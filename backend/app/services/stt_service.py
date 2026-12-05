import logging
import asyncio
import base64
import tempfile
import uuid
import json
import os
from typing import List, Tuple, Optional
from google import genai
from google.cloud import speech_v1 as speech
from google.cloud import storage
from google.oauth2 import service_account
from google.api_core.exceptions import GoogleAPICallError, NotFound, Forbidden

from app.core.config import settings
from app.models.conversation_models import TranscriptionResult, DiarizedWord

logger = logging.getLogger(__name__)

_INLINE_AUDIO_LIMIT_BYTES = 15 * 1024 * 1024  # 15 MB inline base64 cap
_SUPPORTED_AUDIO_MIMES = {
    "audio/wav",
    "audio/mp3",
    "audio/aiff",
    "audio/aac",
    "audio/ogg",
    "audio/flac",
    "audio/mpeg",
    "audio/m4a",
    "audio/l16",
    "audio/opus",
    "audio/alaw",
    "audio/mulaw",
    "audio/webm",
}
_EXT_TO_MIME = {
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".aiff": "audio/aiff",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".mpeg": "audio/mpeg",
    ".m4a": "audio/m4a",
    ".mp4": "audio/m4a",
    ".opus": "audio/opus",
    ".webm": "audio/webm",
}


def _normalize_mime_type(mime_type: Optional[str], filename: Optional[str] = None) -> str:
    """Normalizes browser MIME types (e.g. 'audio/webm;codecs=opus') to Gemini-supported audio MIME types."""
    base = (mime_type or "").split(";")[0].strip().lower()
    aliases = {
        "audio/x-wav": "audio/wav",
        "audio/wave": "audio/wav",
        "audio/x-m4a": "audio/m4a",
        "audio/mp4": "audio/m4a",
        "video/webm": "audio/webm",
        "video/ogg": "audio/ogg",
    }
    base = aliases.get(base, base)
    if base in _SUPPORTED_AUDIO_MIMES:
        return base
    if filename:
        ext = os.path.splitext(filename)[1].lower()
        if ext in _EXT_TO_MIME:
            return _EXT_TO_MIME[ext]
    return "audio/webm"


def _parse_offset_seconds(offset: Optional[str]) -> float:
    if not offset:
        return 0.0
    try:
        return float(str(offset).rstrip("s").strip())
    except (ValueError, TypeError):
        return 0.0


class STTService:
    def __init__(self):
        self.project_id = settings.GCP_PROJECT_ID
        self.language_code = settings.STT_LANGUAGE_CODE
        self.max_speakers = settings.STT_MAX_SPEAKERS

        # 0. Initialize Gemini Transcribe client when GEMINI_API_KEY is available (no GCS/GCP billing required)
        self._gemini_client = None
        if getattr(settings, "GEMINI_API_KEY", None) and settings.GEMINI_API_KEY.strip():
            try:
                self._gemini_client = genai.Client(
                    api_key=settings.GEMINI_API_KEY.strip(),
                    http_options={"api_version": "v1beta"},
                )
                logger.info("[STTService] Gemini 3.5 Transcribe client initialized (using GEMINI_API_KEY).")
            except Exception as e:
                logger.warning(f"[STTService] Could not initialize Gemini Transcribe client: {e}")

        # Load bucket name from settings or env
        self.bucket_name = (
            getattr(settings, "GCP_BUCKET_NAME", None)
            or getattr(settings, "GCP_STT_BUCKET_NAME", None)
            or os.environ.get("GCP_BUCKET_NAME")
            or os.environ.get("GCP_STT_BUCKET_NAME")
            or ""
        )

        # 1. Explicitly load service account credentials from JSON file
        cred_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", settings.GOOGLE_APPLICATION_CREDENTIALS)
        self.credentials = None
        
        if cred_path and os.path.exists(cred_path):
            try:
                self.credentials = service_account.Credentials.from_service_account_file(cred_path)
                if not self.project_id or self.project_id == "your_gcp_project_id":
                    self.project_id = self.credentials.project_id
                logger.info(
                    f"[STTService] Loaded credentials for service account: "
                    f"{getattr(self.credentials, 'service_account_email', 'unknown')} | project={self.project_id}"
                )
            except Exception as e:
                logger.error(f"[STTService] Failed to load credentials from {cred_path}: {e}")

        # 2. Initialize SpeechClient with exact same credentials
        try:
            if self.credentials:
                self.client = speech.SpeechClient(credentials=self.credentials)
            else:
                self.client = speech.SpeechClient()
            logger.info("[STTService] SpeechClient initialized successfully.")
        except Exception as e:
            logger.error(f"[STTService] Could not initialize SpeechClient: {e}")
            self.client = None

        # 3. Initialize GCS StorageClient with exact same credentials
        try:
            if self.credentials:
                self.storage_client = storage.Client(credentials=self.credentials, project=self.project_id)
            else:
                self.storage_client = storage.Client(project=self.project_id)
            logger.info(
                f"[STTService] GCS StorageClient initialized successfully (target bucket='{self.bucket_name}')."
            )
        except Exception as e:
            logger.error(f"[STTService] Could not initialize GCS StorageClient: {e}")
            self.storage_client = None

    async def upload_audio_to_gcs(self, audio_bytes: bytes) -> Tuple[str, storage.Blob]:
        """
        Uploads audio bytes to GCS bucket and returns the gs:// URI and Blob reference.
        Provides verbose logging for tracking permissions, bucket existence, and upload status.
        """
        if not self.storage_client:
            raise RuntimeError(
                "GCS Storage client is not initialized. Please verify your GCP service account credentials."
            )

        if not self.bucket_name:
            raise ValueError(
                "GCP_BUCKET_NAME environment variable is missing. "
                "Please set GCP_BUCKET_NAME in your backend/.env file."
            )

        filename = f"audio_{uuid.uuid4().hex}.webm"
        gcs_uri = f"gs://{self.bucket_name}/{filename}"
        sa_email = getattr(self.credentials, "service_account_email", "default application credentials")

        logger.info(
            f"[GCS Upload] Initiating upload of {len(audio_bytes)} bytes to '{gcs_uri}'\n"
            f"  • Project: {self.project_id}\n"
            f"  • Bucket: {self.bucket_name}\n"
            f"  • Service Account: {sa_email}\n"
            f"  • Content-Type: audio/webm"
        )

        try:
            bucket = self.storage_client.bucket(self.bucket_name)
            blob = bucket.blob(filename)
            
            # Upload string buffer to GCS asynchronously
            await asyncio.to_thread(blob.upload_from_string, audio_bytes, content_type="audio/webm")
            
            logger.info(f"[GCS Upload Success] Audio file available at: {gcs_uri}")
            return gcs_uri, blob

        except Forbidden as e:
            logger.error(
                f"[GCS Permission Denied] 403 Forbidden while uploading to '{gcs_uri}':\n"
                f"  • Service Account: {sa_email}\n"
                f"  • Error: {e}\n"
                f"  • Required Action: Grant 'Storage Object Admin' (roles/storage.objectAdmin) or 'Storage Admin' "
                f"to '{sa_email}' on bucket '{self.bucket_name}' or project '{self.project_id}'."
            )
            raise RuntimeError(
                f"Permission denied on GCS bucket '{self.bucket_name}'. "
                f"Ensure '{sa_email}' has the 'Storage Object Admin' role."
            ) from e

        except NotFound as e:
            logger.error(
                f"[GCS Bucket Not Found] 404 Not Found for bucket '{self.bucket_name}':\n"
                f"  • Error: {e}\n"
                f"  • Required Action: Please create bucket '{self.bucket_name}' in the Google Cloud Console "
                f"under project '{self.project_id}'."
            )
            raise RuntimeError(
                f"GCS bucket '{self.bucket_name}' does not exist. "
                f"Please create it in your Google Cloud Console."
            ) from e

        except GoogleAPICallError as e:
            logger.error(f"[GCS API Error] Failed uploading to '{gcs_uri}': {e}")
            raise RuntimeError(f"GCS upload failed: {e}") from e

        except Exception as e:
            logger.error(f"[GCS Unexpected Error] Failed uploading to '{gcs_uri}': {e}")
            raise e

    def _parse_response(self, response) -> TranscriptionResult:
        full_transcript = ""
        words: List[DiarizedWord] = []
        speakers_seen = set()

        if not response.results:
            return TranscriptionResult(full_transcript="", words=[], speaker_count=0)

        # 1. Accumulate full transcript across all utterances
        for result in response.results:
            if result.alternatives and result.alternatives[0].transcript:
                full_transcript += result.alternatives[0].transcript + " "

        # 2. Extract diarized words
        # In Google Cloud Speech V1, if diarization is enabled, it often appends a final pseudo-result
        # that contains no transcript but has all the diarized words for the entire audio.
        # If this pseudo-result is present, we only extract words from it.
        # Otherwise, the diarized words are distributed across the individual result chunks.
        last_result = response.results[-1] if response.results else None
        is_pseudo_result = False
        
        if last_result and last_result.alternatives:
            last_alt = last_result.alternatives[0]
            has_transcript = bool(last_alt.transcript.strip())
            has_words = len(last_alt.words) > 0
            # If the last result has words but no transcript, it's the aggregated pseudo-result
            if not has_transcript and has_words:
                is_pseudo_result = True

        if is_pseudo_result:
            # Final result contains the aggregated words for the entire audio
            target_results = [last_result]
        else:
            # Each result chunk contains its own words in sequence
            target_results = response.results

        for result in target_results:
            if not result.alternatives:
                continue
            alternative = result.alternatives[0]
            for word_info in alternative.words:
                start_time = word_info.start_time.total_seconds()
                end_time = word_info.end_time.total_seconds()
                speaker_tag = getattr(word_info, "speaker_tag", 1) or 1
                
                try:
                    speaker_id = int(str(speaker_tag).replace("speaker_", ""))
                except ValueError:
                    speaker_id = 1

                speakers_seen.add(speaker_id)
                words.append(DiarizedWord(
                    word=word_info.word,
                    start_time=start_time,
                    end_time=end_time,
                    speaker_tag=speaker_id
                ))

        speaker_count = len(speakers_seen)
        logger.info(
            f"[STT Result] Extracted {len(words)} words across {speaker_count} speaker(s): {sorted(list(speakers_seen))}"
        )
        
        return TranscriptionResult(
            full_transcript=full_transcript.strip(),
            words=words,
            speaker_count=speaker_count
        )

    def _parse_gemini_response(self, response) -> TranscriptionResult:
        full_transcript = (getattr(response, "output_text", None) or "").strip()
        words: List[DiarizedWord] = []
        speaker_map: dict[str, int] = {}
        fallback_text_parts: List[str] = []

        for step in (getattr(response, "steps", None) or []):
            for content_item in (getattr(step, "content", None) or []):
                item_text = getattr(content_item, "text", None)
                if item_text:
                    fallback_text_parts.append(item_text)
                for ann in (getattr(content_item, "annotations", None) or []):
                    ann_type = getattr(ann, "type", None) or (ann.get("type") if isinstance(ann, dict) else None)
                    if ann_type != "word_info":
                        continue
                    word_text = getattr(ann, "text", None) if not isinstance(ann, dict) else ann.get("text")
                    if not word_text:
                        continue
                    raw_speaker = (
                        getattr(ann, "speaker", None) if not isinstance(ann, dict) else ann.get("speaker")
                    ) or "spk:0"
                    speaker_id = speaker_map.setdefault(str(raw_speaker), len(speaker_map) + 1)
                    start_off = getattr(ann, "start_offset", None) if not isinstance(ann, dict) else ann.get("start_offset")
                    end_off = getattr(ann, "end_offset", None) if not isinstance(ann, dict) else ann.get("end_offset")
                    words.append(
                        DiarizedWord(
                            word=word_text,
                            start_time=_parse_offset_seconds(start_off),
                            end_time=_parse_offset_seconds(end_off),
                            speaker_tag=speaker_id,
                        )
                    )

        if not full_transcript and fallback_text_parts:
            full_transcript = " ".join(fallback_text_parts).strip()

        speaker_count = len(speaker_map) if speaker_map else (1 if full_transcript else 0)
        logger.info(
            f"[Gemini STT Result] Extracted {len(words)} words across {speaker_count} speaker(s)"
        )
        return TranscriptionResult(
            full_transcript=full_transcript,
            words=words,
            speaker_count=speaker_count,
        )

    async def _transcribe_with_gemini(
        self,
        audio_bytes: bytes,
        language: Optional[str] = None,
        mime_type: Optional[str] = None,
    ) -> TranscriptionResult:
        normalized_mime = _normalize_mime_type(mime_type)
        lang = language or self.language_code

        uploaded_file = None
        tmp_path = None
        try:
            if len(audio_bytes) <= _INLINE_AUDIO_LIMIT_BYTES:
                b64_audio = base64.b64encode(audio_bytes).decode("ascii")
                input_payload = [{"type": "audio", "data": b64_audio, "mime_type": normalized_mime}]
            else:
                suffix = next((ext for ext, m in _EXT_TO_MIME.items() if m == normalized_mime), ".webm")
                fd, tmp_path = tempfile.mkstemp(suffix=suffix)
                with os.fdopen(fd, "wb") as f:
                    f.write(audio_bytes)
                uploaded_file = await asyncio.to_thread(
                    self._gemini_client.files.upload,
                    file=tmp_path,
                    config={"mime_type": normalized_mime},
                )
                input_payload = [{"type": "audio", "uri": uploaded_file.uri, "mime_type": normalized_mime}]

            def _run_transcribe(lang_codes: List[str]):
                return self._gemini_client.interactions.create(
                    model="gemini-3.5-transcribe",
                    input=input_payload,
                    generation_config={
                        "transcription_config": {
                            "language_codes": lang_codes,
                            "mode": {
                                "type": "verbatim",
                                "diarization_mode": "speaker",
                                "timestamp_granularities": ["word"],
                            },
                        }
                    },
                )

            logger.info(
                f"[Gemini STT] Transcribing {len(audio_bytes)} bytes ({normalized_mime}, lang={lang})..."
            )
            lang_codes = [lang] if lang else []
            try:
                response = await asyncio.to_thread(_run_transcribe, lang_codes)
            except Exception as exc:
                if lang_codes and "language" in str(exc).lower():
                    logger.warning(f"[Gemini STT] Retrying with auto language detection after error: {exc}")
                    response = await asyncio.to_thread(_run_transcribe, [])
                else:
                    raise

            return self._parse_gemini_response(response)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            if uploaded_file is not None:
                try:
                    await asyncio.to_thread(self._gemini_client.files.delete, name=uploaded_file.name)
                except Exception as cleanup_err:
                    logger.warning(f"[Gemini STT] Failed to delete uploaded file: {cleanup_err}")

    async def transcribe(
        self,
        audio_bytes: bytes,
        language: str = None,
        mime_type: Optional[str] = None,
    ) -> TranscriptionResult:
        if self._gemini_client:
            return await self._transcribe_with_gemini(audio_bytes, language=language, mime_type=mime_type)

        if not self.client:
            raise RuntimeError("STT client not initialized. Provide GEMINI_API_KEY or configure GCP credentials.")

        lang = language or self.language_code

        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.WEBM_OPUS,
            language_code=lang,
            model="latest_long",
            enable_automatic_punctuation=True,
            enable_word_time_offsets=True,
            diarization_config=speech.SpeakerDiarizationConfig(
                enable_speaker_diarization=True,
                min_speaker_count=2,
                max_speaker_count=self.max_speakers,
            ),
        )

        blob: Optional[storage.Blob] = None
        gcs_uri: Optional[str] = None

        try:
            # 1. Upload audio bytes to GCS and get gs:// URI
            gcs_uri, blob = await self.upload_audio_to_gcs(audio_bytes)

            # 2. Configure STT using the GCS URI (bypasses 60-second inline audio limit)
            audio = speech.RecognitionAudio(uri=gcs_uri)

            logger.info(f"[STT] Submitting long_running_recognize request for URI: {gcs_uri}...")
            operation = await asyncio.to_thread(self.client.long_running_recognize, config=config, audio=audio)
            
            logger.info("[STT] Processing audio via Google Cloud Speech-to-Text...")
            response = await asyncio.to_thread(operation.result, timeout=600)
            
            logger.info("[STT] Transcription and Diarization completed successfully.")
            return self._parse_response(response)

        except Exception as e:
            logger.error(f"[STT Failed] Error during speech recognition for {gcs_uri}: {e}")
            raise e

        finally:
            # 3. Clean up the temporary blob from GCS
            if blob:
                try:
                    logger.info(f"[GCS Cleanup] Deleting temporary audio blob '{gcs_uri}'...")
                    await asyncio.to_thread(blob.delete)
                    logger.info(f"[GCS Cleanup] Successfully deleted temporary audio blob '{gcs_uri}'.")
                except Exception as e:
                    logger.warning(f"[GCS Cleanup] Failed to delete blob '{gcs_uri}': {e}")

stt_service = STTService()
