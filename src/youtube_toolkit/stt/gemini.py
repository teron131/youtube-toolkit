"""Transcribe audio through the Gemini file store and release the upload even when the model request fails."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from ..execution import redact_api_key
from ..schemas import SpeechTranscription, normalize_text

if TYPE_CHECKING:
    from google import genai

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GeminiProvider:
    label: str
    api_key_env: str
    model: str

    def transcribe(
        self,
        audio_path: Path,
        *,
        api_key: str,
        vocabulary: list[str],
        mime_type: str,
        timeout_seconds: int,
        attempts: int,
        backoff_seconds: float,
    ) -> SpeechTranscription | None:
        """Use the file store to avoid the inline audio size limit.

        This route leaves the language unset and returns untimed text. Requesting word timestamps would limit recordings to 30 minutes.
        """
        from google import genai
        from google.genai import errors, types
        import httpx2

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                # The SDK defaults to v1, which has neither the transcription config nor the transcript it returns.
                api_version="v1beta",
                timeout=timeout_seconds * 1000,
                retry_options=types.HttpRetryOptions(
                    attempts=attempts, initial_delay=backoff_seconds
                ),
            ),
        )
        config = (
            types.GenerateContentConfig(
                audio_transcription_config=types.AudioTranscriptionConfig(
                    custom_vocabulary=vocabulary
                )
            )
            if vocabulary
            else None
        )
        try:
            uploaded = client.files.upload(
                file=audio_path,
                config=types.UploadFileConfig(mime_type=mime_type),
            )
            try:
                response = client.models.generate_content(
                    model=self.model, contents=[uploaded], config=config
                )
            finally:
                _delete_upload(client, uploaded.name, api_key)
        except errors.APIError as error:
            raise RuntimeError(
                f"{self.label} STT request failed ({error.code}): {error.message}"
            ) from error
        except httpx2.TransportError as error:
            raise RuntimeError(f"{self.label} STT request failed: {error}") from error
        # Any reason other than STOP, such as the output limit, leaves the rest of the recording untranscribed.
        reason = response.candidates[0].finish_reason if response.candidates else None
        if reason is not None and reason is not types.FinishReason.STOP:
            raise RuntimeError(f"{self.label} STT stopped early: {reason.name}")
        text = " ".join(
            part_text
            for part in response.parts or []
            if part.audio_transcription
            and (part_text := normalize_text(part.audio_transcription.text))
        )
        return (
            SpeechTranscription(text=text, segments=[], model=self.model)
            if text
            else None
        )


def _delete_upload(client: genai.Client, name: str | None, api_key: str) -> None:
    """Stored files expire by themselves after two days, so a delete that fails, or a file the API left unnamed, must not cost the transcript."""
    from google.genai import errors
    import httpx2

    if name is None:
        return
    try:
        client.files.delete(name=name)
    except (errors.APIError, httpx2.TransportError) as error:
        logger.warning(
            "Could not delete the uploaded Gemini file: %s",
            redact_api_key(error, api_key),
        )
