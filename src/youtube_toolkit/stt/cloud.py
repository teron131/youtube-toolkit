"""Cloud speech-to-text for audio files, with each provider described by a row of settings in PROVIDERS.

ElevenLabs, OpenAI, and xAI take a multipart file upload, Vercel AI Gateway takes base64 audio inside JSON, and Gemini goes through Google's SDK and file store.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from functools import cache
from io import BytesIO
import json
import logging
from pathlib import Path
import re
import shutil
from typing import Any, Literal
import urllib.error
import urllib.request
from uuid import uuid4

from ..config import (
    DEFAULT_ELEVENLABS_STT_MODEL,
    DEFAULT_GEMINI_STT_MODEL,
    DEFAULT_OPENAI_STT_MODEL,
    DEFAULT_STT_PROVIDER,
    DEFAULT_VERCEL_STT_MODEL,
    DEFAULT_XAI_STT_MODEL,
    config_value,
    stt_provider_name,
)
from ..execution import provider_opener, redact_api_key, retry_transient, step
from ..schemas import SpeechTranscription
from .gemini import GeminiProvider
from .responses import parse_transcription
from .synthetic_audio import tone_recording

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class HttpProvider:
    """`vocabulary_field` is the multipart field repeated once per vocabulary term; Vercel AI Gateway documents no way to send one."""

    label: str
    url: str
    api_key_env: str
    auth_header: str
    model: str
    model_field: str = "model"
    auth_prefix: str = ""
    extra_fields: dict[str, str] = field(default_factory=dict)
    vocabulary_field: str | None = None
    language_key: str = "language"
    request_style: Literal["multipart", "vercel"] = "multipart"


# No provider is sent a language, so each detects it; a fixed language would bias the transcription toward it.
type CloudProvider = HttpProvider | GeminiProvider

PROVIDERS: dict[str, CloudProvider] = {
    "elevenlabs": HttpProvider(
        label="ElevenLabs",
        url="https://api.elevenlabs.io/v1/speech-to-text",
        api_key_env="ELEVENLABS_API_KEY",
        auth_header="xi-api-key",
        model=DEFAULT_ELEVENLABS_STT_MODEL,
        model_field="model_id",
        extra_fields={"tag_audio_events": "false", "timestamps_granularity": "word"},
        # ElevenLabs bills transcription with keyterms at a 20% premium.
        vocabulary_field="keyterms",
        language_key="language_code",
    ),
    "gemini": GeminiProvider(
        label="Gemini", api_key_env="GEMINI_API_KEY", model=DEFAULT_GEMINI_STT_MODEL
    ),
    "openai": HttpProvider(
        label="OpenAI",
        url="https://api.openai.com/v1/audio/transcriptions",
        api_key_env="OPENAI_API_KEY",
        auth_header="Authorization",
        model=DEFAULT_OPENAI_STT_MODEL,
        auth_prefix="Bearer ",
        # Only gpt-transcribe takes keywords; other OpenAI models reject the field.
        vocabulary_field="keywords[]",
        language_key="languages",
    ),
    "vercel": HttpProvider(
        label="Vercel AI Gateway",
        url="https://ai-gateway.vercel.sh/v4/ai/transcription-model",
        api_key_env="AI_GATEWAY_API_KEY",
        auth_header="Authorization",
        model=DEFAULT_VERCEL_STT_MODEL,
        auth_prefix="Bearer ",
        request_style="vercel",
    ),
    "xai": HttpProvider(
        label="xAI",
        url="https://api.x.ai/v1/stt",
        api_key_env="XAI_API_KEY",
        auth_header="Authorization",
        model=DEFAULT_XAI_STT_MODEL,
        auth_prefix="Bearer ",
        vocabulary_field="keyterm",
    ),
}
# The strictest of the providers' vocabulary limits. xAI takes at most 100 terms, ElevenLabs rejects terms of 50 characters, of more than five words, or with brackets or a backslash, and OpenAI rejects angle brackets and line breaks.
MAX_VOCABULARY_TERMS = 100
MAX_TERM_CHARACTERS = 49
MAX_TERM_WORDS = 5
UNSAFE_TERM = re.compile(r"[<>{}\[\]\\\r\n]")
# The gateway's transcription route is versioned through these two headers.
VERCEL_PROTOCOL_HEADERS = {
    "ai-gateway-protocol-version": "0.0.1",
    "ai-transcription-model-specification-version": "4",
}
REQUEST_TIMEOUT_SECONDS = 300
REQUEST_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = 1.0
AUDIO_CONTENT_TYPES = {
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".m4a": "audio/x-m4a",
    ".mp3": "audio/mpeg",
    ".mp4": "audio/mp4",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".wav": "audio/wav",
    ".webm": "audio/webm",
}


def cloud_provider() -> CloudProvider:
    """An unknown STT_PROVIDER selects the default and warns once per distinct unknown name."""
    return PROVIDERS[_known_provider(stt_provider_name())]


@cache
def _known_provider(name: str) -> str:
    if name in PROVIDERS:
        return name
    logger.warning(
        "STT_PROVIDER=%s is not one of %s; falling back to the default %s",
        name,
        ", ".join(PROVIDERS),
        DEFAULT_STT_PROVIDER,
    )
    return DEFAULT_STT_PROVIDER


def cloud_stt_configured() -> bool:
    return config_value(cloud_provider().api_key_env) is not None


def transcribe_in_cloud(audio_path: Path, vocabulary: list[str]) -> SpeechTranscription:
    """`vocabulary` lists names to listen for, most important first; terms past the providers' limits are left out."""
    if not audio_path.is_file():
        raise ValueError(f"audio file does not exist: {audio_path}")
    provider = cloud_provider()
    step("transcribing the sound with %s", provider.label)
    transcription = _send(audio_path, provider, _usable_terms(vocabulary))
    if transcription is None:
        raise ValueError(
            f"{provider.label} STT response did not include transcript text"
        )
    return transcription


def cloud_stt_status() -> dict[str, Any]:
    provider = cloud_provider()
    return {
        "provider": provider.label,
        "model": provider.model,
        "key_set": cloud_stt_configured(),
    }


def check_cloud_stt() -> dict[str, Any]:
    """Send a billable test tone. A rejected key, endpoint or model raises with the provider's reason."""
    provider = cloud_provider()
    with tone_recording() as tone_path:
        _send(tone_path, provider, [])
    return {**cloud_stt_status(), "working": True}


def _usable_terms(vocabulary: list[str]) -> list[str]:
    terms = [
        term
        for term in dict.fromkeys(term.strip() for term in vocabulary)
        if term
        and len(term) <= MAX_TERM_CHARACTERS
        and len(term.split()) <= MAX_TERM_WORDS
        and not UNSAFE_TERM.search(term)
    ]
    return terms[:MAX_VOCABULARY_TERMS]


def _send(
    audio_path: Path, provider: CloudProvider, vocabulary: list[str]
) -> SpeechTranscription | None:
    """None means the provider heard no speech."""
    api_key = config_value(provider.api_key_env)
    if api_key is None:
        raise ValueError(
            f"{provider.api_key_env} is required for {provider.label} speech-to-text"
        )
    try:
        if isinstance(provider, GeminiProvider):
            return provider.transcribe(
                audio_path,
                api_key=api_key,
                vocabulary=vocabulary,
                mime_type=audio_content_type(audio_path),
                timeout_seconds=REQUEST_TIMEOUT_SECONDS,
                attempts=REQUEST_ATTEMPTS,
                backoff_seconds=RETRY_BACKOFF_SECONDS,
            )
        if provider.request_style == "vercel":
            data, headers = _vercel_upload(audio_path, provider)
        else:
            data, headers = _multipart_upload(audio_path, provider, vocabulary)
        request = urllib.request.Request(  # noqa: S310 - fixed HTTPS API endpoints from the provider table.
            provider.url,
            data=data,
            headers={
                provider.auth_header: f"{provider.auth_prefix}{api_key}",
                **headers,
            },
            method="POST",
        )
        response = run_json_request(request, provider_name=provider.label)
        return parse_transcription(
            response, language_key=provider.language_key, model=provider.model
        )
    except RuntimeError as error:
        if api_key not in str(error):
            raise
        raise RuntimeError(redact_api_key(error, api_key)) from error


def _vercel_upload(
    audio_path: Path, provider: HttpProvider
) -> tuple[bytes, dict[str, str]]:
    body = BytesIO()
    body.write(b'{"audio": "')
    with audio_path.open("rb") as audio:
        # Three-byte groups keep base64 padding at EOF alone, so successive chunks encode exactly as one file.
        while chunk := audio.read(3 * 64 * 1024):
            body.write(base64.b64encode(chunk))
    body.write(
        b'", "mediaType": ' + json.dumps(audio_content_type(audio_path)).encode() + b"}"
    )
    return body.getvalue(), {
        **VERCEL_PROTOCOL_HEADERS,
        "ai-model-id": provider.model,
        "Content-Type": "application/json",
    }


def _multipart_upload(
    audio_path: Path,
    provider: HttpProvider,
    vocabulary: list[str],
) -> tuple[bytes, dict[str, str]]:
    fields = [(provider.model_field, provider.model), *provider.extra_fields.items()]
    vocabulary_field = provider.vocabulary_field
    if vocabulary_field is not None:
        fields += [(vocabulary_field, term) for term in vocabulary]
    body, content_type = encode_multipart_form(fields=fields, file_path=audio_path)
    return body, {"Content-Type": content_type}


def audio_content_type(audio_path: Path) -> str:
    return AUDIO_CONTENT_TYPES.get(
        audio_path.suffix.casefold(), "application/octet-stream"
    )


def run_json_request(
    request: urllib.request.Request, *, provider_name: str
) -> dict[str, Any]:
    def request_payload() -> dict[str, Any]:
        with provider_opener().open(
            request, timeout=REQUEST_TIMEOUT_SECONDS
        ) as response:
            raw_response = response.read()
        response_data = json.loads(raw_response)
        if not isinstance(response_data, dict):
            raise json.JSONDecodeError("STT response was not a JSON object", "", 0)
        return response_data

    try:
        return retry_transient(
            request_payload,
            attempts=REQUEST_ATTEMPTS,
            backoff_seconds=RETRY_BACKOFF_SECONDS,
            retryable_errors=(urllib.error.URLError, json.JSONDecodeError),
        )
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"{provider_name} STT request failed ({error.code}): {detail}"
        ) from error
    except urllib.error.URLError as error:
        raise RuntimeError(
            f"{provider_name} STT request failed: {error.reason}"
        ) from error
    except json.JSONDecodeError as error:
        raise RuntimeError(
            f"{provider_name} STT response was not valid JSON"
        ) from error


def encode_multipart_form(
    *,
    fields: list[tuple[str, str]],
    file_path: Path,
) -> tuple[bytes, str]:
    """A field name may repeat, as vocabulary fields do; every multipart provider expects the audio under the `file` field."""
    boundary = f"----youtube-toolkit-{uuid4().hex}"
    body = BytesIO()
    for name, value in fields:
        body.write(f"--{boundary}\r\n".encode())
        body.write(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.write(f"{value}\r\n".encode())
    body.write(f"--{boundary}\r\n".encode())
    body.write(
        f'Content-Disposition: form-data; name="file"; filename="{file_path.name}"\r\n'.encode()
    )
    body.write(f"Content-Type: {audio_content_type(file_path)}\r\n\r\n".encode())
    with file_path.open("rb") as audio:
        shutil.copyfileobj(audio, body)
    body.write(f"\r\n--{boundary}--\r\n".encode())
    return body.getvalue(), f"multipart/form-data; boundary={boundary}"
