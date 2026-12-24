"""Transcript retrieval policy: captions first, then speech-to-text when allowed and set up.

Chinese text is converted to Taiwan Traditional, and each document is saved in the video's folder, where a later fetch with the same speech-to-text choice and subtitle languages reuses it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Literal, Protocol

from ..artifacts import Cached, reuse, temporary_directory
from ..convert_zh import convert_zh, is_japanese
from ..execution import step
from ..identity import VideoRef, require_video_id
from ..schemas import (
    SpeechTranscription,
    TranscriptDocument,
    TranscriptSegment,
    VideoMetadata,
    normalize_text,
)
from ..stt import (
    cloud_stt_configured,
    local_stt_installed,
    transcribe_in_cloud,
    transcribe_locally,
)
from ..video_files import CAPTIONS_ONLY, VideoFiles
from ..youtube import (
    CaptionTranscriptUnavailable,
    YtDlpClient,
    fetch_caption_transcript,
    metadata_has_streams,
)
from .names import metadata_names

type SttChoice = Literal["never", "fallback", "always"]

# Ranks manual subtitles only; automatic captions are taken in the video's spoken language, whatever it is.
SUBTITLE_LANGUAGES = (
    "en",
    "zh-Hant",
    "zh-HK",
    "yue-HK",
    "yue",
    "zh-TW",
    "zh-Hans",
    "zh-CN",
    "zh",
)
# What each speech-to-text choice adds to the saved transcript's name.
STT_LABELS: dict[SttChoice, tuple[str, ...]] = {
    "fallback": (),
    "always": ("stt",),
    "never": (CAPTIONS_ONLY,),
}
STT_NOT_SET_UP = "Speech-to-text is not set up; `youtube doctor` names the next step"


class TranscriptClient(Protocol):
    def metadata(self, video_ref: VideoRef, /, *, streams: bool) -> dict[str, Any]: ...

    def download_transcription_audio(
        self, metadata: dict[str, Any], directory: Path, /
    ) -> Path: ...


def fetch_transcript(
    video_ref: VideoRef,
    *,
    stt: SttChoice = "fallback",
    client: TranscriptClient | None = None,
    metadata: dict[str, Any] | None = None,
    fresh: bool,
) -> Cached[TranscriptDocument]:
    """`never` uses captions only. With `fallback`, missing captions trigger speech-to-text only when configured, otherwise the caption error stands. `always` skips captions and fails when speech-to-text is not set up.

    Unless `fresh`, a saved document avoids both caption and speech requests, even after settings change.
    Metadata is still fetched when absent. Supplied metadata must match this video or the call raises ValueError.
    """
    fetcher = client or YtDlpClient()
    # Captions need no stream addresses, and speech-to-text looks the video up again for them, so this lookup skips the player challenge.
    payload = (
        fetcher.metadata(video_ref, streams=False) if metadata is None else metadata
    )
    if payload.get("id") != require_video_id(video_ref):
        raise ValueError("Supplied metadata does not match requested video")
    video = VideoMetadata.from_yt_dlp(payload)
    entry = reuse(
        VideoFiles.for_video(video.video_id, video.title).source(
            "transcript", *STT_LABELS[stt]
        ),
        {"stt": stt, "subtitle_languages": list(SUBTITLE_LANGUAGES)},
        fresh=fresh,
        compute=lambda: asdict(_fetch_document(payload, stt=stt, client=fetcher)),
    )
    return Cached(TranscriptDocument.from_dict(entry.value), entry.reused, entry.path)


def _fetch_document(
    metadata: dict[str, Any],
    *,
    stt: SttChoice,
    client: TranscriptClient,
) -> TranscriptDocument:
    if stt == "always":
        transcribe = _stt_transcriber()
        if transcribe is None:
            raise RuntimeError(STT_NOT_SET_UP)
        document = _fetch_stt_transcript(metadata, client=client, transcribe=transcribe)
    else:
        try:
            document = fetch_caption_transcript(metadata, languages=SUBTITLE_LANGUAGES)
        except CaptionTranscriptUnavailable as error:
            if stt == "never":
                raise
            transcribe = _stt_transcriber()
            if transcribe is None:
                raise CaptionTranscriptUnavailable(
                    f"{error}. {STT_NOT_SET_UP}"
                ) from error
            step("no captions to use, so transcribing the sound")
            document = _fetch_stt_transcript(
                metadata, client=client, transcribe=transcribe
            )
    if is_japanese(document.text):
        return document
    return replace(
        document,
        segments=[
            replace(segment, text=convert_zh(segment.text))
            for segment in document.segments
        ],
    )


def _stt_transcriber() -> Callable[[Path, list[str]], SpeechTranscription] | None:
    """The transcriber takes the audio and a vocabulary of names to listen for, which local models ignore."""
    if cloud_stt_configured():
        return transcribe_in_cloud
    if local_stt_installed():
        return lambda audio_path, _: transcribe_locally(audio_path)
    return None


def _fetch_stt_transcript(
    metadata_payload: dict[str, Any],
    *,
    client: TranscriptClient,
    transcribe: Callable[[Path, list[str]], SpeechTranscription],
) -> TranscriptDocument:
    metadata = VideoMetadata.from_yt_dlp(metadata_payload)
    with temporary_directory("audio-") as directory:
        # Metadata looked up without the player challenge lacks stream addresses, so the sound then comes from a lookup that solves it.
        audio_path = client.download_transcription_audio(
            metadata_payload
            if metadata_has_streams(metadata_payload)
            else client.metadata(metadata.video_id, streams=True),
            directory,
        )
        transcription = transcribe(audio_path, metadata_names(metadata))
    return TranscriptDocument(
        metadata=metadata,
        language=transcription.language
        or normalize_text(metadata_payload.get("language"))
        or "speech-to-text",
        source="speech-to-text",
        segments=transcription.segments
        or [TranscriptSegment(start_seconds=0, end_seconds=0, text=transcription.text)],
        stt_model=transcription.model,
    )
