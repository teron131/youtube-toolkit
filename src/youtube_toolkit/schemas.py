"""Normalize YouTube payloads and media times for the workflows that share video metadata and saved transcripts."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import date
import math
from typing import Any, Literal, overload

from .convert_zh import convert_zh
from .identity import extract_channel_identity, is_video_id, video_url

TranscriptSource = Literal["subtitles", "automatic_captions", "speech-to-text"]


def without_media_tracks(
    metadata: dict[str, Any], *, keep_captions: bool
) -> dict[str, Any]:
    """Return a shallow copy for metadata-only consumers after recording the full lookup. Downloads and transcript selection need the original."""
    dropped = {"formats", "requested_formats", "requested_downloads"}
    if not keep_captions:
        dropped |= {"automatic_captions", "subtitles"}
    return {name: value for name, value in metadata.items() if name not in dropped}


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    video_id: str
    url: str
    title: str | None = None
    channel: str | None = None
    channel_id: str | None = None
    channel_handle: str | None = None
    upload_date: str | None = None
    duration_seconds: float | None = None
    view_count: int | None = None
    like_count: int | None = None
    description: str | None = None
    thumbnail: str | None = None
    # The largest picture, None when the lookup lists no formats.
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    tags: list[str] = field(default_factory=list)
    chapters: list[VideoChapter] = field(default_factory=list)
    # Empty for a video with too few views for YouTube to say.
    most_replayed: list[ReplayedSpan] = field(default_factory=list)

    @classmethod
    def from_yt_dlp(cls, metadata: dict[str, Any]) -> VideoMetadata:
        video_id = normalize_text(metadata.get("id"))
        if video_id is None:
            raise ValueError("yt-dlp metadata did not include a video id")
        if not is_video_id(video_id):
            raise ValueError("yt-dlp metadata did not include a valid video id")

        channel_identity = extract_channel_identity(metadata)
        return cls(
            video_id=video_id,
            url=video_url(video_id),
            title=normalize_title(metadata.get("title")),
            channel=normalize_text(metadata.get("uploader") or metadata.get("channel")),
            channel_id=channel_identity.youtube_channel_id,
            channel_handle=channel_identity.channel_handle,
            upload_date=normalize_upload_date(metadata.get("upload_date")),
            duration_seconds=normalize_number(metadata.get("duration")),
            view_count=normalize_count(metadata.get("view_count")),
            like_count=normalize_count(metadata.get("like_count")),
            description=normalize_text(metadata.get("description")),
            thumbnail=normalize_text(metadata.get("thumbnail")),
            width=normalize_count(metadata.get("width")),
            height=normalize_count(metadata.get("height")),
            fps=normalize_number(metadata.get("fps")),
            tags=list(metadata.get("tags") or []),
            chapters=[
                VideoChapter.from_yt_dlp(chapter)
                for chapter in metadata.get("chapters") or []
            ],
            most_replayed=[
                ReplayedSpan(span["start_time"], span["end_time"], span["value"])
                for span in metadata.get("heatmap") or []
            ],
        )

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> VideoMetadata:
        fields = {
            name: value
            for name, value in saved.items()
            if name not in ("chapters", "most_replayed")
        }
        return cls(
            **fields,
            chapters=[VideoChapter(**chapter) for chapter in saved["chapters"]],
            # Saved without it by toolkit 0.41.0 and earlier.
            most_replayed=[
                ReplayedSpan(**span) for span in saved.get("most_replayed", [])
            ],
        )


@dataclass(frozen=True, slots=True)
class ReplayedSpan:
    """Replay intensity is relative to the most replayed span, whose value is 1."""

    start_seconds: float
    end_seconds: float
    intensity: float


@dataclass(frozen=True, slots=True)
class VideoChapter:
    title: str
    start_seconds: float
    end_seconds: float | None

    @classmethod
    def from_yt_dlp(cls, chapter: dict[str, Any]) -> VideoChapter:
        return cls(
            title=str(chapter.get("title") or "Untitled chapter"),
            start_seconds=float(chapter.get("start_time") or 0),
            end_seconds=float(chapter["end_time"])
            if chapter.get("end_time") is not None
            else None,
        )


@dataclass(frozen=True, slots=True)
class TranscriptSegment:
    start_seconds: float
    end_seconds: float
    text: str


@dataclass(frozen=True, slots=True)
class SpeechTranscription:
    """`segments` is empty when the route reports no timing, and `language` is None when it reports no detected language."""

    text: str
    segments: list[TranscriptSegment]
    model: str
    language: str | None = None


@dataclass(frozen=True, slots=True)
class TranscriptRewrite:
    model: str
    # False for a cleaned-up copy in the transcript's own language.
    translated: bool


@dataclass(frozen=True, slots=True)
class TranscriptDocument:
    """Without timing, a speech-to-text document holds one untimed segment at 0 seconds, and without a detected language its `language` is `speech-to-text`.

    After a translation, `language` is the target language as the caller wrote it.
    """

    metadata: VideoMetadata
    language: str
    source: TranscriptSource
    segments: list[TranscriptSegment]
    rewrite: TranscriptRewrite | None = None
    stt_model: str | None = None

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> TranscriptDocument:
        return cls(
            metadata=VideoMetadata.from_dict(saved["metadata"]),
            language=saved["language"],
            source=saved["source"],
            segments=[TranscriptSegment(**segment) for segment in saved["segments"]],
            rewrite=None
            if saved["rewrite"] is None
            else TranscriptRewrite(**saved["rewrite"]),
            stt_model=saved["stt_model"],
        )

    @property
    def text(self) -> str:
        return " ".join(segment.text for segment in self.segments)

    @property
    def timed(self) -> bool:
        return any(
            segment.end_seconds > segment.start_seconds for segment in self.segments
        )

    def chapter_starts(
        self, segments: list[TranscriptSegment]
    ) -> dict[int, str | None]:
        """The first of `segments` in each chapter's run, by the chapter the segment starts in, with that chapter's title; segments before the first chapter start an untitled run.

        `segments` are this document's lines or sentences cut from them. An untimed document gets one untitled run rather than all its text under the first chapter.
        """
        chapters = self.metadata.chapters if self.timed else []
        ordered = sorted(chapters, key=lambda chapter: chapter.start_seconds)
        starts = [chapter.start_seconds for chapter in ordered]
        runs: dict[int, str | None] = {}
        current: int | None = None
        for index, segment in enumerate(segments):
            chapter = bisect_right(starts, segment.start_seconds) - 1
            if chapter != current:
                runs[index] = ordered[chapter].title if chapter >= 0 else None
                current = chapter
        return runs


@overload
def parse_duration(value: str) -> float: ...
@overload
def parse_duration(value: None) -> None: ...
def parse_duration(value: str | None) -> float | None:
    """Parse seconds, MM:SS or HH:MM:SS. Only seconds may include a fraction. `1:15.25` → 75.25."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        raise ValueError("durations must be non-empty")
    *larger, seconds = stripped.split(":")
    if (
        len(larger) > 2
        or not all(part.isdigit() for part in larger)
        or not seconds.replace(".", "", 1).isdigit()
    ):
        raise ValueError(f"Invalid duration: {value}")

    minutes = 0
    for part in larger:
        minutes = minutes * 60 + int(part)
    return minutes * 60 + float(seconds)


@dataclass(frozen=True, slots=True)
class VideoRange:
    """The seconds of a video that a download or vision run covers. An explicit range is cut and named even when it spans the whole video."""

    start: float
    end: float
    explicit: bool
    video_duration: float

    @classmethod
    def resolve(
        cls, metadata: VideoMetadata, start: float | None, end: float | None
    ) -> VideoRange:
        """An `end` past the video stops at its end."""
        duration = require_duration(metadata)
        first = 0.0 if start is None else start
        last = duration if end is None else min(end, duration)
        if not 0 <= first < last:
            raise ValueError(
                "A range must start before it ends and before the video ends"
            )
        return cls(
            first,
            last,
            explicit=start is not None or end is not None,
            video_duration=duration,
        )

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def section(self) -> tuple[float, float] | None:
        """The cut to request, or None for the whole video."""
        return (self.start, self.end) if self.explicit else None


def require_duration(metadata: VideoMetadata) -> float:
    duration = metadata.duration_seconds
    if duration is None:
        raise ValueError(
            f"Missing duration for {metadata.video_id}; a live stream has none until it ends"
        )
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Missing valid duration for {metadata.video_id}")
    return duration


def parse_upload_date(value: Any) -> date | None:
    """Accept compact yt-dlp dates and ISO dates, returning None for invalid input. `20251207` → 2025-12-07."""
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        return None


def normalize_upload_date(value: Any) -> str | None:
    upload_date = parse_upload_date(value)
    return upload_date.isoformat() if upload_date is not None else None


def normalize_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped_value = value.strip()
    return stripped_value or None


def normalize_title(value: Any) -> str | None:
    normalized_text = normalize_text(value)
    if normalized_text is None:
        return None
    return convert_zh(normalized_text)


def normalize_count(count: Any) -> int | None:
    if isinstance(count, bool):
        return None
    if isinstance(count, int):
        return count
    return None


def normalize_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    return None
