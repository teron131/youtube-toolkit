"""Download names built from a video's title, channel, labels, and range, and the time a range may take to arrive."""

from __future__ import annotations

from math import ceil, floor

from ..artifacts import normalize_filename_component
from ..schemas import VideoMetadata, VideoRange

# Allow twice the playing time for slow streams, with the same ten-minute minimum as vision.
MIN_DOWNLOAD_TIMEOUT_SECONDS = 10 * 60
# Leave space within a 255-byte filename for range labels, the video ID and yt-dlp's partial-file suffixes.
TITLE_BYTES = 108
CHANNEL_BYTES = 60


def range_stem(metadata: VideoMetadata, span: VideoRange, *labels: str) -> str:
    """An explicit range adds its start and end after the labels: `TITLE_CHANNEL_LABELS_START_END_ID`."""
    if span.explicit:
        labels = (*labels, time_label(span.start), time_label(span.end))
    return filename_stem(metadata, *labels)


def download_timeout(span: VideoRange) -> int:
    return max(MIN_DOWNLOAD_TIMEOUT_SECONDS, ceil(2 * span.duration))


def filename_stem(metadata: VideoMetadata, *labels: str) -> str:
    """`TITLE_CHANNEL_LABELS_ID`, leaving out empty parts; the ID ends it as it ends a video's folder, since a channel can give several videos one title.

    Labels are the toolkit's own, such as `1080p` or `00h01m02.812s`, so they stay as given and keep a time's dot.
    """
    parts = (
        _clipped(normalize_filename_component(metadata.title or ""), TITLE_BYTES),
        _clipped(normalize_filename_component(metadata.channel or ""), CHANNEL_BYTES),
        *labels,
        metadata.video_id,
    )
    return "_".join(part for part in parts if part)


def time_label(seconds: float) -> str:
    """Hours, minutes, and seconds to the millisecond, every part at a fixed width so names list in time order: 62.81275 → `00h01m02.812s`.

    Milliseconds round down, since a time finds the first frame at or after it and a name past its frame would find the next one; rounding to the microsecond first keeps float noise from turning 1.005 into `00h00m01.004s`.
    """
    milliseconds = floor(round(seconds * 1000, 3))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole, fraction = divmod(remainder, 1000)
    return f"{hours:02d}h{minutes:02d}m{whole:02d}.{fraction:03d}s"


def _clipped(text: str, limit: int) -> str:
    """Cut at a UTF-8 character boundary, then drop trailing underscores. At three bytes, `A猫` → `A`."""
    return text.encode()[:limit].decode(errors="ignore").rstrip("_")
