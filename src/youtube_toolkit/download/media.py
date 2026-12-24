"""Save video or audio to one file and supply the quality limits, time allowance and FFmpeg check shared with frame downloads."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
import shutil
from typing import Any, Literal, NotRequired, TypedDict

from ..ffmpeg_utils import frame_rate, range_fault
from ..schemas import VideoMetadata, VideoRange
from ..video_files import VideoFiles, range_labels
from ..youtube import YtDlpClient, media_streams

type MediaKind = Literal["video", "audio"]
type DownloadQuality = Literal[
    "360p", "480p", "720p", "1080p", "1440p", "2160p", "4320p"
]

# Frame downloads letterbox other aspect ratios into these 16:9 sizes.
DOWNLOAD_SIZES: dict[DownloadQuality, tuple[int, int]] = {
    "360p": (640, 360),
    "480p": (854, 480),
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "1440p": (2560, 1440),
    "2160p": (3840, 2160),
    "4320p": (7680, 4320),
}
DEFAULT_DOWNLOAD_QUALITY: DownloadQuality = "1080p"
# Allow twice the playing time for slow streams, with the same ten-minute minimum as vision.
MIN_DOWNLOAD_TIMEOUT_SECONDS = 10 * 60


class MediaDownload(TypedDict):
    path: str
    bytes: int
    reused: bool
    # Frame rates can be lower at small sizes, so frame-exact work can tell whether its copy is fine enough.
    fps: NotRequired[float]


def download_media(
    payload: dict[str, Any],
    kind: MediaKind,
    *,
    quality: DownloadQuality,
    start: float | None,
    end: float | None,
    fresh: bool,
    client: YtDlpClient,
    output: Path | None = None,
) -> MediaDownload:
    """Save an optional range in seconds, clamping the end to the video duration.

    Without `output` it goes in the video's results, named `TITLE_1080p.mp4` or `TITLE_sound.m4a` with any range. The quality is the requested cap even when the source is smaller.
    Change an explicit `output` path when any of these change. Unless `fresh`, an existing file is reused by name, with a stream and duration check for ranges only.
    A failed download can leave .part files that yt-dlp resumes for a whole video and replaces for a range.
    """
    target = prepare_media(
        payload, kind, quality=quality, start=start, end=end, output=output
    )
    return target.save(client, fresh=fresh)


@dataclass(frozen=True, slots=True)
class MediaTarget:
    """A resolved destination and stream request. Checking reuse at save time lets a later batch row use a file written by an earlier one."""

    path: Path
    payload: dict[str, Any] = field(repr=False)
    height: int | None
    section: tuple[float, float] | None
    timeout_seconds: int

    def save(self, client: YtDlpClient, *, fresh: bool) -> MediaDownload:
        path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        reused = (
            path.exists()
            and not fresh
            and (
                self.section is None or _holds_section(path, self.height, self.section)
            )
        )
        if not reused:
            require_ffmpeg()
            client.download_media(
                self.payload,
                path,
                height=self.height,
                section=self.section,
                overwrite=fresh or path.exists(),
                timeout_seconds=self.timeout_seconds,
            )
        result: MediaDownload = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "reused": reused,
        }
        if self.height is not None:
            result["fps"] = frame_rate(path)
        return result


def prepare_media(
    payload: dict[str, Any],
    kind: MediaKind,
    *,
    quality: DownloadQuality,
    start: float | None,
    end: float | None,
    output: Path | None,
) -> MediaTarget:
    """Resolve the range and path without touching the destination, so batch rows can be grouped before any file is written."""
    metadata = VideoMetadata.from_yt_dlp(payload)
    span = VideoRange.resolve(metadata, start, end)
    extension = "m4a" if kind == "audio" else "mp4"
    if output is None:
        path = VideoFiles.for_video(metadata.video_id, metadata.title).result(
            "sound" if kind == "audio" else quality,
            *range_labels(span),
            suffix=f".{extension}",
        )
    else:
        # yt-dlp chooses the container by extension.
        if output.suffix != f".{extension}":
            raise ValueError(
                f"A {kind} download is saved as .{extension}, so its output path must end in .{extension}: {output}"
            )
        path = output.absolute()
    return MediaTarget(
        path,
        payload,
        None if kind == "audio" else DOWNLOAD_SIZES[quality][1],
        span.section,
        download_timeout(span),
    )


def download_timeout(span: VideoRange) -> int:
    return max(MIN_DOWNLOAD_TIMEOUT_SECONDS, ceil(2 * span.duration))


def _holds_section(
    path: Path, height: int | None, section: tuple[float, float]
) -> bool:
    start, end = section
    return range_fault(path, media_streams(height), end - start) is None


def require_ffmpeg() -> str:
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise RuntimeError(
            "Downloads need ffmpeg, which joins the picture with its sound, cuts time ranges, and decodes frames"
        )
    return ffmpeg_path
