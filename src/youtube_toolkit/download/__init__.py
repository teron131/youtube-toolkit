"""Download media files or JPEG frames with shared quality and time-range rules."""

from .frames import (
    FrameDownload,
    FrameFolderDownload,
    FrameKind,
    download_frames,
    download_frames_at,
    download_frames_every,
)
from .media import (
    DEFAULT_DOWNLOAD_QUALITY,
    DOWNLOAD_SIZES,
    DownloadQuality,
    MediaDownload,
    MediaKind,
    MediaTarget,
    download_media,
    prepare_media,
)

__all__ = [
    "DEFAULT_DOWNLOAD_QUALITY",
    "DOWNLOAD_SIZES",
    "DownloadQuality",
    "FrameDownload",
    "FrameFolderDownload",
    "FrameKind",
    "MediaDownload",
    "MediaKind",
    "MediaTarget",
    "download_frames",
    "download_frames_at",
    "download_frames_every",
    "download_media",
    "prepare_media",
]
