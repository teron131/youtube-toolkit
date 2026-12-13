"""Paths shared by video result writers and the read-only library.

Each video's results live in `videos/TITLE_ID/`: the title comes first so folders sort by it, and the folder is found by the ID at its end, so it outlives a change of title. Reading copies and collages stay beside the data that produced them.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from .artifacts import (
    artifact_root,
    ensure_artifact_root,
    normalize_filename_component,
    read_json,
)
from .identity import video_url

VIDEOS = "videos"
# Even with four-byte characters, the title, separator and video ID fit in a 255-byte filename.
FOLDER_TITLE_LENGTH = 60
VIDEO_ID_LENGTH = 11
PICKS_FILE = "picks.json"
TIMED_SUFFIX = ".timed.md"


@dataclass(frozen=True, slots=True)
class VideoFiles:
    folder: Path

    @classmethod
    def for_video(cls, video_id: str, title: str | None) -> VideoFiles:
        """Find or create the video folder. A title is needed only to name a new one."""
        videos = ensure_artifact_root() / VIDEOS
        videos.mkdir(exist_ok=True)
        for folder in [*videos.glob(f"*_{video_id}"), videos / video_id]:
            if folder.is_dir():
                return cls(folder)
        normalized = normalize_filename_component(title or "")
        label = normalized[:FOLDER_TITLE_LENGTH].rstrip("_")
        folder = videos / (f"{label}_{video_id}" if label else video_id)
        folder.mkdir(exist_ok=True)
        return cls(folder)

    @property
    def transcripts(self) -> Path:
        return self.folder / "transcripts"

    @property
    def summaries(self) -> Path:
        return self.folder / "summaries"

    @property
    def vision(self) -> Path:
        return self.folder / "vision"

    @property
    def metadata(self) -> Path:
        return self.folder / "metadata.json"

    @property
    def comments(self) -> Path:
        return self.folder / "comments.json"

    def transcript_copies(self) -> list[Path]:
        return sorted(self.transcripts.glob("*.md"))

    def summary_copies(self) -> list[Path]:
        return sorted(self.summaries.glob("*.md"))

    def reading_copy_source(self, copy: Path) -> tuple[Path, bool]:
        """Return the source and whether the copy shows timestamps. `STEM.timed.md` → (`STEM.json`, True)."""
        if copy.parent == self.transcripts and copy.name.endswith(TIMED_SUFFIX):
            return copy.with_name(copy.name.removesuffix(TIMED_SUFFIX) + ".json"), True
        return copy.with_suffix(".json"), False

    def documents(self) -> Iterator[tuple[Literal["comments", "metadata"], Path]]:
        if self.comments.is_file():
            yield "comments", self.comments
        if self.metadata.is_file():
            yield "metadata", self.metadata

    def picks_path(self, key: str) -> Path:
        return self.vision / key / PICKS_FILE

    def picks(self) -> list[Path]:
        return sorted(self.vision.glob(f"*/{PICKS_FILE}"))


def reading_copy_path(source: Path, *, timed: bool = False) -> Path:
    """The two views of a transcript coexist. `STEM.json` → `STEM.md` or `STEM.timed.md`."""
    return source.with_suffix(TIMED_SUFFIX if timed else ".md")


def collage_directory(picks: Path) -> Path:
    return picks.parent / "collages"


def collage_pages(picks: Path) -> list[Path]:
    """Include every saved layout of the same picks."""
    return sorted(collage_directory(picks).glob("*/*.jpg"))


@dataclass(frozen=True, slots=True)
class SavedVideo:
    title: str
    files: VideoFiles
    parts: list[str]
    saved_at: datetime

    @property
    def url(self) -> str:
        return video_url(_video_id(self.files.folder))


def saved_videos() -> list[SavedVideo]:
    """Newest first, without creating any folders. Only videos with a viewable result appear."""
    root = artifact_root() / VIDEOS
    if not root.is_dir():
        return []
    videos = []
    for folder in root.iterdir():
        if not folder.is_dir():
            continue
        files = VideoFiles(folder)
        parts = {
            "transcript": files.transcript_copies(),
            "summary": files.summary_copies(),
            "vision": files.picks(),
            **{name: [path] for name, path in files.documents()},
        }
        paths = [path for found in parts.values() for path in found]
        if paths:
            videos.append(
                SavedVideo(
                    _title(files),
                    files,
                    [name for name, found in parts.items() if found],
                    max(saved_at(path) for path in paths),
                )
            )
    return sorted(videos, key=lambda video: video.saved_at, reverse=True)


def saved_at(path: Path) -> datetime:
    """Modification time in the user's local time zone."""
    return datetime.fromtimestamp(path.stat().st_mtime, UTC).astimezone()


def _video_id(folder: Path) -> str:
    # The ID itself can contain underscores. `TITLE_r_dw-1109Ag` → `r_dw-1109Ag`.
    return folder.name[-VIDEO_ID_LENGTH:]


def _title(files: VideoFiles) -> str:
    for path in (files.metadata, files.comments):
        if path.is_file() and (title := read_json(path)["title"]):
            return title
    for path in files.transcripts.glob("*.json"):
        if title := read_json(path)["data"]["metadata"]["title"]:
            return title
    # The folder name has lost the title's punctuation, so it comes last. `SOME_TITLE_r_dw-1109Ag` → `SOME TITLE`.
    title = files.folder.name.removesuffix(_video_id(files.folder))
    return title.replace("_", " ").strip() or files.folder.name
