"""Own where a video's files go and what they are called, for the commands that write them and the library that lists them.

Everything about a video lives in `videos/TITLE_ID/`, one folder deep:

- `results/` holds what people read or send: transcripts, summaries, collage pages, and downloaded videos, sound and single frames.
- `sources/` holds the JSON behind them, which later runs reuse.
- `frames/` holds each screenshot alone.
- `frames_QUALITY/`, `keyframes_QUALITY/` and `frames_QUALITY_everyTIME/` each hold one download of many frames.
- `work/` holds a vision run's working files when they are kept.

The title comes first so folders sort by it, and a folder is found by the ID at its end, so it outlives a change of title.
A file's name opens with the folder's title, so a file sent alone still says which video it is from, then says what it is and which options made it differ from the default.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from math import floor
from pathlib import Path
import re
from typing import Literal

from .artifacts import (
    artifact_root,
    ensure_artifact_root,
    normalize_filename_component,
    read_json,
)
from .identity import video_url
from .schemas import VideoRange

VIDEOS = "videos"
# Even with four-byte characters, the title, separator and video ID fit in a 255-byte filename.
FOLDER_TITLE_LENGTH = 60
# Leaves room in a 255-byte filename for every label at once and the suffixes of partial files.
FILE_TITLE_BYTES = 108
VIDEO_ID_LENGTH = 11
# Semantic search saves the captions of every video it ranks, which nobody asked to read.
CAPTIONS_ONLY = "captions"


@dataclass(frozen=True, slots=True)
class VideoFiles:
    folder: Path

    @classmethod
    def for_video(cls, video_id: str, title: str | None) -> VideoFiles:
        """Find the video's folder, or name a new one that its first file creates. The title matters only for a new one."""
        videos = ensure_artifact_root() / VIDEOS
        for folder in [*videos.glob(f"*_{video_id}"), videos / video_id]:
            if folder.is_dir():
                return cls(folder)
        normalized = normalize_filename_component(title or "")
        label = normalized[:FOLDER_TITLE_LENGTH].rstrip("_")
        return cls(videos / (f"{label}_{video_id}" if label else video_id))

    @property
    def name(self) -> str:
        """What every file name opens with: the folder's title, or the ID of a video without one."""
        video_id = _video_id(self.folder)
        title = self.folder.name.removesuffix(video_id)
        return _clipped(title, FILE_TITLE_BYTES) or video_id

    @property
    def results(self) -> Path:
        return self.folder / "results"

    @property
    def frames(self) -> Path:
        """Shared by every set of screenshots."""
        return self.folder / "frames"

    @property
    def work(self) -> Path:
        return self.folder / "work"

    def source(self, *labels: str) -> Path:
        """`sources/TITLE_LABELS.json`."""
        return self.folder / "sources" / f"{'_'.join((self.name, *labels))}.json"

    def result(self, *labels: str, suffix: str) -> Path:
        """`results/TITLE_LABELS.SUFFIX`, where labels keep the dot of a time."""
        return self.results / f"{'_'.join((self.name, *labels))}{suffix}"

    def frame_folder(self, *labels: str) -> Path:
        """`LABELS/` for a download of many frames, whose files `frame_name` names."""
        return self.folder / "_".join(labels)

    def frame_name(self, seconds: float) -> str:
        return f"{self.name}_{time_label(seconds)}.jpg"

    def saved_transcripts(self) -> list[Path]:
        return [
            path
            for path in self.sources("transcript")
            if path != self.source("transcript", CAPTIONS_ONLY)
        ]

    def saved_summaries(self) -> list[Path]:
        return [
            path
            for path in self.sources("summary")
            if result_path(path, ".md").is_file()
        ]

    def saved_screenshots(self) -> list[Path]:
        return self.sources("screenshots")

    def documents(self) -> Iterator[tuple[Literal["comments", "metadata"], Path]]:
        for part in ("comments", "metadata"):
            path = self.source(part)
            if path.is_file():
                yield part, path

    def sources(self, part: str) -> list[Path]:
        """Every saved variant of a part, the captions saved by semantic search included."""
        return sorted(self.source(part).parent.glob(f"{self.name}_{part}*.json"))


def video_files_of(path: Path) -> VideoFiles:
    """The video whose `results/`, `sources/` or `frames/` holds this file."""
    return VideoFiles(path.parent.parent)


def result_path(source: Path, suffix: str) -> Path:
    """The readable file made from a source. `sources/STEM.json` with `.md` → `results/STEM.md`."""
    return video_files_of(source).results / f"{source.stem}{suffix}"


def rewrite_path(
    transcript: Path, language: str, *, refined: bool, timed: bool
) -> Path:
    """`sources/TITLE_transcript.json` in `en` → `sources/TITLE_transcript_en_refined_timed.json`."""
    labels = [
        transcript.stem,
        normalize_filename_component(language),
        *(["refined"] if refined else []),
        *(["timed"] if timed else []),
    ]
    return transcript.with_stem("_".join(labels))


def summary_path(transcript: Path, language: str) -> Path:
    """`sources/TITLE_transcript_stt.json` in `en` → `sources/TITLE_summary_stt_en.json`."""
    title, _, variant = transcript.stem.rpartition("_transcript")
    return transcript.with_stem(
        f"{title}_summary{variant}_{normalize_filename_component(language)}"
    )


@dataclass(frozen=True, slots=True)
class ScreenshotFiles:
    """One set of screenshots. `picks` is `sources/TITLE_screenshots_LABELS.json`, and the images made from it open with the same stem."""

    picks: Path

    @property
    def files(self) -> VideoFiles:
        return video_files_of(self.picks)

    def frame(self, seconds: float) -> Path:
        return self.files.frames / f"{self.picks.stem}_{time_label(seconds)}.jpg"

    def layout_pages(self, count: int, layout: str | None) -> list[Path]:
        """Where one layout's pages go, in reading order, even when some have yet to be drawn. None is the default layout, whose names leave it out."""
        stem = "_".join(filter(None, (self.picks.stem, layout)))
        return [
            self.files.results / f"{stem}_page{number:02d}.jpg"
            for number in range(1, count + 1)
        ]

    def pages(self) -> list[Path]:
        """Every page drawn from these picks, in any layout."""
        # Another set's pages open with this stem too when its labels only add to it, so the rest must be a layout and page alone. `STEM_3x3_360p_plain_page01.jpg` and `STEM_page01.jpg` match, `STEM_max30_page01.jpg` does not.
        own = re.compile(
            rf"{re.escape(self.picks.stem)}(_\d+x\d+_\d+p(_plain)?)?_page\d+\.jpg"
        )
        return sorted(
            path
            for path in self.files.results.glob("*.jpg")
            if own.fullmatch(path.name)
        )

    def remove(self) -> None:
        """The picks go first, so an interrupted removal leaves nothing that a later run would reuse."""
        self.picks.unlink(missing_ok=True)
        # One `?` per character of a time label, so frames of a set whose labels add to this stem are too long to match.
        frames = self.files.frames.glob(f"{self.picks.stem}_??h??m??.???s.jpg")
        for path in [*self.pages(), *frames]:
            path.unlink()


def range_labels(span: VideoRange) -> tuple[str, ...]:
    """The start and end of an explicit range, and nothing for the whole video."""
    return (time_label(span.start), time_label(span.end)) if span.explicit else ()


def time_label(seconds: float) -> str:
    """Hours, minutes, and seconds to the millisecond, every part at a fixed width so names list in time order: 62.81275 → `00h01m02.812s`.

    Milliseconds round down, since a time finds the first frame at or after it and a name past its frame would find the next one; rounding to the microsecond first keeps float noise from turning 1.005 into `00h00m01.004s`.
    """
    milliseconds = floor(round(seconds * 1000, 3))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole, fraction = divmod(remainder, 1000)
    return f"{hours:02d}h{minutes:02d}m{whole:02d}.{fraction:03d}s"


def short_name(path: Path) -> str:
    """A name without the video's title, which a list of one video's files need not repeat. `videos/TITLE_ID/results/TITLE_transcript.md` → `transcript.md`."""
    if not path.is_relative_to(artifact_root() / VIDEOS):
        return path.name
    return path.name.removeprefix(f"{video_files_of(path).name}_")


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
            "transcript": files.saved_transcripts(),
            "summary": files.saved_summaries(),
            "vision": files.saved_screenshots(),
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
    for _, path in files.documents():
        if title := read_json(path)["title"]:
            return title
    for path in files.sources("transcript"):
        if title := read_json(path)["data"]["metadata"]["title"]:
            return title
    # The folder name has lost the title's punctuation, so it comes last. `SOME_TITLE_r_dw-1109Ag` → `SOME TITLE`.
    title = files.folder.name.removesuffix(_video_id(files.folder))
    return title.replace("_", " ").strip() or files.folder.name


def _clipped(text: str, limit: int) -> str:
    """Cut at a UTF-8 character boundary, then drop trailing underscores. At three bytes, `A猫` → `A`."""
    return text.encode()[:limit].decode(errors="ignore").rstrip("_")
