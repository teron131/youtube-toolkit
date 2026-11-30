"""The videos that earlier runs in the working directory saved, read from their folders, as a list whose rows open a video's saved results.

Search and channel lists are not saved as results, and downloads are saved outside the video folders, so neither is here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import json
from pathlib import Path
from typing import Any, ClassVar

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.content import Content
from textual.screen import Screen
from textual.widgets import Footer, OptionList, Static
from textual.widgets.option_list import Option

from ...artifacts import directory_video_id, saved_video_directories
from .outputs import (
    VIDEO_URL,
    Entry,
    FileEntry,
    JsonEntry,
    OutputView,
    VideoEntry,
    entry_label,
)
from .pages import JsonPart


@dataclass(frozen=True, slots=True)
class SavedVideo:
    title: str
    folder: Path
    parts: list[str]
    saved_at: datetime

    @property
    def url(self) -> str:
        return VIDEO_URL.format(directory_video_id(self.folder))

    def entries(self) -> list[Entry]:
        return [
            *_transcript_entries(self.folder),
            *_summary_entries(self.folder),
            *_vision_entries(self.folder),
            *_json_entries(self.folder),
            VideoEntry(entry_label("video", "take to the video form"), self.url),
        ]


class LibraryList(OptionList):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter", "select", "Open"),
        Binding("left", "screen.switch_command(-1)", "Command", show=False),
        Binding("right", "screen.switch_command(1)", "Command", key_display="←→"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.videos: list[SavedVideo] = []

    def load(self) -> None:
        """Reads the folders again, so videos saved since the last time appear."""
        self.videos = saved_videos()
        rows = [Option(_row(video)) for video in self.videos]
        rows = rows or [Option("No videos saved in this folder.", disabled=True)]
        self.clear_options()
        # A None option draws a line between its neighbours.
        self.add_options([option for row in rows for option in (None, row)][1:])
        if self.videos:
            self.highlighted = 0


class LibraryScreen(Screen[str | None]):
    """Dismisses with the video's URL when it is taken to the video form, else with None."""

    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "back", "Back")]

    def __init__(self, video: SavedVideo) -> None:
        super().__init__()
        self.video = video

    def compose(self) -> ComposeResult:
        yield Static(Content(self.video.title), id="heading")
        yield OutputView(self.video.entries())
        yield Footer()

    def action_back(self) -> None:
        self.dismiss(None)

    @on(OutputView.Picked)
    def _picked(self, event: OutputView.Picked) -> None:
        self.dismiss(event.url)


def saved_videos() -> list[SavedVideo]:
    """Latest first, leaving out folders without a part to show."""
    videos = []
    for folder in saved_video_directories():
        parts = {
            "transcript": list(folder.glob("transcripts/*.md")),
            "summary": list(folder.glob("summaries/*.md")),
            "vision": list(folder.glob("vision/*/picks.json")),
            "comments": list(folder.glob("comments.json")),
            "metadata": list(folder.glob("metadata.json")),
        }
        paths = [path for found in parts.values() for path in found]
        if paths:
            videos.append(
                SavedVideo(
                    _title(folder),
                    folder,
                    [name for name, found in parts.items() if found],
                    max(_saved_at(path) for path in paths),
                )
            )
    return sorted(videos, key=lambda video: video.saved_at, reverse=True)


def _title(folder: Path) -> str:
    """The folder name has lost the title's punctuation, so it comes last."""
    for name in ("metadata.json", "comments.json"):
        path = folder / name
        if path.is_file() and (title := _load(path)["title"]):
            return title
    for path in folder.glob("transcripts/*.json"):
        if title := _load(path)["data"]["metadata"]["title"]:
            return title
    title = folder.name.removesuffix(directory_video_id(folder))
    return title.replace("_", " ").strip() or folder.name


def _transcript_entries(folder: Path) -> list[Entry]:
    entries: list[Entry] = []
    for path in sorted(folder.glob("transcripts/*.md")):
        timed = path.name.endswith(".timed.md")
        # Both reading copies, `STEM.md` and `STEM.timed.md`, come from `STEM.json`.
        stem = path.name.removesuffix(".md").removesuffix(".timed")
        source = path.with_name(f"{stem}.json")
        saved = _load(source)
        key, data = saved["key"], saved["data"]
        rewrite = data["rewrite"]
        names = []
        if rewrite is None:
            names.append("original")
        else:
            if key["refine"]:
                names.append("refined")
            if rewrite["translated"]:
                names.append(f"in {data['language']}")
        if timed:
            names.append("with times")
        facts = [data["language"], data["source"].replace("_", " ")]
        if rewrite is not None:
            facts.append(rewrite["model"])
        # A reading copy is written again by each run that reuses its JSON.
        facts.append(_saved(source))
        entries.append(_file_entry("transcript", ", ".join(names), path, facts))
    return entries


def _summary_entries(folder: Path) -> list[Entry]:
    entries: list[Entry] = []
    for path in sorted(folder.glob("summaries/*.md")):
        source = path.with_suffix(".json")
        key = _load(source)["key"]
        language = key["language"]
        what = "original language" if language is None else f"in {language}"
        entries.append(
            _file_entry("summary", what, path, [key["model"], _saved(source)])
        )
    return entries


def _vision_entries(folder: Path) -> list[Entry]:
    entries: list[Entry] = []
    for path in sorted(folder.glob("vision/*/picks.json")):
        saved = _load(path)
        data = saved["data"]
        facts = [f"picked by {data['selection_mode']}", _saved(path)]
        entries.append(
            JsonEntry(
                entry_label("vision", f"{data['frame_count']} frames"),
                path,
                " · ".join(facts),
                "vision",
            )
        )
        entries += [
            _file_entry("vision", f"{page.parent.name} {page.stem}", page, facts)
            for page in sorted(path.parent.glob("collages/*/*.jpg"))
        ]
    return entries


def _json_entries(folder: Path) -> list[Entry]:
    parts: tuple[JsonPart, ...] = ("comments", "metadata")
    entries: list[Entry] = []
    for part in parts:
        path = folder / f"{part}.json"
        if path.is_file():
            entries.append(
                JsonEntry(entry_label(part, path.name), path, _saved(path), part)
            )
    return entries


def _file_entry(part: str, what: str, path: Path, facts: list[str]) -> FileEntry:
    return FileEntry(entry_label(part, what), path, " · ".join(facts))


def _saved(path: Path) -> str:
    return f"saved {_saved_at(path).date().isoformat()}"


def _saved_at(path: Path) -> datetime:
    """In local time."""
    return datetime.fromtimestamp(path.stat().st_mtime, UTC).astimezone()


def _row(video: SavedVideo) -> Content:
    facts = f"{video.saved_at.date().isoformat()}  {' · '.join(video.parts)}"
    return Content.assemble((video.title, "bold"), "\n", (facts, "dim"))


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
