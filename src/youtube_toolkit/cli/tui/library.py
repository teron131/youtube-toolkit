"""List saved results by video, newest first. Search results, channel listings and downloads live outside these video folders."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.content import Content
from textual.screen import Screen
from textual.widgets import Footer, Input, OptionList, Static
from textual.widgets.option_list import Option

from ...artifacts import read_json
from ...video_files import (
    SavedVideo,
    VideoFiles,
    collage_pages,
    saved_at,
    saved_videos,
)
from .outputs import (
    Entry,
    FileEntry,
    JsonEntry,
    OutputView,
    VideoEntry,
    entry_label,
)


class Library(Vertical):
    def __init__(self) -> None:
        super().__init__(id="library-list")
        self.saved: list[SavedVideo] = []

    def compose(self) -> ComposeResult:
        yield Input(
            placeholder="Filter saved videos by title", id="filter", compact=True
        )
        yield Static(id="library-count")
        yield LibraryList()

    def load(self) -> None:
        """Include videos saved since the last visit without refetching from YouTube."""
        self.saved = saved_videos()
        self._filter()

    @on(Input.Changed)
    def _filter(self) -> None:
        query = self.query_one(Input).value.strip().casefold()
        matches = [
            VideoOption(video)
            for video in self.saved
            if query in video.title.casefold()
        ]
        count = f"{len(matches)} of {len(self.saved)}" if query else str(len(matches))
        self.query_one("#library-count", Static).update(
            f"{count} saved  ·  Newest first"
        )
        listing = self.query_one(LibraryList)
        if not matches:
            empty = (
                "No matching titles."
                if query
                else "No saved videos in this folder yet."
            )
            listing.set_options([Option(empty, disabled=True)])
            return
        # None draws a divider between adjacent videos.
        listing.set_options([option for row in matches for option in (None, row)][1:])
        listing.highlighted = 0

    @on(Input.Submitted)
    def _focus_list(self) -> None:
        self.query_one(LibraryList).focus()


class LibraryList(OptionList):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter", "select", "Open"),
        Binding("left", "screen.switch_command(-1)", "Command", show=False),
        Binding("right", "screen.switch_command(1)", "Command", key_display="←→"),
    ]


class VideoOption(Option):
    """Keep the video on its row so a pending selection is independent of later filtering."""

    def __init__(self, video: SavedVideo) -> None:
        self.video = video
        facts = f"{video.saved_at.date().isoformat()}  {' · '.join(video.parts)}"
        super().__init__(
            Content.assemble((video.title, "bold"), "\n", (facts, "$secondary"))
        )


class LibraryScreen(Screen[str | None]):
    """Dismisses with the video's URL when it is taken to the video form, else with None."""

    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "back", "Back")]

    def __init__(self, video: SavedVideo) -> None:
        super().__init__()
        self.video = video

    def compose(self) -> ComposeResult:
        yield Static(Content(self.video.title), id="heading")
        files = self.video.files
        yield OutputView(
            [
                *_transcript_entries(files),
                *_summary_entries(files),
                *_vision_entries(files),
                *_json_entries(files),
                VideoEntry(
                    entry_label("video", "take to the video form"), self.video.url
                ),
            ]
        )
        yield Footer()

    def action_back(self) -> None:
        self.dismiss(None)

    @on(OutputView.Picked)
    def _picked(self, event: OutputView.Picked) -> None:
        self.dismiss(event.url)


def _transcript_entries(files: VideoFiles) -> list[Entry]:
    entries: list[Entry] = []
    for path in files.transcript_copies():
        source, timed = files.reading_copy_source(path)
        saved = read_json(source)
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


def _summary_entries(files: VideoFiles) -> list[Entry]:
    entries: list[Entry] = []
    for path in files.summary_copies():
        source, _ = files.reading_copy_source(path)
        key = read_json(source)["key"]
        language = key["language"]
        what = "original language" if language is None else f"in {language}"
        entries.append(
            _file_entry("summary", what, path, [key["model"], _saved(source)])
        )
    return entries


def _vision_entries(files: VideoFiles) -> list[Entry]:
    entries: list[Entry] = []
    for path in files.picks():
        saved = read_json(path)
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
            for page in collage_pages(path)
        ]
    return entries


def _json_entries(files: VideoFiles) -> list[Entry]:
    return [
        JsonEntry(entry_label(part, path.name), path, _saved(path), part)
        for part, path in files.documents()
    ]


def _file_entry(part: str, what: str, path: Path, facts: list[str]) -> FileEntry:
    return FileEntry(entry_label(part, what), path, " · ".join(facts))


def _saved(path: Path) -> str:
    return f"saved {saved_at(path).date().isoformat()}"
