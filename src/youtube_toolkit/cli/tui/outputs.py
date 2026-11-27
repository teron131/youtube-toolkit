"""What a finished run made, listed beside a preview of the highlighted item: Markdown rendered, JSON as a code block, an image as a thumbnail, or a found video's facts.

Every item can be copied or opened in its own app or Quick Look, by key or by the buttons above its preview, under a link that opens its folder in Finder; a found video's link and buttons open it on YouTube instead, and choosing it takes it into the video form.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import (
    Button,
    Footer,
    Markdown,
    MarkdownViewer,
    OptionList,
    Static,
)

from . import desktop

try:
    from textual_image.widget import Image
except ImportError:
    # textual-image comes with the vision extra, the only install that saves images; without it an image previews like any other file.
    Image = None

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
VIDEO_URL = "https://www.youtube.com/watch?v={}"
SNIPPET_LENGTH = 70
# The longest part name, "transcript", and a space, so the file names after it line up.
PART_COLUMN = 11


@dataclass(frozen=True, slots=True)
class FileEntry:
    """`facts` are the few the command reported beside the file, such as its length, shown under the link to its folder."""

    label: str
    path: Path
    facts: str

    @property
    def folder(self) -> Path:
        """A downloaded folder of frames is its own folder."""
        return self.path if self.path.is_dir() else self.path.parent


@dataclass(frozen=True, slots=True)
class VideoEntry:
    label: str
    url: str


type Entry = FileEntry | VideoEntry


class OutputView(Horizontal):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("c", "copy", "Copy"),
        Binding("f", "follow_link", "Finder"),
        Binding("o", "open", "Open"),
        Binding("space", "quick_look", "Quick Look"),
    ]

    class Picked(Message):
        """A found video was chosen for the video form."""

        def __init__(self, url: str) -> None:
            super().__init__()
            self.url = url

    def __init__(self, entries: list[Entry]) -> None:
        super().__init__()
        self.entries = entries
        self.current = entries[0]

    def compose(self) -> ComposeResult:
        yield OptionList(*(entry.label for entry in self.entries), id="outputs")
        with Vertical(id="preview"):
            yield Button("", id="link", compact=True)
            yield Static(id="facts")
            with Horizontal(id="actions"):
                yield Button("Copy", id="copy", compact=True)
                yield Button("Open", id="open", compact=True)
            yield VerticalScroll(id="body")

    def on_mount(self) -> None:
        outputs = self.query_one(OptionList)
        outputs.highlighted = 0
        outputs.focus()

    @on(OptionList.OptionHighlighted)
    def _highlighted(self, event: OptionList.OptionHighlighted) -> None:
        self.current = self.entries[event.option_index]
        self._preview()

    @on(OptionList.OptionSelected)
    def _selected(self) -> None:
        match self.current:
            case VideoEntry(url=url):
                self.post_message(self.Picked(url))
            case FileEntry(path=path) if path.suffix in desktop.TEXT_SUFFIXES:
                self.app.push_screen(FileScreen(path))
            case FileEntry(path=path):
                desktop.open_path(path)

    @on(Button.Pressed, "#link")
    def action_follow_link(self) -> None:
        match self.current:
            case VideoEntry(url=url):
                self.app.open_url(url)
            case FileEntry(folder=folder):
                desktop.open_path(folder)

    @on(Button.Pressed, "#open")
    def action_open(self) -> None:
        match self.current:
            case VideoEntry(url=url):
                self.app.open_url(url)
            case FileEntry(path=path):
                desktop.open_path(path)

    def action_quick_look(self) -> None:
        match self.current:
            case VideoEntry(url=url):
                self.app.open_url(url)
            case FileEntry(path=path):
                desktop.quick_look(path)

    @on(Button.Pressed, "#copy")
    def action_copy(self) -> None:
        match self.current:
            case VideoEntry(url=url):
                try:
                    desktop.copy_text(url)
                except desktop.ClipboardError as error:
                    self.notify(f"Could not copy: {error}", severity="error")
                    return
                self.notify("Copied the video's link")
            case FileEntry(path=path):
                try:
                    copied = desktop.copy(path)
                except (OSError, desktop.ClipboardError) as error:
                    self.notify(
                        f"Could not copy {path.name}: {error}", severity="error"
                    )
                    return
                self.notify(f"Copied the {copied}")

    @work(exclusive=True)
    async def _preview(self) -> None:
        """Exclusive, so moving quickly down the list renders only where it stops."""
        link = self.query_one("#link", Button)
        facts = self.query_one("#facts", Static)
        body = self.query_one("#body", VerticalScroll)
        await body.remove_children()
        match self.current:
            case VideoEntry(label=label, url=url):
                link.label = url
                facts.update("")
                await body.mount(Static(label))
            case FileEntry(path=path, folder=folder, facts=details):
                link.label = f"{folder.relative_to(Path.cwd(), walk_up=True)}/"
                facts.update(details)
                await body.mount(_preview_widget(path))
        body.scroll_home(animate=False)


class FileScreen(Screen[None]):
    """A saved Markdown file rendered with its headings listed beside it, or a JSON file as a code block."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "app.pop_screen", "Back")
    ]

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.path = path

    def compose(self) -> ComposeResult:
        yield Static(str(self.path), id="heading")
        yield MarkdownViewer(_markdown(self.path), open_links=False)
        yield Footer()


def entries(command: str, payload: Any) -> list[Entry]:
    match command:
        case "video":
            return [
                entry
                for name, part in payload.items()
                for entry in _part_entries(name, part)
            ]
        case "search":
            return [_search_entry(result) for result in payload]
        case "channel":
            return [
                _video_entry(entry["id"], entry.get("title"), entry)
                for entry in payload["entries"]
            ]
        case _:
            return []


def warnings(payload: Any) -> list[str]:
    """Vision parts and degraded search results carry `warnings`; nothing else does."""
    items = payload.values() if isinstance(payload, dict) else payload
    return [
        warning
        for item in items
        if isinstance(item, dict)
        for warning in item.get("warnings", [])
    ]


def clock(seconds: float) -> str:
    minutes, second = divmod(int(seconds), 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours}:{minute:02}:{second:02}" if hours else f"{minute}:{second:02}"


def _preview_widget(path: Path) -> Widget:
    if not path.exists():
        return Static(f"{path.name} is no longer there.")
    if path.suffix in desktop.TEXT_SUFFIXES:
        return Markdown(_markdown(path), open_links=False)
    if path.suffix in IMAGE_SUFFIXES and Image is not None:
        return Image(path)
    if path.is_dir():
        return Static("A folder: o opens it, c copies it.")
    return Static("A file: o opens it, f opens its folder, c copies it.")


def _markdown(path: Path) -> str:
    """JSON shows as a fenced code block, so every text file reads as Markdown."""
    text = path.read_text(encoding="utf-8")
    return f"```json\n{text}\n```" if path.suffix == ".json" else text


def _part_entries(name: str, part: Any) -> list[Entry]:
    """Frames downloaded at given times come as a list, one file each; vision adds its collages after picks.json."""
    if isinstance(part, list):
        return [_file_entry(name, item["path"]) for item in part]
    entries: list[Entry] = [_file_entry(name, part["path"], _facts(part))]
    if name == "vision":
        entries += [_file_entry(name, collage) for collage in part["collages"]]
    return entries


def _file_entry(name: str, path: str, facts: str = "") -> FileEntry:
    return FileEntry(f"{name:<{PART_COLUMN}}{Path(path).name}", Path(path), facts)


def _facts(part: dict[str, Any]) -> str:
    facts = []
    for key, value in part.items():
        name = key.replace("_", " ")
        if key in ("path", "collages", "warnings") or value is None or value is False:
            continue
        if value is True:
            facts.append(name)
        elif isinstance(value, int):
            facts.append(f"{value:,} {name}")
        else:
            facts.append(f"{name} {value}")
    return " · ".join(facts)


def _search_entry(result: dict[str, Any]) -> VideoEntry:
    if result["type"] == "chunk":
        entry = _video_entry(
            result["video_id"], result["video"]["title"], result["video"]
        )
        snippet = result["text"][:SNIPPET_LENGTH]
        return VideoEntry(f"{entry.label}\n  “{snippet}…”", entry.url)
    return _video_entry(result["video_id"], result["title"], result)


def _video_entry(video_id: str, title: str | None, facts: dict[str, Any]) -> VideoEntry:
    """yt-dlp listings may lack any of the facts."""
    duration, views = facts.get("duration"), facts.get("view_count")
    parts = [
        title or video_id,
        facts.get("channel_handle") or facts.get("channel"),
        None if duration is None else clock(duration),
        None if views is None else f"{_count(views)} views",
    ]
    return VideoEntry(
        "  ·  ".join(part for part in parts if part), VIDEO_URL.format(video_id)
    )


def _count(number: int) -> str:
    for size, suffix in ((1_000_000_000, "B"), (1_000_000, "M"), (1_000, "K")):
        if number >= size:
            return f"{number / size:.1f}".removesuffix(".0") + suffix
    return str(number)
