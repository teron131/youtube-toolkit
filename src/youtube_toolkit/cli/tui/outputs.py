"""Preview the highlighted result from a command or the library. Files can be opened or copied, while choosing a video fills the video form."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, override

from textual import events, on, work
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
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

from ...artifacts import ROOT_NAME, read_json, save_text
from ...identity import video_url
from ...reading_copies import (
    TRANSCRIPT_SOURCE_LABELS,
    TranscriptFormat,
    TranscriptLayout,
    transcript_copy_path,
    transcript_layout,
    transcript_page,
)
from ...schemas import TranscriptDocument, TranscriptSource
from ...video_files import VIDEOS, short_name
from . import desktop
from .comments import CommentList
from .pages import CommentsPage, JsonPart, read_page

try:
    from textual_image.widget import Image
except ImportError:
    # textual-image comes with the vision extra, the only install that saves images; without it an image previews like any other file.
    Image = None

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
SNIPPET_LENGTH = 70
# Align names one space past the longest part, transcript. (`video`, `NAME`) → `video      NAME`.
PART_COLUMN = 11
# Shorter than TRANSCRIPT_SOURCE_LABELS, in the words of the form's Source.
TRANSCRIPT_ENTRY_NAMES: dict[TranscriptSource, str] = {
    "subtitles": "subtitles",
    "automatic_captions": "auto captions",
    "speech-to-text": "speech to text",
}


@dataclass(frozen=True, slots=True)
class FileEntry:
    """File details appear beneath the folder link."""

    label: str
    path: Path
    facts: str

    @property
    def folder(self) -> Path:
        """A downloaded folder of frames is its own folder."""
        return self.path if self.path.is_dir() else self.path.parent

    @property
    def copies(self) -> str:
        if self.path.is_dir():
            return "folder"
        if self.path.suffix in desktop.TEXT_SUFFIXES:
            return "text"
        return "image file" if self.path.suffix in IMAGE_SUFFIXES else "file"

    @property
    def opens(self) -> Path | None:
        """What Open and Quick Look show, None when there is no file to show yet."""
        return self.path

    def copy(self) -> None:
        desktop.copy(self.path)


@dataclass(frozen=True, slots=True)
class JsonEntry(FileEntry):
    part: JsonPart

    @property
    @override
    def copies(self) -> str:
        match self.part:
            case "comments":
                return "video info and all comments"
            case "metadata":
                return "all video info"
            case "vision":
                return "frame list"

    @override
    def copy(self) -> None:
        desktop.copy_text(read_page(self.part, self.path).text)

    def copy_json(self) -> None:
        desktop.copy(self.path)


@dataclass(frozen=True, slots=True)
class PicksEntry(JsonEntry):
    collages: tuple[Path, ...]

    @property
    @override
    def folder(self) -> Path:
        """Where the collages are; no frames leave no collages."""
        return self.collages[0].parent if self.collages else self.path.parent


@dataclass(frozen=True, slots=True)
class TranscriptEntry(FileEntry):
    """Shown straight from the saved JSON at `path`; a Markdown or text file exists only once saved."""

    layout: TranscriptLayout

    @property
    @override
    def folder(self) -> Path:
        """Where the saved file is, or the JSON until there is one."""
        return (self.opens or self.path).parent

    @property
    @override
    def copies(self) -> str:
        return "text"

    @property
    @override
    def opens(self) -> Path | None:
        """The file saved last. One older than the JSON holds a transcript that has since been fetched again."""
        if not self.path.is_file():
            return None
        fetched = self.path.stat().st_mtime
        files = [
            transcript_copy_path(self.path, self.layout, file_format)
            for file_format in ("md", "txt")
        ]
        times = {file: file.stat().st_mtime for file in files if file.is_file()}
        current = [file for file, saved in times.items() if saved >= fetched]
        return max(current, key=times.__getitem__, default=None)

    def text(self, file_format: TranscriptFormat) -> str:
        document = TranscriptDocument.from_dict(read_json(self.path)["data"])
        return transcript_page(document, self.layout, file_format)

    @override
    def copy(self) -> None:
        desktop.copy_text(self.text("md"))

    def save(self, file_format: TranscriptFormat) -> Path:
        file = transcript_copy_path(self.path, self.layout, file_format)
        save_text(file, self.text(file_format))
        return file


@dataclass(frozen=True, slots=True)
class VideoEntry:
    label: str
    url: str
    copies: ClassVar[str] = "video link"

    def copy(self) -> None:
        desktop.copy_text(self.url)


type Entry = FileEntry | VideoEntry


class OutputView(Horizontal):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("m", "save('md')", "Save Markdown"),
        Binding("t", "save('txt')", "Save text"),
        Binding("c", "copy", "Copy"),
        Binding("j", "copy_json", "Copy JSON"),
        Binding("f", "follow_link", "Folder"),
        Binding("o", "open", "Open"),
        Binding("space", "quick_look", "Quick Look"),
    ]

    class Picked(Message):
        """A video was chosen for the video form."""

        def __init__(self, url: str) -> None:
            super().__init__()
            self.url = url

    def __init__(self, entries: list[Entry]) -> None:
        super().__init__()
        self.entries = entries
        self.current = entries[0]

    def compose(self) -> ComposeResult:
        yield OptionList(
            *(entry.label for entry in self.entries), id="outputs", markup=False
        )
        with Vertical(id="preview"):
            with Horizontal(id="location"):
                yield Button("Open folder", id="open-folder", compact=True)
                yield Button("", id="link", compact=True)
            yield Static(id="facts", markup=False)
            with Horizontal(id="save-actions"):
                yield Button(
                    "Save as Markdown", id="save-md", variant="primary", compact=True
                )
                yield Button(
                    "Save as text", id="save-txt", variant="primary", compact=True
                )
            with Horizontal(id="actions"):
                yield Button(
                    "Use video", id="use-video", variant="primary", compact=True
                )
                yield Button("Copy", id="copy", compact=True)
                yield Button("Copy JSON", id="copy-json", compact=True)
                yield Button("Open", id="open", compact=True)
            yield VerticalScroll(id="body")

    def on_mount(self) -> None:
        outputs = self.query_one("#outputs", OptionList)
        outputs.highlighted = 0
        outputs.focus()

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.width < 78, "narrow")

    @override
    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        match action:
            case "copy_json":
                return isinstance(self.current, JsonEntry)
            case "save":
                return isinstance(self.current, TranscriptEntry)
            case "open" | "quick_look":
                return self._can_open()
            case _:
                return True

    @on(OptionList.OptionHighlighted, "#outputs")
    def _highlighted(self, event: OptionList.OptionHighlighted) -> None:
        self.current = self.entries[event.option_index]
        self.query_one("#use-video").display = isinstance(self.current, VideoEntry)
        self.query_one("#open-folder").display = isinstance(self.current, FileEntry)
        copy = self.query_one("#copy", Button)
        copy.label = f"Copy {self.current.copies}"
        # A changed label alone keeps the button as wide as the old one.
        copy.refresh(layout=True)
        self.query_one("#copy-json").display = isinstance(self.current, JsonEntry)
        self.query_one("#save-actions").display = isinstance(
            self.current, TranscriptEntry
        )
        self._show_location()
        self._preview()

    def _can_open(self) -> bool:
        return isinstance(self.current, VideoEntry) or self.current.opens is not None

    def _show_location(self) -> None:
        """Saving a transcript gives it a file to open and moves its folder link there."""
        link = self.query_one("#link", Button)
        match self.current:
            case VideoEntry(url=url):
                link.label = Content(url)
            case FileEntry(folder=folder):
                link.label = Content(_folder_label(folder))
        self.query_one("#open").display = self._can_open()
        self.refresh_bindings()

    @on(Button.Pressed, "#use-video")
    @on(OptionList.OptionSelected, "#outputs")
    def _selected(self) -> None:
        match self.current:
            case VideoEntry(url=url):
                self.post_message(self.Picked(url))
            case JsonEntry(path=path) as entry:
                page = _page_widget(entry)
                if not isinstance(page, CommentList):
                    page = VerticalScroll(page)
                self.app.push_screen(FileScreen(path, page))
            case TranscriptEntry(path=path) as entry:
                viewer = MarkdownViewer(entry.text("md"), open_links=False)
                self.app.push_screen(FileScreen(path, viewer))
            case FileEntry(path=path) if path.suffix in desktop.TEXT_SUFFIXES:
                text = path.read_text(encoding="utf-8")
                viewer = MarkdownViewer(text, open_links=False)
                self.app.push_screen(FileScreen(path, viewer))
            case FileEntry(path=path):
                desktop.open_path(path)

    @on(Button.Pressed, "#open-folder")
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
            case FileEntry(opens=Path() as path):
                desktop.open_path(path)

    def action_quick_look(self) -> None:
        match self.current:
            case VideoEntry(url=url):
                self.app.open_url(url)
            case FileEntry(opens=Path() as path):
                desktop.quick_look(path)

    @on(Button.Pressed, "#save-md")
    def _save_markdown(self) -> None:
        self.action_save("md")

    @on(Button.Pressed, "#save-txt")
    def _save_text(self) -> None:
        self.action_save("txt")

    def action_save(self, file_format: TranscriptFormat) -> None:
        if not isinstance(self.current, TranscriptEntry):
            return
        try:
            file = self.current.save(file_format)
        except OSError as error:
            self.notify(f"Could not save: {error}", severity="error", markup=False)
            return
        self._show_location()
        self.notify(f"Saved {file.relative_to(Path.cwd(), walk_up=True)}", markup=False)

    @on(Button.Pressed, "#copy")
    def action_copy(self) -> None:
        self._copy(self.current.copy, self.current.copies)

    @on(Button.Pressed, "#copy-json")
    def action_copy_json(self) -> None:
        if isinstance(self.current, JsonEntry):
            self._copy(self.current.copy_json, "JSON")

    def _copy(self, copy: Callable[[], None], copied: str) -> None:
        try:
            copy()
        except (OSError, desktop.ClipboardError) as error:
            self.notify(f"Could not copy: {error}", severity="error", markup=False)
            return
        self.notify(f"Copied {copied}", markup=False)

    @work(exclusive=True)
    async def _preview(self) -> None:
        """Exclusive, so moving quickly down the list renders only where it stops."""
        facts = self.query_one("#facts", Static)
        body = self.query_one("#body", VerticalScroll)
        await body.remove_children()
        match self.current:
            case VideoEntry(label=label):
                facts.update("")
                await body.mount(Static(label, markup=False))
            case FileEntry(facts=details) as entry:
                facts.update(details)
                await body.mount(_preview_widget(entry))
        body.scroll_home(animate=False)


class FileScreen(Screen[None]):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "app.pop_screen", "Back")
    ]

    def __init__(self, path: Path, body: Widget) -> None:
        super().__init__()
        self.path = path
        self.body = body

    def compose(self) -> ComposeResult:
        yield Static(str(self.path), id="heading", markup=False)
        yield self.body
        yield Footer()


def entries(command: str, payload: Any, *, timestamps: bool) -> list[Entry]:
    match command:
        case "video" if isinstance(payload, list):
            return [
                entry
                for result in payload
                for entry in _result_entries(result, timestamps=timestamps)
            ]
        case "video":
            return _parts_entries(payload, timestamps=timestamps)
        case "search":
            return [_search_entry(result) for result in payload]
        case "channel":
            return [
                _video_entry(entry["id"], entry.get("title"), entry)
                for entry in payload["entries"]
            ]
        case _:
            return []


def entry_label(part: str, name: str) -> str:
    return f"{part:<{PART_COLUMN}}{name}"


def collage_entry(page: Path, facts: str = "") -> FileEntry:
    """`TITLE_screenshots_3x3_360p_page01.jpg` → `3x3_360p_page01.jpg`, short enough for one line of the list on a narrow terminal."""
    name = short_name(page).removeprefix("screenshots_")
    return FileEntry(entry_label("vision", name), page, facts)


def transcript_entry(path: Path, facts: str, *, timestamps: bool) -> TranscriptEntry:
    saved = read_json(path)
    document = TranscriptDocument.from_dict(saved["data"])
    layout = transcript_layout(document, timestamps=timestamps)
    # One video can have several, so each is named by what tells it apart, short enough for one line of the list.
    if document.rewrite is None:
        name = TRANSCRIPT_ENTRY_NAMES[document.source]
    elif document.rewrite.translated:
        name = "refined translation" if saved["key"]["refine"] else "translation"
    else:
        name = "refined"
    # Speech whose language nobody reported is saved under its source's name instead.
    if document.language != document.source:
        name = f"{name} in {document.language}"
    if layout == "timed":
        name = f"{name}, timed"
    return TranscriptEntry(entry_label("transcript", name), path, facts, layout)


def warnings(payload: Any) -> list[str]:
    """Collect warnings from results and their parts, including errors on individual video and CSV rows."""
    found = []
    for item in payload if isinstance(payload, list) else [payload]:
        if "error" in item:
            found.append(f"{item['url']}: {item['error']}")
        for part in (item, *item.values()):
            if isinstance(part, dict):
                found += part.get("warnings", [])
    return found


def clock(seconds: float) -> str:
    # Drop fractional seconds and omit zero hours. 65.9 → `1:05`.
    minutes, second = divmod(int(seconds), 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours}:{minute:02}:{second:02}" if hours else f"{minute}:{second:02}"


def _folder_label(folder: Path) -> str:
    """The end of the path, since a long title would push it out of view. `.youtube-toolkit/videos/TITLE_ID/results` → `…/results/`."""
    shown = folder.relative_to(Path.cwd(), walk_up=True)
    if len(shown.parts) == 4 and shown.parts[:2] == (ROOT_NAME, VIDEOS):
        return f"…/{shown.name}/"
    return f"{shown}/"


def _preview_widget(entry: FileEntry) -> Widget:
    path = entry.path
    if not path.exists():
        return Static(f"{path.name} is no longer there.", markup=False)
    if isinstance(entry, JsonEntry):
        return _page_widget(entry)
    if isinstance(entry, TranscriptEntry):
        return Markdown(entry.text("md"), open_links=False)
    if path.suffix in desktop.TEXT_SUFFIXES:
        return Markdown(path.read_text(encoding="utf-8"), open_links=False)
    if path.suffix in IMAGE_SUFFIXES and Image is not None:
        return Image(path)
    if path.is_dir():
        return Static("A folder: o opens it, c copies it.")
    return Static("A file: o opens it, f opens its folder, c copies it.")


def _page_widget(entry: JsonEntry) -> Widget:
    page = read_page(entry.part, entry.path)
    if isinstance(page, CommentsPage):
        return CommentList(page)
    return Static(page.content, classes="page")


def _result_entries(result: dict[str, Any], *, timestamps: bool) -> list[Entry]:
    parts = {
        name: part for name, part in result.items() if name not in ("url", "error")
    }
    heading = VideoEntry(entry_label("video", result["url"]), result["url"])
    return [heading, *_parts_entries(parts, timestamps=timestamps)]


def _parts_entries(parts: dict[str, Any], *, timestamps: bool) -> list[Entry]:
    return [
        entry
        for name, part in parts.items()
        for entry in _part_entries(name, part, timestamps=timestamps)
    ]


def _part_entries(name: str, part: Any, *, timestamps: bool) -> list[Entry]:
    """Frames downloaded at given times come as a list, one file each; vision adds its collages after the list of picks."""
    if isinstance(part, list):
        return [_file_entry(name, item["path"]) for item in part]
    if name == "transcript":
        return [
            transcript_entry(
                Path(part["path"]),
                _facts({**part, "source": TRANSCRIPT_SOURCE_LABELS[part["source"]]}),
                timestamps=timestamps,
            )
        ]
    if name not in ("comments", "metadata", "vision"):
        return [_file_entry(name, part["path"], _facts(part))]
    path = Path(part["path"])
    label = entry_label(name, short_name(path))
    if name != "vision":
        return [JsonEntry(label, path, _facts(part), name)]
    collages = part["collages"]
    return [
        PicksEntry(label, path, _facts(part), name, tuple(map(Path, collages))),
        *(collage_entry(Path(collage)) for collage in collages),
    ]


def _file_entry(name: str, path: str, facts: str = "") -> FileEntry:
    return FileEntry(entry_label(name, short_name(Path(path))), Path(path), facts)


def _facts(part: dict[str, Any]) -> str:
    # Links, warnings, and the details page show these.
    shown_elsewhere = ("path", "collages", "warnings", "captions")
    facts = []
    for key, value in part.items():
        name = key.replace("_", " ")
        if key in shown_elsewhere or value is None or value is False:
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
        facts.get("channel_handle") or facts.get("channel"),
        None if duration is None else clock(duration),
        None if views is None else f"{_count(views)} views",
    ]
    details = "  ·  ".join(part for part in parts if part)
    label = title or video_id
    return VideoEntry(f"{label}\n{details}" if details else label, video_url(video_id))


def _count(number: int) -> str:
    for size, suffix in ((1_000_000_000, "B"), (1_000_000, "M"), (1_000, "K")):
        if number >= size:
            return f"{number / size:.1f}".removesuffix(".0") + suffix
    return str(number)
