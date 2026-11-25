"""Runs one `youtube` command as a child process, streaming its progress lines, then lists what it made: files to read here or open in their own app, and videos to take into the video form.

The child runs in its own process group, so cancelling it, or quitting while it runs, also stops the yt-dlp and FFmpeg processes it started.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import partial
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from typing import Any, ClassVar, override

from rich.syntax import Syntax
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.widgets import Footer, MarkdownViewer, OptionList, RichLog, Static

YOUTUBE = [sys.executable, "-m", "youtube_toolkit.cli"]
VIDEO_URL = "https://www.youtube.com/watch?v={}"
SNIPPET_LENGTH = 70
# The longest part name, "transcript", and a space, so the file names after it line up.
PART_COLUMN = 11


@dataclass(frozen=True, slots=True)
class FileEntry:
    label: str
    path: Path


@dataclass(frozen=True, slots=True)
class VideoEntry:
    label: str
    url: str


type Entry = FileEntry | VideoEntry


class RunScreen(Screen[str | None]):
    """Dismisses with a video URL when a listed video is picked for the video form, else with None."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", "Cancel"),
        Binding("escape", "back", "Back"),
    ]

    def __init__(self, command: str, arguments: list[str]) -> None:
        super().__init__()
        self.command = command
        self.arguments = arguments
        self.entries: list[Entry] = []
        self.process: asyncio.subprocess.Process | None = None
        self.started = time.monotonic()
        self.cancelled = False
        self.last_line = ""
        self.outcome: str | None = None

    def compose(self) -> ComposeResult:
        yield Static(
            shlex.join(["youtube", self.command, *self.arguments]), id="heading"
        )
        yield RichLog(id="log", wrap=True, auto_scroll=True)
        yield Static(id="status")
        yield OptionList(id="results")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#results").display = False
        self.set_interval(1, self._show_status)
        self._show_status()
        self.run_command()

    @override
    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        running = self.outcome is None
        if action == "cancel":
            return running
        if action == "back":
            return not running
        return True

    def action_cancel(self) -> None:
        if self.process is not None and self.process.returncode is None:
            self.cancelled = True
            _stop(self.process)

    def action_back(self) -> None:
        self.dismiss(None)

    @work(exclusive=True)
    async def run_command(self) -> None:
        log = self.query_one(RichLog)
        process = await _spawn([*YOUTUBE, self.command, *self.arguments])
        self.process = process
        assert process.stdout is not None
        assert process.stderr is not None
        stdout = asyncio.create_task(process.stdout.read())
        try:
            async for line in process.stderr:
                self.last_line = line.decode(errors="replace").rstrip()
                log.write(self.last_line)
            output = (await stdout).decode(errors="replace")
            code = await process.wait()
        finally:
            if process.returncode is None:
                _stop(process)
        elapsed = _clock(time.monotonic() - self.started)
        if code == 0:
            self.outcome = f"done in {elapsed}"
            self._show_results(output)
        elif self.cancelled:
            self.outcome = f"cancelled after {elapsed}"
        else:
            self.outcome = f"failed after {elapsed}: {self.last_line}"
        self._show_status()
        self.refresh_bindings()

    def _show_status(self) -> None:
        status = self.outcome or f"running {_clock(time.monotonic() - self.started)}"
        self.query_one("#status", Static).update(status)

    def _show_results(self, output: str) -> None:
        """Output that becomes a list of results stays out of the log, apart from its warnings; any other output, such as doctor's report, goes into it."""
        log = self.query_one(RichLog)
        try:
            payload = json.loads(output)
        except json.JSONDecodeError:
            payload = None
        self.entries = [] if payload is None else _entries(self.command, payload)
        if not self.entries:
            log.write(output.rstrip())
            return
        for warning in _warnings(payload):
            log.write(f"warning: {warning}")
        results = self.query_one(OptionList)
        results.add_options([entry.label for entry in self.entries])
        results.highlighted = 0
        results.display = True
        results.focus()

    @on(OptionList.OptionSelected)
    def _open(self, event: OptionList.OptionSelected) -> None:
        match self.entries[event.option_index]:
            case VideoEntry(url=url):
                self.dismiss(url)
            case FileEntry(path=path) if path.suffix in (".md", ".json"):
                self.app.push_screen(FileScreen(path))
            case FileEntry(path=path):
                try:
                    _open_externally(path)
                except (OSError, subprocess.CalledProcessError) as error:
                    self.notify(str(error), severity="error")


class FileScreen(Screen[None]):
    """A saved Markdown file rendered with its headings listed beside it, or a JSON file highlighted."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "app.pop_screen", "Back")
    ]

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.path = path

    def compose(self) -> ComposeResult:
        yield Static(str(self.path), id="heading")
        text = self.path.read_text(encoding="utf-8")
        if self.path.suffix == ".md":
            yield MarkdownViewer(text, open_links=False)
        else:
            with VerticalScroll():
                yield Static(Syntax(text, "json", theme="ansi_dark", word_wrap=True))
        yield Footer()


def _entries(command: str, payload: Any) -> list[Entry]:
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


def _open_externally(path: Path) -> None:
    """Opens path in the app the system picks for it, such as Preview for a collage."""
    if sys.platform == "win32":
        os.startfile(path)  # noqa: S606 - the system opener on a file the command saved.
    elif sys.platform == "darwin":
        subprocess.run(["open", path], check=True)  # noqa: S603, S607 - the system opener on a file the command saved.
    else:
        subprocess.run(["xdg-open", path], check=True)  # noqa: S603, S607 - the system opener on a file the command saved.


async def _spawn(arguments: list[str]) -> asyncio.subprocess.Process:
    spawn = partial(
        asyncio.create_subprocess_exec,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    if sys.platform == "win32":
        return await spawn(
            *arguments, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
        )
    return await spawn(*arguments, start_new_session=True)


def _stop(process: asyncio.subprocess.Process) -> None:
    """The process may end on its own between the caller's check and the signal."""
    try:
        if sys.platform == "win32":
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass


def _warnings(payload: Any) -> list[str]:
    """Vision parts and degraded search results carry `warnings`; nothing else does."""
    items = payload.values() if isinstance(payload, dict) else payload
    return [
        warning
        for item in items
        if isinstance(item, dict)
        for warning in item.get("warnings", [])
    ]


def _part_entries(name: str, part: Any) -> list[Entry]:
    """Frames downloaded at given times come as a list, one file each; vision adds its collages after picks.json."""
    if isinstance(part, list):
        return [_file_entry(name, item["path"]) for item in part]
    entries: list[Entry] = [_file_entry(name, part["path"], _facts(part))]
    if name == "vision":
        entries += [_file_entry(name, collage) for collage in part["collages"]]
    return entries


def _file_entry(name: str, path: str, facts: str = "") -> FileEntry:
    label = f"{name:<{PART_COLUMN}}{Path(path).name}  {facts}".rstrip()
    return FileEntry(label, Path(path))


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
        None if duration is None else _clock(duration),
        None if views is None else f"{_count(views)} views",
    ]
    return VideoEntry(
        "  ·  ".join(part for part in parts if part), VIDEO_URL.format(video_id)
    )


def _clock(seconds: float) -> str:
    minutes, second = divmod(int(seconds), 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours}:{minute:02}:{second:02}" if hours else f"{minute}:{second:02}"


def _count(number: int) -> str:
    for size, suffix in ((1_000_000_000, "B"), (1_000_000, "M"), (1_000, "K")):
        if number >= size:
            return f"{number / size:.1f}".removesuffix(".0") + suffix
    return str(number)
