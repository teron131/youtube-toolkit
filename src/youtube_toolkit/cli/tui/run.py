"""Runs one `youtube` command as a child process and streams its progress lines, then shows what it made in an output view, or its plain output in the log.

The child runs in its own process group, so cancelling it, or quitting while it runs, also stops the yt-dlp and FFmpeg processes it started.
"""

from __future__ import annotations

import asyncio
from functools import partial
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from typing import ClassVar, override

from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.screen import Screen
from textual.widgets import Footer, RichLog, Static

from . import outputs

YOUTUBE = [sys.executable, "-m", "youtube_toolkit.cli"]


class RunScreen(Screen[str | None]):
    """Dismisses with a video URL when a found video is picked for the video form, else with None."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", "Cancel"),
        Binding("escape", "back", "Back"),
    ]

    def __init__(self, command: str, arguments: list[str]) -> None:
        super().__init__()
        self.command = command
        self.arguments = arguments
        self.process: asyncio.subprocess.Process | None = None
        self.started = time.monotonic()
        self.cancelled = False
        self.last_line = ""
        self.outcome: str | None = None

    def compose(self) -> ComposeResult:
        yield Static(
            shlex.join(["youtube", self.command, *self.arguments]),
            id="heading",
            markup=False,
        )
        yield RichLog(id="log", wrap=True, auto_scroll=True)
        yield Static(id="status", markup=False)
        yield Footer()

    def on_mount(self) -> None:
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

    @on(outputs.OutputView.Picked)
    def _picked(self, event: outputs.OutputView.Picked) -> None:
        self.dismiss(event.url)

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
        elapsed = outputs.clock(time.monotonic() - self.started)
        if code == 0:
            self.outcome = f"done in {elapsed}"
        elif self.cancelled:
            self.outcome = f"cancelled after {elapsed}"
        else:
            self.outcome = f"failed after {elapsed}: {self.last_line}"
        # A command of several videos prints its whole list even when some of them failed.
        if output:
            await self._show_output(output)
        self._show_status()
        self.refresh_bindings()

    def _show_status(self) -> None:
        elapsed = outputs.clock(time.monotonic() - self.started)
        self.query_one("#status", Static).update(self.outcome or f"running {elapsed}")

    async def _show_output(self, output: str) -> None:
        """Output that lists results goes to the output view, with only its warnings left in the log; any other output, such as doctor's report, goes into the log."""
        log = self.query_one(RichLog)
        try:
            payload = json.loads(output)
        except json.JSONDecodeError:
            payload = None
        listed = [] if payload is None else outputs.entries(self.command, payload)
        if not listed:
            log.write(output.rstrip())
            return
        for warning in outputs.warnings(payload):
            log.write(f"warning: {warning}")
        self.add_class("-done")
        await self.mount(outputs.OutputView(listed), before=self.query_one(Footer))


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
