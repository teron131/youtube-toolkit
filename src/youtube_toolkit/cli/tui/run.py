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

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal
from textual.screen import Screen
from textual.widgets import Button, Footer, RichLog, Static

from . import outputs

YOUTUBE = [sys.executable, "-m", "youtube_toolkit.cli"]


def command_line(command: str, arguments: list[str]) -> str:
    """The copyable shell equivalent of the child process, including quoting for each argument."""
    return shlex.join(["youtube", command, *arguments])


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
        self.finished = False

    def compose(self) -> ComposeResult:
        with Horizontal(id="status-bar"):
            yield Static(id="status", markup=False)
            yield Button("Cancel", id="back", compact=True)
        yield RichLog(id="log", wrap=True, auto_scroll=True)
        yield Static(
            "$ " + command_line(self.command, self.arguments),
            id="command",
            classes="command-line",
            markup=False,
        )
        yield Footer()

    def on_mount(self) -> None:
        self.timer = self.set_interval(1, self._show_elapsed)
        self._show_elapsed()
        self.run_command()

    @override
    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action == "cancel":
            return not self.finished
        if action == "back":
            return self.finished
        return True

    @on(Button.Pressed, "#back")
    def _back(self) -> None:
        if self.finished:
            self.action_back()
        else:
            self.action_cancel()

    def action_cancel(self) -> None:
        if self.process is not None and self.process.returncode is not None:
            return
        self.cancelled = True
        if self.process is not None:
            _stop(self.process)

    def action_back(self) -> None:
        self.dismiss(None)

    @on(outputs.OutputView.Picked)
    def _picked(self, event: outputs.OutputView.Picked) -> None:
        self.dismiss(event.url)

    @work(exclusive=True)
    async def run_command(self) -> None:
        process = await _spawn([*YOUTUBE, self.command, *self.arguments])
        self.process = process
        if self.cancelled:
            _stop(process)
        assert process.stdout is not None
        assert process.stderr is not None
        try:
            # Drain stdout while rendering stderr so a large result cannot block the child.
            async with asyncio.TaskGroup() as streams:
                stdout = streams.create_task(process.stdout.read())
                await self._show_progress(process.stderr)
            code = await process.wait()
        finally:
            if process.returncode is None:
                _stop(process)

        self._finish(code)
        # A batch may have useful results even when the command failed.
        if output := stdout.result():
            await self._show_output(output.decode(errors="replace"))

    async def _show_progress(self, stream: asyncio.StreamReader) -> None:
        log = self.query_one(RichLog)
        async for line in stream:
            message = line.decode(errors="replace").rstrip()
            if message.startswith("error: "):
                log.write(Text(message, style=self.app.theme_variables["error"]))
            elif message.startswith("youtube: "):
                log.write(
                    Text.assemble(("→  ", "bold"), message.removeprefix("youtube: "))
                )
            else:
                log.write(message)

    def _show_elapsed(self) -> None:
        elapsed = outputs.clock(time.monotonic() - self.started)
        self.query_one("#status", Static).update(f"Running  ·  {elapsed}")

    def _finish(self, code: int) -> None:
        self.timer.stop()
        self.finished = True
        elapsed = outputs.clock(time.monotonic() - self.started)
        status = self.query_one("#status", Static)
        if self.cancelled:
            status.update(f"Cancelled  ·  {elapsed}")
        elif code == 0:
            status.add_class("success")
            status.update(f"✓  Complete  ·  {elapsed}")
        else:
            status.add_class("failure")
            status.update(f"Failed  ·  {elapsed}  ·  Back to edit your request")
        self.query_one("#back", Button).label = "Back"
        self.refresh_bindings()

    async def _show_output(self, output: str) -> None:
        """Keep progress and warnings above the results. Plain reports stay in the log."""
        log = self.query_one(RichLog)
        try:
            payload = json.loads(output)
        except json.JSONDecodeError:
            payload = None
        listed = (
            []
            if payload is None
            else outputs.entries(
                self.command, payload, timestamps="--timestamps" in self.arguments
            )
        )
        if not listed:
            if self.command == "search" and payload == []:
                log.write("No videos matched. Go back to adjust the query or filters.")
            elif (
                self.command == "channel"
                and isinstance(payload, dict)
                and payload.get("entries") == []
            ):
                log.write("No uploads in this range. Go back to change the range.")
            else:
                log.write(output.rstrip())
            return
        for warning in outputs.warnings(payload):
            log.write(f"warning: {warning}")
        self.add_class("-done")
        log.display = bool(log.lines)
        await self.mount(outputs.OutputView(listed), before=self.query_one("#command"))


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
