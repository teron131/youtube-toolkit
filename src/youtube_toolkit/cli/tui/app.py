"""The full-screen app: one tab per command, its form beside the focused option's help, and below them the command the form adds up to or the first reason it would be refused.

Each check is the one the command itself runs before fetching, so the form refuses exactly what the command line would.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import shlex
import subprocess
from typing import ClassVar

from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal
from textual.screen import Screen
from textual.theme import Theme
from textual.widgets import Button, Footer, Static, TabbedContent, TabPane

from ...search import resolve_request
from ..commands import PART_OPTIONS, any_of, check_video_options, search_request
from ..parser import build_parser
from .form import CommandForm, Field
from .run import YOUTUBE, RunScreen

# Commands that prompt for hidden input run in the plain terminal while the app steps aside.
TERMINAL_COMMANDS = frozenset({"setup"})
CHECKS: dict[str, Callable[[argparse.Namespace], object]] = {
    "video": check_video_options,
    "search": lambda args: resolve_request(search_request(args)),
}
# The palette of the README's diagrams: a dark cutting room with cream type and lavender marks.
THEME = Theme(
    name="youtube-toolkit",
    primary="#A998FF",
    secondary="#40D2BD",
    accent="#FFB54A",
    foreground="#E8E1CF",
    background="#15151A",
    surface="#1B1B20",
    panel="#23232A",
    success="#96DA5E",
    warning="#FFB54A",
    error="#FF7CC0",
    dark=True,
)


class ToolkitApp(App[None]):
    TITLE = "youtube"
    CSS = """
    #body { height: 1fr; }
    TabbedContent { width: 1fr; }
    .form { padding: 1 1 0 1; scrollbar-size-vertical: 1; scrollbar-background: $surface; scrollbar-color: $panel-lighten-2; }
    FieldRow { height: 1; }
    FieldRow:disabled { opacity: 40%; }
    FieldRow.nested { padding-left: 4; }
    FieldRow .name { width: 32; padding-left: 4; }
    FieldRow Checkbox { width: 32; background: transparent; }
    FieldRow.nested .name, FieldRow.nested Checkbox { width: 28; }
    FieldRow Input, FieldRow Select { width: 1fr; max-width: 40; }
    .caption { color: $secondary; padding-left: 2; text-style: italic; }
    .run { margin: 1 0 1 1; }
    #help { width: 34; padding: 1 2; border-left: vkey $panel; color: $text-muted; }
    #preview { height: auto; padding: 0 1; background: $panel; }
    #heading { height: auto; padding: 0 1; background: $panel; color: $primary; }
    #log { height: 1fr; padding: 0 1; }
    #status { height: 1; padding: 0 1; color: $accent; }
    #results { height: auto; max-height: 50%; border-top: hkey $panel; }
    MarkdownViewer > MarkdownTableOfContents { width: 32; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+q", "quit", "Quit"),
        Binding("up", "focus_previous", "Move", show=False),
        Binding("down", "focus_next", "Move", show=False),
    ]

    def get_default_screen(self) -> CommandsScreen:
        return CommandsScreen()

    def on_mount(self) -> None:
        self.register_theme(THEME)
        self.theme = THEME.name


class CommandsScreen(Screen[None]):
    BINDINGS: ClassVar[list[BindingType]] = [Binding("ctrl+r", "run", "Run")]

    def __init__(self) -> None:
        super().__init__()
        parser = build_parser()
        # argparse keeps subcommands only on the private `_actions`.
        commands = next(
            action
            for action in parser._actions
            if isinstance(action, argparse._SubParsersAction)
        )
        self.parsers: dict[str, argparse.ArgumentParser] = dict(commands.choices)
        for command_parser in self.parsers.values():
            command_parser.exit_on_error = False

    def compose(self) -> ComposeResult:
        with Horizontal(id="body"):
            with TabbedContent():
                for command, parser in self.parsers.items():
                    with TabPane(command, id=command):
                        yield CommandForm(
                            command, parser, PART_OPTIONS if command == "video" else {}
                        )
            yield Static(id="help")
        yield Static(id="preview")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#video Input").focus()

    def action_run(self) -> None:
        form = self._active_form()
        arguments = form.arguments()
        problem = self._problem(form.command, arguments)
        if problem is not None:
            self.app.bell()
            self.notify(problem, severity="warning")
        elif form.command in TERMINAL_COMMANDS:
            with self.app.suspend():
                subprocess.run([*YOUTUBE, form.command, *arguments], check=False)  # noqa: S603 - this interpreter running the toolkit.
                input("\nPress Enter to return to youtube.")
        else:
            self.app.push_screen(RunScreen(form.command, arguments), self._take_video)

    @on(Button.Pressed, ".run")
    def _run_pressed(self) -> None:
        self.action_run()

    @on(CommandForm.Changed)
    @on(TabbedContent.TabActivated)
    def _show_preview(self) -> None:
        form = self._active_form()
        arguments = form.arguments()
        preview = Text(f"$ {shlex.join(['youtube', form.command, *arguments])}")
        problem = self._problem(form.command, arguments)
        if problem is not None:
            preview.append(f"\n{problem}", style=THEME.warning)
        self.query_one("#preview", Static).update(preview)

    @on(CommandForm.Focused)
    def _show_help(self, event: CommandForm.Focused) -> None:
        self.query_one("#help", Static).update(_help(event.field))

    def _take_video(self, url: str | None) -> None:
        if url is None:
            return
        self.query_one(TabbedContent).active = "video"
        self.query_one("#video CommandForm", CommandForm).fill_positional(url)

    def _active_form(self) -> CommandForm:
        pane = self.query_one(TabbedContent).active_pane
        assert pane is not None
        return pane.query_one(CommandForm)

    def _problem(self, command: str, arguments: list[str]) -> str | None:
        try:
            args = self.parsers[command].parse_args(arguments)
            if command in CHECKS:
                CHECKS[command](args)
        except (argparse.ArgumentError, ValueError) as error:
            return str(error)
        return None


def run_tui() -> None:
    ToolkitApp().run()


def _help(field: Field | None) -> Text:
    if field is None:
        return Text("Run the command, or press ctrl+r from anywhere.")
    text = Text()
    text.append(field.usage(), style=f"bold {THEME.primary}")
    if field.parents:
        needs = any_of([f"--{part}" for part in field.parents])
        text.append(f"\nneeds {needs}", style=THEME.secondary)
    text.append(f"\n\n{field.help()}")
    return text
