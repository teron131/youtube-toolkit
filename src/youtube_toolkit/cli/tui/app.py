"""The full-screen app: a tab per command, its form beside the focused option's help, and below them the command the form adds up to or the first reason it would be refused, and a last tab with the videos saved by earlier runs.

The form shares the CLI's option checks; credentials, dependencies, and remote failures are checked when the command runs.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import shlex
import subprocess
from typing import ClassVar, override

from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal
from textual.screen import Screen
from textual.theme import Theme
from textual.widgets import (
    Button,
    Footer,
    OptionList,
    Static,
    Tab,
    TabbedContent,
    TabPane,
    Tabs,
)

# Textual keeps the tab bar's underline private, with no public way to move it.
from textual.widgets._tabs import Underline

from ...artifacts import artifact_root
from ...search import resolve_request
from ..commands import (
    DOWNLOAD_KIND_OPTIONS,
    PART_OPTIONS,
    any_of,
    check_video_options,
    search_request,
)
from ..parser import build_parser
from .form import CommandForm, Field
from .library import LibraryList, LibraryScreen
from .run import YOUTUBE, RunScreen

LIBRARY = "library"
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
    FileScreen #heading { text-wrap: nowrap; text-overflow: ellipsis; }
    #log { height: 1fr; padding: 0 1; }
    #status { height: 1; padding: 0 1; color: $accent; }
    RunScreen.-done #log { height: 7; }
    OutputView { height: 1fr; border-top: hkey $panel; }
    #outputs { width: 2fr; border: none; }
    #preview { width: 3fr; padding: 0 1; border-left: vkey $panel; }
    #link { width: 100%; height: 1; text-wrap: nowrap; text-overflow: ellipsis; background: transparent; color: $secondary; text-style: underline; text-align: left; content-align: left middle; }
    #facts { color: $text-muted; }
    #actions { height: 1; margin: 0 0 1 0; }
    #actions Button { min-width: 0; margin-right: 1; }
    .page { height: auto; padding: 0 2; }
    CommentList, LibraryList, CommentList:focus, LibraryList:focus { height: 1fr; border: none; background: transparent; }
    CommentList { padding: 0 2; }
    LibraryList { padding: 1 1 0 1; }
    CommentList > .option-list--option-highlighted, LibraryList > .option-list--option-highlighted { background: transparent; }
    CommentList:focus > .option-list--option-highlighted, LibraryList:focus > .option-list--option-highlighted { background: $primary 30%; color: $foreground; text-style: none; }
    CommentList > .option-list--option-disabled { color: $foreground; }
    LibraryList > .option-list--option-disabled { color: $text-muted; }
    #body Image { width: auto; height: auto; }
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
        # Animations only lag behind the keys, such as the form gliding to an option focused off screen.
        self.animation_level = "none"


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
                        yield (
                            CommandForm(
                                command, parser, PART_OPTIONS, DOWNLOAD_KIND_OPTIONS
                            )
                            if command == "video"
                            else CommandForm(command, parser, {}, {})
                        )
                with TabPane(LIBRARY, id=LIBRARY):
                    yield LibraryList()
            yield Static(id="help")
        yield Static(id="preview")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#video Input").focus()
        self.watch(self.query_one(Tabs), "active", self._place_underline, init=False)

    @override
    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        return action != "run" or self.query_one(TabbedContent).active != LIBRARY

    def action_run(self) -> None:
        form = self._active_form()
        if form is None:
            return
        arguments = form.arguments()
        problem = self._problem(form.command, arguments)
        if problem is not None:
            self.app.bell()
            self.notify(problem, severity="warning", markup=False)
        elif form.command in TERMINAL_COMMANDS:
            with self.app.suspend():
                subprocess.run([*YOUTUBE, form.command, *arguments], check=False)  # noqa: S603 - this interpreter running the toolkit.
                input("\nPress Enter to return to youtube.")
        else:
            self.app.push_screen(RunScreen(form.command, arguments), self._take_video)

    def action_switch_command(self, step: int) -> None:
        """Leaves focus on the tab bar, where further left and right keep switching and down enters the form; a form's first field may be text, which would keep them for its cursor."""
        tabs = self.query_one(TabbedContent)
        commands = [*self.parsers, LIBRARY]
        tabs.active = commands[(commands.index(tabs.active) + step) % len(commands)]
        tabs.query_one(Tabs).focus()

    def _place_underline(self) -> None:
        """Textual moves the bar under the active tab only after the next repaint, which shows it under the old tab for a frame; placing it as the tab changes paints both at once."""
        tabs = self.query_one(Tabs)
        tab = tabs.query_one("Tab.-active", Tab)
        underline = tabs.query_one(Underline)
        underline.highlight_start, underline.highlight_end = tab.virtual_region.shrink(
            tab.styles.gutter
        ).column_span

    @on(Button.Pressed, ".run")
    def _run_pressed(self) -> None:
        self.action_run()

    @on(CommandForm.Changed)
    @on(TabbedContent.TabActivated)
    def _show_preview(self) -> None:
        form = self._active_form()
        if form is None:
            return
        arguments = form.arguments()
        preview = Text(f"$ {shlex.join(['youtube', form.command, *arguments])}")
        problem = self._problem(form.command, arguments)
        if problem is not None:
            preview.append(f"\n{problem}", style=THEME.warning)
        self.query_one("#preview", Static).update(preview)

    @on(TabbedContent.TabActivated)
    def _show_library(self, event: TabbedContent.TabActivated) -> None:
        self.refresh_bindings()
        if event.pane.id == LIBRARY:
            library = self.query_one(LibraryList)
            library.load()
            count = len(library.videos)
            root = artifact_root()
            self.query_one("#preview", Static).update(
                Text(
                    f"{count} {'video' if count == 1 else 'videos'} saved in {root.parent.name}/{root.name}"
                )
            )
            self.query_one("#help", Static).update(
                "What earlier runs in this folder saved, to read and copy again without fetching."
            )

    @on(OptionList.OptionSelected, "LibraryList")
    def _open_video(self, event: OptionList.OptionSelected) -> None:
        video = self.query_one(LibraryList).videos[event.option_index]
        self.app.push_screen(LibraryScreen(video), self._take_video)

    @on(CommandForm.Focused)
    def _show_help(self, event: CommandForm.Focused) -> None:
        self.query_one("#help", Static).update(_help(event.field))

    def _take_video(self, url: str | None) -> None:
        if url is None:
            return
        self.query_one(TabbedContent).active = "video"
        self.query_one("#video CommandForm", CommandForm).fill_positional(url)

    def _active_form(self) -> CommandForm | None:
        """None on the library tab."""
        pane = self.query_one(TabbedContent).active_pane
        assert pane is not None
        return None if pane.id == LIBRARY else pane.query_one(CommandForm)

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
        if field.values:
            needs = f"{needs} {any_of(list(field.values))}"
        text.append(f"\nneeds {needs}", style=THEME.secondary)
    text.append(f"\n\n{field.help()}")
    return text
