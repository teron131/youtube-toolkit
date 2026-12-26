"""The Outline interface keeps a command preview below each form. Setup and the library work in place."""

from __future__ import annotations

import argparse
from typing import ClassVar, override

from rich.text import Text
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.theme import Theme
from textual.widgets import (
    Button,
    ContentSwitcher,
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
from ...stt import cloud_provider, cloud_stt_configured
from ..options import any_of
from ..parser import build_parser
from . import desktop
from .form import CommandForm, Field
from .library import Library, LibraryScreen, VideoOption
from .run import RunScreen, command_line
from .setup import SetupForm

TABS = ("video", "search", "channel", "library", "setup", "checks")
CHECK_TABS = {"doctor": "System", "stt-check": "Speech to text"}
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
    TabbedContent, TabPane, ContentSwitcher { height: 1fr; }
    TabbedContent > Tabs { background: $surface; }
    Tabs Tab.-active { color: $secondary; text-style: bold; }
    Tabs:focus Tab.-active { background: $secondary; color: $background; }
    Tabs Underline > .underline--bar { color: $secondary; }
    TabPane { padding: 0; align-horizontal: center; }
    CommandForm, SetupForm, #library-list, #check-types, #checks ContentSwitcher { width: 100%; max-width: 94; }
    CommandForm { padding: 1 2; scrollbar-size-vertical: 1; }
    CommandsScreen.compact CommandForm { padding: 0 2; }
    CommandsScreen.compact FieldRow.output, CommandsScreen.compact #command-actions { margin-bottom: 0; }
    CommandsScreen.compact #add-outputs { margin-top: 0; }
    #check-types { margin: 1 0 0 0; padding: 0 2; }
    #checks .section { margin-top: 0; }
    .section { height: auto; margin: 1 0; text-style: bold; color: $foreground; }
    .note { height: auto; margin: 1 0; color: $text-muted; }
    FieldRow { height: 1; }
    FieldRow .name, FieldRow Checkbox { width: 24; background: transparent; }
    FieldRow Toggle > .toggle--button { color: $panel-lighten-1; background: $panel-lighten-1; }
    FieldRow Toggle.-on > .toggle--button { color: $background; background: $secondary; text-style: bold; }
    FieldRow .name { padding-left: 4; }
    FieldRow Input, FieldRow Select { width: 1fr; max-width: 58; }
    FieldRow.option { padding-left: 1; border-left: vkey $secondary 60%; }
    FieldRow.option:focus-within { background: $panel; border-left: vkey $secondary; }
    FieldRow.source { height: 1; padding: 0 1; background: $surface; border-left: thick $primary; margin-bottom: 1; }
    FieldRow.source .name { width: auto; padding: 0 2 0 0; color: $primary; text-style: bold; }
    FieldRow.source Input { max-width: 100%; }
    FieldRow.output { border-top: hkey $panel-lighten-1; height: 2; margin-bottom: 1; }
    FieldRow.output .name { width: 26; padding-left: 0; text-style: bold; color: $foreground; }
    .shared { margin-top: 1; height: auto; color: $secondary; }
    FieldRow.output .remove { dock: right; min-width: 9; background: transparent; color: $text-muted; }
    FieldRow.output .remove:focus, FieldRow.output .remove:hover { background: $error 20%; color: $error; }
    #field-fresh { border-left: vkey $primary; }
    #add-outputs { height: auto; margin-top: 1; border-top: hkey $panel-lighten-1; grid-rows: 1; }
    #add-outputs Button { min-width: 0; width: 100%; color: $primary; background: transparent; text-align: left; content-align: left middle; }
    #add-outputs Button:focus, #add-outputs Button:hover { background: $primary 25%; color: $foreground; }
    CommandForm Collapsible { margin: 1 0 0 0; padding: 0; border: none; }
    CommandForm Collapsible Contents { padding: 1 0 0 0; }
    CommandForm CollapsibleTitle { color: $primary; padding: 0; }
    #command-actions { height: auto; padding: 0 2; margin-bottom: 1; }
    #command-actions Button { min-width: 10; margin-left: 1; }
    #message { width: 1fr; height: auto; max-height: 3; color: $text-muted; }
    #message.attention { color: $warning; }
    .command-line { height: auto; max-height: 25%; padding: 0 2; background: $panel; overflow-y: auto; scrollbar-size-vertical: 1; }
    HelpScreen { align: center middle; background: $background 65%; }
    HelpScreen VerticalScroll { width: 90%; max-width: 76; height: auto; max-height: 85%; background: $panel; border: round $primary; padding: 1 2; }
    HelpScreen Button { margin-top: 1; }
    #heading { height: auto; padding: 0 1; background: $panel; color: $primary; }
    FileScreen #heading { text-wrap: nowrap; text-overflow: ellipsis; }
    #log { height: 1fr; padding: 1 2; background: $background; }
    #status { height: auto; padding: 0 2; color: $accent; text-style: bold; }
    #status.success { color: $secondary; }
    #status.failure { color: $error; }
    #status-bar { height: auto; padding: 1 0; background: $surface; }
    #status-bar #status { width: 1fr; }
    #status-bar Button { min-width: 9; margin-right: 2; }
    RunScreen.-done #log { height: 4; padding: 0 2; }
    OutputView { height: 1fr; border-top: hkey $panel; }
    #outputs { width: 2fr; max-width: 42; border: none; padding: 1; background: $surface; }
    #outputs > .option-list--option-highlighted { background: $primary 24%; color: $foreground; text-style: bold; }
    OutputView.narrow { layout: vertical; }
    OutputView.narrow #outputs { width: 100%; max-width: 100%; height: 25%; padding: 0 1; }
    OutputView.narrow #preview { width: 100%; height: 1fr; border-left: none; border-top: hkey $panel; padding: 0 1; }
    #preview { width: 3fr; padding: 1 2 0 2; border-left: vkey $panel; }
    #location { height: 1; }
    #open-folder { min-width: 0; margin-right: 1; }
    #link { width: 1fr; height: 1; text-wrap: nowrap; text-overflow: ellipsis; background: transparent; color: $secondary; text-style: underline; text-align: left; content-align: left middle; }
    #facts { color: $text-muted; }
    #save-actions { height: 1; margin: 1 0 0 0; }
    #actions { height: 1; margin: 0 0 1 0; }
    #save-actions Button, #actions Button { min-width: 0; margin-right: 1; }
    .page { height: auto; padding: 0 2; }
    CommentList, LibraryList, CommentList:focus, LibraryList:focus { height: 1fr; border: none; background: transparent; }
    CommentList { padding: 0 2; }
    LibraryList { padding: 1 1 0 1; }
    CommentList > .option-list--option-highlighted, LibraryList > .option-list--option-highlighted { background: transparent; }
    CommentList:focus > .option-list--option-highlighted, LibraryList:focus > .option-list--option-highlighted { background: $primary 30%; color: $foreground; text-style: none; }
    CommentList > .option-list--option-disabled { color: $foreground; }
    LibraryList > .option-list--option-disabled { color: $text-muted; }
    #library-list { padding: 1 2; }
    #filter { margin-bottom: 1; }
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
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+r", "run", "Run"),
        Binding("f1", "help", "Help"),
    ]

    def compose(self) -> ComposeResult:
        # argparse keeps its subcommands only on the private `_actions`.
        parsers = next(
            action.choices
            for action in build_parser()._actions
            if isinstance(action, argparse._SubParsersAction)
        )
        with TabbedContent():
            for name in TABS:
                with TabPane(name.title(), id=name):
                    if name == "setup":
                        yield SetupForm()
                    elif name == "library":
                        yield Library()
                    elif name == "checks":
                        yield Tabs(
                            *(
                                Tab(label, id=command)
                                for command, label in CHECK_TABS.items()
                            ),
                            id="check-types",
                        )
                        with ContentSwitcher(initial="doctor-form"):
                            for check in CHECK_TABS:
                                yield CommandForm(check, parsers[check])
                    else:
                        yield CommandForm(name, parsers[name])
        with Horizontal(id="command-actions"):
            yield Static(id="message", markup=False)
            yield Button("Copy CLI", id="copy-command", compact=True)
            yield Button("▶ Run", id="run", variant="primary", compact=True)
        yield Static(id="command", classes="command-line")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#video Input").focus()
        self.watch(self.query_one(Tabs), "active", self._place_underline, init=False)

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.height < 24, "compact")

    @override
    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        return action not in {"run", "help"} or self._active_form() is not None

    def action_help(self) -> None:
        form = self._active_form()
        if form is None:
            return
        fields = form.focused_fields(self.focused)
        text = (
            Text("\n\n").join(map(_help, fields)) if fields else Text(form.help_text())
        )
        self.app.push_screen(HelpScreen(text))

    @on(Button.Pressed, "#run")
    def action_run(self) -> None:
        form = self._active_form()
        if form is None:
            return
        arguments = form.arguments()
        problem = form.problem(arguments)
        if problem is not None:
            self.app.bell()
            self.notify(problem, severity="warning", markup=False)
        else:
            self.app.push_screen(RunScreen(form.command, arguments), self._take_video)

    def action_switch_command(self, step: int) -> None:
        """Leaves focus on the tab bar, where further left and right keep switching and down enters the form; a form's first field may be text, which would keep them for its cursor."""
        tabs = self.query_one(TabbedContent)
        tabs.active = TABS[(TABS.index(tabs.active) + step) % len(TABS)]
        tabs.query_one(Tabs).focus()

    def _place_underline(self) -> None:
        """Textual moves the bar under the active tab only after the next repaint, which shows it under the old tab for a frame; placing it as the tab changes paints both at once."""
        tabs = self.query_one(Tabs)
        tab = tabs.query_one("Tab.-active", Tab)
        underline = tabs.query_one(Underline)
        underline.highlight_start, underline.highlight_end = tab.virtual_region.shrink(
            tab.styles.gutter
        ).column_span

    @on(Button.Pressed, "#copy-command")
    def _copy_command(self) -> None:
        form = self._active_form()
        if form is None:
            return
        try:
            desktop.copy_text(command_line(form.command, form.arguments()))
        except desktop.ClipboardError as error:
            self.notify(str(error), severity="error", markup=False)
            return
        self.notify("Copied command")

    @on(TabbedContent.TabActivated)
    def _show_tab(self, event: TabbedContent.TabActivated) -> None:
        self.refresh_bindings()
        if event.pane.id == "setup":
            self.query_one(SetupForm).load()
        elif event.pane.id == "library":
            self.query_one(Library).load()
        self._show_preview()

    @on(Tabs.TabActivated, "#check-types")
    def _check_changed(self, event: Tabs.TabActivated) -> None:
        self.query_one(
            "#checks ContentSwitcher", ContentSwitcher
        ).current = f"{event.tab.id}-form"
        self._show_preview()

    @on(Tabs.TabActivated, "#setup Tabs")
    @on(CommandForm.Changed)
    def _show_preview(self) -> None:
        form = self._active_form()
        self.query_one("#command-actions").display = form is not None
        command = self.query_one("#command", Static)
        if form is None:
            if self.query_one(TabbedContent).active == "setup":
                command.update(
                    Text(f"$ youtube setup --{self.query_one(SetupForm).group}")
                )
            else:
                root = artifact_root()
                command.update(Text(f"Local library   {root.parent.name}/{root.name}"))
            return
        arguments = form.arguments()
        line = Text.assemble(("$ ", "bold"), command_line(form.command, arguments))
        command.update(line)
        message = self.query_one("#message", Static)
        notice = (form.problem(arguments) or _services(arguments)) if arguments else ""
        message.set_class(bool(notice), "attention")
        message.update(
            notice
            or ("Video details only" if form.details_only else "F1 for option help")
        )

    @on(OptionList.OptionSelected, "LibraryList")
    def _open_video(self, event: OptionList.OptionSelected) -> None:
        if isinstance(event.option, VideoOption):
            self.app.push_screen(LibraryScreen(event.option.video), self._take_video)

    def _take_video(self, url: str | None) -> None:
        if url is None:
            return
        self.query_one(TabbedContent).active = "video"
        self.query_one("#video CommandForm", CommandForm).fill_video(url)

    def _active_form(self) -> CommandForm | None:
        pane = self.query_one(TabbedContent).active_pane
        if pane is None:
            return None
        if pane.id == "checks":
            current = pane.query_one(ContentSwitcher).visible_content
            return current if isinstance(current, CommandForm) else None
        return pane.query_one_optional(CommandForm)


class HelpScreen(ModalScreen[None]):
    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "dismiss", "Back")]

    def __init__(self, text: Text) -> None:
        super().__init__()
        self.text = text

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield Static(self.text)
            yield Button("Close", compact=True)

    @on(Button.Pressed)
    def _close(self) -> None:
        self.dismiss()


def run_tui() -> None:
    ToolkitApp().run()


def _services(arguments: list[str]) -> str:
    if "--cloud-test" in arguments:
        return "Billable cloud test"
    names = []
    if "--stt" in arguments:
        try:
            if cloud_stt_configured():
                names.append(cloud_provider().label)
        except (ValueError, OSError):
            return "Check the key in Setup"
    if any(flag in arguments for flag in ("--translate", "--refine", "--summary")):
        names.append("language model")
    return f"API · {' + '.join(names)}" if names else ""


def _help(field: Field) -> Text:
    text = Text()
    text.append(field.usage(), style=f"bold {THEME.primary}")
    if field.parents:
        needs = any_of([f"--{part}" for part in field.parents])
        if field.values:
            needs = f"{needs} {any_of(list(field.values))}"
        text.append(f"\nneeds {needs}", style=THEME.secondary)
    text.append(f"\n\n{field.help()}")
    return text
