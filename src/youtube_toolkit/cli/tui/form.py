"""Build terminal fields from argparse actions and turn the selected values back into command arguments.

An output owns a single set of options. Removing it hides its draft and omits its arguments until it is added again.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from dataclasses import dataclass
import re
from typing import ClassVar, Literal

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, ItemGrid, VerticalScroll
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Button, Checkbox, Collapsible, Input, Label, Select, Static

from ...search import resolve_request
from ..options import (
    DOWNLOAD_KIND_OPTIONS,
    PART_OPTIONS,
    check_video_options,
    search_request,
)

type FieldKind = Literal["switch", "switch_value", "value", "list"]
OUTPUTS = ("transcript", "summary", "vision", "download", "comments", "metadata")
# Each label with the flag it sends, none for what happens without one.
SWITCH_CHOICES = {
    "stt": (
        ("Auto captions first", ""),
        ("Subtitles first", "--no-auto-captions"),
        ("Speech to text", "--stt"),
    ),
    "timestamps": (("Sentences", ""), ("Timecodes", "--timestamps")),
}
# Options without a row of their own, each with the row whose choices set it.
SET_BY = {"auto_captions": "stt"}
# The results and the Library save a transcript as Markdown or text on request, so a run fetches only its data.
FIXED_VALUES = {"transcript": "json"}
LABELS = {
    "video_refs": "URL",
    "vision": "Screenshots",
    "stt": "Source",
    "captions": "Caption language",
    "translate": "Translate to",
    "timestamp_annotation": "Hide timestamps",
    "fresh": "Fetch again",
    "refine": "Refine text",
    "timestamps": "Layout",
    "cloud_test": "Billable cloud test",
    "last": "Latest videos",
    "days": "Within days",
    "channels": "Channels",
    "semantic": "Semantic ranking",
    "sort": "Order by",
    "include_channel": "Include channels",
    "exclude_channel": "Exclude channels",
    "include_title": "Include titles",
    "exclude_title": "Exclude titles",
    "uploaded_within_days": "Within days",
}
PLACEHOLDERS = {
    "video_refs": "Paste a YouTube URL or video ID",
    "queries": "Search YouTube",
    "channel_ref": "@handle, channel URL or ID",
    "channels": "All channels",
    "captions": "English if available, or zh, Chinese, …",
    "translate": "English",
    "summary": "Transcript's language",
    "comments": "All comments or filter by text",
    "days": "Optional",
    "semantic": "Off",
    "output": "Automatic filename",
    "batch": "CSV file (optional)",
    "start": "Beginning",
    "end": "End of video",
    "at": "1:15, 2:30, …",
    "every": "Seconds or change",
}
# Index the same option groups the CLI validates so the UI and parser agree on when a field applies.
PARENTS = {
    name: parents for parents, options in PART_OPTIONS.items() for name in options
}
# A short default in a help string becomes the placeholder, as in "Rows (1-6; default: 3)" → "3".
HELP_DEFAULT = re.compile(r"default: ([^;)]{1,10})\)")


@dataclass(frozen=True, slots=True)
class Field:
    """An option needs any one of its parent outputs. Only download options restrict the parent's value."""

    action: argparse.Action
    parents: tuple[str, ...]
    values: tuple[str, ...]

    @property
    def name(self) -> str:
        return self.action.dest

    @property
    def label(self) -> str:
        if self.name in LABELS:
            return LABELS[self.name]
        # --min-views → Min views. Positional arguments use the parser's metavar.
        label = self.flag or self.action.metavar or self.name
        return (
            str(label)
            .removeprefix("--")
            .replace("-", " ")
            .replace("_", " ")
            .capitalize()
        )

    def matches_output(self, selected: dict[str, str]) -> bool:
        return any(
            part in selected and (not self.values or selected[part] in self.values)
            for part in self.parents
        )

    @property
    def kind(self) -> FieldKind:
        action = self.action
        if action.nargs == 0:
            return "switch"
        if action.nargs == "?":
            return "switch_value"
        if action.nargs in ("+", "*"):
            return "list"
        return "value"

    @property
    def flag(self) -> str | None:
        """None for a positional argument; the `--no-` form for a negated switch."""
        strings = self.action.option_strings
        if not strings:
            return None
        return (
            strings[-1]
            if isinstance(self.action, argparse.BooleanOptionalAction)
            else strings[0]
        )

    def usage(self) -> str:
        metavar = str(self.action.metavar or self.action.dest.upper())
        if self.action.choices is not None:
            metavar = "{" + ",".join(map(str, self.action.choices)) + "}"
        if self.flag is None:
            return metavar
        match self.kind:
            case "switch":
                return self.flag
            case "switch_value":
                return f"{self.flag} [{metavar}]"
            case "value":
                return f"{self.flag} {metavar}"
            case "list":
                return f"{self.flag} {metavar} ..."

    def help(self) -> str:
        text = self.action.help or ""
        return text % vars(self.action) if "%(" in text else text


def _fields(parser: argparse.ArgumentParser, *, video: bool) -> Iterator[Field]:
    """Defer a shared option until its last parent, preserving parser order among deferred options."""
    # argparse keeps its actions only on the private `_actions`; -h's default is SUPPRESS.
    actions = [
        action for action in parser._actions if action.default != argparse.SUPPRESS
    ]
    positions = {action.dest: index for index, action in enumerate(actions)}
    pending: dict[str, list[Field]] = {}
    for action in actions:
        name = action.dest
        parents = PARENTS.get(name, ()) if video else ()
        values = DOWNLOAD_KIND_OPTIONS.get(name, ()) if video else ()
        field = Field(action, parents, values)
        last = max((name, *parents), key=positions.__getitem__)
        if last != name:
            pending.setdefault(last, []).append(field)
            continue
        yield field
        yield from pending.pop(name, [])


class Toggle(Checkbox, inherit_bindings=False):
    """Both Enter and Space toggle the switch, but the footer advertises Space."""

    BUTTON_INNER = "✓"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter,space", "toggle_button", "Toggle", key_display="space")
    ]


class Choice(Select[str], inherit_bindings=False):
    """Opens only on enter or space, leaving up and down to move between rows."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter,space", "show_overlay", "Choose", key_display="space")
    ]


class FieldRow(Horizontal):
    """Output headers are included by Add and Remove. Ordinary switches use a checkbox."""

    def __init__(self, field: Field, *, output: bool = False) -> None:
        self.field = field
        self.output = output
        role = "output" if output else "source" if field.flag is None else "option"
        super().__init__(id=f"field-{field.name}", classes=role)
        self.entry = _value_widget(field)
        self.checkbox = None
        if not output and (self.entry is None or field.kind == "switch_value"):
            self.checkbox = Toggle(field.label, compact=True)
        self.display = not output

    def compose(self) -> ComposeResult:
        if self.output:
            yield Label(f"▾ {self.field.label}", classes="name")
        elif self.checkbox is not None:
            yield self.checkbox
        else:
            yield Label(self.field.label, classes="name")
        if self.entry is not None:
            yield self.entry
        if self.output:
            yield Button("Remove", name=self.field.name, classes="remove", compact=True)

    def arguments(self) -> list[str]:
        if not self.display or (self.checkbox is not None and not self.checkbox.value):
            return []
        flag = self.field.flag
        value = self.value()
        match self.field.kind:
            case "switch":
                assert flag is not None
                if self.entry is None:
                    return [flag]
                return [value] if value else []
            case "switch_value":
                assert flag is not None
                return (
                    [flag] if value in ("", self.field.action.const) else [flag, value]
                )
            case "value":
                if not value:
                    return []
                return [value] if flag is None else [flag, value]
            case "list":
                # A comma separates entries, including times such as "1:30, 2:00" → ["1:30", "2:00"].
                items = [item for item in map(str.strip, value.split(",")) if item]
                return [flag, *items] if flag and items else items

    def value(self) -> str:
        match self.entry:
            case Input() as widget:
                return widget.value.strip()
            case Choice() as widget:
                return "" if widget.is_blank() else str(widget.value)
            case None:
                return FIXED_VALUES.get(self.field.name, "")


class CommandForm(VerticalScroll, inherit_bindings=False):
    """Keep a draft per command. Shared flags appear once, after the last output they apply to."""

    can_focus = False
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("up", "app.focus_previous", "Move", show=False),
        Binding("down", "app.focus_next", "Move", key_display="↑↓"),
        Binding("left", "screen.switch_command(-1)", "Tab", show=False),
        Binding("right", "screen.switch_command(1)", "Tab", key_display="←→"),
    ]

    class Changed(Message):
        """Rebuild the preview after an edit or a change of outputs."""

    def __init__(self, command: str, parser: argparse.ArgumentParser) -> None:
        super().__init__(id=f"{command}-form")
        self.command = command
        self._parser = parser
        self._parser.exit_on_error = False
        video = command == "video"
        self._fields = list(_fields(parser, video=video))
        self._rows = {
            field.name: FieldRow(field, output=video and field.name in OUTPUTS)
            for field in self._fields
            if field.name not in SET_BY
        }
        self._shared = {
            options[0]: Static(classes="shared")
            for parents, options in PART_OPTIONS.items()
            if video and len(parents) > 1 and len(options) > 1
        }

    def focused_fields(self, focused: Widget | None) -> list[Field]:
        """Every option the focused row sets, none outside a row."""
        if focused is None:
            return []
        if isinstance(focused, Button) and focused.name in self._rows:
            return [self._rows[focused.name].field]
        for node in focused.ancestors_with_self:
            if isinstance(node, FieldRow):
                name = node.field.name
                return [
                    field
                    for field in self._fields
                    if name in (field.name, SET_BY.get(field.name))
                ]
        return []

    @property
    def details_only(self) -> bool:
        return self.command == "video" and not any(
            self._rows[name].display for name in OUTPUTS
        )

    def compose(self) -> ComposeResult:
        if self.command == "search":
            yield self._rows["queries"]
            yield self._rows["channels"]
            yield Static("Results", classes="section")
            for name in ("limit", "sort", "semantic"):
                yield self._rows[name]
            with Collapsible(title="Views, duration and upload date"):
                for name in (
                    "min_views",
                    "max_views",
                    "min_duration",
                    "max_duration",
                    "uploaded_after",
                    "uploaded_before",
                    "uploaded_within_days",
                ):
                    yield self._rows[name]
            with Collapsible(title="Match titles and channels"):
                for name in (
                    "include_title",
                    "exclude_title",
                    "include_channel",
                    "exclude_channel",
                ):
                    yield self._rows[name]
        elif self.command == "video":
            for name, row in self._rows.items():
                if name in self._shared:
                    yield self._shared[name]
                yield row
            yield Static("Add outputs", id="add-heading", classes="section")
            with ItemGrid(id="add-outputs", min_column_width=15, stretch_height=False):
                for name in OUTPUTS:
                    yield Button(
                        f"+ {self._rows[name].field.label}",
                        id=f"add-{name}",
                        name=name,
                        classes="add",
                        compact=True,
                    )
        elif self.command == "channel":
            yield self._rows["channel_ref"]
            yield Static("Recent uploads", classes="section")
            yield self._rows["last"]
            yield self._rows["days"]
            yield Static(
                "Set a day range to get every upload in that period instead of a fixed count.",
                classes="note",
            )
        elif self.command == "doctor":
            yield Static("System check", classes="section")
            yield Static(
                "Check saved keys, model settings, and installed tools. This check stays offline.",
                classes="note",
            )
        elif self.command == "stt-check":
            yield Static("Speech to text", classes="section")
            yield Static(
                "Check the configured provider and test any installed local model. Local models may download on first use.",
                classes="note",
            )
            yield from self._rows.values()
            yield Static(
                "The cloud test sends two seconds of generated audio to the provider.",
                classes="note",
            )

    def on_mount(self) -> None:
        self._sync()

    def arguments(self) -> list[str]:
        return [argument for row in self._rows.values() for argument in row.arguments()]

    def problem(self, arguments: list[str]) -> str | None:
        """Preview and Run apply the same parser and request checks before starting a child."""
        try:
            args = self._parser.parse_args(arguments)
            if self.command == "video":
                check_video_options(args)
            elif self.command == "search":
                resolve_request(search_request(args))
        except (argparse.ArgumentError, ValueError) as error:
            return str(error)
        return None

    def help_text(self) -> str:
        return self._parser.format_help()

    def fill_video(self, url: str) -> None:
        entry = self._rows["video_refs"].entry
        assert isinstance(entry, Input)
        entry.value = url
        entry.focus()

    @on(Button.Pressed, ".add")
    @on(Button.Pressed, ".remove")
    def _toggle_output(self, event: Button.Pressed) -> None:
        event.stop()
        name = event.button.name
        assert name is not None
        row = self._rows[name]
        row.display = not row.display
        add = self.query_one(f"#add-{name}", Button)
        add.display = not row.display
        self._sync()
        if not row.display:
            add.focus()
            return
        if row.entry is not None:
            row.entry.focus()
            return
        child = next(
            (
                item
                for item in self._rows.values()
                if name in item.field.parents and item.display
            ),
            None,
        )
        target = (child.checkbox or child.entry) if child else None
        (target or row.query_one(Button)).focus()

    @on(Checkbox.Changed)
    @on(Input.Changed)
    @on(Select.Changed)
    def _changed(self, event: Message) -> None:
        event.stop()
        self._sync()

    def _sync(self) -> None:
        if self.command == "video":
            self._sync_outputs()
        self.post_message(self.Changed())

    def _sync_outputs(self) -> None:
        selected = {
            name: self._rows[name].value()
            for name in OUTPUTS
            if self._rows[name].display
        }
        for row in self._rows.values():
            field = row.field
            if field.parents:
                row.display = field.matches_output(selected)
            if row.checkbox is not None and row.entry is not None:
                row.entry.disabled = not row.checkbox.value
        # Speech to text does without captions, so there are none to choose.
        if self._rows["stt"].value() == "--stt":
            self._rows["captions"].display = False
        for name, heading in self._shared.items():
            active = [
                self._rows[part].field.label
                for part in self._rows[name].field.parents
                if part in selected
            ]
            heading.display = len(active) > 1
            if heading.display:
                heading.update(" + ".join(active))
        self.query_one("#add-heading").display = not selected
        self.query_one("#add-outputs").display = len(selected) < len(OUTPUTS)


def _value_widget(field: Field) -> Input | Choice | None:
    action = field.action
    if action.dest in SWITCH_CHOICES:
        return Choice(
            SWITCH_CHOICES[action.dest], value="", allow_blank=False, compact=True
        )
    if field.kind == "switch" or field.name in FIXED_VALUES:
        return None
    if action.choices is not None:
        options = [(str(choice), str(choice)) for choice in action.choices]
        if field.kind == "switch_value":
            return Choice(
                options, value=str(action.const), allow_blank=False, compact=True
            )
        return Choice(options, prompt=_placeholder(field), compact=True)
    return Input(
        placeholder=_placeholder(field),
        type="integer"
        if action.type is int
        else "number"
        if action.type is float
        else "text",
        compact=True,
    )


def _placeholder(field: Field) -> str:
    action = field.action
    if field.name in PLACEHOLDERS:
        return PLACEHOLDERS[field.name]
    metavar = str(action.metavar or action.dest).lower()
    match field.kind:
        case "list":
            return f"{metavar}, ..."
        case "switch_value":
            return str(action.const or metavar)
        case _:
            if field.flag is None:
                return field.help()
            match = HELP_DEFAULT.search(field.help())
            return match.group(1) if match else "default"
