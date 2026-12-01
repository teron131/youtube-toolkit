"""Turns a subcommand's argparse options into form rows and back into the arguments that subcommand parses, so the form follows every change to the parser.

An option that needs a part sits under it, disabled until the part is on, or on with one of the values the option applies to, with the relationships taken from maps like the video command's `PART_OPTIONS` and `DOWNLOAD_KIND_OPTIONS`; an option shared by several parts follows the last of them under a caption naming them all.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import re
from typing import ClassVar, Literal

from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, VerticalScroll
from textual.message import Message
from textual.widgets import Button, Checkbox, Input, Label, Select, Static

from ..commands import any_of

type PartOptions = dict[tuple[str, ...], tuple[str, ...]]
type PartValues = dict[str, tuple[str, ...]]
FieldKind = Literal["switch", "negated_switch", "switch_value", "value", "list"]
ACRONYMS = frozenset({"llm", "stt", "url"})
# The default a help text states in parentheses, when it is a short value: "Rows (1-6; default: 3)" → "3"; longer defaults are sentences that only the help panel has room for.
HELP_DEFAULT = re.compile(r"default: ([^;)]{1,10})\)")


@dataclass(frozen=True, slots=True)
class Field:
    """`parents` are the parts of which at least one must be on for the option to apply, none for a part or a free option; `values` are the parent's values it applies to, none for any."""

    action: argparse.Action
    parents: tuple[str, ...]
    values: tuple[str, ...]
    label: str

    @property
    def kind(self) -> FieldKind:
        action = self.action
        if isinstance(action, argparse.BooleanOptionalAction):
            return "negated_switch"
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
        return strings[-1] if self.kind == "negated_switch" else strings[0]

    def usage(self) -> str:
        metavar = str(self.action.metavar or self.action.dest.upper())
        if self.action.choices is not None:
            metavar = "{" + ",".join(map(str, self.action.choices)) + "}"
        if self.flag is None:
            return metavar
        match self.kind:
            case "switch" | "negated_switch":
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


def command_fields(
    parser: argparse.ArgumentParser,
    part_options: PartOptions,
    part_values: PartValues,
) -> list[Field]:
    """Fields in parser order, except that an option whose parts are not all placed yet waits until the last of them is."""
    parents_of = {
        option: parts for parts, options in part_options.items() for option in options
    }
    placed: set[str] = set()
    waiting: list[Field] = []
    fields: list[Field] = []
    # argparse keeps its actions only on the private `_actions`; -h's default is SUPPRESS.
    for action in parser._actions:
        if action.default == argparse.SUPPRESS:
            continue
        field = Field(
            action,
            parents_of.get(action.dest, ()),
            part_values.get(action.dest, ()),
            _label(action),
        )
        placed.add(action.dest)
        (fields if placed.issuperset(field.parents) else waiting).append(field)
        ready = [item for item in waiting if placed.issuperset(item.parents)]
        fields.extend(ready)
        waiting = [item for item in waiting if item not in ready]
    return fields


class Toggle(Checkbox, inherit_bindings=False):
    """Names space, not enter, as its key in the footer."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter,space", "toggle_button", "Toggle", key_display="space")
    ]


class Choice(Select[str], inherit_bindings=False):
    """Opens only on enter or space, leaving up and down to move between rows."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter,space", "show_overlay", "Choose", key_display="space")
    ]


class FieldRow(Horizontal):
    def __init__(self, field: Field) -> None:
        super().__init__(classes="nested" if field.parents else "")
        self.field = field
        kind = field.kind
        self.checkbox = (
            Toggle(field.label, compact=True)
            if kind in ("switch", "negated_switch", "switch_value")
            else None
        )
        self.entry = (
            None if kind in ("switch", "negated_switch") else _value_widget(field)
        )

    def compose(self) -> ComposeResult:
        if self.checkbox is None:
            yield Label(self.field.label, classes="name")
        else:
            yield self.checkbox
        if self.entry is not None:
            yield self.entry

    @property
    def is_on(self) -> bool:
        return self.checkbox is not None and self.checkbox.value

    def sync(self) -> None:
        """A switch's value applies only while the switch is on."""
        if self.checkbox is not None and self.entry is not None:
            self.entry.disabled = not self.checkbox.value

    def fill(self, value: str) -> None:
        if isinstance(self.entry, Input):
            self.entry.value = value

    def arguments(self) -> list[str]:
        flag = self.field.flag
        match self.field.kind:
            case "switch" | "negated_switch":
                return [flag] if flag and self.is_on else []
            case "switch_value":
                if not (flag and self.is_on):
                    return []
                value = self.value()
                return (
                    [flag] if value in ("", self.field.action.const) else [flag, value]
                )
            case "value":
                value = self.value()
                if not value:
                    return []
                return [value] if flag is None else [flag, value]
            case "list":
                items = [item.strip() for item in self.value().split(",")]
                items = [item for item in items if item]
                if not items:
                    return []
                return items if flag is None else [flag, *items]

    def value(self) -> str:
        """What is typed or chosen, whether or not the row is enabled; empty for a switch."""
        match self.entry:
            case Input() as widget:
                return widget.value.strip()
            case Choice() as widget:
                return "" if widget.is_blank() else str(widget.value)
            case None:
                return ""


class CommandForm(VerticalScroll, inherit_bindings=False):
    """One subcommand's options as rows, ending in a Run button; up and down move between rows rather than scroll, and focus scrolls the focused row into view.

    Left and right switch commands, except in a text field, whose own bindings keep them for the cursor.
    """

    can_focus = False
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("up", "app.focus_previous", "Move", show=False),
        Binding("down", "app.focus_next", "Move", key_display="↑↓"),
        Binding("left", "screen.switch_command(-1)", "Command", show=False),
        Binding("right", "screen.switch_command(1)", "Command", key_display="←→"),
    ]

    class Changed(Message):
        """Any value changed, which may also have enabled or disabled rows."""

    class Focused(Message):
        """`field` is None when the focus is on the Run button."""

        def __init__(self, field: Field | None) -> None:
            super().__init__()
            self.field = field

    def __init__(
        self,
        command: str,
        parser: argparse.ArgumentParser,
        part_options: PartOptions,
        part_values: PartValues,
    ) -> None:
        super().__init__(classes="form")
        self.command = command
        self.fields = command_fields(parser, part_options, part_values)

    def compose(self) -> ComposeResult:
        labels = {field.action.dest: field.label for field in self.fields}
        previous: tuple[str, ...] = ()
        for field in self.fields:
            if len(field.parents) > 1 and field.parents != previous:
                names = any_of([labels[part] for part in field.parents])
                yield Static(f"with {names}", classes="caption")
            previous = field.parents
            yield FieldRow(field)
        yield Button("Run", classes="run", compact=True)

    def on_mount(self) -> None:
        self._sync()

    def arguments(self) -> list[str]:
        return [
            argument
            for row in self.query(FieldRow)
            if not row.disabled
            for argument in row.arguments()
        ]

    def fill_positional(self, value: str) -> None:
        """Puts value in the first positional field and focuses the row after it."""
        rows = list(self.query(FieldRow))
        index = next(i for i, row in enumerate(rows) if row.field.flag is None)
        rows[index].fill(value)
        next_row = next((row for row in rows[index + 1 :] if not row.disabled), None)
        target = next_row.checkbox if next_row else None
        (target or self.query_one(".run")).focus()

    @on(Checkbox.Changed)
    @on(Input.Changed)
    @on(Select.Changed)
    def _changed(self, event: Message) -> None:
        event.stop()
        self._sync()

    def on_descendant_focus(self, event: events.DescendantFocus) -> None:
        row = next(
            (
                node
                for node in event.widget.ancestors_with_self
                if isinstance(node, FieldRow)
            ),
            None,
        )
        self.post_message(self.Focused(None if row is None else row.field))

    def _sync(self) -> None:
        rows = list(self.query(FieldRow))
        on = {row.field.action.dest: row.value() for row in rows if row.is_on}
        for row in rows:
            field = row.field
            row.disabled = bool(field.parents) and not any(
                part in on and (not field.values or on[part] in field.values)
                for part in field.parents
            )
            row.sync()
        self.post_message(self.Changed())


def _label(action: argparse.Action) -> str:
    """`--no-timestamp-annotation` → `No timestamp annotation`, `--stt` → `STT`, and a positional by its metavar."""
    strings = action.option_strings
    name = strings[-1] if strings else str(action.metavar or action.dest)
    words = name.lstrip("-").replace("_", "-").split("-")
    words = [word.upper() if word in ACRONYMS else word for word in words]
    return " ".join([words[0][:1].upper() + words[0][1:], *words[1:]])


def _value_widget(field: Field) -> Input | Choice:
    action = field.action
    if action.choices is not None:
        options = [(str(choice), str(choice)) for choice in action.choices]
        if field.kind == "switch_value":
            return Choice(
                options, value=str(action.const), allow_blank=False, compact=True
            )
        return Choice(options, prompt=_default(field), compact=True)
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
    metavar = str(action.metavar or action.dest).lower()
    match field.kind:
        case "list":
            return f"{metavar}, ..."
        case "switch_value":
            return str(action.const or metavar)
        case _:
            if field.flag is None:
                return field.help()
            return _default(field)


def _default(field: Field) -> str:
    match = HELP_DEFAULT.search(field.help())
    return match.group(1) if match else "default"
