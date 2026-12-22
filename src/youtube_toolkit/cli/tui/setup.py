"""Edit one settings group in place. Saved secrets never enter a text field or a command preview."""

from __future__ import annotations

from typing import ClassVar

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Button, Input, Label, Select, Static, Tab, Tabs

from ... import config
from ...stt import PROVIDERS
from ..setup import GROUPS, Setting, key_is_set
from .form import Choice


class SettingRow(Horizontal):
    def __init__(self, group: str, field: Setting) -> None:
        super().__init__()
        self.group = group
        self.field = field
        self.entry = Input(id=field.name, password=field.secret, compact=True)
        self.remove_button = Button("Remove", compact=True, classes="remove")

    def compose(self) -> ComposeResult:
        yield Label(self.field.label)
        yield self.entry
        yield self.remove_button

    def load(self, settings: dict[str, str]) -> None:
        current = settings.get(self.field.name, "")
        self.entry.value = ""
        hint = self.field.hint(current)
        self.entry.placeholder = (
            "Saved • type to replace"
            if hint is None
            else hint or "Paste a key or enter a variable name"
        )
        self.remove_button.display = bool(current)
        self._mark_removal(False)

    @on(Button.Pressed)
    def _toggle_removal(self, event: Button.Pressed) -> None:
        event.stop()
        self._mark_removal(not self.entry.disabled)

    def _mark_removal(self, remove: bool) -> None:
        self.entry.disabled = remove
        self.remove_button.label = "Undo" if remove else "Remove"
        self.set_class(remove, "removing")

    def apply(self, settings: dict[str, str]) -> None:
        value = None if self.entry.disabled else self.entry.value.strip()
        if value != "":
            self.field.apply(settings, value)


class SetupForm(VerticalScroll, inherit_bindings=False):
    can_focus = False
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+s", "save", "Save"),
        Binding("escape", "discard", "Discard"),
        Binding("up", "app.focus_previous", "Move", show=False),
        Binding("down", "app.focus_next", "Move", key_display="↑↓"),
    ]
    DEFAULT_CSS = """
    SetupForm { padding: 0 2; scrollbar-size-vertical: 1; }
    SetupForm > * { max-width: 92; }
    SetupForm > Horizontal { height: 1; }
    SetupForm Label { width: 15; }
    SetupForm Input, SetupForm Select { width: 1fr; }
    SetupForm Button { min-width: 10; margin-right: 1; }
    SetupForm .remove { margin: 0 0 0 1; min-width: 8; }
    SetupForm .removing Label, SetupForm .removing Button { color: $error; }
    SetupForm #key-status { color: $secondary; height: auto; margin-top: 1; }
    SetupForm #notice { color: $warning; height: auto; }
    """

    def compose(self) -> ComposeResult:
        yield Tabs(
            *(
                Tab(GROUPS[name].label, id=name)
                for name in ("stt", "llm", "embeddings", "decisions")
            )
        )
        yield Static(classes="note", id="description")
        with Horizontal(id="provider"):
            yield Label("Provider")
            default = PROVIDERS[config.DEFAULT_STT_PROVIDER].label
            yield Choice(
                [
                    (f"Default ({default})", ""),
                    *((provider.label, name) for name, provider in PROVIDERS.items()),
                ],
                allow_blank=False,
                compact=True,
                id="STT_PROVIDER",
            )
        for group, settings in GROUPS.items():
            for field in settings.fields:
                if field.name != "STT_PROVIDER":
                    yield SettingRow(group, field)
        yield Static(id="key-status", markup=False)
        yield Static(id="notice", markup=False)
        yield Static(
            "Blank fields keep their values. Save applies only to this section.",
            classes="note",
        )
        with Horizontal():
            yield Button("Save", id="save", variant="primary", compact=True)
            yield Button("Discard", id="discard", compact=True)

    @property
    def group(self) -> str:
        return self.query_one(Tabs).active

    @property
    def provider(self) -> str:
        return str(self.query_one(Choice).value) or config.DEFAULT_STT_PROVIDER

    def load(self, *, current_only: bool = False) -> None:
        try:
            saved = config.read_config()
        except (OSError, ValueError) as error:
            notice = self.query_one("#notice", Static)
            notice.display = True
            notice.update(str(error))
            self.query_one("#save").disabled = True
            return
        self.query_one("#save").disabled = False
        self._populate(saved, current_only=current_only)

    def _populate(self, saved: dict[str, str], *, current_only: bool) -> None:
        if not current_only or self.group == "stt":
            select = self.query_one(Choice)
            select.disabled = bool(config.environment_overrides(["STT_PROVIDER"]))
            provider = (
                config.stt_provider_name()
                if select.disabled
                else saved.get("STT_PROVIDER", "")
            )
            select.value = provider if provider in PROVIDERS else ""
        for row in self.query(SettingRow):
            if not current_only or row.group == self.group:
                row.load(saved)
        self._show_group()

    @on(Tabs.TabActivated)
    @on(Select.Changed)
    def _show_group(self) -> None:
        group = self.group
        self.query_one("#description", Static).update(GROUPS[group].description)
        self.query_one("#provider").display = group == "stt"
        names = ["STT_PROVIDER"] if group == "stt" else []
        provider = self.provider
        for row in self.query(SettingRow):
            field = row.field
            row.display = row.group == group and field.applies_to(provider)
            if row.display:
                names.append(field.name)
                if field.secret:
                    self.query_one("#key-status", Static).update(
                        _key_status(field.name)
                    )
        if self.query_one("#save").disabled:
            return
        overrides = config.environment_overrides(names)
        notice = self.query_one("#notice", Static)
        notice.display = bool(overrides)
        if overrides:
            notice.update(
                f"The shell overrides saved values for {', '.join(overrides)}."
            )

    @on(Button.Pressed, "#save")
    def action_save(self) -> None:
        if self.query_one("#save").disabled:
            return
        try:
            saved = config.read_config()
            updated = saved.copy()
            for row in self.query(SettingRow):
                if row.display:
                    row.apply(updated)
            if self.group == "stt":
                self._apply_provider(updated)
            if updated == saved:
                self.notify("No changes to save.")
                return
            config.save_config(updated)
        except (ValueError, OSError) as error:
            self.notify(str(error), severity="error", markup=False)
            return
        self._populate(updated, current_only=True)
        self.notify(f"{GROUPS[self.group].label} settings saved.")

    def _apply_provider(self, settings: dict[str, str]) -> None:
        select = self.query_one(Choice)
        if select.disabled or select.value == settings.get("STT_PROVIDER", ""):
            return
        key = PROVIDERS[self.provider].api_key_env
        if not key_is_set(settings, key):
            raise ValueError(f"Set {key} before switching providers.")
        if select.value:
            settings["STT_PROVIDER"] = self.provider
        else:
            settings.pop("STT_PROVIDER", None)

    @on(Button.Pressed, "#discard")
    def action_discard(self) -> None:
        self.load(current_only=True)


def _key_status(name: str) -> str:
    try:
        available = config.config_value(name)
    except (ValueError, OSError) as error:
        message = f"{error}."
    else:
        if available:
            if config.environment_overrides([name]):
                return f"{name} is set in your shell."
            return f"{name} is set. Saved changes apply on the next run."
        message = f"{name} is not set."
    return f"{message} Keys saved here work immediately. If you edited your shell profile, relaunch youtube in a new terminal."
