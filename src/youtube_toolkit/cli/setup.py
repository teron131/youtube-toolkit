"""Settings shared by the terminal editor and `youtube setup`, whose prompts commit together after the last answer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import getpass
import sys
from urllib.parse import urlsplit
import warnings

from .. import config
from ..stt import PROVIDERS


@dataclass(frozen=True, slots=True)
class Setting:
    name: str
    label: str
    default: str = ""
    provider: str = ""

    @property
    def secret(self) -> bool:
        return self.name.endswith("_API_KEY")

    def applies_to(self, provider: str) -> bool:
        return not self.provider or self.provider == provider

    def hint(self, current: str) -> str | None:
        """Only a key reference may be shown verbatim. Endpoints can carry credentials too."""
        if self.secret and current and not config.KEY_REFERENCE.fullmatch(current):
            return None
        if current and self.name.endswith("_BASE_URL"):
            try:
                endpoint = urlsplit(current)
            except ValueError:
                return None
            if endpoint.username is not None or endpoint.query or endpoint.fragment:
                return None
        return current or self.default

    def apply(self, settings: dict[str, str], value: str | None) -> None:
        """None removes the saved value. A blank answer keeps and validates the current value."""
        if value is None:
            settings.pop(self.name, None)
            return
        self._validate(value or settings.get(self.name, self.default))
        if value:
            settings[self.name] = value

    def _validate(self, value: str) -> None:
        if self.name == "STT_PROVIDER" and value not in PROVIDERS:
            raise ValueError(f"STT_PROVIDER must be one of {', '.join(PROVIDERS)}")
        if self.name.endswith("_BASE_URL"):
            config.check_http_url(self.name, value)
        if self.name in ("EMBEDDING_DIMENSIONS", "EMBEDDING_CONCURRENCY"):
            config.parse_positive_int(self.name, value)


@dataclass(frozen=True, slots=True)
class Group:
    label: str
    description: str
    fields: tuple[Setting, ...]


GROUPS = {
    "embeddings": Group(
        "Embeddings",
        "Search and vision use the local embedding model without an API key.",
        (
            Setting("EMBEDDING_API_KEY", "API key"),
            Setting(
                "EMBEDDING_BASE_URL", "Base URL", config.DEFAULT_EMBEDDING_BASE_URL
            ),
            Setting("EMBEDDING_MODEL", "Model", config.DEFAULT_EMBEDDING_MODEL),
            Setting(
                "EMBEDDING_DIMENSIONS",
                "Dimensions",
                str(config.DEFAULT_EMBEDDING_DIMENSIONS),
            ),
            Setting(
                "EMBEDDING_CONCURRENCY",
                "Concurrency",
                str(config.DEFAULT_EMBEDDING_CONCURRENCY),
            ),
            Setting(
                "EMBEDDING_LOCAL_MODEL",
                "Local model",
                config.DEFAULT_LOCAL_EMBEDDING_MODEL,
            ),
        ),
    ),
    "decisions": Group(
        "Decisions",
        "Decision models rank vision frames ahead of embeddings. Use a TypeSafe System One host such as Vercel AI Gateway or OpenRouter (https://openrouter.ai/api).",
        (
            Setting("DECISION_API_KEY", "API key"),
            Setting("DECISION_BASE_URL", "Base URL", config.DEFAULT_DECISION_BASE_URL),
            Setting("DECISION_MODEL", "Model", config.DEFAULT_DECISION_MODEL),
        ),
    ),
    "stt": Group(
        "Speech to text",
        "Transcribe with a provider or use an installed local model without a key.",
        (
            Setting("STT_PROVIDER", "Provider", config.DEFAULT_STT_PROVIDER),
            *(
                Setting(provider.api_key_env, "API key", provider=name)
                for name, provider in PROVIDERS.items()
            ),
            Setting("STT_LOCAL_MODEL", "Local model", config.DEFAULT_LOCAL_STT_MODEL),
        ),
    ),
    "llm": Group(
        "Language model",
        "Refine and translate transcripts or write summaries with any OpenAI-compatible chat API. The default is Vercel AI Gateway.",
        (
            Setting("LLM_API_KEY", "API key"),
            Setting("LLM_BASE_URL", "Base URL", config.DEFAULT_LLM_BASE_URL),
            Setting("LLM_MODEL", "Model", config.DEFAULT_LLM_MODEL),
        ),
    ),
}


def key_is_set(settings: dict[str, str], name: str) -> bool:
    """Count key references as configured even when their variables will be set in a later shell."""
    return bool(settings.get(name) or config.environment_overrides([name]))


def run_setup(args: argparse.Namespace) -> dict[str, object]:
    """Environment overrides are neither copied into the file nor modified."""
    if not sys.stdin.isatty():
        raise ValueError(
            "Run `youtube setup` in an interactive terminal to enter keys securely"
        )
    settings = config.read_config()
    selected = [group for name, group in GROUPS.items() if getattr(args, name)]
    print(
        f"YouTube Toolkit settings: {config.config_path()}\n"
        "Enter keeps saved values; '-' removes a saved value.\n"
        "Keys are hidden. A key prompt also takes a variable name, such as GEMINI_API_KEY, to use that variable's value.\n"
        "Environment variables override saved settings.",
        file=sys.stderr,
    )
    try:
        for group in selected or GROUPS.values():
            _prompt_group(settings, group)
    except (EOFError, KeyboardInterrupt) as error:
        raise ValueError("Setup cancelled; no settings were saved") from error
    except getpass.GetPassWarning as error:
        raise ValueError(
            "Hidden key entry is unavailable; no settings were saved"
        ) from error
    except ValueError as error:
        raise ValueError(f"{error}; no settings were saved") from error
    path = config.save_config(settings)
    overridden = config.environment_overrides(settings)
    if overridden:
        print(
            f"Environment variables currently override: {', '.join(overridden)}",
            file=sys.stderr,
        )
    return {"config_path": str(path), "saved_settings": list(settings)}


def _prompt_group(settings: dict[str, str], group: Group) -> None:
    print(f"\n{group.description}", file=sys.stderr)
    use_api = True
    for field in group.fields:
        name = field.name
        if name == "STT_PROVIDER":
            print(f"Providers: {', '.join(PROVIDERS)}", file=sys.stderr)
        if not field.applies_to(
            settings.get("STT_PROVIDER", config.DEFAULT_STT_PROVIDER)
        ):
            continue
        if not use_api and not name.endswith("_LOCAL_MODEL"):
            continue
        _prompt(settings, field)
        if field.secret:
            use_api = key_is_set(settings, name)


def _prompt(settings: dict[str, str], field: Setting) -> None:
    name = field.name
    hint = field.hint(settings.get(name, ""))
    prompt = f"{name} [{'saved' if hint is None else hint or 'not saved'}]: "
    if field.secret:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            value = getpass.getpass(prompt, stream=sys.stderr).strip()
    else:
        print(prompt, end="", file=sys.stderr, flush=True)
        value = input().strip()
    field.apply(settings, None if value == "-" else value)
