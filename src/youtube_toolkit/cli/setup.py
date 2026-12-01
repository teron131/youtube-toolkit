"""`youtube setup`, which reads keys at hidden prompts and saves only after every prompt succeeds."""

from __future__ import annotations

import argparse
import getpass
import sys
from urllib.parse import urlsplit
import warnings

from .. import config
from ..config import (
    DEFAULT_DECISION_BASE_URL,
    DEFAULT_DECISION_MODEL,
    DEFAULT_EMBEDDING_BASE_URL,
    DEFAULT_EMBEDDING_CONCURRENCY,
    DEFAULT_EMBEDDING_DIMENSIONS,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
    DEFAULT_LOCAL_EMBEDDING_MODEL,
    DEFAULT_LOCAL_STT_MODEL,
    DEFAULT_STT_PROVIDER,
)
from ..stt import PROVIDERS


def run_setup(args: argparse.Namespace) -> dict[str, object]:
    """Environment overrides are neither copied into the file nor modified."""
    if not sys.stdin.isatty():
        raise ValueError(
            "Run `youtube setup` in an interactive terminal to enter keys securely"
        )
    settings = config.read_config()
    configure_all = not (args.embeddings or args.decisions or args.stt or args.llm)
    print(
        f"YouTube Toolkit settings: {config.config_path()}\n"
        "Enter keeps saved values; '-' removes a saved value.\n"
        "Keys are hidden. A key prompt also takes a variable name, such as GEMINI_API_KEY, to use that variable's value.\n"
        "Environment variables override saved settings.",
        file=sys.stderr,
    )
    try:
        if configure_all or args.embeddings:
            _setup_embeddings(settings)
        if configure_all or args.decisions:
            _setup_decisions(settings)
        if configure_all or args.stt:
            _setup_stt(settings)
        if configure_all or args.llm:
            _setup_llm(settings)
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


def _setup_embeddings(settings: dict[str, str]) -> None:
    print(
        "\nEmbeddings for semantic search and vision: the API when its key is set, otherwise the local model.",
        file=sys.stderr,
    )
    _prompt(settings, "EMBEDDING_API_KEY", secret=True)
    if _is_set(settings, "EMBEDDING_API_KEY"):
        _prompt(settings, "EMBEDDING_BASE_URL", DEFAULT_EMBEDDING_BASE_URL)
        _prompt(settings, "EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        _prompt(settings, "EMBEDDING_DIMENSIONS", str(DEFAULT_EMBEDDING_DIMENSIONS))
        _prompt(settings, "EMBEDDING_CONCURRENCY", str(DEFAULT_EMBEDDING_CONCURRENCY))
        config.check_http_url(
            "EMBEDDING_BASE_URL",
            settings.get("EMBEDDING_BASE_URL", DEFAULT_EMBEDDING_BASE_URL),
        )
        for name in ("EMBEDDING_DIMENSIONS", "EMBEDDING_CONCURRENCY"):
            if (value := settings.get(name)) is not None:
                config.parse_positive_int(name, value)
    _prompt(settings, "EMBEDDING_LOCAL_MODEL", DEFAULT_LOCAL_EMBEDDING_MODEL)


def _setup_decisions(settings: dict[str, str]) -> None:
    print(
        "\nDecision models rank vision frames ahead of embeddings, through any host that takes TypeSafe's System One requests: Vercel AI Gateway by default, or OpenRouter at https://openrouter.ai/api.",
        file=sys.stderr,
    )
    _prompt(settings, "DECISION_API_KEY", secret=True)
    if not _is_set(settings, "DECISION_API_KEY"):
        return
    _prompt(settings, "DECISION_BASE_URL", DEFAULT_DECISION_BASE_URL)
    _prompt(settings, "DECISION_MODEL", DEFAULT_DECISION_MODEL)
    config.check_http_url(
        "DECISION_BASE_URL",
        settings.get("DECISION_BASE_URL", DEFAULT_DECISION_BASE_URL),
    )


def _setup_stt(settings: dict[str, str]) -> None:
    print(
        f"\nSpeech-to-text for videos without captions: the provider's API when its key is set, otherwise the local model. Providers: {', '.join(PROVIDERS)}.",
        file=sys.stderr,
    )
    _prompt(settings, "STT_PROVIDER", DEFAULT_STT_PROVIDER)
    name = settings.get("STT_PROVIDER", DEFAULT_STT_PROVIDER)
    if name not in PROVIDERS:
        raise ValueError(f"STT_PROVIDER must be one of {', '.join(PROVIDERS)}")
    _prompt(settings, PROVIDERS[name].api_key_env, secret=True)
    _prompt(settings, "STT_LOCAL_MODEL", DEFAULT_LOCAL_STT_MODEL)


def _setup_llm(settings: dict[str, str]) -> None:
    print(
        "\nLLM for `youtube video --transcript --refine` and `--translate`, and `youtube video --summary`: any OpenAI-compatible chat API, Vercel AI Gateway by default.",
        file=sys.stderr,
    )
    _prompt(settings, "LLM_API_KEY", secret=True)
    if not _is_set(settings, "LLM_API_KEY"):
        return
    _prompt(settings, "LLM_BASE_URL", DEFAULT_LLM_BASE_URL)
    _prompt(settings, "LLM_MODEL", DEFAULT_LLM_MODEL)
    config.check_http_url(
        "LLM_BASE_URL", settings.get("LLM_BASE_URL", DEFAULT_LLM_BASE_URL)
    )


def _is_set(settings: dict[str, str], name: str) -> bool:
    """An API's other settings apply only once its key is saved or in the environment, so setup skips them otherwise and leaves any saved ones as they are."""
    return bool(settings.get(name) or config.environment_overrides([name]))


def _prompt(
    settings: dict[str, str], name: str, default: str = "", *, secret: bool = False
) -> None:
    current = settings.get(name, "")
    label = current or default
    if secret and not config.KEY_REFERENCE.fullmatch(current):
        label = "saved" if current else "not saved"
    elif current and name.endswith("_BASE_URL"):
        # A malformed saved endpoint must still be replaceable without printing it.
        try:
            endpoint = urlsplit(current)
        except ValueError:
            label = "saved"
        else:
            if endpoint.username is not None or endpoint.query or endpoint.fragment:
                label = "saved"
    prompt = f"{name} [{label}]: "
    if secret:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            value = getpass.getpass(prompt, stream=sys.stderr).strip()
    else:
        print(prompt, end="", file=sys.stderr, flush=True)
        value = input().strip()
    if value == "-":
        settings.pop(name, None)
    elif value:
        settings[name] = value
