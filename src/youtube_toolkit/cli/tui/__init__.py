"""The interactive terminal builds forms from the CLI parser and runs commands in child processes. The library reopens saved video results."""

from .app import run_tui

__all__ = ["run_tui"]
