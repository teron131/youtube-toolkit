"""The interactive terminal front end of the `youtube` command: forms drawn from its parser, runs as child processes, their results to read or open, and a library of what earlier runs saved."""

from .app import run_tui

__all__ = ["run_tui"]
