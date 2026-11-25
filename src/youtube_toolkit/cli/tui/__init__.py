"""The interactive terminal front end of the `youtube` command: forms drawn from its parser, runs as child processes, and their results to read or open."""

from .app import run_tui

__all__ = ["run_tui"]
