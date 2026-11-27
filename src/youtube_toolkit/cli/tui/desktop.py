"""The desktop around the terminal: opening files and folders in their own apps, Finder or Explorer for a folder, or in Quick Look, and copying them to the clipboard.

Each opener starts its app and returns without waiting, so a slow app never stalls the TUI.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from typing import Literal

import copykitten

TEXT_SUFFIXES = frozenset({".md", ".json"})

type Copied = Literal["text", "file"]


class ClipboardError(Exception):
    """The system clipboard refused what was copied."""


def open_path(path: Path) -> None:
    """Opens path in the app the system picks for it, such as Preview for a collage or Finder for a folder."""
    if sys.platform == "darwin":
        _start(["open", str(path)])
    elif sys.platform == "win32":
        _start(["explorer", str(path)])
    else:
        _start(["xdg-open", str(path)])


def quick_look(path: Path) -> None:
    """Quick Look exists only on macOS; elsewhere the file opens in its own app."""
    if sys.platform == "darwin":
        _start(["qlmanage", "-p", str(path)])
    else:
        open_path(path)


def copy(path: Path) -> Copied:
    """Copies a text file's text, or anything else as the file itself, as Finder's Copy does, so an image pastes as an attachment."""
    try:
        if path.suffix in TEXT_SUFFIXES:
            copykitten.copy(path.read_text(encoding="utf-8"))
            return "text"
        copykitten.copy_paths(path)
    except copykitten.CopykittenError as error:
        raise ClipboardError(str(error)) from error
    return "file"


def copy_text(text: str) -> None:
    try:
        copykitten.copy(text)
    except copykitten.CopykittenError as error:
        raise ClipboardError(str(error)) from error


def _start(command: list[str]) -> None:
    subprocess.Popen(  # noqa: S603 - a system opener on a path the toolkit saved.
        command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
