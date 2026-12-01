"""CLI entrypoint: command results go to stdout, while progress lines and expected failures go to stderr, a failure as one line with exit status 1."""

from __future__ import annotations

import io
import json
import sys
from typing import Any

from ..execution import shown_on_stderr
from .commands import VideosFailed
from .parser import build_parser


def main(argv: list[str] | None = None) -> int:
    # Windows writes piped output in its legacy code page, which cannot hold most non-Latin titles.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        # Agents run commands without a terminal, where a full-screen app would sit waiting for keys.
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            parser.error("the following arguments are required: command")
        # Textual takes about as long to import as the rest of the CLI, so only the form pays for it.
        from .tui import run_tui

        run_tui()
        return 0
    # Agents read a silent command as hung and may rerun it, so each stage reports on stderr, leaving stdout to the result.
    with shown_on_stderr():
        try:
            _show(args.command, args.handler(args))
            return 0
        except VideosFailed as exc:
            _show(args.command, exc.results)
            print(f"error: {exc}", file=sys.stderr)
            return 1
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1


def _show(command: str, payload: Any) -> None:
    if command == "doctor":
        print(payload)
    else:
        json.dump(payload, sys.stdout, indent=2, ensure_ascii=False)
        print()


if __name__ == "__main__":
    raise SystemExit(main())
