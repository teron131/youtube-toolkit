"""The request and reply format every rewrite step shares, and the parallel batch runner."""

from __future__ import annotations

from collections.abc import Callable
import re

from ..execution import collect_concurrently
from ..llm import ChatModel, CutReplyError
from ..prompts import HEADER, TRANSLATION_TARGET
from ..schemas import TranscriptDocument
from ..transcript import repeated_names

MAX_WORKERS = 64
# Counts attempts at a reply that is empty, cut short, misses an ID, or fails its step's checks; the SDK already retries transport failures.
ATTEMPTS = 3
# A reply line opens with its item's ID, so a merged or split item shows as a missing ID or a line without one instead of shifting every later line onto the wrong item.
# " [LINE12]  TEXT" → ("12", "TEXT")
LINE_ID = re.compile(r"\s*\[LINE(\d+)\]\s*(.*)")
MAX_NAMES = 60


class RewriteError(RuntimeError):
    pass


def request_header(document: TranscriptDocument) -> str:
    """Every request opens with this header, which lists the names said more than once."""
    names = repeated_names(document.text)[:MAX_NAMES]
    metadata = document.metadata
    return HEADER.format(
        title=metadata.title or "",
        description=metadata.description or "",
        names=", ".join(names),
    )


def request(
    header: str,
    lines: list[str],
    bounds: tuple[int, int],
    items: list[str],
    *,
    context: int,
    language: str | None,
) -> str:
    """The numbered `items` between up to `context` of `lines` before `bounds` and after it, closing with the target language when `language` asks for a translation."""
    start, end = bounds
    before = "\n".join(lines[max(0, start - context) : start])
    after = "\n".join(lines[end : end + context])
    user = f"{header}\n\n<before>\n{before}\n</before>\n\n{numbered(items)}\n\n<after>\n{after}\n</after>"
    if language:
        return f"{user}\n\n{TRANSLATION_TARGET.format(language=language)}"
    return user


def numbered(lines: list[str]) -> str:
    block = "\n".join(f"[LINE{number}] {line}" for number, line in enumerate(lines, 1))
    return f'<lines count="{len(lines)}">\n{block}\n</lines>'


def ask(llm: ChatModel, system: str, user: str) -> str:
    """A cut reply comes back empty, since its last line is not whole and each step already handles an empty reply."""
    try:
        return llm.invoke(system, user)
    except CutReplyError:
        return ""


def replies(reply: str, count: int) -> dict[int, str]:
    """A line without an ID continues the one before it, and lines before the first ID or under an ID outside 1 to `count` are dropped."""
    parts: dict[int, list[str]] = {}
    current = None
    for line in reply.splitlines():
        if match := LINE_ID.fullmatch(line):
            number = int(match[1])
            current = number if 1 <= number <= count else None
            line = match[2]
        if current is not None and line.strip():
            parts.setdefault(current, []).append(line.strip())
    return {number: " ".join(texts) for number, texts in parts.items()}


def run_batches[Result](
    batches: list[tuple[int, int]],
    job: Callable[[int, int], Result],
    *,
    task: str,
    unit: str,
    total: int,
) -> list[Result]:
    """Results come back in batch order, and the earliest failed batch raises RewriteError naming its 1-based span."""
    results, failures = collect_concurrently(
        dict(enumerate(batches)), lambda bounds: job(*bounds), max_workers=MAX_WORKERS
    )
    if failures:
        index, error = min(failures.items())
        start, end = batches[index]
        raise RewriteError(
            f"{task} failed for {unit} {start + 1}-{end} of {total}: {error}"
        ) from error
    return [results[index] for index in range(len(batches))]


def fixed_batches(count: int, size: int) -> list[tuple[int, int]]:
    return [(start, min(start + size, count)) for start in range(0, count, size)]
