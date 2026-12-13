"""Read a download CSV and serialize ranges sharing one destination while preserving CSV order in the result."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import partial
import io
from pathlib import Path
import sys
from typing import Any

from ..download import DownloadQuality, MediaKind, MediaTarget, prepare_media
from ..execution import collect_concurrently, step
from ..identity import require_video_id, video_url
from ..schemas import parse_duration
from ..youtube import MAX_CONCURRENT_METADATA_FETCHES, YtDlpClient

COLUMNS = ("video", "start", "end", "output")
# Each download also needs a machine-wide yt-dlp slot.
MAX_WORKERS = 4


@dataclass(frozen=True)
class _Range:
    video_id: str
    start: float | None
    end: float | None
    output: Path | None


def download_batch(
    source: str,
    kind: MediaKind,
    *,
    quality: DownloadQuality,
    fresh: bool,
    client: YtDlpClient,
) -> list[dict[str, Any]]:
    """Read CSV from a file or stdin for `-`. Malformed references and time syntax fail the batch before lookup.

    Lookup, range and download errors appear on the affected rows, in input order.
    """
    ranges = _read_ranges(source)
    videos = {row.video_id: row.video_id for row in ranges}
    step("looking up %d videos for %d ranges", len(videos), len(ranges))
    payloads, failures = collect_concurrently(
        videos,
        partial(client.metadata, streams=True),
        max_workers=MAX_CONCURRENT_METADATA_FETCHES,
    )

    # Rows sharing a destination run in CSV order so later rows see the first one's file.
    # Each worker owns whole rows, so it can fill their results in place without reordering them.
    entries: list[dict[str, Any]] = []
    # A row with no target still gets its progress line after a preparation error.
    type Job = tuple[int, MediaTarget | None]
    files: dict[Path | int, list[Job]] = {}
    for index, row in enumerate(ranges):
        entries.append(
            {
                "url": video_url(row.video_id),
                "start": row.start,
                "end": row.end,
            }
        )
        try:
            if row.video_id in failures:
                raise failures[row.video_id]
            target = prepare_media(
                payloads[row.video_id],
                kind,
                quality=quality,
                start=row.start,
                end=row.end,
                output=row.output,
            )
        except (RuntimeError, ValueError, OSError) as error:
            entries[index]["error"] = str(error)
            files[index] = [(index, None)]
        else:
            files.setdefault(target.path, []).append((index, target))

    def run(rows: list[Job]) -> None:
        for index, target in rows:
            entry = entries[index]
            step("%s, range %d of %d", entry["url"], index + 1, len(entries))
            if target is None:
                continue
            try:
                entry["download"] = target.save(client, fresh=fresh)
            except (RuntimeError, ValueError, OSError) as error:
                entry["error"] = str(error)

    _, crashed = collect_concurrently(files, run, max_workers=MAX_WORKERS)
    if crashed:
        raise next(iter(crashed.values()))
    return entries


def _read_ranges(source: str) -> list[_Range]:
    text = (
        sys.stdin.read()
        if source == "-"
        else Path(source).read_text(encoding="utf-8-sig")
    )
    rows = csv.DictReader(io.StringIO(text))
    columns = rows.fieldnames or []
    if "video" not in columns or any(name not in COLUMNS for name in columns):
        raise ValueError(
            f"--batch needs a CSV header naming video and any of start, end, and output; {source} has {', '.join(columns) or 'none'}"
        )
    ranges: list[_Range] = []
    for line, row in enumerate(rows, start=2):
        try:
            video_id = require_video_id(row["video"])
            output = row.get("output")
            ranges.append(
                _Range(
                    video_id,
                    parse_duration(row.get("start") or None),
                    parse_duration(row.get("end") or None),
                    Path(output) if output else None,
                )
            )
        except ValueError as error:
            raise ValueError(f"{source} line {line}: {error}") from error
    if not ranges:
        raise ValueError(f"{source} lists no ranges")
    outputs = [row.output for row in ranges if row.output is not None]
    # Explicit destinations must be unique because a later row could overwrite an unrelated range.
    if len(set(outputs)) != len(outputs):
        raise ValueError(f"{source} names an output path in more than one row")
    return ranges
