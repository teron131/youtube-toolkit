"""Option dependencies and request validation shared by the argument parser, terminal forms and command handlers."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from ..schemas import parse_duration
from ..search import ChannelTarget, SearchRequest

DEFAULT_MIN_VIEWS = 10_000

# The keys are parser destinations and the values are sample_vision parameters.
VISION_OPTIONS = {
    "max_frames": "max_frames",
    "rows": "rows",
    "columns": "columns",
    "resolution": "resolution",
    "timestamp_annotation": "timestamp_annotation",
    "min_similarity": "min_similarity",
    "min_gap": "min_gap_seconds",
    "local_models_only": "local_models_only",
    "keep_work_files": "keep_work_files",
}
PART_OPTIONS = {
    ("transcript",): ("timestamps", "refine"),
    ("transcript", "summary"): ("stt", "captions", "auto_captions", "translate"),
    ("vision",): tuple(VISION_OPTIONS),
    ("download",): ("quality", "at", "every", "output", "batch"),
    ("download", "vision"): ("start", "end"),
    ("comments",): ("comment_limit",),
    ("transcript", "summary", "vision", "download"): ("fresh",),
}
DOWNLOAD_KIND_OPTIONS = {
    "quality": ("video", "frames", "keyframes"),
    "at": ("frames",),
    "every": ("frames",),
    "output": ("video", "audio"),
    "batch": ("video", "audio"),
}
EVERY_CHANGE = "change"


@dataclass(frozen=True, slots=True)
class VideoTimes:
    start: float | None
    end: float | None
    at: list[float] | None
    interval: float | None


def check_video_options(args: argparse.Namespace) -> VideoTimes:
    """Reject invalid option combinations before lookup and return times in seconds.

    The terminal preview uses the same validation. A missing interval also covers `--every change`.
    """
    for parts, options in PART_OPTIONS.items():
        if any(getattr(args, part) not in (None, False) for part in parts):
            continue
        for option in options:
            if getattr(args, option) is not None:
                flags = any_of([f"--{part}" for part in parts])
                raise ValueError(f"--{option.replace('_', '-')} requires {flags}")
    if args.stt and (args.captions is not None or args.auto_captions is not None):
        raise ValueError(
            "--stt transcribes the sound, so it cannot take --captions or --no-auto-captions"
        )
    for option, kinds in DOWNLOAD_KIND_OPTIONS.items():
        if getattr(args, option) is not None and args.download not in kinds:
            raise ValueError(
                f"--{option} applies only to --download {any_of(list(kinds))}"
            )
    if args.batch is not None:
        if args.video_refs:
            raise ValueError("--batch names its videos in its rows, so it takes no url")
        others = [
            f"--{name}"
            for name in ("transcript", "summary", "vision", "comments", "metadata")
            if getattr(args, name) not in (None, False)
        ]
        others += [
            f"--{name}"
            for name in ("start", "end", "output")
            if getattr(args, name) is not None
        ]
        if others:
            raise ValueError(
                f"--batch downloads its rows' ranges alone, so it cannot take {any_of(others)}"
            )
    if args.output is not None and len(args.video_refs) > 1:
        raise ValueError(
            "--output names one file, so it takes one video; --batch gives each range its own"
        )
    if args.at is not None and (args.start is not None or args.end is not None):
        raise ValueError("--at gives its own times, so it cannot take --start or --end")
    if args.at is not None and args.every is not None:
        raise ValueError("--at and --every each choose the frames, so use one of them")
    if args.download == "frames" and args.at is None and args.every is None:
        raise ValueError(
            f"--download frames needs to know which frames: --every {EVERY_CHANGE}, --every with an interval such as 10, or --at with times such as 1:15"
        )
    start = parse_duration(args.start)
    end = parse_duration(args.end)
    at = None if args.at is None else [parse_duration(time) for time in args.at]
    interval = None
    if args.every not in (None, EVERY_CHANGE):
        try:
            interval = parse_duration(args.every)
        except ValueError as error:
            raise ValueError(
                f"--every takes {EVERY_CHANGE} or an interval such as 10 or 0.5 seconds, not {args.every!r}"
            ) from error
        if interval == 0:
            raise ValueError("--every must be longer than 0 seconds")
    return VideoTimes(start, end, at, interval)


def any_of(names: list[str]) -> str:
    """Joins names as English does: `a or b`, and `a, b, or c` for more."""
    if len(names) <= 2:
        return " or ".join(names)
    return f"{', '.join(names[:-1])}, or {names[-1]}"


def search_request(args: argparse.Namespace) -> SearchRequest:
    min_views = args.min_views
    if min_views is None and args.max_views is None:
        min_views = DEFAULT_MIN_VIEWS
    return SearchRequest(
        queries=tuple(query for query in args.queries if query),
        mode="native" if args.semantic is None else "semantic",
        return_type=args.semantic,
        channels=tuple(ChannelTarget.from_ref(channel) for channel in args.channels),
        limit=args.limit,
        sort=args.sort,
        min_views=min_views,
        max_views=args.max_views,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        uploaded_after=args.uploaded_after,
        uploaded_before=args.uploaded_before,
        uploaded_within_days=args.uploaded_within_days,
        include_channel=tuple(args.include_channel),
        exclude_channel=tuple(args.exclude_channel),
        include_title=tuple(args.include_title),
        exclude_title=tuple(args.exclude_title),
    )
