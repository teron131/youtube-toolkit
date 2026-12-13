"""CLI command handlers: each translates parsed arguments into retrieval workflows and returns their JSON payload."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import csv
from dataclasses import asdict, dataclass
from functools import cache, partial
import io
from pathlib import Path
import sys
from typing import Any

from ..artifacts import Cached, decisions_path, save_json, save_text, video_directory
from ..config import VISION_SOURCE_HEIGHT, LLMConfig, decision_config, llm_config
from ..download import (
    DEFAULT_DOWNLOAD_QUALITY,
    DOWNLOAD_SIZES,
    FrameDownload,
    FrameFolderDownload,
    MediaDownload,
    download_frames,
    download_frames_at,
    download_frames_every,
    download_media,
    media_path,
)
from ..execution import collect_concurrently, step
from ..identity import normalize_youtube_url, parse_video_ids
from ..markdown import TranscriptLayout, summary_markdown, transcript_markdown
from ..schemas import TranscriptDocument, VideoMetadata
from ..search import (
    ChannelTarget,
    ChunkResult,
    SearchRequest,
    VideoResult,
    parse_duration,
    search_videos,
)
from ..stt import (
    check_cloud_stt,
    check_local_stt,
    cloud_stt_status,
    local_stt_installed,
)
from ..transcript import fetch_transcript
from ..youtube import (
    DEFAULT_COMMENT_LIMIT,
    MAX_CONCURRENT_METADATA_FETCHES,
    ChannelOptions,
    YtDlpClient,
    fetch_channel_videos,
    search_comments,
)
from .health import require_vision

type LookUp = Callable[[str], dict[str, Any]]

DEFAULT_MIN_VIEWS = 10_000

# Music and end screens close many videos without speech, so a shorter silence is not worth a warning.
SILENT_END_SECONDS = 60
# CLI option names that apply only with one of their parts' flags, and the sample_vision parameter each vision option sets.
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
    ("transcript", "summary"): ("stt", "translate"),
    ("vision",): tuple(VISION_OPTIONS),
    ("download",): ("quality", "at", "every", "output", "batch"),
    ("download", "vision"): ("start", "end"),
    ("comments",): ("comment_limit",),
    ("transcript", "summary", "vision", "download"): ("fresh",),
}
# Download options that apply only to some kinds of download.
DOWNLOAD_KIND_OPTIONS = {
    "quality": ("video", "frames", "keyframes"),
    "at": ("frames",),
    "every": ("frames",),
    "output": ("video", "audio"),
    "batch": ("video", "audio"),
}
# The columns a --batch CSV may have; only video is required.
BATCH_COLUMNS = ("video", "start", "end", "output")
# Ranges downloading at once; each yt-dlp process also waits for one of the machine's shared slots.
BATCH_WORKERS = 4
# The --every value that keeps one frame per visible change, rather than one per interval.
EVERY_CHANGE = "change"
# The files decide takes from a folder; each file's own bytes tell JPEG from PNG.
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


class SomeFailed(RuntimeError):
    """Some or all of several videos, ranges, or decision requests failed, and `results` holds the command's output all the same, the good ones included, for the entrypoint to print."""

    def __init__(
        self, message: str, results: list[dict[str, Any]] | dict[str, Any]
    ) -> None:
        super().__init__(message)
        self.results = results


def check_video_options(args: argparse.Namespace) -> None:
    """Raises ValueError for any option combination or time that the video command refuses before fetching; the TUI runs it on every change."""
    for parts, options in PART_OPTIONS.items():
        if any(getattr(args, part) not in (None, False) for part in parts):
            continue
        for option in options:
            if getattr(args, option) is not None:
                flags = any_of([f"--{part}" for part in parts])
                raise ValueError(f"--{option.replace('_', '-')} requires {flags}")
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
    for time in [args.start, args.end, *(args.at or [])]:
        parse_duration(time)
    if args.every not in (None, EVERY_CHANGE):
        try:
            interval = parse_duration(args.every)
        except ValueError as error:
            raise ValueError(
                f"--every takes {EVERY_CHANGE} or an interval such as 10 or 0.5 seconds, not {args.every!r}"
            ) from error
        if interval == 0:
            raise ValueError("--every must be longer than 0 seconds")


def any_of(names: list[str]) -> str:
    """Joins names as English does: `a or b`, and `a, b, or c` for more."""
    if len(names) <= 2:
        return " or ".join(names)
    return f"{', '.join(names[:-1])}, or {names[-1]}"


def video(args: argparse.Namespace) -> dict[str, Any] | list[dict[str, Any]]:
    """One video gives its parts; several give a list in the order asked for, each entry its `url` with its parts, or with the `error` that ended it; any error raises SomeFailed, carrying the list, once every video has had its turn."""
    check_video_options(args)
    if args.batch is not None:
        return _batch(_read_batch(args.batch), args, YtDlpClient())
    video_ids = parse_video_ids(args.video_refs)
    if args.vision or args.download in ("frames", "keyframes"):
        require_vision()
    llm = None
    if args.refine or args.translate is not None or args.summary is not None:
        llm = llm_config()
        if llm is None:
            raise ValueError(
                "--refine, --translate, and --summary need LLM_API_KEY; save one with `youtube setup --llm`"
            )
    client = YtDlpClient()
    # Downloads, vision, and speech-to-text reuse this lookup's stream addresses, so it solves the player challenge when one of them is sure to run; forced speech-to-text is sure only when fresh, since a saved transcript otherwise skips it.
    look_up = partial(
        client.metadata,
        streams=bool(args.vision or args.download or (args.stt and args.fresh)),
    )
    if len(video_ids) == 1:
        if _needs_lookup(args):
            step("looking up %s", video_ids[0])
        return _video(video_ids[0], args, llm, client, look_up)
    return _videos(video_ids, args, llm, client, look_up)


def _videos(
    video_ids: list[str],
    args: argparse.Namespace,
    llm: LLMConfig | None,
    client: YtDlpClient,
    look_up: LookUp,
) -> list[dict[str, Any]]:
    payloads: dict[str, dict[str, Any]] = {}
    failures: dict[str, Exception] = {}
    # Looked up together, while the parts, any of which can fill the connection or the processor, are made one video at a time.
    if _needs_lookup(args):
        step("looking up %d videos", len(video_ids))
        payloads, failures = collect_concurrently(
            {video_id: video_id for video_id in video_ids},
            look_up,
            max_workers=MAX_CONCURRENT_METADATA_FETCHES,
        )
    results: list[dict[str, Any]] = []
    failed = 0
    for number, video_id in enumerate(video_ids, start=1):
        url = normalize_youtube_url(video_id)
        step("%s, video %d of %d", url, number, len(video_ids))
        try:
            if video_id in failures:
                raise failures[video_id]
            parts = _video(video_id, args, llm, client, payloads.__getitem__)
        except (RuntimeError, ValueError, OSError) as error:
            failed += 1
            results.append({"url": url, "error": str(error)})
        else:
            results.append({"url": url, **parts})
    if failed:
        raise SomeFailed(f"{failed} of {len(video_ids)} videos failed", results)
    return results


@dataclass(frozen=True)
class BatchRange:
    video_id: str
    start: float | None
    end: float | None
    output: Path | None


def _read_batch(source: str) -> list[BatchRange]:
    """The ranges a --batch CSV lists, from a file or from standard input for `-`; an empty cell leaves out that range end or output."""
    text = (
        sys.stdin.read()
        if source == "-"
        else Path(source).read_text(encoding="utf-8-sig")
    )
    rows = csv.DictReader(io.StringIO(text))
    columns = rows.fieldnames or []
    if "video" not in columns or any(name not in BATCH_COLUMNS for name in columns):
        raise ValueError(
            f"--batch needs a CSV header naming video and any of start, end, and output; {source} has {', '.join(columns) or 'none'}"
        )
    ranges: list[BatchRange] = []
    for line, row in enumerate(rows, start=2):
        try:
            [video_id] = parse_video_ids([row["video"]])
            output = row.get("output")
            ranges.append(
                BatchRange(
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
    outputs = [range_.output for range_ in ranges if range_.output is not None]
    # Two rows saving to one path would leave whichever came last, so the list cannot say what it holds.
    if len(set(outputs)) != len(outputs):
        raise ValueError(f"{source} names an output path in more than one row")
    return ranges


def _batch(
    ranges: list[BatchRange], args: argparse.Namespace, client: YtDlpClient
) -> list[dict[str, Any]]:
    """Each range in the order listed, as its `url`, `start`, and `end` with its download or the `error` that ended it; any error raises SomeFailed, carrying the list, once every range has had its turn."""
    video_ids = list(dict.fromkeys(range_.video_id for range_ in ranges))
    step("looking up %d videos for %d ranges", len(video_ids), len(ranges))
    payloads, failures = collect_concurrently(
        {video_id: video_id for video_id in video_ids},
        partial(client.metadata, streams=True),
        max_workers=MAX_CONCURRENT_METADATA_FETCHES,
    )
    quality = args.quality or DEFAULT_DOWNLOAD_QUALITY

    def payload(range_: BatchRange) -> dict[str, Any]:
        if range_.video_id in failures:
            raise failures[range_.video_id]
        return payloads[range_.video_id]

    def target(index: int) -> Path | int:
        """The file a row saves to, or the row itself when it fails before saving anything."""
        range_ = ranges[index]
        try:
            return media_path(
                payload(range_),
                args.download,
                quality=quality,
                start=range_.start,
                end=range_.end,
                output=range_.output,
            )
        except (RuntimeError, ValueError, OSError):
            return index

    def run(rows: list[int]) -> dict[int, dict[str, Any]]:
        entries: dict[int, dict[str, Any]] = {}
        for index in rows:
            range_ = ranges[index]
            url = normalize_youtube_url(range_.video_id)
            entry = {"url": url, "start": range_.start, "end": range_.end}
            step("%s, range %d of %d", url, index + 1, len(ranges))
            try:
                download = download_media(
                    payload(range_),
                    args.download,
                    quality=quality,
                    start=range_.start,
                    end=range_.end,
                    fresh=bool(args.fresh),
                    client=client,
                    output=range_.output,
                )
            except (RuntimeError, ValueError, OSError) as error:
                entries[index] = {**entry, "error": str(error)}
            else:
                entries[index] = {**entry, "download": download}
        return entries

    # Rows saving to one file run in row order, as they would alone, so later ones reuse it; different files download side by side.
    files: dict[Path | int, list[int]] = {}
    for index in range(len(ranges)):
        files.setdefault(target(index), []).append(index)
    done, crashed = collect_concurrently(files, run, max_workers=BATCH_WORKERS)
    if crashed:
        raise next(iter(crashed.values()))
    entries = {
        index: entry for group in done.values() for index, entry in group.items()
    }
    results = [entries[index] for index in range(len(ranges))]
    failed = sum("error" in entry for entry in results)
    if failed:
        raise SomeFailed(f"{failed} of {len(ranges)} ranges failed", results)
    return results


def _needs_lookup(args: argparse.Namespace) -> bool:
    """Comments alone do without, since their own request carries the title."""
    return bool(
        args.comments is None
        or args.transcript
        or args.summary is not None
        or args.vision
        or args.download
        or args.metadata
    )


def _video(
    video_id: str,
    args: argparse.Namespace,
    llm: LLMConfig | None,
    client: YtDlpClient,
    look_up: LookUp,
) -> dict[str, Any]:
    """Each part is saved in the video's folder, and the output gives its path with a few facts, so its size never depends on the content's.

    Parts share one lookup.
    """
    fresh = bool(args.fresh)
    start = parse_duration(args.start)
    end = parse_duration(args.end)
    quality = args.quality or DEFAULT_DOWNLOAD_QUALITY
    payload = cache(partial(look_up, video_id))
    shown_alone = not (
        args.transcript
        or args.summary is not None
        or args.comments is not None
        or args.vision
        or args.download
    )
    metadata = _metadata(payload()) if args.metadata or shown_alone else None
    transcript = None
    if args.transcript or args.summary is not None:
        # Looked up first, so the lookup's step line comes before the transcript's.
        video_payload = payload()
        step("getting the transcript")
        transcript = fetch_transcript(
            video_id,
            stt="always" if args.stt else "fallback",
            client=client,
            metadata=video_payload,
            fresh=fresh,
        )
    comments = (
        _comments(
            video_id,
            args.comments,
            limit=DEFAULT_COMMENT_LIMIT
            if args.comment_limit is None
            else args.comment_limit,
            client=client,
        )
        if args.comments is not None
        else None
    )
    summary = None
    if args.summary is not None and transcript is not None and llm is not None:
        from ..summary import summarize_transcript

        # The summary reads the transcript as fetched rather than a translation of it, and writes in the --translate language itself.
        language = args.summary or args.translate
        summary = _summary(
            summarize_transcript(transcript, llm, language=language, fresh=fresh),
            transcript.value,
            language,
            model=llm.model,
        )
    download: MediaDownload | FrameFolderDownload | list[FrameDownload] | None = None
    downloaded_video = None
    if args.download in ("video", "audio"):
        media = download_media(
            payload(),
            args.download,
            quality=quality,
            start=start,
            end=end,
            fresh=fresh,
            client=client,
            output=None if args.output is None else Path(args.output),
        )
        download = media
        # Vision downloads its source at VISION_SOURCE_HEIGHT, so a video download at least that tall, over the same range, serves it instead.
        if (
            args.download == "video"
            and DOWNLOAD_SIZES[quality][1] >= VISION_SOURCE_HEIGHT
        ):
            downloaded_video = Path(media["path"])
    elif args.at is not None:
        download = download_frames_at(
            payload(),
            [parse_duration(time) for time in args.at],
            quality=quality,
            fresh=fresh,
            client=client,
        )
    elif args.every not in (None, EVERY_CHANGE):
        download = download_frames_every(
            payload(),
            parse_duration(args.every),
            quality=quality,
            start=start,
            end=end,
            fresh=fresh,
            client=client,
        )
    elif args.download is not None:
        download = download_frames(
            payload(),
            args.download,
            quality=quality,
            start=start,
            end=end,
            fresh=fresh,
            client=client,
        )
    vision = None
    if args.vision:
        from ..vision import sample_vision

        vision = sample_vision(
            video_id,
            metadata=payload(),
            document=None if transcript is None else transcript.value,
            start=start,
            end=end,
            fresh=fresh,
            video_path=downloaded_video,
            **{
                parameter: getattr(args, option)
                for option, parameter in VISION_OPTIONS.items()
                if getattr(args, option) is not None
            },
        )
    # Rewriting waits for vision, which matches frames to timed caption lines that an article replaces with one block of paragraphs.
    # A summary alone shows no transcript, so its --translate language must not buy a translation nobody reads.
    if args.transcript and transcript is not None and llm is not None:
        from ..rewrite import rewrite_transcript

        transcript = rewrite_transcript(
            transcript,
            llm,
            language=args.translate,
            refine=bool(args.refine),
            article=not args.timestamps,
            fresh=fresh,
        )
    parts = {
        "transcript": None
        if transcript is None or not args.transcript
        else _transcript(transcript, timestamps=bool(args.timestamps)),
        "summary": summary,
        "vision": vision,
        "download": download,
        "comments": comments,
        "metadata": metadata,
    }
    return {name: part for name, part in parts.items() if part is not None}


def _metadata(payload: dict[str, Any]) -> dict[str, Any]:
    metadata = VideoMetadata.from_yt_dlp(payload)
    path = video_directory(metadata.video_id, metadata.title) / "metadata.json"
    save_json(path, asdict(metadata))
    return {
        "path": str(path),
        "title": metadata.title,
        "channel": metadata.channel,
        "duration_seconds": metadata.duration_seconds,
    }


def _transcript(
    transcript: Cached[TranscriptDocument], *, timestamps: bool
) -> dict[str, Any]:
    """The timed reading copy ends in `.timed.md`, so a transcript read both ways keeps both copies."""
    document = transcript.value
    layout: TranscriptLayout = (
        "timed"
        if timestamps and document.timed
        # Without --timestamps, a rewrite takes the article route.
        else "article"
        if document.rewrite is not None and not timestamps
        else "sentences"
    )
    suffix = ".timed.md" if layout == "timed" else ".md"
    return {
        **_reading_copy(
            transcript.path.with_name(transcript.path.stem + suffix),
            transcript_markdown(document, layout),
        ),
        "language": document.language,
        "source": document.source,
        "reused": transcript.reused,
        **_transcript_warnings(document),
    }


def _summary(
    summary: Cached[str],
    document: TranscriptDocument,
    language: str | None,
    *,
    model: str,
) -> dict[str, Any]:
    return {
        **_reading_copy(
            summary.path.with_suffix(".md"),
            summary_markdown(document.metadata, summary.value, model=model),
        ),
        "language": language or document.language,
        "reused": summary.reused,
        **_transcript_warnings(document),
    }


def _transcript_warnings(document: TranscriptDocument) -> dict[str, list[str]]:
    """The `warnings` field of a part made from the document, if any: a provider can stop partway through a recording and still answer successfully, which only the distance to the video's end shows."""
    duration = document.metadata.duration_seconds
    if document.source != "speech-to-text" or not document.timed or duration is None:
        return {}
    end = max(segment.end_seconds for segment in document.segments)
    if duration - end <= SILENT_END_SECONDS:
        return {}
    warning = f"Speech-to-text ends at {end:.0f} of {duration:.0f} seconds: the rest has no speech, or the provider stopped early, which --fresh tries again"
    return {"warnings": [warning]}


def _comments(
    video_id: str, query: str, *, limit: int, client: YtDlpClient
) -> dict[str, Any]:
    result = search_comments(video_id, query, limit=limit, client=client)
    path = video_directory(video_id, result["title"]) / "comments.json"
    save_json(path, result)
    return {
        "path": str(path),
        "matches": len(result["comments"]),
        "sampled": result["sampled"],
    }


def _reading_copy(path: Path, text: str) -> dict[str, Any]:
    save_text(path, text)
    return {"path": str(path), "characters": len(text)}


def channel(args: argparse.Namespace) -> dict[str, Any]:
    return fetch_channel_videos(
        args.channel_ref, options=ChannelOptions(last=args.last, days=args.days)
    )


def stt_check(args: argparse.Namespace) -> dict[str, Any]:
    cloud = check_cloud_stt() if args.cloud_test else cloud_stt_status()
    local = check_local_stt() if local_stt_installed() else {"installed": False}
    return {"cloud": cloud, "local": local}


def search(args: argparse.Namespace) -> list[VideoResult] | list[ChunkResult]:
    return search_videos(search_request(args))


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


def decide(args: argparse.Namespace) -> dict[str, Any]:
    """The answers saved as a list in the order given, each request's `input` with the SDK's `answers` and their `cost_usd`, or with the `error` it ended in, and the output that file's `path` with counts and the total cost. Some requests failing raises SomeFailed carrying that output; all of them failing raises their first error alone, as a bad key or a question the model cannot answer fails every request alike."""
    require_vision()
    decision = decision_config()
    if decision is None:
        raise ValueError(
            "decide needs DECISION_API_KEY; save one with `youtube setup --decisions`"
        )
    from typesafe_sdk import Asset, Content

    from .. import decisions

    if args.questions == "-":
        label = "questions"
        questions = decisions.parse_questions(sys.stdin.read(), "standard input")
    else:
        source = Path(args.questions)
        label = source.stem
        questions = decisions.parse_questions(
            source.read_text(encoding="utf-8"), str(source)
        )
    requests: list[Content] = []
    for ref in map(Path, args.inputs):
        if ref.suffix.lower() == ".json":
            requests += decisions.parse_requests(
                ref.read_text(encoding="utf-8"), str(ref)
            )
        else:
            requests += [[Asset(image.absolute())] for image in _images(ref)]
    step("sending %d requests to %s", len(requests), decision.model)
    rows = decisions.decide(decision, questions=questions, requests=requests)
    failures = [row for row in rows if isinstance(row, decisions.DecisionError)]
    if len(failures) == len(rows):
        raise (
            failures[0]
            if len(rows) == 1
            else decisions.DecisionError(
                f"all {len(rows)} requests failed, the first with: {failures[0]}"
            )
        )
    path = decisions_path(label)
    save_json(
        path,
        [
            {
                "input": decisions.request_json(request),
                **(
                    {
                        "answers": {
                            name: answer.model_dump(mode="json")
                            for name, answer in row.answers.items()
                        },
                        "cost_usd": row.cost_usd,
                    }
                    if isinstance(row, decisions.DecisionResult)
                    else {"error": str(row)}
                ),
            }
            for request, row in zip(requests, rows, strict=True)
        ],
    )
    answered = [row for row in rows if isinstance(row, decisions.DecisionResult)]
    costs = [row.cost_usd for row in answered if row.cost_usd is not None]
    output = {
        "path": str(path),
        "requests": len(rows),
        "failed": len(failures),
        "cost_usd": sum(costs) if len(costs) == len(answered) else None,
    }
    if failures:
        raise SomeFailed(
            f"{len(failures)} of {len(rows)} requests failed; the answers hold each one's error",
            output,
        )
    return output


def _images(ref: Path) -> list[Path]:
    """ref itself, or each of the folder's JPEG and PNG images in name order, which for downloaded frames is time order."""
    if ref.is_dir():
        found = sorted(
            path for path in ref.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not found:
            raise ValueError(f"{ref} holds no JPEG or PNG images")
        return found
    if not ref.is_file():
        raise ValueError(f"{ref} is neither a file nor a folder")
    return [ref]
