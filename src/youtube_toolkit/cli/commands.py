"""CLI command handlers: each translates parsed arguments into retrieval workflows and returns their JSON payload."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import asdict
from functools import cache, partial
from pathlib import Path
import sys
from typing import Any, Literal

from ..artifacts import Cached, decisions_path, save_json, save_text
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
)
from ..execution import collect_concurrently, step
from ..identity import parse_video_ids, video_url
from ..reading_copies import (
    TranscriptFormat,
    summary_page,
    transcript_copy_path,
    transcript_layout,
    transcript_page,
)
from ..schemas import TranscriptDocument, VideoMetadata, without_media_tracks
from ..search import (
    ChunkResult,
    VideoResult,
    search_videos,
)
from ..stt import (
    check_cloud_stt,
    check_local_stt,
    cloud_stt_status,
    local_stt_installed,
)
from ..transcript import fetch_transcript
from ..usage_utils import sum_reported
from ..video_files import VideoFiles, result_path
from ..youtube import (
    DEFAULT_COMMENT_LIMIT,
    MAX_CONCURRENT_METADATA_FETCHES,
    ChannelOptions,
    YtDlpClient,
    caption_languages,
    fetch_channel_videos,
    search_comments,
)
from .batch import download_batch
from .health import require_vision
from .options import VISION_OPTIONS, VideoTimes, check_video_options, search_request

type MetadataLookup = Callable[[str], dict[str, Any]]

# Music and end screens close many videos without speech, so a shorter silence is not worth a warning.
SILENT_END_SECONDS = 60


class SomeFailed(RuntimeError):
    """The entrypoint prints `results` even though the command exits with status 1."""

    def __init__(
        self, message: str, results: list[dict[str, Any]] | dict[str, Any]
    ) -> None:
        super().__init__(message)
        self.results = results


def video(args: argparse.Namespace) -> dict[str, Any] | list[dict[str, Any]]:
    """Return parts directly for one video, or one row per distinct video in input order.

    A CSV batch keeps every range, including repeats. Failed rows raise SomeFailed with the full list once all rows finish.
    """
    times = check_video_options(args)
    if args.batch is not None:
        results = download_batch(
            args.batch,
            args.download,
            quality=args.quality or DEFAULT_DOWNLOAD_QUALITY,
            fresh=bool(args.fresh),
            client=YtDlpClient(),
        )
        return _batch_results(results, "ranges")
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
    # Stream addresses cost the lookup YouTube's player challenge, so it asks for them only when a part is sure to use them; forced speech-to-text is sure only when fresh, since a saved transcript otherwise skips it.
    streams = bool(args.vision or args.download or (args.stt and args.fresh))

    def look_up(video_id: str) -> dict[str, Any]:
        metadata = client.metadata(video_id, streams=streams)
        if _needs_tracks(args):
            return metadata
        return without_media_tracks(metadata, keep_captions=True)

    build_parts = partial(_video, args=args, times=times, llm=llm, client=client)
    if len(video_ids) == 1:
        if _needs_lookup(args):
            step("looking up %s", video_ids[0])
        return build_parts(video_ids[0], look_up)

    payloads: dict[str, dict[str, Any]] = {}
    failures: dict[str, Exception] = {}
    # Lookups can overlap, but processing one video can occupy the whole network connection or CPU.
    if _needs_lookup(args):
        step("looking up %d videos", len(video_ids))
        payloads, failures = collect_concurrently(
            {video_id: video_id for video_id in video_ids},
            look_up,
            max_workers=MAX_CONCURRENT_METADATA_FETCHES,
        )
    results: list[dict[str, Any]] = []
    for number, video_id in enumerate(video_ids, start=1):
        url = video_url(video_id)
        step("%s, video %d of %d", url, number, len(video_ids))
        try:
            if video_id in failures:
                raise failures[video_id]
            # parse_video_ids deduplicates the IDs, so later videos never need this lookup.
            result = build_parts(video_id, payloads.pop)
        except (RuntimeError, ValueError, OSError) as error:
            results.append({"url": url, "error": str(error)})
        else:
            results.append({"url": url, **result})
    return _batch_results(results, "videos")


def _batch_results(results: list[dict[str, Any]], unit: str) -> list[dict[str, Any]]:
    failed = sum("error" in entry for entry in results)
    if failed:
        raise SomeFailed(f"{failed} of {len(results)} {unit} failed", results)
    return results


def _needs_lookup(args: argparse.Namespace) -> bool:
    """Comments alone do without, since their own request carries the title."""
    return args.comments is None or bool(args.metadata) or _needs_tracks(args)


def _needs_tracks(args: argparse.Namespace) -> bool:
    return bool(
        args.transcript or args.summary is not None or args.vision or args.download
    )


def _video(
    video_id: str,
    look_up: MetadataLookup,
    *,
    args: argparse.Namespace,
    times: VideoTimes,
    llm: LLMConfig | None,
    client: YtDlpClient,
) -> dict[str, Any]:
    """Each part is saved in the video's folder, and the output gives its path with a few facts, so its size never depends on the content's.

    Parts share one lookup. Comments can finish without it.

    Summary and vision use the original transcript before any rewrite replaces its timing.
    """
    fresh = bool(args.fresh)
    quality = args.quality or DEFAULT_DOWNLOAD_QUALITY
    payload = cache(partial(look_up, video_id))
    shown_alone = args.comments is None and not _needs_tracks(args)
    metadata = _metadata(payload()) if args.metadata or shown_alone else None
    transcript = None
    if args.transcript or args.summary is not None:
        # Looked up first, so the lookup's step line comes before the transcript's.
        video_payload = payload()
        step("getting the transcript")
        transcript = fetch_transcript(
            video_id,
            stt="always" if args.stt else "fallback",
            captions=args.captions,
            auto_captions=args.auto_captions is not False,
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

        # The summary model writes directly in the requested language.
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
            start=times.start,
            end=times.end,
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
    elif times.at is not None:
        download = download_frames_at(
            payload(),
            times.at,
            quality=quality,
            fresh=fresh,
            client=client,
        )
    elif times.interval is not None:
        download = download_frames_every(
            payload(),
            times.interval,
            quality=quality,
            start=times.start,
            end=times.end,
            fresh=fresh,
            client=client,
        )
    elif args.download is not None:
        download = download_frames(
            payload(),
            args.download,
            quality=quality,
            start=times.start,
            end=times.end,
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
            start=times.start,
            end=times.end,
            fresh=fresh,
            video_path=downloaded_video,
            **{
                parameter: getattr(args, option)
                for option, parameter in VISION_OPTIONS.items()
                if getattr(args, option) is not None
            },
        )
    # A summary alone uses --translate for its own language and needs no translated transcript.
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
        else _transcript(transcript, args.transcript, timestamps=bool(args.timestamps)),
        "summary": summary,
        "vision": vision,
        "download": download,
        "comments": comments,
        "metadata": metadata,
    }
    return {name: part for name, part in parts.items() if part is not None}


def _metadata(payload: dict[str, Any]) -> dict[str, Any]:
    metadata = VideoMetadata.from_yt_dlp(payload)
    path = VideoFiles.for_video(metadata.video_id, metadata.title).source("metadata")
    captions = caption_languages(payload)
    save_json(path, {**asdict(metadata), "captions": captions})
    return {
        "path": str(path),
        "title": metadata.title,
        "channel": metadata.channel,
        "duration_seconds": metadata.duration_seconds,
        "captions": captions,
    }


def _transcript(
    transcript: Cached[TranscriptDocument],
    file_format: TranscriptFormat | Literal["json"],
    *,
    timestamps: bool,
) -> dict[str, Any]:
    document = transcript.value
    if file_format == "json":
        saved = {"path": str(transcript.path)}
    else:
        layout = transcript_layout(document, timestamps=timestamps)
        saved = _reading_copy(
            transcript_copy_path(transcript.path, layout, file_format),
            transcript_page(document, layout, file_format),
        )
    return {
        **saved,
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
            result_path(summary.path, ".md"),
            summary_page(document.metadata, summary.value, model=model),
        ),
        "language": language or document.language,
        "reused": summary.reused,
        **_transcript_warnings(document),
    }


def _transcript_warnings(document: TranscriptDocument) -> dict[str, list[str]]:
    """A provider can return success after transcribing only part of a recording. A long silent tail is evidence of a possible cutoff."""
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
    path = VideoFiles.for_video(video_id, result["title"]).source("comments")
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


def decide(args: argparse.Namespace) -> dict[str, Any]:
    """Save answers or per-request errors in input order. Return the path, request and failure counts, and total reported cost.

    A partial failure raises SomeFailed with that report. If every request fails, raise the first error or a count with its message and save nothing.
    """
    require_vision()
    decision = decision_config()
    if decision is None:
        raise ValueError(
            "decide needs DECISION_API_KEY; save one with `youtube setup --decisions`"
        )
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
    requests = decisions.read_requests(map(Path, args.inputs))
    step("sending %d requests to %s", len(requests), decision.model)
    rows = decisions.decide(decision, questions=questions, requests=requests)
    failures = [row for row in rows if isinstance(row, decisions.DecisionError)]
    if len(failures) == len(rows):
        if len(rows) == 1:
            raise failures[0]
        raise decisions.DecisionError(
            f"all {len(rows)} requests failed, the first with: {failures[0]}"
        )
    path = decisions_path(label)
    save_json(
        path,
        [
            decisions.answer_record(request, row)
            for request, row in zip(requests, rows, strict=True)
        ],
    )
    costs = [row.cost_usd for row in rows if isinstance(row, decisions.DecisionResult)]
    output = {
        "path": str(path),
        "requests": len(rows),
        "failed": len(failures),
        "cost_usd": sum_reported(costs),
    }
    if failures:
        raise SomeFailed(
            f"{len(failures)} of {len(rows)} requests failed; the answers hold each one's error",
            output,
        )
    return output
