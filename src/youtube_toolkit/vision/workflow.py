"""Select or reuse frames, then render the requested collage layout.

One JSON file describes each set of picks, and its frames and collage pages open with the same name, which adds only the options that differ from the defaults, such as `screenshots_max30` or `screenshots_3x3_360p_plain_page01`.
A page without times is `plain`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
import math
from pathlib import Path
import re
import shutil
from typing import Any

from ..artifacts import save_data, saved_data, temporary_directory
from ..config import (
    API_EMBEDDING_CUTOFFS,
    DEFAULT_VISION_COLUMNS,
    DEFAULT_VISION_MAX_FRAMES,
    DEFAULT_VISION_MIN_GAP_SECONDS,
    DEFAULT_VISION_RESOLUTION,
    DEFAULT_VISION_ROWS,
    MAX_VISION_COLUMNS,
    MAX_VISION_FRAMES,
    MAX_VISION_ROWS,
    VISION_RESOLUTIONS,
    VISION_SOURCE_HEIGHT,
    DecisionConfig,
    EmbeddingCutoffs,
    VisionEmbeddingRoute,
    VisionResolution,
    local_embedding_cutoffs,
    vision_ranker,
)
from ..embeddings import (
    EmbeddingResult,
    EmbeddingUsage,
    GeminiEmbeddingClient,
    LocalImageEmbeddingClient,
)
from ..execution import step
from ..ffmpeg_utils import decode_frame
from ..identity import VideoRef, require_matching_video_id, require_video_id
from ..schemas import TranscriptDocument, VideoChapter, VideoMetadata, VideoRange
from ..transcript import fetch_transcript
from ..video_files import ScreenshotFiles, VideoFiles, range_labels
from ..youtube import (
    YTDLP_DOWNLOAD_TIMEOUT_SECONDS,
    YtDlpClient,
    extract_sponsorblock_intervals,
)
from .candidates import (
    CANDIDATE_HEIGHT,
    CANDIDATE_WIDTH,
    Pick,
    StoredFrame,
    VisualScores,
    collect_candidates,
    select_slot_frames,
    store_frame,
)
from .collages import page_count, render_collages
from .reranking import rerank_frames
from .text import TextTarget, prepare_targets

DEFAULT_LAYOUT = (
    f"{DEFAULT_VISION_ROWS}x{DEFAULT_VISION_COLUMNS}_{DEFAULT_VISION_RESOLUTION}"
)
MAX_VIDEO_DURATION_SECONDS = 2 * 60 * 60
MAX_VIDEO_BYTES = 500 * 1024 * 1024
# Match whole sponsorship or advertising terms in chapter titles. `Our ad break` → `ad break`.
SPONSOR_TITLE = re.compile(r"\b(?:sponsor(?:ed|ship)?|advertisement|ad break)\b", re.I)


@dataclass(frozen=True, slots=True)
class _EmbeddedTargets:
    """Texts are embedded before the video downloads, so a bad key, quota, or model fails before the slow work."""

    embedder: GeminiEmbeddingClient | LocalImageEmbeddingClient
    cutoffs: EmbeddingCutoffs
    warning: str | None
    targets: list[TextTarget]
    vectors: EmbeddingResult


def sample_vision(
    video_ref: VideoRef,
    *,
    max_frames: int = DEFAULT_VISION_MAX_FRAMES,
    rows: int = DEFAULT_VISION_ROWS,
    columns: int = DEFAULT_VISION_COLUMNS,
    resolution: VisionResolution = DEFAULT_VISION_RESOLUTION,
    timestamp_annotation: bool = True,
    start: float | None = None,
    end: float | None = None,
    min_similarity: float | None = None,
    min_gap_seconds: float | None = None,
    local_models_only: bool = False,
    keep_work_files: bool = False,
    metadata: dict[str, Any] | None = None,
    document: TranscriptDocument | None = None,
    fresh: bool = False,
    video_path: Path | None = None,
) -> dict[str, Any]:
    """Rank frames by decision model, Gemini embeddings, local embeddings or time slots, in that order of availability.

    `start` and `end` are seconds in the original video. The end is clamped to the duration.
    A supplied `video_path` must cover that range at the requested resolution or better. It stays in place.
    `local_models_only` disables remote ranking and speech-to-text fallback. A supplied transcript can still provide timing.
    Without timed speech the decision model can rank pictures alone, while embedding routes fall back to time slots.
    The transcript is fetched only when a model will rank and no document is given.

    `max_frames` caps picks, not candidates. `min_similarity` overrides the embedding model's cutoff.
    The default minimum gap is DEFAULT_VISION_MIN_GAP_SECONDS, except none with the decision model, whose items already keep one frame of each thing shown, so a gap there would only drop ideas shown seconds apart.

    Picking options and range name a set of picks, and a matching set of sufficient resolution can be laid out again without downloading or ranking. The supplied transcript plays no part in the match.
    New picks replace the set of that name with every layout of it, once they are ready. They are made when `fresh` or `keep_work_files` asks, or when the ranking model, toolkit version or a higher resolution calls for them.
    The result names the picks' JSON and the pages, with the frame count, route, warnings and reuse status.
    """
    if not 1 <= max_frames <= MAX_VISION_FRAMES:
        raise ValueError(f"max_frames must be between 1 and {MAX_VISION_FRAMES}")
    if not 1 <= rows <= MAX_VISION_ROWS:
        raise ValueError(f"rows must be between 1 and {MAX_VISION_ROWS}")
    if not 1 <= columns <= MAX_VISION_COLUMNS:
        raise ValueError(f"columns must be between 1 and {MAX_VISION_COLUMNS}")
    width, height = VISION_RESOLUTIONS[resolution]
    if min_similarity is not None and (
        not math.isfinite(min_similarity) or not -1 <= min_similarity <= 1
    ):
        raise ValueError("min_similarity must be finite and between -1 and 1")
    if min_gap_seconds is not None and (
        not math.isfinite(min_gap_seconds) or min_gap_seconds < 0
    ):
        raise ValueError("min_gap_seconds must be finite and non-negative")
    video_id = require_video_id(video_ref)
    client = YtDlpClient()
    if metadata is None:
        metadata = client.metadata(video_ref)
    require_matching_video_id(metadata, video_id)
    ranker = vision_ranker(local_models_only=local_models_only)
    decision = ranker if isinstance(ranker, DecisionConfig) else None
    default_gap = 0.0 if decision else DEFAULT_VISION_MIN_GAP_SECONDS
    if min_gap_seconds is None:
        min_gap_seconds = default_gap
    video = VideoMetadata.from_yt_dlp(metadata)
    span = VideoRange.resolve(video, start, end)
    pick_options = {
        "max_frames": max_frames,
        "min_similarity": min_similarity,
        "min_gap_seconds": min_gap_seconds,
        "local_models_only": local_models_only,
        "start": start,
        "end": end,
        "ranking_model": ranker.model if ranker else None,
        "toolkit_version": version("youtube-toolkit"),
    }
    files = VideoFiles.for_video(video_id, video.title)
    screenshots = ScreenshotFiles(
        files.source(
            "screenshots",
            *range_labels(span),
            *_changed_options(
                max_frames=max_frames,
                min_gap_seconds=None
                if min_gap_seconds == default_gap
                else min_gap_seconds,
                min_similarity=min_similarity,
                local_models_only=local_models_only,
            ),
        )
    )
    layout = f"{rows}x{columns}_{resolution}{'' if timestamp_annotation else '_plain'}"

    def collage_pages(frame_count: int) -> list[Path]:
        return screenshots.layout_pages(
            page_count(frame_count, rows=rows, columns=columns),
            None if layout == DEFAULT_LAYOUT else layout,
        )

    saved = None
    if not fresh and not keep_work_files:
        saved = saved_data(screenshots.picks, pick_options)
    if saved is not None and saved["frame_height"] >= height:
        try:
            # Picking afresh replaces every layout, so pages already drawn for this one show these picks.
            pages = collage_pages(len(saved["frames"]))
            if not all(page.is_file() for page in pages):
                frames = [
                    StoredFrame(
                        frame["timestamp_seconds"],
                        Path(frame["image_path"]),
                        VisualScores(**frame["visual_scores"]),
                    )
                    for frame in saved["frames"]
                ]
                render_collages(
                    frames,
                    pages,
                    rows=rows,
                    columns=columns,
                    frame_size=(width, height),
                    timestamp_annotation=timestamp_annotation,
                )
        except OSError as error:
            raise _filesystem_error(files, error) from error
        return _output(screenshots.picks, saved, pages, reused=True)
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise RuntimeError("ffmpeg is required for video vision extraction")
    if span.duration > MAX_VIDEO_DURATION_SECONDS:
        raise ValueError(
            f"Vision covers at most {MAX_VIDEO_DURATION_SECONDS // 3600} hours of video; narrow it with --start and --end"
        )
    excluded_intervals = _excluded_intervals(
        metadata, video.chapters, span.video_duration
    )
    transcript_warning = None
    embedding_warning = None
    targets: list[TextTarget] = []
    if ranker is not None:
        fallback = (
            "the decision model judges frames without speech"
            if decision
            else "using visual sampling"
        )
        if document is None:
            try:
                document = fetch_transcript(
                    video_ref,
                    stt="never" if local_models_only else "fallback",
                    client=client,
                    metadata=metadata,
                    fresh=fresh,
                ).value
            # Speech-to-text reports a recording without speech as ValueError, which leaves no speech context, as missing captions do.
            except (RuntimeError, ValueError) as error:
                transcript_warning = f"No timed transcript; {fallback}: {error}"
        if document is not None:
            # Speech density is judged over the whole video, so the range applies after targets are prepared.
            targets = [
                target
                for target in prepare_targets(
                    document, excluded_intervals, paragraphs_only=decision is not None
                )
                if target.end_seconds > span.start and target.start_seconds < span.end
            ]
            if not targets:
                transcript_warning = (
                    f"Too little timed speech to rank against; {fallback}."
                    if document.timed
                    else f"Speech-to-text gave no timestamps; {fallback}."
                )
    elif not local_models_only:
        embedding_warning = "Set DECISION_API_KEY or EMBEDDING_API_KEY, or install youtube-toolkit[embeddings], for relevance ranking; using local frame selection."
    embedding = None
    if isinstance(ranker, VisionEmbeddingRoute) and targets:
        embedding = _embed_targets(ranker.gemini_key, targets)
        embedding_warning = embedding.warning
    cutoffs = API_EMBEDDING_CUTOFFS if embedding is None else embedding.cutoffs
    match_floor = cutoffs.vision_match if min_similarity is None else min_similarity
    decision_requests = None
    embedding_usage = None
    try:
        with temporary_directory("vision-") as scratch:
            work_dir = scratch
            if keep_work_files:
                work_dir = files.work
                shutil.rmtree(work_dir, ignore_errors=True)
                work_dir.mkdir(parents=True)
            if video_path is None:
                video_path = work_dir / f"{video_id}.mp4"
                client.download_silent_video(
                    metadata,
                    video_path,
                    height=VISION_SOURCE_HEIGHT,
                    section=span.section,
                    max_bytes=MAX_VIDEO_BYTES,
                    timeout_seconds=YTDLP_DOWNLOAD_TIMEOUT_SECONDS,
                )
            candidates = collect_candidates(
                video_path,
                ffmpeg_path,
                start=span.start,
                duration=span.duration,
                frame_size=(CANDIDATE_WIDTH, CANDIDATE_HEIGHT),
                directory=work_dir,
                excluded_intervals=excluded_intervals,
                distinct=True,
            )
            step("picking from %d candidate frames", len(candidates))
            if decision:
                from .decisions import rank_by_decisions

                picks, decision_requests = rank_by_decisions(
                    candidates,
                    document if targets else None,
                    decision,
                    duration=span.duration,
                    max_frames=max_frames,
                    min_gap_seconds=min_gap_seconds,
                )
            elif embedding:
                picks, embedding_usage = _rank_by_embeddings(
                    embedding,
                    candidates,
                    max_frames=max_frames,
                    min_similarity=match_floor,
                    min_gap_seconds=min_gap_seconds,
                )
            else:
                picks = [
                    (frame, None)
                    for frame in select_slot_frames(
                        candidates,
                        start=span.start,
                        duration=span.duration,
                        max_frames=max_frames,
                        min_gap_seconds=min_gap_seconds,
                    )
                ]
            picks.sort(key=lambda pick: pick[0].timestamp_seconds)
            # Candidates stay at the size picking was tuned on, so only the picks are decoded again above it.
            if height > CANDIDATE_HEIGHT:
                for index, (frame, relevance) in enumerate(picks):
                    image = decode_frame(
                        video_path,
                        frame.timestamp_seconds - span.start,
                        ffmpeg_path,
                        width=width,
                        height=height,
                    )
                    picks[index] = replace(frame, image=image), relevance
            # The picks' JSON goes first and comes back last, so a run cut short leaves nothing that a later run would reuse.
            screenshots.remove()
            files.frames.mkdir(parents=True, exist_ok=True)
            stored = [
                store_frame(screenshots.frame(frame.timestamp_seconds), frame)
                for frame, _ in picks
            ]
            pages = collage_pages(len(picks))
            render_collages(
                [frame for frame, _ in picks],
                pages,
                rows=rows,
                columns=columns,
                frame_size=(width, height),
                timestamp_annotation=timestamp_annotation,
            )
        result = {
            "video_id": video_id,
            "duration_seconds": span.video_duration,
            "heatmap_available": bool(metadata.get("heatmap")),
            "selection_mode": "decision"
            if decision
            else "semantic"
            if embedding
            else "visual",
            "transcript_warning": transcript_warning,
            "embedding_warning": embedding_warning,
            "embedding_model": None if embedding is None else embedding.embedder.model,
            "embedding_usage": None
            if embedding_usage is None
            else asdict(embedding_usage),
            "decision_model": decision.model if decision else None,
            "decision_warning": None
            if decision_requests is None
            else decision_requests.warning,
            "decision_usage": None
            if decision_requests is None
            else asdict(decision_requests.usage),
            "candidate_count": len(candidates),
            "min_similarity": None if decision else match_floor,
            "min_gap_seconds": min_gap_seconds,
            "frame_count": len(picks),
            "frame_height": max(height, CANDIDATE_HEIGHT),
            "timestamps_seconds": [frame.timestamp_seconds for frame, _ in picks],
            "frames": [
                {
                    **frame.to_dict(),
                    "image_path": str(stored_frame.image_path),
                    "relevance": relevance,
                }
                for (frame, relevance), stored_frame in zip(picks, stored, strict=True)
            ],
        }
        save_data(screenshots.picks, pick_options, result)
    except OSError as error:
        raise _filesystem_error(files, error) from error
    return _output(screenshots.picks, result, pages, reused=False)


def _changed_options(
    *,
    max_frames: int,
    min_gap_seconds: float | None,
    min_similarity: float | None,
    local_models_only: bool,
) -> list[str]:
    """What a set's name says about how it was picked, leaving out every default."""
    labels = []
    if max_frames != DEFAULT_VISION_MAX_FRAMES:
        labels.append(f"max{max_frames}")
    if min_gap_seconds is not None:
        labels.append(f"gap{min_gap_seconds:g}s")
    if min_similarity is not None:
        labels.append(f"similarity{min_similarity:g}")
    if local_models_only:
        labels.append("local")
    return labels


def _filesystem_error(files: VideoFiles, error: OSError) -> RuntimeError:
    return RuntimeError(
        f"Vision artifact filesystem error under {files.folder}: {error}"
    )


def _output(
    picks_path: Path,
    result: dict[str, Any],
    pages: list[Path],
    *,
    reused: bool,
) -> dict[str, Any]:
    warnings = [
        result[name]
        for name in ("transcript_warning", "embedding_warning", "decision_warning")
        if result[name]
    ]
    return {
        "path": str(picks_path),
        "collages": [str(page) for page in pages],
        "frames": result["frame_count"],
        "selection_mode": result["selection_mode"],
        "warnings": warnings,
        "reused": reused,
    }


def _embed_targets(
    gemini_key: str | None, targets: list[TextTarget]
) -> _EmbeddedTargets:
    if gemini_key:
        embedder = GeminiEmbeddingClient(gemini_key)
        cutoffs, warning = API_EMBEDDING_CUTOFFS, None
    else:
        embedder = LocalImageEmbeddingClient()
        cutoffs, warning = local_embedding_cutoffs(embedder.model)
    step("embedding %d passages of speech", len(targets))
    vectors = embedder.embed([], [target.text for target in targets])
    return _EmbeddedTargets(embedder, cutoffs, warning, targets, vectors)


def _rank_by_embeddings(
    embedding: _EmbeddedTargets,
    candidates: list[StoredFrame],
    *,
    max_frames: int,
    min_similarity: float,
    min_gap_seconds: float,
) -> tuple[list[Pick], EmbeddingUsage]:
    if not candidates:
        return [], embedding.vectors.usage
    step("embedding %d frames", len(candidates))
    frame_vectors = embedding.embedder.embed(
        [frame.image_path for frame in candidates], []
    )
    rankings = rerank_frames(
        frame_vectors.images,
        embedding.vectors.texts,
        embedding.targets,
        [frame.timestamp_seconds for frame in candidates],
        max_frames=max_frames,
        min_similarity=min_similarity,
        min_gap_seconds=min_gap_seconds,
        duplicate_cosine=embedding.cutoffs.vision_duplicate,
    )
    picks: list[Pick] = [
        (
            candidates[ranking.index].load(),
            {
                "selection_rank": rank,
                "rrf_score": ranking.score,
                "matches": [asdict(match) for match in ranking.matches],
            },
        )
        for rank, ranking in enumerate(rankings, start=1)
    ]
    return picks, embedding.vectors.usage + frame_vectors.usage


def _excluded_intervals(
    metadata: dict[str, Any], chapters: list[VideoChapter], duration: float
) -> list[tuple[float, float]]:
    intervals = extract_sponsorblock_intervals(metadata)
    chapters = sorted(
        (chapter for chapter in chapters if 0 <= chapter.start_seconds < duration),
        key=lambda chapter: chapter.start_seconds,
    )
    for index, chapter in enumerate(chapters):
        if not SPONSOR_TITLE.search(chapter.title):
            continue
        stop = (
            chapters[index + 1].start_seconds if index + 1 < len(chapters) else duration
        )
        if chapter.end_seconds is not None and math.isfinite(chapter.end_seconds):
            stop = min(stop, chapter.end_seconds)
        if stop > chapter.start_seconds:
            intervals.append((chapter.start_seconds, stop))
    return intervals
