"""Collect a video's candidate frames on disk, each a keyframe or a sample that no look-alike neighbour outshines, leaving out near-blank frames, near-duplicates, and cross-fades, and select frames from them, either in a ranked order or spread over equal time slots."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..execution import step
from .pixels import (
    BlockStats,
    clarity,
    ink_share,
    is_cross_fade,
    pixel_change,
    small_gray,
    thumbnail,
)
from .sampling import window_frames

# Picking was tuned on candidates of this size.
CANDIDATE_WIDTH = 960
CANDIDATE_HEIGHT = 540
SLOT_SECONDS = 12
REPEAT_SIMILARITY = 0.95
MIN_CONTRAST = 3.0
DUPLICATE_LOOKBACK_SECONDS = 30
# A near-copy this close in time is the same page or view further along, and every candidate costs decision requests; lower lets a cross-fade, which carries the drawing of the frames either side, take their place.
CANDIDATE_DUPLICATE_SIMILARITY = 0.95


@dataclass(frozen=True, slots=True)
class VisualScores:
    """Raw image measurements, not confidence or semantic importance probabilities."""

    clarity: float
    neighbor_change: float
    similarity_to_previous: float


@dataclass(frozen=True, slots=True)
class DecodedFrame:
    timestamp_seconds: float
    image: np.ndarray = field(repr=False, compare=False)
    visual_scores: VisualScores

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_seconds": self.timestamp_seconds,
            "visual_scores": asdict(self.visual_scores),
        }


@dataclass(frozen=True, slots=True)
class StoredFrame:
    timestamp_seconds: float
    image_path: Path
    visual_scores: VisualScores

    def load(self) -> DecodedFrame:
        with Image.open(self.image_path) as image:
            rgb = np.array(image.convert("RGB"))
        return DecodedFrame(self.timestamp_seconds, rgb, self.visual_scores)


def collect_candidates(
    video_path: Path,
    ffmpeg_path: str,
    *,
    start: float,
    duration: float,
    frame_size: tuple[int, int],
    directory: Path,
    excluded_intervals: list[tuple[float, float]],
    distinct: bool,
) -> list[StoredFrame]:
    """Write candidate frames of video_path, which holds `duration` seconds of the video from `start`, to directory as JPEGs timed in the video, skipping excluded intervals.

    distinct takes samples through the video, each giving way to a neighbour that shows the same view with more drawn, which catches an animation, drawing, or page as it finishes and a moving shot where it is sharp, and skips near-blank frames and cross-fades and, of near-duplicates within DUPLICATE_LOOKBACK_SECONDS, keeps the one with more drawn; it decodes every frame to find them.
    Otherwise every keyframe is kept as it is, decoded alone.
    """
    step("reading the video's frames" if distinct else "reading the video's keyframes")
    directory.mkdir(parents=True, exist_ok=True)
    candidates: list[tuple[StoredFrame, np.ndarray]] = []
    recent: list[_Recent] = []
    for offsets, images in window_frames(
        video_path, ffmpeg_path, duration, frame_size, sampled=distinct
    ):
        previous = None
        for offset, image in zip(offsets, images, strict=True):
            timestamp = start + offset
            gray = small_gray(image)
            change = 0.0 if previous is None else pixel_change(previous, gray)
            previous = gray
            if (distinct and gray.std() < MIN_CONTRAST) or any(
                left <= timestamp < right for left, right in excluded_intervals
            ):
                continue
            recent = [
                entry
                for entry in recent
                if timestamp - entry.frame.timestamp_seconds
                <= DUPLICATE_LOOKBACK_SECONDS
            ]
            stats = BlockStats.from_gray(gray)
            ink = ink_share(gray)
            similarity, copy = max(
                ((stats.ssim(entry.stats), entry) for entry in recent),
                key=lambda pair: pair[0],
                default=(0.0, None),
            )
            if (
                distinct
                and copy is not None
                and similarity >= CANDIDATE_DUPLICATE_SIMILARITY
            ):
                if ink <= copy.ink:
                    continue
                # A near-copy with more drawn is the same view further along, so it takes the earlier one's place.
                copy.frame.image_path.unlink()
                candidates = [
                    entry for entry in candidates if entry[0] is not copy.frame
                ]
                recent.remove(copy)
            scores = VisualScores(
                clarity=clarity(gray),
                neighbor_change=change,
                similarity_to_previous=similarity,
            )
            stored = store_frame(directory, DecodedFrame(timestamp, image, scores))
            candidates.append((stored, thumbnail(gray)))
            recent.append(_Recent(stored, stats, ink))
    candidates.sort(key=lambda candidate: candidate[0].timestamp_seconds)
    cross_fades = (
        {
            index
            for index in range(1, len(candidates) - 1)
            if is_cross_fade(
                candidates[index][1],
                candidates[index - 1][1],
                candidates[index + 1][1],
            )
        }
        if distinct
        else set()
    )
    for index in cross_fades:
        candidates[index][0].image_path.unlink()
    return [
        frame for index, (frame, _) in enumerate(candidates) if index not in cross_fades
    ]


def store_frame(directory: Path, frame: DecodedFrame) -> StoredFrame:
    path = directory / f"frame-{round(frame.timestamp_seconds * 1000):09d}.jpg"
    save_frame(frame.image, path)
    return StoredFrame(frame.timestamp_seconds, path, frame.visual_scores)


def save_frame(image: np.ndarray, path: Path) -> None:
    Image.fromarray(image).save(path, "JPEG", quality=95)


def select_slot_frames(
    candidates: list[StoredFrame],
    *,
    start: float,
    duration: float,
    max_frames: int,
    min_gap_seconds: float,
) -> list[DecodedFrame]:
    """Split the `duration` seconds from `start` into equal slots of at least SLOT_SECONDS, never more than max_frames, and take the candidate nearest each slot's middle.

    A slot yields nothing when it has no candidates, when its pick falls within min_gap_seconds of the previous pick, or when its pick looks like any earlier pick, so static stretches and screens that return give fewer frames.
    """
    count = min(max_frames, math.ceil(duration / SLOT_SECONDS))
    width = duration / count
    picks: dict[int, StoredFrame] = {}
    for candidate in candidates:
        slot = min(count - 1, int((candidate.timestamp_seconds - start) / width))
        middle = start + (slot + 0.5) * width
        best = picks.get(slot)
        if best is None or abs(candidate.timestamp_seconds - middle) < abs(
            best.timestamp_seconds - middle
        ):
            picks[slot] = candidate
    selected: list[DecodedFrame] = []
    selected_stats: list[BlockStats] = []
    for slot in sorted(picks):
        pick = picks[slot]
        if (
            selected
            and pick.timestamp_seconds - selected[-1].timestamp_seconds
            < min_gap_seconds
        ):
            continue
        frame = pick.load()
        stats = BlockStats.from_gray(small_gray(frame.image))
        if any(stats.ssim(other) >= REPEAT_SIMILARITY for other in selected_stats):
            continue
        selected.append(frame)
        selected_stats.append(stats)
    return selected


def select_ranked_frames(
    candidates: list[StoredFrame],
    order: list[int],
    *,
    max_frames: int,
    min_gap_seconds: float,
    repeats: frozenset[tuple[int, int]],
) -> list[tuple[int, DecodedFrame]]:
    """Walk candidate indexes in order, skipping any within min_gap_seconds of a pick, looking like one, or paired with one in repeats, so a screen that returns minutes later is picked once.

    repeats holds candidate index pairs, lower first, that show the same item. A pair counts only once one of its frames is picked, so a frame skipped for sitting near another pick never takes its repeat down with it.
    """
    selected: list[tuple[int, DecodedFrame]] = []
    selected_stats: list[BlockStats] = []
    for index in order:
        candidate = candidates[index]
        if any(
            abs(candidate.timestamp_seconds - frame.timestamp_seconds) < min_gap_seconds
            or (min(index, picked), max(index, picked)) in repeats
            for picked, frame in selected
        ):
            continue
        frame = candidate.load()
        stats = BlockStats.from_gray(small_gray(frame.image))
        if any(stats.ssim(other) >= REPEAT_SIMILARITY for other in selected_stats):
            continue
        selected.append((index, frame))
        selected_stats.append(stats)
        if len(selected) == max_frames:
            break
    return selected


@dataclass(frozen=True, slots=True, eq=False)
class _Recent:
    """Compared by identity, since stats holds arrays."""

    frame: StoredFrame
    stats: BlockStats
    ink: float
