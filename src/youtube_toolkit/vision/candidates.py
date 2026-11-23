"""Collect a video's keyframes as disk-backed candidates and select frames from them, either in a ranked order or spread over equal time slots."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ..execution import step
from ..ffmpeg_utils import decode_keyframes

# Picking was tuned on candidates of this size.
CANDIDATE_WIDTH = 960
CANDIDATE_HEIGHT = 540
SLOT_SECONDS = 12
REPEAT_SIMILARITY = 0.95
MIN_CONTRAST = 3.0
THUMBNAIL_WIDTH = 160
THUMBNAIL_HEIGHT = 90
DETECTOR_WIDTH = 320
DETECTOR_HEIGHT = 180
DECODE_WINDOW_SECONDS = 60
# FFmpeg decodes keyframes alone on one core whatever its thread count, so windows decode side by side. At most this many windows are held in memory.
DECODE_WORKERS = 4
DUPLICATE_LOOKBACK_SECONDS = 10
# Stricter than REPEAT_SIMILARITY because a candidate dropped here never reaches selection, which drops the remaining duplicates itself.
CANDIDATE_DUPLICATE_SIMILARITY = 0.98
# A candidate that a mix of the candidates on either side fits with under this share of the nearer one's pixel error is a cross-fade or fade.
CROSS_FADE_FIT_RATIO = 0.4
# Outside this mix range the frame is mostly one neighbour, which the fit ratio already compares against.
CROSS_FADE_MIX_RANGE = (0.2, 0.8)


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
            pixels = np.array(image.convert("RGB"))
        return DecodedFrame(self.timestamp_seconds, pixels, self.visual_scores)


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
    """Write the keyframes of video_path, which holds `duration` seconds of the video from `start`, to directory as JPEGs timed in the video, skipping excluded intervals.

    distinct also skips near-blank frames, near-duplicates of recent candidates, and cross-fades; otherwise every keyframe is kept.
    YouTube encodes place a keyframe every few seconds, so keyframes alone give an even grid without decoding the frames between them.
    """
    step("reading the video's keyframes")
    directory.mkdir(parents=True, exist_ok=True)
    candidates: list[tuple[StoredFrame, np.ndarray]] = []
    recent: list[tuple[float, _PixelStats]] = []
    for offsets, images in _keyframe_windows(
        video_path, ffmpeg_path, duration, frame_size
    ):
        previous = None
        for offset, image in zip(offsets, images, strict=True):
            timestamp = start + offset
            gray = _gray(image)
            change = (
                0.0
                if previous is None
                else float(cv2.absdiff(previous, gray).mean() / 255)
            )
            previous = gray
            if (distinct and gray.std() < MIN_CONTRAST) or any(
                left <= timestamp < right for left, right in excluded_intervals
            ):
                continue
            recent = [
                (time, stats)
                for time, stats in recent
                if timestamp - time <= DUPLICATE_LOOKBACK_SECONDS
            ]
            stats = _PixelStats.from_gray(gray)
            similarity = max((stats.ssim(other) for _, other in recent), default=0.0)
            if distinct and similarity >= CANDIDATE_DUPLICATE_SIMILARITY:
                continue
            scores = VisualScores(
                clarity=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                neighbor_change=change,
                similarity_to_previous=similarity,
            )
            stored = store_frame(directory, DecodedFrame(timestamp, image, scores))
            candidates.append((stored, _thumbnail(gray)))
            recent.append((timestamp, stats))
    candidates.sort(key=lambda candidate: candidate[0].timestamp_seconds)
    cross_fades = (
        {
            index
            for index in range(1, len(candidates) - 1)
            if _is_cross_fade(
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
    selected_stats: list[_PixelStats] = []
    for slot in sorted(picks):
        pick = picks[slot]
        if (
            selected
            and pick.timestamp_seconds - selected[-1].timestamp_seconds
            < min_gap_seconds
        ):
            continue
        frame = pick.load()
        stats = _PixelStats.from_gray(_gray(frame.image))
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
    selected_stats: list[_PixelStats] = []
    for index in order:
        candidate = candidates[index]
        if any(
            abs(candidate.timestamp_seconds - frame.timestamp_seconds) < min_gap_seconds
            or (min(index, picked), max(index, picked)) in repeats
            for picked, frame in selected
        ):
            continue
        frame = candidate.load()
        stats = _PixelStats.from_gray(_gray(frame.image))
        if any(stats.ssim(other) >= REPEAT_SIMILARITY for other in selected_stats):
            continue
        selected.append((index, frame))
        selected_stats.append(stats)
        if len(selected) == max_frames:
            break
    return selected


def _keyframe_windows(
    video_path: Path, ffmpeg_path: str, duration: float, frame_size: tuple[int, int]
) -> Iterator[tuple[list[float], np.ndarray]]:
    """Each DECODE_WINDOW_SECONDS window's keyframes, in time order."""
    width, height = frame_size
    with ThreadPoolExecutor(DECODE_WORKERS) as executor:
        pending: deque[Future[tuple[list[float], np.ndarray]]] = deque()
        for start in range(0, math.ceil(duration), DECODE_WINDOW_SECONDS):
            stop = min(duration, start + DECODE_WINDOW_SECONDS)
            pending.append(
                executor.submit(
                    decode_keyframes,
                    video_path,
                    start,
                    stop,
                    ffmpeg_path,
                    width=width,
                    height=height,
                )
            )
            if len(pending) == DECODE_WORKERS:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(
        cv2.resize(image, (DETECTOR_WIDTH, DETECTOR_HEIGHT)), cv2.COLOR_RGB2GRAY
    )


def _thumbnail(gray: np.ndarray) -> np.ndarray:
    return cv2.resize(
        gray, (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT), interpolation=cv2.INTER_AREA
    )


@dataclass(frozen=True, slots=True)
class _PixelStats:
    """Prepare block moments and centered pixels once for repeated duplicate comparisons."""

    mean: np.ndarray
    variance: np.ndarray
    centered_blocks: np.ndarray

    @classmethod
    def from_gray(cls, gray: np.ndarray) -> _PixelStats:
        image = _thumbnail(gray)
        usable_height = THUMBNAIL_HEIGHT - THUMBNAIL_HEIGHT % 8
        usable_width = THUMBNAIL_WIDTH - THUMBNAIL_WIDTH % 8
        blocks = (
            image[:usable_height, :usable_width]
            .reshape(usable_height // 8, 8, usable_width // 8, 8)
            .transpose(0, 2, 1, 3)
            .reshape(-1, 64)
        )
        mean = blocks.mean(axis=1)
        return cls(
            mean=mean,
            variance=blocks.var(axis=1),
            centered_blocks=blocks - mean[:, None],
        )

    def ssim(self, other: _PixelStats) -> float:
        """Approximate FFmpeg SSIM over non-overlapping eight-pixel blocks from prepared moments."""
        covariance = (self.centered_blocks * other.centered_blocks).mean(axis=1)
        luminance_constant = (0.01 * 255) ** 2
        structure_constant = (0.03 * 255) ** 2
        similarity = (
            (2 * self.mean * other.mean + luminance_constant)
            * (2 * covariance + structure_constant)
            / (
                (self.mean**2 + other.mean**2 + luminance_constant)
                * (self.variance + other.variance + structure_constant)
            )
        )
        return float(similarity.mean())


def _is_cross_fade(frame: np.ndarray, before: np.ndarray, after: np.ndarray) -> bool:
    """Fit the frame's thumbnail as mix * before + (1 - mix) * after by least squares and compare the fit's error with the nearer neighbour's."""
    frame, before, after = (
        thumbnail.astype(np.float32).ravel() for thumbnail in (frame, before, after)
    )
    difference = before - after
    spread = float(difference @ difference)
    if spread == 0:
        return False
    mix = float((frame - after) @ difference) / spread
    if not CROSS_FADE_MIX_RANGE[0] < mix < CROSS_FADE_MIX_RANGE[1]:
        return False
    residual = frame - (mix * before + (1 - mix) * after)
    nearest = min(
        float(np.square(frame - before).mean()),
        float(np.square(frame - after).mean()),
    )
    return float(np.square(residual).mean()) < CROSS_FADE_FIT_RATIO**2 * nearest
