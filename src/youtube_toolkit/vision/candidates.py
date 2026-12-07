"""Collect a video's candidate frames on disk, each a keyframe or the point where the stretch after one settles, and select frames from them, either in a ranked order or spread over equal time slots."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from itertools import accumulate, pairwise
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ..execution import step
from ..ffmpeg_utils import decode_keyframes, sample_frames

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
SAMPLE_SECONDS = 0.25
# Cuts, fades, and pop-in animations move a sample's pixels from the last one's by more than this share of the grey range on average; drawing strokes, sparkles, and subtitle swaps by less.
STILL_CHANGE = 0.02
# Higher lets a longer still stretch beat a more finished one; lower lets the half-drawn start of the next step, a little busier, beat the finished idea before it.
INK_TOLERANCE = 0.03
INK_EDGE_THRESHOLDS = (80, 160)
# A later frame builds on an earlier one only when it keeps at least this share of the earlier one's edges, an edge counting as kept when the later frame has one within two pixels; without it, a sparse frame would join any much busier one after it, whose growth would excuse any loss.
BUILD_KEPT = 0.9
# Its ink must also grow by at least this many times the share it loses. Lower joins frames that replace part of a drawing, such as a label giving way to the next step, so the replaced idea loses its own pick; higher leaves half-drawn stages that also lose a stroke or a subtitle competing with their finished frame.
BUILD_GROWTH_PER_LOSS = 3.0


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
    """Write a frame for each keyframe of video_path, which holds `duration` seconds of the video from `start`, to directory as JPEGs timed in the video, skipping excluded intervals.

    YouTube encodes place a keyframe at most cuts and otherwise every few seconds, so the stretch from one keyframe to the next is one shot or part of one.
    distinct takes the frame where that stretch settles rather than the keyframe that opens it, which catches an animation, drawing, or page as it finishes instead of as it starts, and skips near-blank frames and cross-fades and, of near-duplicates within DUPLICATE_LOOKBACK_SECONDS, keeps the one with more drawn; it decodes every frame to find them.
    Otherwise every keyframe is kept as it is, decoded alone.
    """
    step("reading the video's frames" if distinct else "reading the video's keyframes")
    directory.mkdir(parents=True, exist_ok=True)
    candidates: list[tuple[StoredFrame, np.ndarray]] = []
    recent: list[_Recent] = []
    width, height = frame_size
    windows = (
        _settled_windows(video_path, ffmpeg_path, duration, frame_size)
        if distinct
        else _in_order(
            duration,
            lambda first, last: decode_keyframes(
                video_path, first, last, ffmpeg_path, width=width, height=height
            ),
        )
    )
    for offsets, images in windows:
        previous = None
        for offset, image in zip(offsets, images, strict=True):
            timestamp = start + offset
            gray = _gray(image)
            change = 0.0 if previous is None else _change(previous, gray)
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
            stats = _PixelStats.from_gray(gray)
            ink = _ink(gray)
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
                # A settled near-copy with more drawn is the same view further along, so it takes the earlier one's place.
                copy.frame.image_path.unlink()
                candidates = [
                    entry for entry in candidates if entry[0] is not copy.frame
                ]
                recent.remove(copy)
            scores = VisualScores(
                clarity=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                neighbor_change=change,
                similarity_to_previous=similarity,
            )
            stored = store_frame(directory, DecodedFrame(timestamp, image, scores))
            candidates.append((stored, _thumbnail(gray)))
            recent.append(_Recent(stored, stats, ink))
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


def drawing(frame: StoredFrame) -> np.ndarray:
    """The frame's edges, for builds_on; their mean is its ink, the share of it that is drawn."""
    return _edges(_gray(frame.load().image))


def builds_on(earlier: np.ndarray, later: np.ndarray) -> bool:
    """Whether the drawing later shows the drawing earlier further along, as a build that keeps what was drawn and adds to it does."""
    if not earlier.any():
        return False
    near = cv2.dilate(later.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    lost = 1 - (earlier & near).sum() / earlier.sum()
    growth = later.mean() / earlier.mean() - 1
    return bool(lost <= 1 - BUILD_KEPT and growth >= BUILD_GROWTH_PER_LOSS * lost)


def _settled_windows(
    video_path: Path, ffmpeg_path: str, duration: float, frame_size: tuple[int, int]
) -> Iterator[tuple[list[float], np.ndarray]]:
    """Each window's settled frames at frame_size, in time order: small samples find where every keyframe's stretch settles, and a second decode takes those samples at full size."""
    counts: list[int] = []
    keys: list[bool] = []
    ink: list[float] = []
    still: list[bool] = []
    previous = None
    for _, window_keys, images in _in_order(
        duration,
        lambda first, last: sample_frames(
            video_path,
            first,
            last,
            ffmpeg_path,
            interval=SAMPLE_SECONDS,
            width=DETECTOR_WIDTH,
            height=DETECTOR_HEIGHT,
        ),
    ):
        counts.append(len(window_keys))
        keys += window_keys
        for image in images:
            gray = _gray(image)
            ink.append(_ink(gray))
            still.append(
                previous is not None and _change(previous, gray) <= STILL_CHANGE
            )
            previous = gray
    # A range can open between keyframes, so its first sample opens a stretch too.
    openings = [
        0,
        *(index for index, key in enumerate(keys) if key and index),
        len(keys),
    ]
    settled = [
        first + _settle(ink[first:last], still[first:last])
        for first, last in pairwise(openings)
        if first < last
    ]
    bounds = list(accumulate(counts, initial=0))
    keeps = [
        [index - low for index in settled if low <= index < high]
        for low, high in pairwise(bounds)
    ]
    width, height = frame_size

    def fetch(first: float, last: float) -> tuple[list[float], np.ndarray]:
        keep = keeps[int(first) // DECODE_WINDOW_SECONDS]
        if not keep:
            return [], np.empty((0, height, width, 3), dtype=np.uint8)
        times, _, images = sample_frames(
            video_path,
            first,
            last,
            ffmpeg_path,
            interval=SAMPLE_SECONDS,
            width=width,
            height=height,
            keep=keep,
        )
        return times, images

    yield from _in_order(duration, fetch)


def _settle(ink: list[float], still: list[bool]) -> int:
    """The position of the sample that ends the stretch's longest run of still samples within INK_TOLERANCE of the most ink a still sample shows, the later run on a tie, or the first sample when none is still.

    still[n] says whether sample n barely differs from the one before it.
    """
    # The change into the first sample crosses a cut, so the change out of it decides instead, which keeps a keyframe caught mid-wipe out.
    still = [len(still) == 1 or still[1], *still[1:]]
    if not any(still):
        return 0
    floor = (1 - INK_TOLERANCE) * max(
        amount for amount, calm in zip(ink, still, strict=True) if calm
    )
    best = longest = run = 0
    for position, (amount, calm) in enumerate(zip(ink, still, strict=True)):
        run = run + 1 if calm and amount >= floor else 0
        if run and run >= longest:
            best, longest = position, run
    return best


def _in_order[T](duration: float, decode: Callable[[float, float], T]) -> Iterator[T]:
    """decode's result for each DECODE_WINDOW_SECONDS window from its start to its stop, in time order."""
    with ThreadPoolExecutor(DECODE_WORKERS) as executor:
        pending: deque[Future[T]] = deque()
        for start in range(0, math.ceil(duration), DECODE_WINDOW_SECONDS):
            pending.append(
                executor.submit(
                    decode, start, min(duration, start + DECODE_WINDOW_SECONDS)
                )
            )
            if len(pending) == DECODE_WORKERS:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _change(before: np.ndarray, after: np.ndarray) -> float:
    return float(cv2.absdiff(before, after).mean() / 255)


def _ink(gray: np.ndarray) -> float:
    """The share of edge pixels, which grows as a drawing, slide, or page fills in and shrinks as it fades."""
    return float(_edges(gray).mean())


def _edges(gray: np.ndarray) -> np.ndarray:
    return cv2.Canny(gray, *INK_EDGE_THRESHOLDS) > 0


def _gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(
        cv2.resize(image, (DETECTOR_WIDTH, DETECTOR_HEIGHT)), cv2.COLOR_RGB2GRAY
    )


def _thumbnail(gray: np.ndarray) -> np.ndarray:
    return cv2.resize(
        gray, (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT), interpolation=cv2.INTER_AREA
    )


@dataclass(frozen=True, slots=True, eq=False)
class _Recent:
    """Compared by identity, since stats holds arrays."""

    frame: StoredFrame
    stats: _PixelStats
    ink: float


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
