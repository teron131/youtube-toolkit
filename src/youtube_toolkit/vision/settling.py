"""Read a video's frames for candidates one window at a time, several windows decoding at once and coming back in time order: its keyframes, or the frame where the stretch after each keyframe settles, found from small samples through every frame, which decode on the processor and, where the machine has one, a hardware decoder too.

YouTube encodes place a keyframe at most cuts and otherwise every few seconds, so the stretch from one keyframe to the next is one shot or part of one. Where it settles is known only once the next keyframe closes it, so its full-size frames are either held until then, from one decode at both sizes, or decoded a second time.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import accumulate, pairwise
import math
from pathlib import Path
from queue import Queue

import numpy as np
import psutil

from ..ffmpeg_utils import (
    decode_keyframes,
    hardware_method,
    picture_size,
    sample_frame_pairs,
    sample_frames,
)
from .pixels import DETECTOR_HEIGHT, DETECTOR_WIDTH, ink_share, pixel_change, small_gray

DECODE_WINDOW_SECONDS = 60
# FFmpeg decodes keyframes alone on one core whatever its thread count, so windows decode side by side on the processor.
DECODE_WORKERS = 4
# Where a hardware method works, this many more windows decode through it beside the processor's: they spend most of their time waiting on the decoder chip, so they add speed where more processor windows would compete for its cores.
HARDWARE_WORKERS = DECODE_WORKERS
# The most full-size frames one decode holds for a window: the stretch its worker is in, the stretches across its edges, and a pick for each stretch, with YouTube's longest stretch at 7 s of samples.
HELD_FRAMES_PER_WINDOW = 100
# Frames up to 540p always decode once, since holding them for every window takes at most 1.4 GB, with hardware workers too.
ALWAYS_ONCE_PIXELS = 960 * 540
SAMPLE_SECONDS = 0.25
# Cuts, fades, and pop-in animations move a sample's pixels from the last one's by more than this share of the grey range on average; drawing strokes, sparkles, and subtitle swaps by less.
STILL_CHANGE = 0.02
# Higher lets a longer still stretch beat a more finished one; lower lets the half-drawn start of the next step, a little busier, beat the finished idea before it.
INK_TOLERANCE = 0.03

type _Frames = tuple[list[float], list[np.ndarray]]


def window_frames(
    video_path: Path,
    ffmpeg_path: str,
    duration: float,
    frame_size: tuple[int, int],
    *,
    settled: bool,
) -> Iterator[_Frames]:
    """Each DECODE_WINDOW_SECONDS window's frames at frame_size with their offsets in seconds, in time order: with settled the frame where each keyframe's stretch settles, which decodes every frame, otherwise each keyframe decoded alone."""
    if not settled:
        width, height = frame_size
        yield from _in_order(
            duration,
            lambda first, last, _: decode_keyframes(
                video_path, first, last, ffmpeg_path, width=width, height=height
            ),
            None,
        )
        return
    hardware = hardware_method(video_path, ffmpeg_path)
    if _decodes_once(video_path, frame_size, hardware):
        yield from _settled_in_one_decode(
            video_path, ffmpeg_path, duration, frame_size, hardware
        )
    else:
        yield from _settled_in_two_decodes(
            video_path, ffmpeg_path, duration, frame_size, hardware
        )


def _decodes_once(
    video_path: Path, frame_size: tuple[int, int], hardware: str | None
) -> bool:
    """Larger frames decode once only when the video's picture is no smaller, since scaling every sample up gains no time over a second decode and takes several times the processor, and when free memory holds the full-size frames it keeps for every window at once."""
    width, height = frame_size
    if width * height <= ALWAYS_ONCE_PIXELS:
        return True
    picture_width, picture_height = picture_size(video_path)
    return (
        min(width / picture_width, height / picture_height) <= 1
        and (len(_workers(hardware)) + 1) * HELD_FRAMES_PER_WINDOW * width * height * 3
        <= psutil.virtual_memory().available
    )


def _settled_in_one_decode(
    video_path: Path,
    ffmpeg_path: str,
    duration: float,
    frame_size: tuple[int, int],
    hardware: str | None,
) -> Iterator[_Frames]:
    """Each window's worker settles the stretches that open and close inside it; a stretch across window edges is settled here once the window that closes it arrives, from the frames its windows kept."""
    ink: list[float] = []
    still: list[bool] = []
    times: list[float] = []
    owners: list[int] = []
    picks: list[dict[int, np.ndarray]] = []
    # The full-size frames of the stretch still open, by sample position.
    held: dict[int, np.ndarray] = {}
    opened = 0
    previous = None
    yielded = 0

    def decode(first: float, last: float, method: str | None) -> _Window:
        return _decode_window(
            video_path, ffmpeg_path, first, last, frame_size, method, opens=first == 0
        )

    def settle_open(closed: int) -> None:
        if opened < closed:
            index = opened + _settle(ink[opened:closed], still[opened:closed])
            picks[owners[index]][index] = held[index]

    for number, window in enumerate(_in_order(duration, decode, hardware)):
        offset = len(times)
        if window.first_gray is not None:
            window.still[0] = (
                previous is not None
                and pixel_change(previous, window.first_gray) <= STILL_CHANGE
            )
            previous = window.last_gray
        ink += window.ink
        still += window.still
        times += window.times
        owners += [number] * len(window.times)
        picks.append({offset + index: frame for index, frame in window.picks.items()})
        held |= {offset + index: frame for index, frame in window.head.items()}
        if window.openings:
            settle_open(offset + window.openings[0])
            held = {offset + index: frame for index, frame in window.tail.items()}
            opened = offset + window.openings[-1]
        # Windows before the one holding the open stretch's first sample have every pick.
        done = owners[opened] if opened < len(owners) else number + 1
        for complete in range(yielded, done):
            yield _picked(picks[complete], times)
            picks[complete] = {}
        yielded = max(yielded, done)
    settle_open(len(times))
    for complete in range(yielded, len(picks)):
        yield _picked(picks[complete], times)
        picks[complete] = {}


@dataclass(slots=True)
class _Window:
    """One window's samples from a single decode: per sample, its time, its ink, and whether it barely differs from the sample before, the first left False for the caller, who has the sample before it.

    openings are the positions that open a stretch; picks hold the full-size frame each stretch that opens and closes inside the window settles on, head the frames before its first opening, and tail those from its last opening on, or head every frame when nothing opens.
    """

    times: list[float]
    ink: list[float]
    still: list[bool]
    first_gray: np.ndarray | None
    last_gray: np.ndarray | None
    openings: list[int]
    picks: dict[int, np.ndarray]
    head: dict[int, np.ndarray]
    tail: dict[int, np.ndarray]


def _decode_window(
    video_path: Path,
    ffmpeg_path: str,
    first: float,
    last: float,
    frame_size: tuple[int, int],
    hardware: str | None,
    *,
    opens: bool,
) -> _Window:
    """opens says the window's first sample opens a stretch whether or not it is a keyframe, as the range's first sample does."""
    window = _Window([], [], [], None, None, [], {}, {}, {})
    # The full-size frames since the last opening, or since the start before any.
    stretch: dict[int, np.ndarray] = {}
    previous = None
    for index, (time, key, small, large) in enumerate(
        sample_frame_pairs(
            video_path,
            first,
            last,
            ffmpeg_path,
            interval=SAMPLE_SECONDS,
            small=(DETECTOR_WIDTH, DETECTOR_HEIGHT),
            large=frame_size,
            hardware=hardware,
        )
    ):
        gray = small_gray(small)
        window.times.append(time)
        window.ink.append(ink_share(gray))
        window.still.append(
            previous is not None and pixel_change(previous, gray) <= STILL_CHANGE
        )
        if previous is None:
            window.first_gray = gray
        previous = gray
        if key or (opens and index == 0):
            if window.openings:
                start = window.openings[-1]
                settled = start + _settle(
                    window.ink[start:index], window.still[start:index]
                )
                window.picks[settled] = stretch[settled]
            else:
                window.head = stretch
            stretch = {}
            window.openings.append(index)
        stretch[index] = large
    window.last_gray = previous
    if window.openings:
        window.tail = stretch
    else:
        window.head = stretch
    return window


def _picked(picks: dict[int, np.ndarray], times: list[float]) -> _Frames:
    order = sorted(picks)
    return [times[index] for index in order], [picks[index] for index in order]


def _settled_in_two_decodes(
    video_path: Path,
    ffmpeg_path: str,
    duration: float,
    frame_size: tuple[int, int],
    hardware: str | None,
) -> Iterator[_Frames]:
    """Small samples from a first decode find where every stretch settles, and a second decode takes those samples at full size."""
    counts: list[int] = []
    keys: list[bool] = []
    ink: list[float] = []
    still: list[bool] = []
    previous = None
    for _, window_keys, images in _in_order(
        duration,
        lambda first, last, method: sample_frames(
            video_path,
            first,
            last,
            ffmpeg_path,
            interval=SAMPLE_SECONDS,
            width=DETECTOR_WIDTH,
            height=DETECTOR_HEIGHT,
            hardware=method,
        ),
        hardware,
    ):
        counts.append(len(window_keys))
        keys += window_keys
        for image in images:
            gray = small_gray(image)
            ink.append(ink_share(gray))
            still.append(
                previous is not None and pixel_change(previous, gray) <= STILL_CHANGE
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

    def fetch(first: float, last: float, method: str | None) -> _Frames:
        keep = keeps[int(first) // DECODE_WINDOW_SECONDS]
        if not keep:
            return [], []
        times, _, images = sample_frames(
            video_path,
            first,
            last,
            ffmpeg_path,
            interval=SAMPLE_SECONDS,
            width=width,
            height=height,
            hardware=method,
            keep=keep,
        )
        return times, images

    yield from _in_order(duration, fetch, hardware)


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


def _in_order[T](
    duration: float,
    decode: Callable[[float, float, str | None], T],
    hardware: str | None,
) -> Iterator[T]:
    """decode's result for each DECODE_WINDOW_SECONDS window in time order, decode taking the window's start and stop and the hardware method to decode it with, or None for the processor.

    Each window goes to the worker free longest, so the faster side takes more windows.
    Every worker's window, plus the one last yielded, may be held at once.
    """
    workers = _workers(hardware)
    free: Queue[str | None] = Queue()
    for method in workers:
        free.put(method)

    def run(first: float, last: float) -> T:
        # There are as many threads as workers, so a worker is always free when a run starts.
        method = free.get()
        try:
            return decode(first, last, method)
        finally:
            free.put(method)

    with ThreadPoolExecutor(len(workers)) as executor:
        pending: deque[Future[T]] = deque()
        for start in range(0, math.ceil(duration), DECODE_WINDOW_SECONDS):
            pending.append(
                executor.submit(
                    run, start, min(duration, start + DECODE_WINDOW_SECONDS)
                )
            )
            if len(pending) == len(workers):
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _workers(hardware: str | None) -> list[str | None]:
    """The method each worker decodes with, None for the processor.

    Hardware workers come first and so take the first windows: where hardware is slower per window that costs a short video little, and where the processor is far slower, as for AV1, it saves most of the time.
    """
    hardware_workers: list[str | None] = (
        [hardware] * HARDWARE_WORKERS if hardware else []
    )
    return hardware_workers + [None] * DECODE_WORKERS
