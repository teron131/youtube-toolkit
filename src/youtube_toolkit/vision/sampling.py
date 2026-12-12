"""Read a video's frames for candidates one window at a time, several windows decoding at once and coming back in time order: its keyframes, or a sample every SAMPLE_SECONDS that no look-alike neighbour outshines, which decode on the processor and, where the machine has one, a hardware decoder too.

A sample gives way to a neighbour that shows the same view further along, so a build is caught finished and a blurred step of a moving shot gives way to a sharp one, while a sample showing something new stays. A window's last samples are judged only once the next window arrives, so its full-size frames are either held until then, from one decode at both sizes, or decoded a second time.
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
from .pixels import (
    DETECTOR_HEIGHT,
    DETECTOR_WIDTH,
    edges,
    glance,
    is_cross_fade,
    kept_share,
    pixel_change,
    small_gray,
    thumbnail,
)

DECODE_WINDOW_SECONDS = 60
# FFmpeg decodes keyframes alone on one core whatever its thread count, so windows decode side by side on the processor.
DECODE_WORKERS = 4
# Where a hardware method works, this many more windows decode through it beside the processor's: they spend most of their time waiting on the decoder chip, so they add speed where more processor windows would compete for its cores.
HARDWARE_WORKERS = DECODE_WORKERS
# Each sample can become a candidate, and each candidate costs decision requests; a shorter interval catches more payoffs in fast-cut footage, which can hold sharp for half a second, at up to three times a long video's decision cost.
SAMPLE_SECONDS = 1.0
# The most full-size frames one decode holds for a window: all its samples when none gives way, plus the keyframes sampling also takes.
HELD_FRAMES_PER_WINDOW = 80
# Frames up to 540p always decode once, since holding them for every window takes at most 1.3 GB, with hardware workers too.
ALWAYS_ONCE_PIXELS = 960 * 540
# Samples that differ by less than this share of the grey range at a glance look alike. Higher lets more steps of one moving shot give way, leaving KEPT_DRAWING alone to stop a different screen taking a sample's place; lower keeps more steps, each costing decision requests.
ALIKE_CHANGE = 0.10
# The least share of a sample's drawing a neighbour must keep for the sample to give way to it. Higher keeps more steps of a moving subject; lower lets a new screen give way to a busier one beside it.
KEPT_DRAWING = 0.8

type _Frames = tuple[list[float], list[np.ndarray]]


def window_frames(
    video_path: Path,
    ffmpeg_path: str,
    duration: float,
    frame_size: tuple[int, int],
    *,
    sampled: bool,
) -> Iterator[_Frames]:
    """Each DECODE_WINDOW_SECONDS window's frames at frame_size with their offsets in seconds, in time order: with sampled the samples no look-alike neighbour outshines, which decodes every frame, otherwise each keyframe decoded alone."""
    if not sampled:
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
        yield from _sampled_in_one_decode(
            video_path, ffmpeg_path, duration, frame_size, hardware
        )
    else:
        yield from _sampled_in_two_decodes(
            video_path, ffmpeg_path, duration, frame_size, hardware
        )


def _decodes_once(
    video_path: Path, frame_size: tuple[int, int], hardware: str | None
) -> bool:
    """Larger frames decode once only when the video's picture is no smaller, since scaling every sample up gains no time over a second decode and takes several times the processor, and when free memory holds the full-size frames of every window held at once: each worker's, the one waiting on the next, and the one just judged."""
    width, height = frame_size
    if width * height <= ALWAYS_ONCE_PIXELS:
        return True
    picture_width, picture_height = picture_size(video_path)
    return (
        min(width / picture_width, height / picture_height) <= 1
        and (len(_workers(hardware)) + 2) * HELD_FRAMES_PER_WINDOW * width * height * 3
        <= psutil.virtual_memory().available
    )


def _sampled_in_one_decode(
    video_path: Path,
    ffmpeg_path: str,
    duration: float,
    frame_size: tuple[int, int],
    hardware: str | None,
) -> Iterator[_Frames]:
    """A window waits until the judge can decide its last sample, which takes the first samples of the window after it."""
    judge = _Judge()
    waiting: deque[tuple[int, _Window]] = deque()
    for window in _in_order(
        duration,
        lambda first, last, method: _decode_window(
            video_path, ffmpeg_path, first, last, frame_size, method
        ),
        hardware,
    ):
        waiting.append((judge.count, window))
        for look in window.looks:
            judge.add(look)
        while waiting and judge.decided(waiting[0][0] + len(waiting[0][1].times)):
            yield _kept(*waiting.popleft(), judge)
    judge.finish()
    while waiting:
        yield _kept(*waiting.popleft(), judge)


@dataclass(frozen=True, slots=True)
class _Look:
    """What judging a sample compares, measured on its small gray frame: drawing is its edge map and ink that map's share of pixels."""

    glance: np.ndarray
    drawing: np.ndarray
    ink: float
    thumbnail: np.ndarray


def _look(gray: np.ndarray) -> _Look:
    drawing = edges(gray)
    return _Look(glance(gray), drawing, float(drawing.mean()), thumbnail(gray))


@dataclass(frozen=True, slots=True)
class _Window:
    """One window's samples from a single decode: per sample, its time, its look, and its full-size frame."""

    times: list[float]
    looks: list[_Look]
    frames: list[np.ndarray]


def _decode_window(
    video_path: Path,
    ffmpeg_path: str,
    first: float,
    last: float,
    frame_size: tuple[int, int],
    hardware: str | None,
) -> _Window:
    window = _Window([], [], [])
    for time, small, large in sample_frame_pairs(
        video_path,
        first,
        last,
        ffmpeg_path,
        interval=SAMPLE_SECONDS,
        small=(DETECTOR_WIDTH, DETECTOR_HEIGHT),
        large=frame_size,
        hardware=hardware,
    ):
        window.times.append(time)
        window.looks.append(_look(small_gray(small)))
        window.frames.append(large)
    return window


def _kept(first: int, window: _Window, judge: _Judge) -> _Frames:
    """first is the window's first sample among all the judge has."""
    kept = judge.kept(first, len(window.times))
    return [window.times[position] for position in kept], [
        window.frames[position] for position in kept
    ]


def _sampled_in_two_decodes(
    video_path: Path,
    ffmpeg_path: str,
    duration: float,
    frame_size: tuple[int, int],
    hardware: str | None,
) -> Iterator[_Frames]:
    """Small samples from a first decode find the samples that stay, and a second decode takes those at full size."""
    counts: list[int] = []
    judge = _Judge()
    for _, images in _in_order(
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
        counts.append(len(images))
        for image in images:
            judge.add(_look(small_gray(image)))
    judge.finish()
    keeps = [
        judge.kept(low, high - low)
        for low, high in pairwise(accumulate(counts, initial=0))
    ]
    width, height = frame_size

    def fetch(first: float, last: float, method: str | None) -> _Frames:
        keep = keeps[int(first) // DECODE_WINDOW_SECONDS]
        if not keep:
            return [], []
        return sample_frames(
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

    yield from _in_order(duration, fetch, hardware)


class _Judge:
    """Decides which samples, added in time order, give way to the one before or after them: a neighbour that looks the same at a glance, keeps most of the sample's drawing, and shows more drawn, which makes it the same view further along; a title stays beside a busier screen that replaces it on the same plain page.

    A neighbour that is a cross-fade of its own neighbours never wins, since a mix of two frames shows both their edges.
    Each sample is decided once the two after it have come in, or at finish, and only the last few samples' looks are kept.
    """

    def __init__(self) -> None:
        self.count = 0
        # Whether each decided sample gives way, in time order.
        self.gives_way: list[bool] = []
        self.looks: dict[int, _Look] = {}
        # Whether a sample fits as a mix of the samples either side, known once the one after it has come in.
        self.fades: dict[int, bool] = {}

    def add(self, look: _Look) -> None:
        newest = self.count
        self.looks[newest] = look
        self.count += 1
        if newest >= 1:
            self.fades[newest - 1] = newest >= 2 and is_cross_fade(
                self.looks[newest - 1].thumbnail,
                self.looks[newest - 2].thumbnail,
                look.thumbnail,
            )
        if newest >= 2:
            self._decide(newest - 2)
            self.looks.pop(newest - 3, None)
            self.fades.pop(newest - 3, None)

    def finish(self) -> None:
        if self.count:
            self.fades[self.count - 1] = False
        for position in range(len(self.gives_way), self.count):
            self._decide(position)

    def decided(self, end: int) -> bool:
        """Whether every sample before end is decided."""
        return len(self.gives_way) >= end

    def kept(self, first: int, count: int) -> list[int]:
        """The positions, counted from first, of the count decided samples from first that stay."""
        return [
            position
            for position in range(count)
            if not self.gives_way[first + position]
        ]

    def _decide(self, position: int) -> None:
        look = self.looks[position]
        self.gives_way.append(
            any(
                0 <= other < self.count
                and not self.fades[other]
                and self.looks[other].ink > look.ink
                and pixel_change(look.glance, self.looks[other].glance) < ALIKE_CHANGE
                and kept_share(look.drawing, self.looks[other].drawing) >= KEPT_DRAWING
                for other in (position - 1, position + 1)
            )
        )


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

    Hardware workers come first and so take the first windows: where hardware is slower per window that costs a short video little, and where the processor is far slower, it saves most of the time.
    """
    hardware_workers: list[str | None] = (
        [hardware] * HARDWARE_WORKERS if hardware else []
    )
    return hardware_workers + [None] * DECODE_WORKERS
