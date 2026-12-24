"""Save complete frame folders or fetch individual timestamps from stream pieces, with clip fallback for explicit times."""

from __future__ import annotations

from collections.abc import Collection
from itertools import batched
from math import ceil
from pathlib import Path
import shutil
from threading import Event
from time import sleep
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from ..artifacts import temporary_directory
from ..execution import collect_concurrently, machine_slot, step
from ..ffmpeg_utils import decode_frame, decode_frames_after
from ..schemas import VideoMetadata, VideoRange, require_duration
from ..video_files import VideoFiles, range_labels, time_label
from ..youtube import PieceStream, UnreadableStream, YtDlpClient
from .media import (
    DOWNLOAD_SIZES,
    MIN_DOWNLOAD_TIMEOUT_SECONDS,
    DownloadQuality,
    download_timeout,
    require_ffmpeg,
)

if TYPE_CHECKING:
    import numpy as np

type FrameKind = Literal["frames", "keyframes"]

# Clips supply the first frame at or after a requested time when a piece cannot be read.
FRAME_CLIP_SECONDS = 1
# At one frame per second this allows an hour. A mistyped interval could otherwise request thousands of pieces.
MAX_INTERVAL_FRAMES = 3600
# The per-command byte budget lets more small pieces wait on the network together.
# Workers share numbered slots across processes. Larger pieces compete for the lower slots.
MIN_PIECE_WORKERS = 4
MAX_PIECE_WORKERS = 8
PIECE_BYTES_AT_ONCE = 10_000_000
# YouTube refuses requests in short spells, so refused pieces come back after a pause, a few at a time.
REFUSED_PAUSE_SECONDS = 5.0
REFUSED_PIECE_WORKERS = 2
# Bound decoded RGB pixels per worker. A batch holds fewer frames at higher resolutions.
DECODED_BYTES_AT_ONCE = 64_000_000


class FrameFolderDownload(TypedDict):
    path: str
    frames: int
    reused: bool


class FrameDownload(TypedDict):
    path: str
    reused: bool


def download_frames(
    payload: dict[str, Any],
    kind: FrameKind,
    *,
    quality: DownloadQuality,
    start: float | None,
    end: float | None,
    fresh: bool,
    client: YtDlpClient,
) -> FrameFolderDownload:
    """Save JPEGs named by time in the original video, such as `TITLE_00h01m02.812s.jpg`, in the video's `keyframes_1080p/` or `frames_1080p/`, with any range.

    Keyframes keep every keyframe. Distinct frames use the vision sampler and discard cross-fades, near-blank views and near-duplicates.
    A completed folder is reused unless `fresh`. Work stays in a .part folder until every frame is saved.
    """
    metadata = VideoMetadata.from_yt_dlp(payload)
    span = VideoRange.resolve(metadata, start, end)
    files = VideoFiles.for_video(metadata.video_id, metadata.title)
    directory = files.frame_folder(kind, quality, *range_labels(span))
    if directory.exists() and not fresh:
        return {
            "path": str(directory),
            "frames": len(list(directory.glob("*.jpg"))),
            "reused": True,
        }
    ffmpeg_path = require_ffmpeg()
    from ..vision import collect_candidates

    width, height = DOWNLOAD_SIZES[quality]
    partial = directory.with_name(f"{directory.name}.part")
    shutil.rmtree(partial, ignore_errors=True)
    try:
        with temporary_directory("clips-") as clips:
            video_path = clips / "video.mp4"
            client.download_silent_video(
                payload,
                video_path,
                height=height,
                section=span.section,
                max_bytes=None,
                timeout_seconds=download_timeout(span),
            )
            frames = collect_candidates(
                video_path,
                ffmpeg_path,
                start=span.start,
                duration=span.duration,
                frame_size=(width, height),
                directory=partial,
                excluded_intervals=[],
                distinct=kind == "frames",
            )
        for frame in frames:
            frame.image_path.rename(partial / files.frame_name(frame.timestamp_seconds))
        shutil.rmtree(directory, ignore_errors=True)
        partial.rename(directory)
    finally:
        shutil.rmtree(partial, ignore_errors=True)
    return {"path": str(directory), "frames": len(frames), "reused": False}


def download_frames_at(
    payload: dict[str, Any],
    times: list[float],
    *,
    quality: DownloadQuality,
    fresh: bool,
    client: YtDlpClient,
) -> list[FrameDownload]:
    """Save the first frame at or after each requested second in the video's results, as `TITLE_720p_00h01m15.000s.jpg`. Return one result per distinct time in input order.

    An existing JPEG of the requested size is reused unless `fresh`.
    Missing frames come from stream pieces, falling back to short clips when pieces are unavailable or repeatedly refused.
    """
    metadata = VideoMetadata.from_yt_dlp(payload)
    duration = require_duration(metadata)
    outside = next((time for time in times if not 0 <= time < duration), None)
    if outside is not None:
        raise ValueError(
            f"Frame time {outside:g} seconds is outside the video, which is {duration:g} seconds long"
        )
    files = VideoFiles.for_video(metadata.video_id, metadata.title)
    paths = {
        time: files.result(quality, time_label(time), suffix=".jpg") for time in times
    }
    frame_size = width, height = DOWNLOAD_SIZES[quality]
    missing = _missing_frames(paths, frame_size, fresh=fresh)
    if missing:
        ffmpeg_path = require_ffmpeg()
        files.results.mkdir(parents=True, exist_ok=True)
        with temporary_directory("clips-") as directory:
            try:
                stream = client.picture_stream(payload, height=height)
            except UnreadableStream as error:
                step("cannot read the stream in pieces: %s", error)
                unsaved = missing
            else:
                unsaved, after_end = _save_from_pieces(
                    stream, missing, directory, ffmpeg_path, frame_size=frame_size
                )
                if after_end:
                    raise RuntimeError(
                        f"The video has no frame at or after {min(after_end):g} seconds"
                    )
            if unsaved:
                clips = client.download_silent_clips(
                    payload,
                    directory,
                    height=height,
                    sections=[
                        (time, min(time + FRAME_CLIP_SECONDS, duration))
                        for time in unsaved
                    ],
                    timeout_seconds=MIN_DOWNLOAD_TIMEOUT_SECONDS,
                )
                for time, clip in zip(unsaved, clips, strict=True):
                    _save_frame(
                        decode_frame(clip, 0, ffmpeg_path, width=width, height=height),
                        paths[time],
                    )
    return [
        {"path": str(path), "reused": time not in missing}
        for time, path in paths.items()
    ]


def download_frames_every(
    payload: dict[str, Any],
    interval: float,
    *,
    quality: DownloadQuality,
    start: float | None,
    end: float | None,
    fresh: bool,
    client: YtDlpClient,
) -> FrameFolderDownload:
    """Sample from `start` up to but excluding `end` in steps of `interval` seconds. A JPEG is named for the requested time even if the first available frame is later, in the video's folder such as `frames_360p_every10s_01h00m00.000s_02h00m00.000s/`.

    Unless `fresh`, a rerun fetches only missing or wrong-sized frames. The folder reports `reused` when nothing was fetched.
    """
    metadata = VideoMetadata.from_yt_dlp(payload)
    span = VideoRange.resolve(metadata, start, end)
    # Rounded like a frame's own time, so float noise neither adds a frame nor puts one just before its second.
    count = ceil(round(span.duration / interval, 6))
    if count > MAX_INTERVAL_FRAMES:
        raise ValueError(
            f"A frame every {interval:g} seconds is {count:,} frames, over the limit of {MAX_INTERVAL_FRAMES:,}; choose a longer interval or narrow the range with --start and --end"
        )
    files = VideoFiles.for_video(metadata.video_id, metadata.title)
    directory = files.frame_folder(
        "frames", quality, f"every{interval:g}s", *range_labels(span)
    )
    times = [round(span.start + index * interval, 6) for index in range(count)]
    paths = {time: directory / files.frame_name(time) for time in times}
    frame_size = DOWNLOAD_SIZES[quality]
    missing = _missing_frames(paths, frame_size, fresh=fresh)
    after_end: list[float] = []
    if missing:
        ffmpeg_path = require_ffmpeg()
        try:
            stream = client.picture_stream(payload, height=frame_size[1])
        except UnreadableStream as error:
            raise RuntimeError(
                f"Cannot read this video's stream in pieces: {error}; --download keyframes fetches the range whole instead"
            ) from error
        directory.mkdir(parents=True, exist_ok=True)
        with temporary_directory("pieces-") as pieces:
            # YouTube rounds a video's length, so the last times can lie after its last frame.
            refused, after_end = _save_from_pieces(
                stream, missing, pieces, ffmpeg_path, frame_size=frame_size
            )
        if refused:
            raise RuntimeError(
                f"YouTube kept refusing {len(refused)} of {len(missing)} frames; the others are saved in {directory}, and running this again fetches only what is missing"
            )
    return {
        "path": str(directory),
        "frames": sum(path.exists() for path in paths.values()),
        "reused": len(after_end) == len(missing),
    }


def _missing_frames(
    paths: dict[float, Path], frame_size: tuple[int, int], *, fresh: bool
) -> dict[float, Path]:
    return {
        time: path
        for time, path in paths.items()
        if fresh or not _holds_frame(path, frame_size)
    }


def _holds_frame(path: Path, frame_size: tuple[int, int]) -> bool:
    """False as well for a frame cropped or resized in place, which would otherwise pass for the video's own."""
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(path) as image:
            return image.size == frame_size
    except (FileNotFoundError, UnidentifiedImageError):
        return False


def _save_from_pieces(
    stream: PieceStream,
    paths: dict[float, Path],
    directory: Path,
    ffmpeg_path: str,
    *,
    frame_size: tuple[int, int],
) -> tuple[list[float], list[float]]:
    """The times left unsaved, first those whose pieces YouTube kept refusing, then those after the video's last frame. Times in one piece share its download."""
    width, height = frame_size
    frames_at_once = max(1, DECODED_BYTES_AT_ONCE // (width * height * 3))
    after_end: list[float] = []
    times_by_piece: dict[int, list[float]] = {}
    # In order, so that once a time needs the next piece, the piece's later times need it too.
    for time in sorted(paths):
        times_by_piece.setdefault(stream.piece_at(time), []).append(time)

    def save_piece(piece: int) -> None:
        path = directory / f"{piece}"
        left = times_by_piece[piece]
        # A time after a piece's last frame finds the next piece's first.
        for source in range(piece, min(piece + 2, len(stream.starts))):
            path.write_bytes(stream.read(source))
            left = save_times(path, left)
            if not left:
                break
        path.unlink()
        after_end.extend(left)

    def save_times(path: Path, times: list[float]) -> list[float]:
        """The times after the file's last frame."""
        left = []
        for batch in batched(times, frames_at_once, strict=False):
            frames = decode_frames_after(
                path, batch, ffmpeg_path, width=width, height=height
            )
            for time in batch:
                if time in frames:
                    _save_frame(frames.pop(time), paths[time])
                else:
                    left.append(time)
        return left

    def save_round(pieces: Collection[int], workers: int) -> list[int]:
        """After a refusal, stop starting new requests in this round so the block has time to clear."""
        refused = Event()

        def attempt(piece: int) -> None:
            with machine_slot("piece", slots=workers):
                if refused.is_set():
                    raise UnreadableStream("not requested after a refusal")
                try:
                    save_piece(piece)
                except UnreadableStream:
                    refused.set()
                    raise

        _, failures = collect_concurrently(
            {piece: piece for piece in pieces}, attempt, max_workers=workers
        )
        for error in failures.values():
            if not isinstance(error, UnreadableStream):
                raise error
        return sorted(failures)

    step("fetching %d pieces of the picture", len(times_by_piece))
    left = save_round(times_by_piece, _piece_workers(stream, times_by_piece))
    before = 0
    # As long as each round saves some, so scattered refusals do not end a long scan; a round that saves none is a block.
    while left and len(left) != before:
        before = len(left)
        step("%d pieces refused or cut off; trying them again in a moment", before)
        sleep(REFUSED_PAUSE_SECONDS)
        left = save_round(left, REFUSED_PIECE_WORKERS)
    return [time for piece in left for time in times_by_piece[piece]], after_end


def _piece_workers(stream: PieceStream, pieces: Collection[int]) -> int:
    size = sum(map(stream.size, pieces)) / len(pieces)
    return min(
        MAX_PIECE_WORKERS, max(MIN_PIECE_WORKERS, int(PIECE_BYTES_AT_ONCE / size))
    )


def _save_frame(frame: np.ndarray, path: Path) -> None:
    from ..vision import save_frame

    partial = path.with_name(f"{path.name}.part")
    save_frame(frame, partial)
    partial.replace(path)
