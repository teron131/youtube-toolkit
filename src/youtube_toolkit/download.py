"""Downloads to the working directory of a video, its sound, or its frames, whole or one time range, or single frames at given times or at regular intervals, named for the video's title, channel, and ID and handed back as they are when already there."""

from __future__ import annotations

from collections.abc import Collection
from itertools import batched
from math import ceil, floor
from pathlib import Path
import shutil
from threading import Event
from time import sleep
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict

from .artifacts import filename_stem, temporary_directory
from .execution import collect_concurrently, machine_slot, step
from .ffmpeg_utils import decode_frame, decode_frames_after, frame_rate, range_fault
from .schemas import VideoMetadata
from .youtube import PieceStream, UnreadableStream, YtDlpClient, media_streams

if TYPE_CHECKING:
    import numpy as np

type MediaKind = Literal["video", "audio"]
type FrameKind = Literal["frames", "keyframes"]
type DownloadQuality = Literal[
    "360p", "480p", "720p", "1080p", "1440p", "2160p", "4320p"
]

# YouTube's own 16:9 stream sizes. Those above 1080p serve as editing sources rather than for an agent to look at, since they run to several gigabytes an hour. A frame of another shape is centred in this box between black bars.
DOWNLOAD_SIZES: dict[DownloadQuality, tuple[int, int]] = {
    "360p": (640, 360),
    "480p": (854, 480),
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "1440p": (2560, 1440),
    "2160p": (3840, 2160),
    "4320p": (7680, 4320),
}
DEFAULT_DOWNLOAD_QUALITY: DownloadQuality = "1080p"
# A clip opens on the first frame at or after its start, and one second holds a frame at any frame rate.
FRAME_CLIP_SECONDS = 1
# An hour at a frame a second; more is a mistyped interval or a forgotten range, which would send YouTube thousands of requests and fill the disk.
MAX_INTERVAL_FRAMES = 3600
# Small pieces mostly wait for their requests, so several at once pay off, while a few pieces of several megabytes already fill the connection. Ten megabytes at once gives eight workers up to 720p and four from 1080p up.
# More than eight would save only tenths of a second and open more requests for YouTube to refuse.
# Each worker holds one of the machine's slots, as many as its command has workers, so commands running together stay within the same limits: eight pieces, of which at most four are big.
MIN_PIECE_WORKERS = 4
MAX_PIECE_WORKERS = 8
PIECE_BYTES_AT_ONCE = 10_000_000
# YouTube refuses requests in short spells, so refused pieces come back after a pause, a few at a time.
REFUSED_PAUSE_SECONDS = 5.0
REFUSED_PIECE_WORKERS = 2
# What one worker decodes at once: 92 frames at 360p, ten at 1080p, and two at 2160p.
DECODED_BYTES_AT_ONCE = 64_000_000
# A download counts as stuck after twice its span's playing time, and never sooner than vision's ten minutes: at the rate vision's download is sized for, a two-hour 720p video in ten minutes, even 1080p with sound arrives in well under half its playing time. A 4K stream, at about 24 Mbps, needs a connection of at least half that rate to finish in time.
MIN_DOWNLOAD_TIMEOUT_SECONDS = 10 * 60


class MediaDownload(TypedDict):
    path: str
    bytes: int
    reused: bool
    # A video's frames per second, which can be lower at small sizes than at large ones, so frame-exact work knows whether its copy is fine enough.
    fps: NotRequired[float]


class FrameFolderDownload(TypedDict):
    path: str
    frames: int
    reused: bool


class FrameDownload(TypedDict):
    path: str
    reused: bool


def download_media(
    payload: dict[str, Any],
    kind: MediaKind,
    *,
    quality: DownloadQuality,
    start: float | None,
    end: float | None,
    fresh: bool,
    client: YtDlpClient,
    output: Path | None = None,
) -> MediaDownload:
    """`start` and `end` in seconds keep only that span, which opens on the first frame at or after `start`; an `end` past the video stops at its end.

    The file name holds the kind, the video's quality, and the range, so a file already there is that same download and comes back without downloading, with `reused` set, unless `fresh` downloads it again or its range is missing part of a stream.
    `output` replaces that name and place; a file already there is reused by the same test, so a caller's name has to change with the video, quality, and range for reuse to stay right.
    The quality names the requested cap, so a video smaller than it is downloaded again under each larger cap.
    A failed download can leave yt-dlp's .part files beside the target, which a rerun resumes, or for a range overwrites.
    """
    metadata = VideoMetadata.from_yt_dlp(payload)
    first, last, section = _download_range(metadata, start, end)
    path = media_path(
        payload, kind, quality=quality, start=start, end=end, output=output
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    height = None if kind == "audio" else DOWNLOAD_SIZES[quality][1]
    reused = (
        path.exists()
        and not fresh
        and (section is None or _holds_section(path, height, section))
    )
    if not reused:
        _require_ffmpeg()
        client.download_media(
            payload,
            path,
            height=height,
            section=section,
            overwrite=fresh or path.exists(),
            timeout_seconds=_download_timeout(first, last),
        )
    result: MediaDownload = {
        "path": str(path),
        "bytes": path.stat().st_size,
        "reused": reused,
    }
    if kind == "video":
        result["fps"] = frame_rate(path)
    return result


def media_path(
    payload: dict[str, Any],
    kind: MediaKind,
    *,
    quality: DownloadQuality,
    start: float | None,
    end: float | None,
    output: Path | None,
) -> Path:
    """The file download_media saves the same request to, raising its ValueError for a range or output it refuses."""
    metadata = VideoMetadata.from_yt_dlp(payload)
    _, _, section = _download_range(metadata, start, end)
    extension = "m4a" if kind == "audio" else "mp4"
    if output is None:
        labels = ([] if kind == "audio" else [quality]) + _range_labels(section)
        return Path.cwd() / f"{filename_stem(metadata, '_'.join(labels))}.{extension}"
    # yt-dlp writes the container the extension names, so any other would hold something its name does not say.
    if output.suffix != f".{extension}":
        raise ValueError(
            f"A {kind} download is saved as .{extension}, so its output path must end in .{extension}: {output}"
        )
    return output.absolute()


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
    """Save frames of the video from `start` to `end` in seconds, each a `TIME.jpg` at the quality's size named by its time in the video (`00h01m02.812s.jpg`), in a folder named like a video download plus the kind.

    keyframes keeps every keyframe; frames takes a sample every second unless a look-alike neighbour shows the same view with more drawn, and drops near-blank frames, near-duplicates of the last few seconds, and cross-fades, leaving one frame per visible change, caught finished.
    A folder already there is that same download and comes back as it is unless `fresh`; frames gather in a `.part` folder that a rerun replaces, so a folder under the final name is complete.
    """
    metadata = VideoMetadata.from_yt_dlp(payload)
    first, last, section = _download_range(metadata, start, end)
    directory = Path.cwd() / filename_stem(
        metadata, "_".join([quality, kind, *_range_labels(section)])
    )
    if directory.exists() and not fresh:
        return {
            "path": str(directory),
            "frames": len(list(directory.glob("*.jpg"))),
            "reused": True,
        }
    ffmpeg_path = _require_ffmpeg()
    from .vision import collect_candidates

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
                section=section,
                max_bytes=None,
                timeout_seconds=_download_timeout(first, last),
            )
            frames = collect_candidates(
                video_path,
                ffmpeg_path,
                start=first,
                duration=last - first,
                frame_size=(width, height),
                directory=partial,
                excluded_intervals=[],
                distinct=kind == "frames",
            )
        for frame in frames:
            frame.image_path.rename(
                partial / f"{_time_label(frame.timestamp_seconds)}.jpg"
            )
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
    """Save the first frame at or after each time in seconds, keyframe or not, as a JPEG at the quality's size named like a video download with the time for its range (`TITLE_CHANNEL_720p_00h01m15.000s_ID.jpg`), one result per distinct time in the order given.

    A frame already there at that size comes back as it is unless `fresh`; the rest are decoded from the pieces of the stream that hold them, and those YouTube keeps refusing, or all when the stream cannot be read in pieces, from one-second clips downloaded together.
    """
    metadata = VideoMetadata.from_yt_dlp(payload)
    duration = _require_duration(metadata)
    outside = next((time for time in times if not 0 <= time < duration), None)
    if outside is not None:
        raise ValueError(
            f"Frame time {outside:g} seconds is outside the video, which is {duration:g} seconds long"
        )
    paths = {
        time: Path.cwd()
        / f"{filename_stem(metadata, f'{quality}_{_time_label(time)}')}.jpg"
        for time in times
    }
    frame_size = width, height = DOWNLOAD_SIZES[quality]
    missing = _missing_frames(paths, frame_size, fresh=fresh)
    if missing:
        ffmpeg_path = _require_ffmpeg()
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
    """Save the first frame at or after every `interval` seconds from `start` to `end`, keyframe or not, each a `TIME.jpg` at the quality's size named by the time asked for, in a folder named like a frames download with the interval for its kind (`TITLE_CHANNEL_360p_every10s_01h00m00.000s_02h00m00.000s_ID`).

    A frame already there at that size stays as it is unless `fresh`, so running again after a failure, or after frames were deleted or cropped in place, fetches only those; `reused` is set when nothing was fetched.
    """
    metadata = VideoMetadata.from_yt_dlp(payload)
    first, last, section = _download_range(metadata, start, end)
    # Rounded like a frame's own time, so float noise neither adds a frame nor puts one just before its second.
    count = ceil(round((last - first) / interval, 6))
    if count > MAX_INTERVAL_FRAMES:
        raise ValueError(
            f"A frame every {interval:g} seconds is {count:,} frames, over the limit of {MAX_INTERVAL_FRAMES:,}; choose a longer interval or narrow the range with --start and --end"
        )
    directory = Path.cwd() / filename_stem(
        metadata, "_".join([quality, f"every{interval:g}s", *_range_labels(section)])
    )
    times = [round(first + index * interval, 6) for index in range(count)]
    paths = {time: directory / f"{_time_label(time)}.jpg" for time in times}
    frame_size = DOWNLOAD_SIZES[quality]
    missing = _missing_frames(paths, frame_size, fresh=fresh)
    after_end: list[float] = []
    if missing:
        ffmpeg_path = _require_ffmpeg()
        try:
            stream = client.picture_stream(payload, height=frame_size[1])
        except UnreadableStream as error:
            raise RuntimeError(
                f"Cannot read this video's stream in pieces: {error}; --download keyframes fetches the range whole instead"
            ) from error
        directory.mkdir(exist_ok=True)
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
            for time, frame in frames.items():
                _save_frame(frame, paths[time])
            left += [time for time in batch if time not in frames]
        return left

    def save_round(pieces: Collection[int], workers: int) -> list[int]:
        """The pieces left unsaved: the first refusal ends the round, rather than meeting a spell of refusals with more requests."""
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
    from .vision import save_frame

    partial = path.with_name(f"{path.name}.part")
    save_frame(frame, partial)
    partial.replace(path)


def _holds_section(
    path: Path, height: int | None, section: tuple[float, float]
) -> bool:
    start, end = section
    return range_fault(path, media_streams(height), end - start) is None


def _download_range(
    metadata: VideoMetadata, start: float | None, end: float | None
) -> tuple[float, float, tuple[float, float] | None]:
    """The first and last second to keep, and the section to cut, which is None when neither end is given."""
    duration = _require_duration(metadata)
    first = 0.0 if start is None else start
    last = duration if end is None else min(end, duration)
    if not 0 <= first < last:
        raise ValueError(
            "A download range must start before it ends and before the video ends"
        )
    return first, last, None if start is None and end is None else (first, last)


def _require_duration(metadata: VideoMetadata) -> float:
    if metadata.duration_seconds is None:
        raise ValueError(
            f"Missing duration for {metadata.video_id}; a live stream has none until it ends"
        )
    return metadata.duration_seconds


def _require_ffmpeg() -> str:
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise RuntimeError(
            "Downloads need ffmpeg, which joins the picture with its sound, cuts time ranges, and decodes frames"
        )
    return ffmpeg_path


def _download_timeout(first: float, last: float) -> int:
    return max(MIN_DOWNLOAD_TIMEOUT_SECONDS, ceil(2 * (last - first)))


def _range_labels(section: tuple[float, float] | None) -> list[str]:
    if section is None:
        return []
    first, last = section
    return [f"{_time_label(first)}_{_time_label(last)}"]


def _time_label(seconds: float) -> str:
    """Hours, minutes, and seconds to the millisecond, every part at a fixed width so names list in time order: 62.81275 → `00h01m02.812s`.

    Milliseconds round down, since a time finds the first frame at or after it and a name past its frame would find the next one; rounding to the microsecond first keeps float noise from turning 1.005 into `00h00m01.004s`.
    """
    milliseconds = floor(round(seconds * 1000, 3))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole, fraction = divmod(remainder, 1000)
    return f"{hours:02d}h{minutes:02d}m{whole:02d}.{fraction:03d}s"
