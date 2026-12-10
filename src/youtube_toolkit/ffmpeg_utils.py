"""Decode video keyframes, samples through every frame on the processor or a hardware decoder that a one-frame trial finds working, or the frames at given times into RGB arrays and audio into mono PCM, judge whether a cut range arrived whole, and read a picture's size and frame rate, through bounded FFmpeg subprocesses.

NumPy loads only when decoding is requested, keeping imports usable without the optional media dependencies.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
from queue import Queue
import re
import subprocess
import threading
from typing import IO, TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

# Decoding a two-hour video's keyframes or audio track takes well under a minute, so ten minutes means FFmpeg is stuck.
FFMPEG_TIMEOUT_SECONDS = 10 * 60
# FFmpeg reports a failure in its final lines, so a failure message quotes this many.
FAILURE_LINES = 5
FFMPEG_THREADS = min(4, os.process_cpu_count() or 1)
# Every decode of more than one frame runs with these.
BULK_DECODE_OPTIONS = (
    "-nostats",
    "-threads",
    str(FFMPEG_THREADS),
    "-filter_threads",
    "1",
    "-y",
)
# showinfo logs one line per frame: `[Parsed_showinfo_0 @ ADDRESS] n:N pts:PTS pts_time:SECONDS ...` → `SECONDS`.
SHOWINFO_PTS_TIME = re.compile(rb"Parsed_showinfo[^\n]*?pts_time:\s*(-?[0-9.]+)")
# The same line with whether the frame is a keyframe: `... pts_time:64.4167 duration:1 iskey:0 type:P` → (`64.4167`, `0`).
SHOWINFO_KEYED_PTS_TIME = re.compile(
    rb"Parsed_showinfo[^\n]*?pts_time:\s*(-?[0-9.]+)[^\n]*?iskey:([01])"
)
# showinfo prints times to the microsecond, so one can print just before the frame's own.
SHOWINFO_ROUNDING_SECONDS = 1e-6
SAMPLE_RATE = 16_000
# YouTube gives a video's length in whole seconds, so a range that runs to the end can come out up to a second short.
RANGE_SHORTFALL_SECONDS = 1.0
# Each hardware decoding method FFmpeg can name, with the frame format that keeps decoded frames on the device, in the order hardware_method tries them.
# A named method, unlike -hwaccel auto, holds frames on the device until a selection has dropped most of them, and has FFmpeg use its own decoder for a codec such as AV1 whose default decoder runs only on the processor.
HARDWARE_METHODS = {
    "cuda": "cuda",
    "videotoolbox": "videotoolbox_vld",
    "d3d11va": "d3d11",
    "vaapi": "vaapi",
}
# Hardware decoders give 8-bit video, as the SDR streams downloads rank first are, in this format. A 10-bit video fails hardware_method's trial and decodes on the processor: FFmpeg settles the format before it sees a frame, so offering p010le beside nv12 never takes effect.
HARDWARE_DOWNLOAD = "hwdownload,format=nv12"


def run_ffmpeg(
    ffmpeg_path: str, arguments: list[str], *, loglevel: str = "error"
) -> subprocess.CompletedProcess[bytes]:
    """Process failures propagate so each caller can report its audio or video operation."""
    return subprocess.run(  # noqa: S603 -- The executable and arguments are assembled by local media callers.
        [ffmpeg_path, "-hide_banner", "-loglevel", loglevel, *arguments],
        capture_output=True,
        check=True,
        timeout=FFMPEG_TIMEOUT_SECONDS,
    )


def decode_keyframes(
    video_path: Path,
    start: float,
    stop: float,
    ffmpeg_path: str,
    *,
    width: int,
    height: int,
) -> tuple[list[float], list[np.ndarray]]:
    """Decode only keyframes, which need no earlier frames, so cost follows how many there are rather than every frame in the window.

    Timestamps are absolute seconds read from FFmpeg's showinfo log.
    A timestamp count that disagrees with the decoded frames raises ValueError.
    """
    frames, log = _decode(
        ffmpeg_path,
        [
            *BULK_DECODE_OPTIONS,
            # The VP9 decoder ignores -skip_frame, so the other packets are dropped before any decoder sees them.
            "-bsf:v",
            "noise=drop=not(key)",
            "-ss",
            str(start),
            "-i",
            str(video_path),
            "-t",
            str(stop - start),
            "-vf",
            f"showinfo,{_frame_filter(width, height)}",
            "-fps_mode",
            "passthrough",
        ],
        width=width,
        height=height,
        loglevel="info",
    )
    # showinfo also logs the first keyframe past the window, which -t then drops from the output.
    times = [
        start + offset
        for offset in map(float, SHOWINFO_PTS_TIME.findall(log))
        if 0 <= offset < stop - start
    ]
    if len(times) != len(frames):
        raise ValueError(
            f"FFmpeg reported {len(times)} keyframe timestamps for {len(frames)} frames"
        )
    return times, frames


def sample_frames(
    video_path: Path,
    start: float,
    stop: float,
    ffmpeg_path: str,
    *,
    interval: float,
    width: int,
    height: int,
    hardware: str | None,
    keep: Sequence[int] | None = None,
) -> tuple[list[float], list[bool], list[np.ndarray]]:
    """Every keyframe from `start` to `stop` seconds and, between keyframes, each frame at least `interval` seconds after the last one taken, with their absolute times and which are keyframes.

    hardware names a method from hardware_method to decode on, or None for the processor; both give the same frames.
    keep names samples by their position among those of a call with the same window and interval, which takes the same frames at any size; None keeps every sample, and an empty keep is not allowed.
    Unlike decode_keyframes this decodes every frame in the window.
    A timestamp count that disagrees with the decoded frames raises ValueError.
    """
    selection = _selection(interval)
    if keep is not None:
        selection += ",select=" + "+".join(f"eq(n\\,{index})" for index in keep)
    frames, log = _decode(
        ffmpeg_path,
        _sampling(
            video_path, start, stop, hardware, selection, _frame_filter(width, height)
        ),
        width=width,
        height=height,
        loglevel="info",
    )
    found = [
        (float(offset), key == b"1")
        for offset, key in SHOWINFO_KEYED_PTS_TIME.findall(log)
    ]
    if len(found) != len(frames):
        raise ValueError(
            f"FFmpeg reported {len(found)} sample timestamps for {len(frames)} frames"
        )
    # Decoding stops at packet times, so the last frame can be one shown just past the window.
    inside = sum(offset < stop - start for offset, _ in found)
    return (
        [start + offset for offset, _ in found[:inside]],
        [key for _, key in found[:inside]],
        frames[:inside],
    )


def sample_frame_pairs(
    video_path: Path,
    start: float,
    stop: float,
    ffmpeg_path: str,
    *,
    interval: float,
    small: tuple[int, int],
    large: tuple[int, int],
    hardware: str | None,
) -> Iterator[tuple[float, bool, np.ndarray, np.ndarray]]:
    """sample_frames' samples at two sizes from one decode, each as its absolute time, whether it is a keyframe, and its small and large frames, byte for byte what sample_frames gives at each size.

    Samples come as FFmpeg writes them, so a caller holds only the large frames it keeps; the large size must be at least as wide as the small.
    Failures raise as sample_frames' do, after the samples before them have come.
    """
    import numpy as np

    small_width, small_height = small
    width, height = large
    # split scales each decoded sample twice; both go out as one frame, the large on top and the small padded to its width, so one pipe carries them in step.
    process = _start(
        ffmpeg_path,
        _sampling(
            video_path,
            start,
            stop,
            hardware,
            _selection(interval),
            "split[a][b];"
            f"[a]{_frame_filter(small_width, small_height)},format=rgb24,pad={width}:{small_height}:0:0[s];"
            f"[b]{_frame_filter(width, height)},format=rgb24[l];[l][s]vstack",
        ),
        loglevel="info",
    )
    large_bytes = width * height * 3
    small_bytes = width * small_height * 3
    tail: deque[bytes] = deque(maxlen=FAILURE_LINES)
    found = 0
    shown: Queue[tuple[float, bool] | None] = Queue()
    timed_out = threading.Event()

    def read_log(stream: IO[bytes]) -> None:
        nonlocal found
        # FFmpeg logs each sample's line before writing its pixels, so a sample's line is always on its way when its frame is read.
        for line in stream:
            if line.strip():
                tail.append(line)
            if sample := SHOWINFO_KEYED_PTS_TIME.search(line):
                found += 1
                shown.put((float(sample[1]), sample[2] == b"1"))
        shown.put(None)

    def stop_running() -> None:
        timed_out.set()
        process.kill()

    read = leftover = 0
    finished = False
    with process:
        assert process.stdout is not None
        assert process.stderr is not None
        reader = threading.Thread(target=read_log, args=(process.stderr,))
        timer = threading.Timer(FFMPEG_TIMEOUT_SECONDS, stop_running)
        reader.start()
        timer.start()
        try:
            while large_frame := process.stdout.read(large_bytes):
                small_frame = process.stdout.read(small_bytes)
                if len(large_frame) + len(small_frame) < large_bytes + small_bytes:
                    leftover = len(large_frame) + len(small_frame)
                    break
                read += 1
                sample = shown.get()
                if sample is None:
                    break
                offset, key = sample
                # Decoding stops at packet times, so the last frame can be one shown just past the window.
                if offset < stop - start:
                    yield (
                        start + offset,
                        key,
                        np.frombuffer(small_frame, dtype=np.uint8).reshape(
                            small_height, width, 3
                        )[:, :small_width],
                        np.frombuffer(large_frame, dtype=np.uint8).reshape(
                            height, width, 3
                        ),
                    )
            else:
                finished = True
        finally:
            timer.cancel()
            # The caller stopped early or the output went wrong, so FFmpeg's remaining output has no reader.
            if not finished:
                process.kill()
            reader.join()
    if timed_out.is_set():
        raise _timed_out()
    if finished and process.returncode:
        raise _failure(b"".join(tail))
    if leftover:
        raise ValueError(
            f"FFmpeg returned incomplete RGB frames ({read * (large_bytes + small_bytes) + leftover} bytes)"
        )
    if found != read:
        raise ValueError(f"FFmpeg reported {found} sample timestamps for {read} frames")


def hardware_method(video_path: Path, ffmpeg_path: str) -> str | None:
    """The first of HARDWARE_METHODS that decodes this video's first frame on this machine, or None when none does and decoding stays on the processor.

    A named method that cannot start, for want of a device, a decoder for the codec, or access from a sandbox, fails or gives no frame here, where it would otherwise stop a whole decode.
    """
    for method in HARDWARE_METHODS:
        try:
            frames, _ = _decode(
                ffmpeg_path,
                [
                    "-nostats",
                    *_hardware_options(method),
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    f"{HARDWARE_DOWNLOAD},{_frame_filter(16, 16)}",
                ],
                width=16,
                height=16,
            )
        # A file FFmpeg cannot read fails the decode that follows with FFmpeg's own error, so here it only rules the method out.
        except (RuntimeError, ValueError):
            continue
        if frames:
            return method
    return None


def decode_frame(
    video_path: Path, timestamp: float, ffmpeg_path: str, *, width: int, height: int
) -> np.ndarray:
    """The first frame at or after timestamp, allowing for a time FFmpeg reported rounded up to the microsecond."""
    frames, _ = _decode(
        ffmpeg_path,
        [
            "-nostats",
            "-y",
            "-ss",
            str(max(0.0, timestamp - SHOWINFO_ROUNDING_SECONDS)),
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            _frame_filter(width, height),
        ],
        width=width,
        height=height,
    )
    return frames[0]


def decode_frames_after(
    video_path: Path,
    timestamps: Sequence[float],
    ffmpeg_path: str,
    *,
    width: int,
    height: int,
) -> dict[float, np.ndarray]:
    """The first frame at or after each timestamp as the file itself counts, which need not be from zero, leaving out a timestamp the file ends before.

    One pass decodes them all; the frames come back together, so the caller bounds their memory by how many it asks for.
    """
    # A frame is the first at or after a timestamp when the frame before it is earlier; the file's first frame has none before it.
    selected = "+".join(
        f"gte(t\\,{timestamp:.6f})*(isnan(prev_t)+lt(prev_t\\,{timestamp:.6f}))"
        for timestamp in timestamps
    )
    frames, log = _decode(
        ffmpeg_path,
        [
            *BULK_DECODE_OPTIONS,
            "-copyts",
            "-i",
            str(video_path),
            "-vf",
            f"select={selected},showinfo,{_frame_filter(width, height)}",
            "-fps_mode",
            "passthrough",
            "-frames:v",
            str(len(timestamps)),
        ],
        width=width,
        height=height,
        loglevel="info",
    )
    times = list(map(float, SHOWINFO_PTS_TIME.findall(log)))
    if len(times) != len(frames):
        raise ValueError(
            f"FFmpeg reported {len(times)} timestamps for {len(frames)} frames"
        )
    # Timestamps closer together than the frames share one.
    indexes = {
        timestamp: bisect_left(times, timestamp - SHOWINFO_ROUNDING_SECONDS)
        for timestamp in timestamps
    }
    return {
        timestamp: frames[index]
        for timestamp, index in indexes.items()
        if index < len(frames)
    }


def _frame_filter(width: int, height: int) -> str:
    return f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black"


def _selection(interval: float) -> str:
    return (
        f"select=eq(key\\,1)+isnan(prev_selected_t)+gte(t-prev_selected_t\\,{interval})"
    )


def _sampling(
    video_path: Path,
    start: float,
    stop: float,
    hardware: str | None,
    selection: str,
    scaling: str,
) -> list[str]:
    """Arguments that decode every frame from `start` to `stop` seconds and pass those selection takes through scaling."""
    return [
        *BULK_DECODE_OPTIONS,
        *_hardware_options(hardware),
        "-ss",
        str(start),
        # As an output option -t would wait for an output frame past the window, which a selection may never let through, so FFmpeg would decode to the end of the file.
        "-t",
        str(stop - start),
        "-i",
        str(video_path),
        "-vf",
        f"{selection},{HARDWARE_DOWNLOAD + ',' if hardware else ''}showinfo,{scaling}",
        "-fps_mode",
        "passthrough",
    ]


def _hardware_options(hardware: str | None) -> list[str]:
    if hardware is None:
        return []
    return ["-hwaccel", hardware, "-hwaccel_output_format", HARDWARE_METHODS[hardware]]


def _decode(
    ffmpeg_path: str,
    arguments: list[str],
    *,
    width: int,
    height: int,
    loglevel: str = "error",
) -> tuple[list[np.ndarray], bytes]:
    """The RGB frames and FFmpeg's log; `arguments` scales them to the size.

    Each frame is read into its own buffer as FFmpeg writes it, since collecting the whole output before splitting it holds every frame twice.
    """
    process = _start(ffmpeg_path, arguments, loglevel=loglevel)
    with process, ThreadPoolExecutor(2) as readers:
        assert process.stdout is not None
        assert process.stderr is not None
        # Both pipes drain at once, since FFmpeg stops writing frames while its log pipe is full.
        frames = readers.submit(_read_frames, process.stdout, width, height)
        log = readers.submit(process.stderr.read)
        # FFmpeg closes both pipes as it exits, so the readers finishing marks the run's end; Popen.wait with a timeout would instead poll on a sleep that grows to 50 ms, a delay each single-frame decode would pay.
        if wait([frames, log], timeout=FFMPEG_TIMEOUT_SECONDS).not_done:
            process.kill()
            raise _timed_out()
    if process.returncode:
        raise _failure(log.result())
    return frames.result(), log.result()


def _start(
    ffmpeg_path: str, arguments: list[str], *, loglevel: str
) -> subprocess.Popen[bytes]:
    """FFmpeg writing raw RGB frames to stdout and its log to stderr."""
    try:
        return subprocess.Popen(  # noqa: S603 -- The executable and arguments are assembled by local media callers.
            [
                ffmpeg_path,
                "-hide_banner",
                "-loglevel",
                loglevel,
                *arguments,
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as error:
        raise RuntimeError(f"Could not start FFmpeg frame decoding: {error}") from error


def _failure(log: bytes) -> RuntimeError:
    # Info-level keyframe runs log every frame, so only the final lines go into the message.
    lines = log.decode(errors="replace").strip().splitlines()
    return RuntimeError(
        "\n".join(lines[-FAILURE_LINES:]) or "FFmpeg frame decoding failed"
    )


def _timed_out() -> RuntimeError:
    return RuntimeError(
        f"FFmpeg frame decoding timed out after {FFMPEG_TIMEOUT_SECONDS} seconds"
    )


def _read_frames(stream: IO[bytes], width: int, height: int) -> list[np.ndarray]:
    import numpy as np

    frame_bytes = height * width * 3
    frames: list[np.ndarray] = []
    while chunk := stream.read(frame_bytes):
        if len(chunk) < frame_bytes:
            raise ValueError(
                f"FFmpeg returned incomplete RGB frames ({len(frames) * frame_bytes + len(chunk)} bytes)"
            )
        frames.append(np.frombuffer(chunk, dtype=np.uint8).reshape(height, width, 3))
    return frames


def range_fault(path: Path, kinds: list[str], seconds: float) -> str | None:
    """Why the file does not hold `seconds` of every kind of stream in kinds, `video` or `audio`, worded to follow its name, or None when it does."""
    try:
        lengths = stream_seconds(path)
    except subprocess.CalledProcessError:
        return "is unreadable"
    # Nothing at all fails even a range shorter than the allowance.
    shortest = max(0.0, seconds - RANGE_SHORTFALL_SECONDS)
    for kind in kinds:
        held = lengths.get(kind, 0.0)
        if held <= shortest:
            return f"holds {held:g} of {seconds:g} seconds of {kind}"
    return None


def stream_seconds(path: Path) -> dict[str, float]:
    """The length of each kind of stream the mp4 or m4a holds; a stream without packets states none and counts as empty, as any in WebM would."""
    probed = run_ffmpeg(
        "ffprobe",
        ["-show_entries", "stream=codec_type,duration", "-of", "json", str(path)],
    )
    return {
        stream["codec_type"]: float(stream.get("duration", 0))
        for stream in json.loads(probed.stdout)["streams"]
    }


def picture_size(path: Path) -> tuple[int, int]:
    """The width and height of the file's first video stream."""
    stream = _video_stream(path, "width,height")
    return stream["width"], stream["height"]


def frame_rate(path: Path) -> float:
    """The picture's nominal frames per second to the thousandth, such as 59.94 for YouTube's 60000/1001; the average over a short range drifts by a few thousandths."""
    numerator, denominator = _video_stream(path, "r_frame_rate")["r_frame_rate"].split(
        "/"
    )
    return round(int(numerator) / int(denominator), 3)


def _video_stream(path: Path, entries: str) -> dict[str, Any]:
    probed = run_ffmpeg(
        "ffprobe",
        [
            "-select_streams",
            "v:0",
            "-show_entries",
            f"stream={entries}",
            "-of",
            "json",
            str(path),
        ],
    )
    return json.loads(probed.stdout)["streams"][0]


def decode_audio(audio_path: Path) -> np.ndarray:
    """ffmpeg reads the file itself because some containers cannot be decoded from a pipe, which is how transformers would feed it."""
    import numpy as np

    try:
        decoded = run_ffmpeg(
            "ffmpeg",
            [
                "-nostdin",
                "-i",
                str(audio_path),
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "-f",
                "f32le",
                "-",
            ],
        )
    except subprocess.CalledProcessError as error:
        detail = error.stderr.decode(errors="replace").strip()
        raise RuntimeError(
            f"ffmpeg could not decode audio for speech-to-text: {detail}"
        ) from error
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"ffmpeg audio decoding timed out after {FFMPEG_TIMEOUT_SECONDS} seconds"
        ) from error
    samples = np.frombuffer(decoded.stdout, dtype=np.float32)
    if not len(samples):
        raise ValueError("Audio for speech-to-text is empty")
    return samples
