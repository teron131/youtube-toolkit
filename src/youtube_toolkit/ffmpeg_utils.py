"""Decode video keyframes or single frames into RGB arrays and audio into mono PCM, and judge whether a cut range arrived whole, through bounded FFmpeg subprocesses.

NumPy loads only when decoding is requested, keeping imports usable without the optional media dependencies.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

# Decoding a two-hour video's keyframes or audio track takes well under a minute, so ten minutes means FFmpeg is stuck.
FFMPEG_TIMEOUT_SECONDS = 10 * 60
FFMPEG_THREADS = min(4, os.process_cpu_count() or 1)
# showinfo logs one line per frame: `[Parsed_showinfo_0 @ ADDRESS] n:N pts:PTS pts_time:SECONDS ...` → `SECONDS`.
SHOWINFO_PTS_TIME = re.compile(rb"Parsed_showinfo[^\n]*?pts_time:\s*(-?[0-9.]+)")
SAMPLE_RATE = 16_000
# YouTube gives a video's length in whole seconds, so a range that runs to the end can come out up to a second short.
RANGE_SHORTFALL_SECONDS = 1.0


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
) -> tuple[list[float], np.ndarray]:
    """Decode only keyframes, which need no earlier frames, so cost follows how many there are rather than every frame in the window.

    Timestamps are absolute seconds read from FFmpeg's showinfo log.
    A timestamp count that disagrees with the decoded frames raises ValueError.
    """
    completed = _run_video_ffmpeg(
        ffmpeg_path,
        [
            "-nostats",
            "-threads",
            str(FFMPEG_THREADS),
            "-filter_threads",
            "1",
            "-y",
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
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        loglevel="info",
    )
    frames = _rgb_frames(completed.stdout, width, height)
    # showinfo also logs the first keyframe past the window, which -t then drops from the output.
    times = [
        start + offset
        for offset in map(float, SHOWINFO_PTS_TIME.findall(completed.stderr))
        if 0 <= offset < stop - start
    ]
    if len(times) != len(frames):
        raise ValueError(
            f"FFmpeg reported {len(times)} keyframe timestamps for {len(frames)} frames"
        )
    return times, frames


def decode_frame(
    video_path: Path, timestamp: float, ffmpeg_path: str, *, width: int, height: int
) -> np.ndarray:
    """The frame at a keyframe's timestamp, or the next frame when float rounding puts the seek just past it."""
    completed = _run_video_ffmpeg(
        ffmpeg_path,
        [
            "-nostats",
            "-y",
            "-ss",
            str(timestamp),
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            _frame_filter(width, height),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
    )
    return _rgb_frames(completed.stdout, width, height)[0]


def _frame_filter(width: int, height: int) -> str:
    return f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black"


def _run_video_ffmpeg(
    ffmpeg_path: str, arguments: list[str], *, loglevel: str = "error"
) -> subprocess.CompletedProcess[bytes]:
    try:
        return run_ffmpeg(ffmpeg_path, arguments, loglevel=loglevel)
    except subprocess.CalledProcessError as error:
        # Info-level keyframe runs log every frame, and FFmpeg reports the failure in the final lines.
        lines = error.stderr.decode(errors="replace").strip().splitlines()
        raise RuntimeError(
            "\n".join(lines[-5:]) or "FFmpeg vision processing failed"
        ) from error
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"FFmpeg vision processing timed out after {FFMPEG_TIMEOUT_SECONDS} seconds"
        ) from error
    except OSError as error:
        raise RuntimeError(
            f"Could not start FFmpeg vision processing: {error}"
        ) from error


def _rgb_frames(output: bytes, width: int, height: int) -> np.ndarray:
    import numpy as np

    pixels = np.frombuffer(output, dtype=np.uint8)
    frame_bytes = height * width * 3
    if pixels.size % frame_bytes:
        raise ValueError(f"FFmpeg returned incomplete RGB frames ({pixels.size} bytes)")
    return pixels.reshape(-1, height, width, 3)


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
