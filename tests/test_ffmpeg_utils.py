"""FFmpeg subprocess helpers and their failures."""

import io
import subprocess
import threading

import numpy as np
import pytest

from youtube_toolkit import ffmpeg_utils


def test_decode_audio_keeps_mono_pcm_options_and_float32_samples(
    monkeypatch, tmp_path
) -> None:
    samples = np.array([0.0, 0.25, -0.5], dtype=np.float32)
    calls = []

    def run(command, *, capture_output, check, timeout):
        assert capture_output is True
        assert check is True
        assert timeout == ffmpeg_utils.FFMPEG_TIMEOUT_SECONDS == 600
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, samples.tobytes(), b"")

    monkeypatch.setattr(ffmpeg_utils.subprocess, "run", run)
    path = tmp_path / "audio.webm"
    decoded = ffmpeg_utils.decode_audio(path)
    (command,) = calls
    assert command[:4] == ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    assert "-nostdin" in command
    assert command[command.index("-i") + 1] == str(path)
    assert command[command.index("-ac") + 1] == "1"
    assert command[command.index("-ar") + 1] == "16000"
    assert command[command.index("-f") + 1] == "f32le"
    assert command[-1] == "-"
    assert "-vf" not in command
    assert "-threads" not in command
    assert decoded.dtype == np.float32
    assert np.array_equal(decoded, samples)


def test_decode_audio_rejects_empty_pcm(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        ffmpeg_utils,
        "run_ffmpeg",
        lambda *_args, **_kwargs: subprocess.CompletedProcess([], 0, b"", b""),
    )
    with pytest.raises(ValueError, match="Audio for speech-to-text is empty"):
        ffmpeg_utils.decode_audio(tmp_path / "audio.webm")


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (
            subprocess.CalledProcessError(1, ["ffmpeg"], stderr=b"invalid audio"),
            "ffmpeg could not decode audio for speech-to-text: invalid audio",
        ),
        (
            subprocess.TimeoutExpired(["ffmpeg"], timeout=600),
            "ffmpeg audio decoding timed out after 600 seconds",
        ),
    ],
)
def test_decode_audio_preserves_context_on_subprocess_failure(
    monkeypatch, tmp_path, error, message
) -> None:
    def fail(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(ffmpeg_utils.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match=message):
        ffmpeg_utils.decode_audio(tmp_path / "audio.webm")


def showinfo_log(*offsets: float) -> bytes:
    return b"".join(
        f"[Parsed_showinfo_0 @ 0x1] n:{n} pts:{n} pts_time:{offset} duration:1\n".encode()
        for n, offset in enumerate(offsets)
    )


def fake_ffmpeg(
    monkeypatch,
    output: bytes = b"",
    log: bytes = b"",
    *,
    returncode: int = 0,
    start_error: Exception | None = None,
    hangs: bool = False,
) -> list[list[str]]:
    """Replace subprocess.Popen with an FFmpeg that writes output and log and exits with returncode, or with hangs keeps its log open until killed; returns the commands it ran."""
    commands: list[list[str]] = []

    class Log(io.BytesIO):
        def __init__(self, killed: threading.Event) -> None:
            super().__init__(log)
            self.killed = killed

        def read(self, size: int | None = -1) -> bytes:
            if hangs:
                self.killed.wait()
            return super().read(size)

    class Process:
        def __init__(self, command, *, stdout, stderr) -> None:
            if start_error is not None:
                raise start_error
            commands.append(command)
            self.killed = threading.Event()
            self.stdout = io.BytesIO(output)
            self.stderr = Log(self.killed)
            self.returncode = None

        def __enter__(self):
            return self

        def __exit__(self, *_exc) -> None:
            self.returncode = -9 if self.killed.is_set() else returncode

        def kill(self) -> None:
            self.killed.set()

    monkeypatch.setattr(ffmpeg_utils.subprocess, "Popen", Process)
    return commands


def test_decode_keyframes_skips_other_frames_and_keeps_window_timestamps(
    monkeypatch, tmp_path
) -> None:
    pixels = np.zeros((2, 540, 960, 3), dtype=np.uint8)
    calls = fake_ffmpeg(monkeypatch, pixels.tobytes(), showinfo_log(1.5, 6.5, 11.5))
    times, frames = ffmpeg_utils.decode_keyframes(
        tmp_path / "v.mp4", 60, 70, "/resolved/ffmpeg", width=960, height=540
    )
    (command,) = calls
    assert command[command.index("-loglevel") + 1] == "info"
    assert command[command.index("-bsf:v") + 1] == "noise=drop=not(key)"
    assert command.index("-bsf:v") < command.index("-i")
    assert command[command.index("-vf") + 1].startswith("showinfo,scale=960:540")
    assert command[command.index("-fps_mode") + 1] == "passthrough"
    assert command[command.index("-threads") + 1] == str(ffmpeg_utils.FFMPEG_THREADS)
    assert command[command.index("-ss") + 1] == "60"
    assert command.index("-ss") < command.index("-i")
    assert command[command.index("-t") + 1] == "10"
    assert command[command.index("-pix_fmt") + 1] == "rgb24"
    assert times == [61.5, 66.5]
    assert np.stack(frames).shape == pixels.shape


def test_sample_frames_bound_decoding_to_the_window_and_take_kept_positions(
    monkeypatch, tmp_path
) -> None:
    pixels = np.zeros((3, 180, 320, 3), dtype=np.uint8)
    log = b"".join(
        f"[Parsed_showinfo_2 @ 0x1] n:{n} pts:{n} pts_time:{offset} duration:1 iskey:{key} type:I\n".encode()
        for n, (offset, key) in enumerate([(0.0, 1), (0.25, 0), (10.02, 0)])
    )
    calls = fake_ffmpeg(monkeypatch, pixels.tobytes(), log)
    times, keys, frames = ffmpeg_utils.sample_frames(
        tmp_path / "v.mp4",
        60,
        70,
        "ffmpeg",
        interval=0.25,
        width=320,
        height=180,
        hardware=None,
        keep=[4, 9],
    )
    (command,) = calls
    assert "-hwaccel" not in command
    assert command.index("-ss") < command.index("-t") < command.index("-i")
    assert command[command.index("-t") + 1] == "10"
    assert command[command.index("-vf") + 1].startswith(
        "select=eq(key\\,1)+isnan(prev_selected_t)+gte(t-prev_selected_t\\,0.25),select=eq(n\\,4)+eq(n\\,9),showinfo,"
    )
    assert times == [60.0, 60.25]
    assert keys == [True, False]
    assert np.stack(frames).shape == (2, 180, 320, 3)


def stacked_samples(count: int) -> bytes:
    """Samples as sample_frame_pairs reads them: an 8x4 large frame of sevens over a 3x2 small one of nines padded to 8 wide."""
    small = np.zeros((2, 8, 3), dtype=np.uint8)
    small[:, :3] = 9
    return (np.full((4, 8, 3), 7, dtype=np.uint8).tobytes() + small.tobytes()) * count


def test_sample_frame_pairs_split_each_stacked_sample_within_the_window(
    monkeypatch, tmp_path
) -> None:
    log = b"".join(
        f"[Parsed_showinfo_1 @ 0x1] n:{n} pts:{n} pts_time:{offset} duration:1 iskey:{key} type:I\n".encode()
        for n, (offset, key) in enumerate([(0.0, 1), (0.25, 0), (10.02, 0)])
    )
    calls = fake_ffmpeg(monkeypatch, stacked_samples(3), log)

    samples = list(
        ffmpeg_utils.sample_frame_pairs(
            tmp_path / "v.mp4",
            60,
            70,
            "ffmpeg",
            interval=0.25,
            small=(3, 2),
            large=(8, 4),
            hardware="cuda",
        )
    )

    (command,) = calls
    hwaccel = command.index("-hwaccel")
    assert command[hwaccel : hwaccel + 4] == [
        "-hwaccel",
        "cuda",
        "-hwaccel_output_format",
        "cuda",
    ]
    assert hwaccel < command.index("-i")
    graph = command[command.index("-vf") + 1]
    assert graph.startswith("select=eq(key\\,1)+isnan(prev_selected_t)")
    # Only the selected samples leave the device.
    assert "0.25),hwdownload,format=nv12|p010le,showinfo,split[a][b]" in graph
    assert graph.endswith("[l][s]vstack")
    assert [(time, key) for time, key, _, _ in samples] == [
        (60.0, True),
        (60.25, False),
    ]
    for _, _, small, large in samples:
        assert small.shape == (2, 3, 3)
        assert (small == 9).all()
        assert large.shape == (4, 8, 3)
        assert (large == 7).all()


def test_sample_frame_pairs_reject_timestamp_count_mismatch(
    monkeypatch, tmp_path
) -> None:
    fake_ffmpeg(monkeypatch, stacked_samples(2), b"")
    samples = ffmpeg_utils.sample_frame_pairs(
        tmp_path / "v.mp4",
        0,
        10,
        "ffmpeg",
        interval=0.25,
        small=(3, 2),
        large=(8, 4),
        hardware=None,
    )
    with pytest.raises(ValueError, match="0 sample timestamps for 1 frames"):
        list(samples)


@pytest.mark.parametrize(
    ("outcomes", "method"),
    [
        (
            {
                "cuda": RuntimeError("Device creation failed"),
                "videotoolbox": 0,
                "d3d11va": 1,
            },
            "d3d11va",
        ),
        ({"cuda": 1}, "cuda"),
        ({}, None),
    ],
)
def test_hardware_method_takes_the_first_method_that_decodes_a_frame(
    monkeypatch, tmp_path, outcomes, method
) -> None:
    """Each method in outcomes fails with its error or gives that many frames, and every other method fails."""
    tried: list[str] = []

    def decode(ffmpeg_path, arguments, *, width, height):
        hwaccel = arguments[arguments.index("-hwaccel") + 1]
        tried.append(hwaccel)
        assert arguments.index("-hwaccel_output_format") < arguments.index("-i")
        assert arguments[arguments.index("-vf") + 1].startswith(
            "hwdownload,format=nv12|p010le,"
        )
        outcome = outcomes.get(hwaccel, RuntimeError("Unrecognized hwaccel"))
        if isinstance(outcome, Exception):
            raise outcome
        return [np.zeros((height, width, 3), dtype=np.uint8)] * outcome, b""

    monkeypatch.setattr(ffmpeg_utils, "_decode", decode)

    assert ffmpeg_utils.hardware_method(tmp_path / "v.mp4", "ffmpeg") == method
    order = ["cuda", "videotoolbox", "d3d11va", "vaapi"]
    assert tried == (order[: order.index(method) + 1] if method else order)


def test_decode_keyframes_rejects_timestamp_count_mismatch(
    monkeypatch, tmp_path
) -> None:
    pixels = np.zeros((2, 540, 960, 3), dtype=np.uint8)
    fake_ffmpeg(monkeypatch, pixels.tobytes(), showinfo_log(1.5))
    with pytest.raises(ValueError, match="1 keyframe timestamps for 2 frames"):
        ffmpeg_utils.decode_keyframes(
            tmp_path / "v.mp4", 0, 10, "ffmpeg", width=960, height=540
        )


def test_decode_keyframes_rejects_truncated_rgb(monkeypatch, tmp_path) -> None:
    fake_ffmpeg(monkeypatch, b"bad")
    with pytest.raises(ValueError, match="incomplete RGB"):
        ffmpeg_utils.decode_keyframes(
            tmp_path / "v.mp4", 0, 10, "ffmpeg", width=960, height=540
        )


@pytest.mark.parametrize(
    ("ffmpeg", "message"),
    [
        (
            {"hangs": True},
            "FFmpeg frame decoding timed out",
        ),
        (
            {"start_error": OSError("cannot execute")},
            "Could not start FFmpeg frame decoding",
        ),
        (
            {"returncode": 1, "log": b"frame 1\nInvalid data found\n"},
            "^frame 1\nInvalid data found$",
        ),
    ],
)
def test_decode_keyframes_failures_become_user_facing_runtime_errors(
    monkeypatch, tmp_path, ffmpeg, message
) -> None:
    monkeypatch.setattr(ffmpeg_utils, "FFMPEG_TIMEOUT_SECONDS", 0.05)
    fake_ffmpeg(monkeypatch, **ffmpeg)
    with pytest.raises(RuntimeError, match=message):
        ffmpeg_utils.decode_keyframes(
            tmp_path / "v.mp4", 0, 10, "ffmpeg", width=960, height=540
        )
