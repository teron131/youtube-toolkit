"""Subprocess adapter that owns every yt-dlp command.

Metadata, search, and listing responses are saved as records when fetched; records are never read back.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
import json
from pathlib import Path
import re
import subprocess
import sys
from threading import Event
from typing import Any
from urllib.parse import unquote, urlencode, urlparse

from ..artifacts import write_record
from ..execution import PROGRESS_PREFIX, machine_slot, retry_transient, step
from ..ffmpeg_utils import range_fault
from ..identity import (
    VideoRef,
    normalize_youtube_url,
    require_matching_video_id,
    require_video_id,
)
from .pieces import PieceStream, open_stream

SEARCH_SORT_PARAMS = {
    "relevance": "EgIQAQ==",  # videos only
    "popularity": "CAMSAhAB",  # videos only, most viewed first
}
STT_AUDIO_FORMAT_SELECTOR = "bestaudio[ext=m4a]/bestaudio[ext=mp4]/bestaudio[ext=aac]"
# YouTube's sound comes at about 128 kbps AAC and its only other level is about 50 kbps, so the m4a stream is always the best that plays everywhere; plain bestaudio would take the Opus stream instead.
DOWNLOAD_AUDIO_FORMAT = "bestaudio[ext=m4a]"
# Video streams rank SDR first, since HDR footage looks washed out beside SDR in an edit unless it is tone-mapped, then by height and frame rate, then VP9 over other codecs, then by bits per second. VP9 runs smaller than H.264 for about the same picture and decodes faster than AV1; a size with no VP9, such as some 8K streams, falls to the next codec.
VIDEO_FORMAT_SORT = "+hdr,res,fps,vcodec:vp9,vbr"
# ffmpeg cuts a range from one open-ended request, which YouTube throttles to about playback speed, so it asks in bounded requests of the size yt-dlp's own YouTube downloads use.
RANGE_REQUEST_BYTES = 10 * 1024 * 1024
# ffmpeg, which only ranges go through, copies a range from the keyframe before its start. An mp4 marks that lead-in to be skipped, while WebM, which VP9 without sound arrives in, plays it and so puts every frame seconds late.
SILENT_RANGE_CONTAINER = ("--downloader-args", "ffmpeg_o:-f mp4")
# yt-dlp writes `SECTION_START PATH` for each clip it saves: `75 /DIR/75.mp4`.
CLIP_PRINT_TEMPLATE = "after_move:%(section_start)s %(filepath)s"
AUDIO_PRINT_TEMPLATE = "after_move:%(filepath)s"
# A metadata, search, or listing request that takes over a minute is stuck.
YTDLP_REQUEST_TIMEOUT_SECONDS = 60
MAX_CONCURRENT_METADATA_FETCHES = 8
# Every toolkit process with the same temporary directory shares these, because agents run many commands at once and a lookup that solves YouTube's player challenge takes about 400 MB with its Deno process.
MAX_YTDLP_PROCESSES = 8
# Sized for a two-hour 720p video at YouTube's slowest observed download rate.
YTDLP_DOWNLOAD_TIMEOUT_SECONDS = 10 * 60
# YouTube refuses requests in short bursts, so a refused process is retried after growing pauses.
FORBIDDEN_RETRIES = 3
FORBIDDEN_BACKOFF_SECONDS = 5.0
# yt-dlp's words for YouTube refusing the machine: "Sign in to confirm you're not a bot", "The current session has been rate-limited by YouTube for up to an hour", and "YouTube is requiring a captcha challenge".
BLOCK_SIGNS = ("not a bot", "rate-limited by YouTube", "captcha challenge")
INCOMPLETE_RETRIES = 2
INCOMPLETE_BACKOFF_SECONDS = 5.0
# YouTube marks machine-translated caption tracks with a tlang query parameter.
TRANSLATED_TRACK_URL = re.compile(r"[?&]tlang=")
# yt-dlp runs as a module of this interpreter, so the installed package version is the one used.
YTDLP_COMMAND = (sys.executable, "-m", "yt_dlp", "--no-cache-dir")
# yt-dlp by default keeps the pages it has when YouTube leaves one out of a listing or the comments, and only warns.
REQUIRE_EVERY_PAGE = "youtube:raise_incomplete_data"
# Downloads print yt-dlp's own progress lines, which go to stdout, so a download's stdout is this process's stderr: `youtube: 1280x720  45.0% of  312.00MiB at   12.00MiB/s ETA 00:20` every few seconds.
PROGRESS_ARGUMENTS = (
    "--progress",
    "--newline",
    "--progress-delta",
    "5",
    "--progress-template",
    f"download:{PROGRESS_PREFIX}%(info.resolution)s %(progress._default_template)s",
)
STDERR_DESCRIPTOR = 2


class YtDlpForbidden(RuntimeError): ...


class BlockedByYouTube(RuntimeError):
    """YouTube refuses every lookup from this machine, rather than one video, until it lets up by itself."""

    def __init__(self) -> None:
        super().__init__(
            "YouTube is refusing lookups from this machine, as it does for up to an hour or more after too many; wait before trying again"
        )


class IncompleteDownload(RuntimeError): ...


def lookup_warning(failures: dict[str, Exception], *, attempted: int) -> str:
    video_id, error = next(iter(failures.items()))
    return f"{len(failures)} of {attempted} video lookups failed, so videos may be missing; {video_id}: {error}"


def media_streams(height: int | None) -> list[str]:
    """The kinds of stream in what `download_media` saves."""
    return ["audio"] if height is None else ["video", "audio"]


class _StreamMetadata(dict[str, Any]):
    """A metadata reply whose lookup solved YouTube's player challenge."""


def metadata_has_streams(metadata: dict[str, Any]) -> bool:
    """Whether `metadata` is a `YtDlpClient.metadata` reply with stream addresses; a copy of one is a plain dict and reads False, which costs only another lookup."""
    return isinstance(metadata, _StreamMetadata)


class YtDlpClient:
    """Once YouTube blocks one lookup, the client's others raise BlockedByYouTube without asking again."""

    def __init__(self) -> None:
        self._blocked = Event()

    def metadata(self, video_ref: VideoRef, *, streams: bool = True) -> dict[str, Any]:
        """A reply for a different or missing ID raises before recording; matching replies are recorded without machine-translated caption tracks.

        Without `streams`, yt-dlp skips YouTube's player challenge and the Deno process that solves it, so formats that need the challenge are missing, possibly all of them, and the response is unfit for downloads; titles, dates, counts, chapters, and captions are unaffected.
        """
        video_id = require_video_id(video_ref)
        result = self._json(
            [
                *YTDLP_COMMAND,
                "-J",
                "--skip-download",
                "--sponsorblock-mark",
                "default",
                *(
                    []
                    if streams
                    else [
                        "--extractor-args",
                        "youtube:player_skip=js",
                        "--ignore-no-formats-error",
                    ]
                ),
                normalize_youtube_url(video_ref),
            ],
            namespace="metadata",
            identifier=video_id,
            error_message="yt-dlp metadata request failed",
            prepare=partial(_prepare_metadata, video_id),
        )
        return _StreamMetadata(result) if streams else result

    def comments(self, video_ref: VideoRef, *, limit: int) -> dict[str, Any]:
        """The extractor arguments fetch up to `limit` Top-sorted comments and no replies, and skip the player challenge, since nothing reads the formats, so a video left with none still yields its comments.

        The response is not recorded here; the comment workflow records a lean copy.
        """
        return self._request(
            [
                *YTDLP_COMMAND,
                "--ignore-config",
                "-J",
                "--skip-download",
                "--no-playlist",
                "--write-comments",
                "--extractor-args",
                f"{REQUIRE_EVERY_PAGE};comment_sort=top;max_comments={limit},all,0,0,1;player_skip=js",
                "--ignore-no-formats-error",
                normalize_youtube_url(video_ref),
            ],
            error_message="yt-dlp comments request failed",
        )

    def search(
        self,
        query: str,
        *,
        fetch: int,
        sort: str,
    ) -> dict[str, Any]:
        search_params = {
            "search_query": query,
            "sp": SEARCH_SORT_PARAMS[sort],
        }
        search_url = f"https://www.youtube.com/results?{urlencode(search_params)}"
        return self._json(
            [
                *YTDLP_COMMAND,
                "--quiet",
                "--no-warnings",
                "--dump-single-json",
                "--flat-playlist",
                "--extractor-args",
                REQUIRE_EVERY_PAGE,
                "--playlist-end",
                str(fetch),
                search_url,
            ],
            namespace="searches",
            identifier=query,
            error_message="yt-dlp search query failed",
        )

    def channel_videos(self, channel_url: str, *, last: int) -> dict[str, Any]:
        channel_path = urlparse(channel_url).path.rstrip("/").removesuffix("/videos")
        return self._json(
            [
                *YTDLP_COMMAND,
                "--quiet",
                "--no-warnings",
                "--dump-single-json",
                "--flat-playlist",
                "--extractor-args",
                REQUIRE_EVERY_PAGE,
                "--playlist-end",
                str(last),
                channel_url,
            ],
            namespace="channels",
            identifier=unquote(channel_path.rsplit("/", 1)[-1]),
            error_message="yt-dlp channel query failed",
        )

    def download_transcription_audio(
        self, metadata: dict[str, Any], directory: Path
    ) -> Path:
        """Saves the sound in directory, which the caller removes along with any partial files."""
        step("downloading the sound")
        saved = directory / "saved.txt"
        return _download(
            [
                *YTDLP_COMMAND,
                "--quiet",
                "--no-warnings",
                "--format",
                STT_AUDIO_FORMAT_SELECTOR,
                "--output",
                str(Path(_literal_template(directory)) / "audio.%(ext)s"),
                "--print-to-file",
                AUDIO_PRINT_TEMPLATE,
                _literal_template(saved),
            ],
            metadata,
            action="audio download",
            timeout_seconds=YTDLP_DOWNLOAD_TIMEOUT_SECONDS,
            collect=partial(_saved_audio, saved),
        )

    def download_media(
        self,
        metadata: dict[str, Any],
        path: Path,
        *,
        height: int | None,
        section: tuple[float, float] | None,
        overwrite: bool,
        timeout_seconds: int,
    ) -> None:
        """Writes an mp4 with sound no taller than `height`, or with None the m4a sound alone, keeping only `section` in seconds when given, opened on the first frame at or after its start; a section that keeps arriving with a stream missing or cut short is deleted and raises."""
        command = [
            *YTDLP_COMMAND,
            "--quiet",
            "--no-warnings",
            *(
                ["--format", DOWNLOAD_AUDIO_FORMAT]
                if height is None
                else _video_format_arguments(height, sound=True)
            ),
            "--output",
            _literal_template(path),
            *_range_arguments([] if section is None else [section]),
        ]
        if overwrite:
            command.append("--force-overwrites")
        if height is not None:
            command += ["--merge-output-format", "mp4"]
        step(
            "downloading the sound"
            if height is None
            else f"downloading the {height}p video"
        )
        _download(
            command,
            metadata,
            action="download",
            timeout_seconds=timeout_seconds,
            collect=partial(_require_file, path, media_streams(height), section),
        )

    def download_silent_video(
        self,
        metadata: dict[str, Any],
        path: Path,
        *,
        height: int,
        section: tuple[float, float] | None,
        max_bytes: int | None,
        timeout_seconds: int,
    ) -> None:
        """Writes the picture alone no taller than `height`, keeping only `section` in seconds when given, opened on the first frame at or after its start; a section that keeps arriving cut short, or a file over max_bytes, is deleted and raises."""
        path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            *YTDLP_COMMAND,
            "--quiet",
            "--no-warnings",
            "--concurrent-fragments",
            "1",
            *_video_format_arguments(height, sound=False),
            "--output",
            _literal_template(path),
            *_range_arguments([] if section is None else [section]),
            *SILENT_RANGE_CONTAINER,
        ]
        # yt-dlp judges --max-filesize by the whole stream, which would refuse a short section of a long video, so a section is checked only once saved.
        if max_bytes is not None and section is None:
            command += ["--max-filesize", str(max_bytes)]
        step("downloading the %dp picture without sound", height)
        _download(
            command,
            metadata,
            action="video download",
            timeout_seconds=timeout_seconds,
            collect=partial(_require_file, path, ["video"], section),
        )
        if max_bytes is not None and path.stat().st_size > max_bytes:
            path.unlink()
            raise RuntimeError(f"yt-dlp video download exceeded {max_bytes} bytes")

    def picture_stream(self, metadata: dict[str, Any], *, height: int) -> PieceStream:
        """The stream that `download_silent_clips` takes its picture from, to read piece by piece; one that cannot be read so raises UnreadableStream."""
        step("finding the %dp picture's pieces", height)
        picked = _run(
            [
                *YTDLP_COMMAND,
                "--quiet",
                "--no-warnings",
                *_video_format_arguments(height, sound=False),
                "--print",
                "%(format_id)s",
                "--load-info-json",
                "-",
            ],
            action="format choice",
            timeout_seconds=YTDLP_REQUEST_TIMEOUT_SECONDS,
            stdin=json.dumps(metadata),
        ).stdout.strip()
        return open_stream(
            next(
                stream_format
                for stream_format in metadata["formats"]
                if stream_format["format_id"] == picked
            )
        )

    def download_silent_clips(
        self,
        metadata: dict[str, Any],
        directory: Path,
        *,
        height: int,
        sections: list[tuple[float, float]],
        timeout_seconds: int,
    ) -> list[Path]:
        """Writes the picture alone of each section in seconds, no taller than `height`, as its own clip in directory, all in one yt-dlp run; clips come back in sections' order, each opened on the first frame at or after its start; a clip that keeps arriving empty or cut short raises."""
        directory.mkdir(parents=True, exist_ok=True)
        step("downloading %d short %dp clips", len(sections), height)
        saved = directory / "saved.txt"
        return _download(
            [
                *YTDLP_COMMAND,
                "--quiet",
                "--no-warnings",
                *_video_format_arguments(height, sound=False),
                "--output",
                str(Path(_literal_template(directory)) / "%(section_start)s.mp4"),
                "--print-to-file",
                CLIP_PRINT_TEMPLATE,
                _literal_template(saved),
                *_range_arguments(sections),
                *SILENT_RANGE_CONTAINER,
            ],
            metadata,
            action="clip download",
            timeout_seconds=timeout_seconds,
            collect=partial(_saved_clips, saved, sections),
        )

    def _json(
        self,
        command: list[str],
        *,
        namespace: str,
        identifier: str,
        error_message: str,
        prepare: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        request = {"arguments": command[len(YTDLP_COMMAND) :]}
        data = self._request(command, error_message=error_message)
        if prepare is not None:
            data = prepare(data)
        write_record(namespace, identifier, request, data)
        return data

    def _request(self, command: list[str], *, error_message: str) -> dict[str, Any]:
        if self._blocked.is_set():
            raise BlockedByYouTube
        try:
            return _request_json(command, error_message=error_message)
        except BlockedByYouTube:
            self._blocked.set()
            raise


def _request_json(command: list[str], *, error_message: str) -> dict[str, Any]:
    result = _run(
        command,
        action="request",
        timeout_seconds=YTDLP_REQUEST_TIMEOUT_SECONDS,
        failure_message=error_message,
    )
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("yt-dlp did not return valid JSON") from exc
    if not isinstance(data, dict):
        raise RuntimeError("yt-dlp returned a non-object JSON payload")
    # Under --ignore-no-formats-error, a refused machine and a video that is not there are only warnings, and yt-dlp makes up the missing title.
    _require_unblocked(result.stderr)
    if data.get("title") == f"youtube video #{data.get('id')}":
        # The reason follows any other warning about the video: `WARNING: [youtube] This video is unavailable`.
        reasons = [line for line in result.stderr.splitlines() if "[youtube]" in line]
        raise RuntimeError(
            reasons[-1].removeprefix("WARNING: ") if reasons else error_message
        )
    return data


def _download[Result](
    command: list[str],
    metadata: dict[str, Any],
    *,
    action: str,
    timeout_seconds: int,
    collect: Callable[[], Result],
) -> Result:
    """Starts yt-dlp from metadata already fetched rather than the video's address, sparing it a lookup of the video that takes seconds; when the metadata's stream addresses have expired or are refused, yt-dlp looks the video up afresh itself.

    `collect` then checks and returns what was saved, and an IncompleteDownload from it runs the download again.
    """

    def attempt() -> Result:
        _run(
            [
                *command,
                # yt-dlp by default leaves a segment it cannot get out of the file and reports success.
                "--abort-on-unavailable-fragments",
                *PROGRESS_ARGUMENTS,
                "--load-info-json",
                "-",
            ],
            action=action,
            timeout_seconds=timeout_seconds,
            stdin=json.dumps(metadata),
            show_progress=True,
        )
        return collect()

    return retry_transient(
        attempt,
        attempts=INCOMPLETE_RETRIES + 1,
        backoff_seconds=INCOMPLETE_BACKOFF_SECONDS,
        retryable_errors=(IncompleteDownload,),
    )


def _saved_audio(saved: Path) -> Path:
    if not saved.is_file():
        raise RuntimeError(f"yt-dlp completed but saved no audio in {saved.parent}")
    return Path(saved.read_text(encoding="utf-8").strip())


def _saved_clips(saved: Path, sections: list[tuple[float, float]]) -> list[Path]:
    lines = saved.read_text(encoding="utf-8").splitlines() if saved.is_file() else []
    clips = {
        float(start): Path(path)
        for start, path in (line.split(" ", 1) for line in lines if line)
    }
    missing = [start for start, _ in sections if start not in clips]
    if missing:
        raise RuntimeError(
            f"yt-dlp completed but saved no clip from {missing[0]} seconds"
        )
    for section in sections:
        _require_section(clips[section[0]], ["video"], section)
    return [clips[start] for start, _ in sections]


def _require_file(
    path: Path, kinds: list[str], section: tuple[float, float] | None
) -> None:
    if not path.exists():
        raise RuntimeError(f"yt-dlp completed but did not create {path}")
    if section is not None:
        _require_section(path, kinds, section)


def _require_section(
    path: Path, kinds: list[str], section: tuple[float, float]
) -> None:
    """Deletes a file that does not hold the whole section, because ffmpeg can lose one stream's requests and still exit successfully, and a file under the final name passes for a finished download."""
    start, end = section
    fault = range_fault(path, kinds, end - start)
    if fault is not None:
        path.unlink()
        raise IncompleteDownload(f"The download of {path.name} {fault}")


def _video_format_arguments(height: int, *, sound: bool) -> list[str]:
    """HLS copies of YouTube's encodes report peak rather than average bitrates, which would win the ranking, so they serve only a video with nothing else; YouTube's own mp4 with sound is the last resort for a download with sound."""
    joined = f"+{DOWNLOAD_AUDIO_FORMAT}" if sound else ""
    video = f"bestvideo[height<={height}]"
    selectors = [f"{video}[protocol=https]{joined}", f"{video}{joined}"]
    if sound:
        selectors.append(f"best[height<={height}][ext=mp4]")
    return ["--format", "/".join(selectors), "--format-sort", VIDEO_FORMAT_SORT]


def _literal_template(path: Path) -> str:
    """yt-dlp reads the output as a template, where a literal % is written %%."""
    return str(path).replace("%", "%%")


def _range_arguments(sections: list[tuple[float, float]]) -> list[str]:
    if not sections:
        return []
    return [
        *(
            argument
            for start, end in sections
            for argument in ("--download-sections", f"*{start}-{end}")
        ),
        "--downloader-args",
        f"ffmpeg_i:-request_size {RANGE_REQUEST_BYTES}",
    ]


def _prepare_metadata(video_id: str, metadata: dict[str, Any]) -> dict[str, Any]:
    """YouTube offers each recognized track machine-translated into every supported language, which can dominate a metadata payload."""
    require_matching_video_id(metadata, video_id)
    captions = metadata.get("automatic_captions")
    if not isinstance(captions, dict):
        return metadata
    originals = {
        language: kept
        for language, tracks in captions.items()
        if (
            kept := [
                track
                for track in tracks
                if not TRANSLATED_TRACK_URL.search(track.get("url") or "")
            ]
        )
    }
    return {**metadata, "automatic_captions": originals}


def _require_unblocked(stderr: str) -> None:
    if any(sign in stderr for sign in BLOCK_SIGNS):
        raise BlockedByYouTube


def _run(
    command: list[str],
    *,
    action: str,
    timeout_seconds: int,
    failure_message: str | None = None,
    stdin: str | None = None,
    show_progress: bool = False,
) -> subprocess.CompletedProcess[str]:
    """`show_progress` sends yt-dlp's output to this process's stderr instead of returning it; a process YouTube refuses with HTTP 403 is rerun after a pause, because a fresh run requests new media URLs."""

    def attempt() -> subprocess.CompletedProcess[str]:
        # The slot is held only while yt-dlp runs, so the timeout never counts time spent queueing and a refused process frees its slot during the pause.
        with machine_slot("yt-dlp", slots=MAX_YTDLP_PROCESSES):
            try:
                result = subprocess.run(  # noqa: S603 - fixed yt-dlp executable prefix and argument list.
                    command,
                    input=stdin,
                    stdout=STDERR_DESCRIPTOR if show_progress else subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                    timeout=timeout_seconds,
                )
            except subprocess.TimeoutExpired as error:
                raise RuntimeError(
                    f"yt-dlp {action} timed out after {timeout_seconds} seconds"
                ) from error
            except OSError as error:
                raise RuntimeError(
                    f"Could not start yt-dlp {action}: {error}"
                ) from error
        if result.returncode != 0:
            message = (
                result.stderr.strip() or failure_message or f"yt-dlp {action} failed"
            )
            _require_unblocked(result.stderr)
            if "HTTP Error 403" in result.stderr:
                raise YtDlpForbidden(message)
            raise RuntimeError(message)
        return result

    return retry_transient(
        attempt,
        attempts=FORBIDDEN_RETRIES + 1,
        backoff_seconds=FORBIDDEN_BACKOFF_SECONDS,
        retryable_errors=(YtDlpForbidden,),
    )
