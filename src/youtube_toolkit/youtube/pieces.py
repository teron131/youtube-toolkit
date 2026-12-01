"""Reads single pieces of a YouTube picture stream over HTTP, so one frame costs a few seconds of video however long the stream is.

YouTube stores a stream as pieces of a few seconds that each open on a keyframe, after a head that tells a decoder how to read them and an index of where each lies: the sidx box in mp4, the Cues element in WebM.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
import http.client
import struct
from typing import Any
import urllib.error
import urllib.request

from ..execution import retry_transient

# Holds the head and index of a seven-hour stream; a longer index is read in a second request.
HEAD_BYTES = 256 * 1024
REQUEST_TIMEOUT_SECONDS = 60
REQUEST_ATTEMPTS = 3
REQUEST_BACKOFF_SECONDS = 1.0
EBML_HEADER = 0x1A45DFA3
SEGMENT = 0x18538067
INFO = 0x1549A966
TIMESTAMP_SCALE = 0x2AD7B1
CUES = 0x1C53BB6B
CUE_TIME = 0xB3
CUE_TRACK_POSITIONS = 0xB7
CUE_CLUSTER_POSITION = 0xF1
DEFAULT_TIMESTAMP_SCALE = 1_000_000
NANOSECONDS = 1_000_000_000
# A sidx entry that points at another sidx instead of media sets the top bit of its size.
NESTED_INDEX = 0x80000000


class UnreadableStream(RuntimeError):
    """The stream has no index to read, or YouTube refuses or cuts its requests."""


@dataclass(frozen=True, slots=True)
class PieceStream:
    """`offsets` has one entry more than `starts`, the end of the last piece."""

    url: str
    headers: dict[str, str]
    head: bytes
    starts: list[float]
    offsets: list[int]

    def piece_at(self, time: float) -> int:
        """The piece that holds `time`, or the first when `time` is before a video whose picture starts late."""
        return max(bisect_right(self.starts, time) - 1, 0)

    def size(self, piece: int) -> int:
        return self.offsets[piece + 1] - self.offsets[piece]

    def read(self, piece: int) -> bytes:
        """A file of the one piece, timed as in the video."""
        start, size = self.offsets[piece], self.size(piece)
        data, _ = _request(self.url, self.headers, start, start + size - 1)
        if len(data) != size:
            raise UnreadableStream(f"a piece arrived as {len(data)} of {size} bytes")
        return self.head + data


def open_stream(stream_format: dict[str, Any]) -> PieceStream:
    """`stream_format` is one of the formats in a yt-dlp lookup."""
    container = stream_format.get("container")
    if container not in ("mp4_dash", "webm_dash"):
        raise UnreadableStream(
            f"format {stream_format['format_id']} is not one indexed file"
        )
    find, parse = (
        (_find_sidx, _parse_sidx)
        if container == "mp4_dash"
        else (_find_cues, _parse_cues)
    )
    url, headers = stream_format["url"], stream_format.get("http_headers", {})
    data, size = _request(url, headers, 0, HEAD_BYTES - 1)
    try:
        end = find(data)
        if end > len(data):
            rest, _ = _request(url, headers, len(data), end - 1)
            data += rest
        head_bytes, starts, offsets = parse(data)
    except (LookupError, struct.error) as error:
        raise UnreadableStream(
            f"format {stream_format['format_id']} has no readable index"
        ) from error
    return PieceStream(url, headers, data[:head_bytes], starts, [*offsets, size])


def _request(
    url: str, headers: dict[str, str], start: int, end: int
) -> tuple[bytes, int]:
    """The bytes from `start` through `end` and the size of the whole file; asking past its end returns what there is."""
    request = urllib.request.Request(  # noqa: S310 -- The address comes from yt-dlp's own lookup of the video.
        url, headers={**headers, "Range": f"bytes={start}-{end}"}
    )

    def attempt() -> tuple[bytes, int]:
        with urllib.request.urlopen(  # noqa: S310
            request, timeout=REQUEST_TIMEOUT_SECONDS
        ) as response:
            # A server that ignores the range answers 200 with the whole stream.
            if response.status != http.HTTPStatus.PARTIAL_CONTENT:
                raise UnreadableStream("YouTube ignored a request for part of a stream")
            # "bytes 0-262143/1020093670" → 1020093670
            size = int(response.headers["Content-Range"].rpartition("/")[2])
            return response.read(), size

    try:
        return retry_transient(
            attempt,
            attempts=REQUEST_ATTEMPTS,
            backoff_seconds=REQUEST_BACKOFF_SECONDS,
            retryable_errors=(
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
                ConnectionError,
            ),
        )
    except (OSError, http.client.HTTPException) as error:
        raise UnreadableStream(f"a stream request failed: {error}") from error


def _find_sidx(data: bytes) -> int:
    """Where the index ends, which can be past what was read."""
    return _sidx(data)[1]


def _parse_sidx(data: bytes) -> tuple[int, list[float], list[int]]:
    position, end = _sidx(data)
    version = data[position + 8]
    (timescale,) = struct.unpack_from(">I", data, position + 16)
    times = ">II" if version == 0 else ">QQ"
    start, gap = struct.unpack_from(times, data, position + 20)
    entries = position + 20 + struct.calcsize(times)
    (count,) = struct.unpack_from(">H", data, entries + 2)
    offset = end + gap
    starts: list[float] = []
    offsets: list[int] = []
    for size, duration, _ in struct.iter_unpack(
        ">III", data[entries + 4 : entries + 4 + 12 * count]
    ):
        if size & NESTED_INDEX:
            raise LookupError("the index points at other indexes")
        starts.append(start / timescale)
        offsets.append(offset)
        start += duration
        offset += size
    return position, starts, offsets


def _sidx(data: bytes) -> tuple[int, int]:
    position = 0
    while position + 8 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, position)
        if kind == b"sidx":
            return position, position + size
        if size < 8:
            break
        position += size
    raise LookupError("no sidx box")


def _find_cues(data: bytes) -> int:
    """Where the index ends, which can be past what was read."""
    _, _, end = _cues(data)
    return end


def _parse_cues(data: bytes) -> tuple[int, list[float], list[int]]:
    scale, cues, end = _cues(data)
    segment = _segment(data)
    starts: list[float] = []
    offsets: list[int] = []
    for _, point, point_end in _elements(data, cues, end):
        for kind, body, body_end in _elements(data, point, point_end):
            if kind == CUE_TIME:
                starts.append(_integer(data, body, body_end) * scale / NANOSECONDS)
            elif kind == CUE_TRACK_POSITIONS:
                offsets += [
                    segment + _integer(data, value, value_end)
                    for field, value, value_end in _elements(data, body, body_end)
                    if field == CUE_CLUSTER_POSITION
                ]
    return offsets[0], starts, offsets


def _cues(data: bytes) -> tuple[int, int, int]:
    """The length of one timestamp in nanoseconds, and where the Cues' content starts and ends."""
    scale = DEFAULT_TIMESTAMP_SCALE
    for kind, body, end in _elements(data, _segment(data), len(data)):
        if kind == INFO:
            for field, value, value_end in _elements(data, body, end):
                if field == TIMESTAMP_SCALE:
                    scale = _integer(data, value, value_end)
        elif kind == CUES:
            return scale, body, end
    raise LookupError("no Cues element")


def _segment(data: bytes) -> int:
    """Where the Segment's content starts, which every position in the Cues counts from."""
    for kind, body, _ in _elements(data, 0, len(data)):
        if kind == SEGMENT:
            return body
        if kind != EBML_HEADER:
            break
    raise LookupError("no Segment element")


def _elements(data: bytes, position: int, end: int) -> Iterator[tuple[int, int, int]]:
    """Each element's ID and where its content starts and ends."""
    while position < end:
        kind, size_position = _variable_integer(data, position, marker=True)
        size, body = _variable_integer(data, size_position, marker=False)
        yield kind, body, body + size
        position = body + size


def _variable_integer(data: bytes, position: int, *, marker: bool) -> tuple[int, int]:
    """The integer and where it ends: the first byte's leading zeros count the bytes after it, and IDs keep the bit that ends those zeros as a `marker` while sizes drop it, so b"\\x40\\x02" is the ID 0x4002 or the size 2."""
    length = 9 - data[position].bit_length()
    value = _integer(data, position, position + length)
    if not marker:
        value &= (1 << (7 * length)) - 1
    return value, position + length


def _integer(data: bytes, start: int, end: int) -> int:
    return int.from_bytes(data[start:end])
