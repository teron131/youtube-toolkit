"""Reading single pieces of a picture stream through its index."""

from dataclasses import dataclass, field
from email.message import Message
import io
import struct
import urllib.error

import pytest

from youtube_toolkit.youtube import UnreadableStream, pieces
from youtube_toolkit.youtube.pieces import open_stream


def box(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(body), kind) + body


def mp4(sizes: list[int], *, reference_type: int = 0) -> bytes:
    """Pieces of two seconds at a timescale of 1000, the first a second into the video, after a gap of three bytes."""
    index = struct.pack(">IIIII", 0, 1, 1000, 1000, 3) + struct.pack(
        ">HH", 0, len(sizes)
    )
    index += b"".join(
        struct.pack(">III", reference_type << 31 | size, 2000, 0) for size in sizes
    )
    media = b"".join(bytes([65 + n]) * size for n, size in enumerate(sizes))
    return (
        box(b"ftyp", b"iso5")
        + box(b"moov", b"m")
        + box(b"sidx", index)
        + b"gap"
        + media
    )


def element(kind: str, body: bytes) -> bytes:
    return bytes.fromhex(kind) + b"\x01" + len(body).to_bytes(7) + body


def webm(sizes: list[int]) -> bytes:
    """Clusters of two seconds, the first a second into the video."""
    info = element("1549A966", element("2AD7B1", (1_000_000).to_bytes(3)))
    points = len(sizes)
    blank = element(
        "BB", element("B3", bytes(2)) + element("B7", element("F1", bytes(4)))
    )
    first = len(info) + len(element("1C53BB6B", blank * points))
    cues = b"".join(
        element(
            "BB",
            element("B3", (1000 + 2000 * n).to_bytes(2))
            + element("B7", element("F1", (first + sum(sizes[:n])).to_bytes(4))),
        )
        for n in range(points)
    )
    media = b"".join(bytes([65 + n]) * size for n, size in enumerate(sizes))
    return element("1A45DFA3", b"webm") + element(
        "18538067", info + element("1C53BB6B", cues) + media
    )


@dataclass
class Served:
    """What the fake YouTube holds, and the headers of the requests it got."""

    data: bytes = b""
    status: int = 206
    requests: list[dict[str, str]] = field(default_factory=list)


class Response(io.BytesIO):
    def __init__(self, served: Served, start: int, end: int) -> None:
        super().__init__(served.data[start : end + 1])
        self.status = served.status
        self.headers = {"Content-Range": f"bytes {start}-{end}/{len(served.data)}"}


@pytest.fixture
def served(monkeypatch) -> Served:
    served = Served()

    def urlopen(request, *, timeout):
        served.requests.append(dict(request.header_items()))
        start, end = map(int, request.get_header("Range")[6:].split("-"))
        return Response(served, start, end)

    monkeypatch.setattr(pieces.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr("youtube_toolkit.execution.time.sleep", lambda _seconds: None)
    return served


def stream_format(container: str) -> dict:
    return {
        "format_id": "244",
        "container": container,
        "url": "https://rr1.googlevideo.example/videoplayback",
        "http_headers": {"User-agent": "yt-dlp"},
    }


@pytest.mark.parametrize(
    ("container", "build"), [("mp4_dash", mp4), ("webm_dash", webm)]
)
@pytest.mark.parametrize("head_bytes", [pieces.HEAD_BYTES, 80])
def test_a_piece_is_read_alone_after_the_streams_head(
    monkeypatch, served, container, build, head_bytes
) -> None:
    monkeypatch.setattr(pieces, "HEAD_BYTES", head_bytes)
    served.data = build([5, 7, 4])

    stream = open_stream(stream_format(container))

    assert stream.starts == [1.0, 3.0, 5.0]
    assert [stream.piece_at(time) for time in (0.0, 1.0, 2.9, 3.0, 99.0)] == [
        0,
        0,
        0,
        1,
        2,
    ]
    assert [stream.read(piece) for piece in range(3)] == [
        stream.head + media for media in (b"AAAAA", b"BBBBBBB", b"CCCC")
    ]
    assert served.data.startswith(stream.head)
    assert b"A" not in stream.head[-5:]
    assert {request["User-agent"] for request in served.requests} == {"yt-dlp"}


def test_a_piece_that_arrives_cut_short_is_unreadable(served) -> None:
    served.data = mp4([5, 7])
    stream = open_stream(stream_format("mp4_dash"))
    served.data = served.data[:-3]

    with pytest.raises(UnreadableStream, match="4 of 7 bytes"):
        stream.read(1)


@pytest.mark.parametrize(
    ("data", "status", "message"),
    [
        (box(b"ftyp", b"iso5") + box(b"moov", b"m"), 206, "no readable index"),
        (mp4([5], reference_type=1), 206, "no readable index"),
        (mp4([5]), 200, "ignored a request for part"),
    ],
)
def test_a_stream_without_a_usable_index_is_unreadable(
    served, data, status, message
) -> None:
    served.data, served.status = data, status

    with pytest.raises(UnreadableStream, match=message):
        open_stream(stream_format("mp4_dash"))


def test_a_stream_youtube_refuses_or_serves_as_a_playlist_is_unreadable(
    monkeypatch,
) -> None:
    def refuse(request, *, timeout):
        raise urllib.error.HTTPError(
            request.full_url, 403, "Forbidden", Message(), None
        )

    monkeypatch.setattr(pieces.urllib.request, "urlopen", refuse)

    with pytest.raises(UnreadableStream, match="403"):
        open_stream(stream_format("webm_dash"))
    with pytest.raises(UnreadableStream, match="not one indexed file"):
        open_stream({**stream_format("webm_dash"), "container": None})
