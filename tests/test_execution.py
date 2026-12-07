"""Provider redirect boundaries and the slot pool shared across toolkit processes."""

from email.message import Message
from io import BytesIO
import threading
import time
from urllib.request import HTTPHandler, HTTPSHandler, Request
from urllib.response import addinfourl

import pytest

from youtube_toolkit.execution import machine_slot, provider_opener


class _Response(addinfourl):
    # urllib reads a response's status message, which only real HTTP responses carry.
    msg = "response"


@pytest.mark.parametrize(
    ("destination", "keeps_credentials"),
    [
        ("https://api.example.test:443/result", True),
        ("https://other.example.test/result", False),
        ("https://api.example.test:8443/result", False),
        ("http://api.example.test/result", False),
    ],
)
def test_provider_headers_follow_redirects_only_within_the_origin(
    monkeypatch, destination, keeps_credentials
) -> None:
    sent = []

    def respond(_handler, request):
        sent.append(request.get_header("Example-key"))
        headers = Message()
        code = 200
        if len(sent) == 1:
            code = 302
            headers["Location"] = destination
        return _Response(BytesIO(b"ok"), headers, request.full_url, code)

    monkeypatch.setattr(HTTPSHandler, "https_open", respond)
    monkeypatch.setattr(HTTPHandler, "http_open", respond)
    request = Request(
        "https://api.example.test/start",
        data=b"request",
        headers={"Example-key": "test"},
    )
    with provider_opener().open(request, timeout=1) as response:
        assert response.read() == b"ok"
    assert sent == ["test", "test" if keeps_credentials else None]


def test_slots_admit_that_many_runs_and_free_when_a_run_fails() -> None:
    inside = 0
    peak = 0
    count_lock = threading.Lock()

    def run() -> None:
        nonlocal inside, peak
        with machine_slot("test", slots=2):
            with count_lock:
                inside += 1
                peak = max(peak, inside)
            time.sleep(0.3)
            with count_lock:
                inside -= 1

    threads = [threading.Thread(target=run) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert peak == 2

    with pytest.raises(RuntimeError), machine_slot("test", slots=1):
        raise RuntimeError("yt-dlp failed")
    entered = threading.Event()

    def enter() -> None:
        with machine_slot("test", slots=1):
            entered.set()

    threading.Thread(target=enter).start()
    assert entered.wait(1)
