"""The slot pool that every toolkit process shares."""

import threading
import time

import pytest

from youtube_toolkit.execution import machine_slot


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
