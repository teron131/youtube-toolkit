"""Shared execution policies for authenticated provider redirects, retries, partial-result workers, cross-process slots, and progress reporting.

Progress lines are logged at INFO: the CLI shows them on stderr, and code using the toolkit as a library sees them only once it configures logging.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from functools import cache
from http.client import HTTPMessage
import logging
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import IO, TYPE_CHECKING, override
import urllib.error
from urllib.parse import urlsplit
import urllib.request

if TYPE_CHECKING:
    from filelock import FileLock

_RETRYABLE_HTTP_STATUS_CODES = frozenset({408, 425, 429, 500, 502, 503, 504})
# A waiter polls every slot instead of blocking on one, which could stay asleep while another slot frees.
_SLOT_POLL_SECONDS = 0.25
# Taken by the first thread to wait and never released, so a process prints the wait notice once however many of its threads queue together.
_wait_noticed = threading.Lock()
# The CLI and yt-dlp share this prefix for progress lines.
PROGRESS_PREFIX = "youtube: "

logger = logging.getLogger(__name__)


def step(message: str, *args: object) -> None:
    """`args` fill %-style placeholders in message, as in logging."""
    logger.info(message, *args)


@contextmanager
def shown_on_stderr() -> Generator[None]:
    """Shows progress lines, and the toolkit's own warnings with them, on stderr for the block."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(f"{PROGRESS_PREFIX}%(message)s"))
    package = logging.getLogger(__package__)
    package.setLevel(logging.INFO)
    package.addHandler(handler)
    try:
        yield
    finally:
        package.removeHandler(handler)


class _ProviderRedirects(urllib.request.HTTPRedirectHandler):
    @override
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and _origin(req.full_url) != _origin(
            redirected.full_url
        ):
            # Provider-defined headers can carry a key under any name; the next origin gets none of them.
            redirected.headers.clear()
        return redirected


def _origin(url: str) -> tuple[str, str | None, int | None]:
    parts = urlsplit(url)
    port = (
        parts.port
        if parts.port is not None
        else {"https": 443, "http": 80}.get(parts.scheme)
    )
    return parts.scheme, parts.hostname, port


@cache
def provider_opener() -> urllib.request.OpenerDirector:
    """Follow urllib's redirects without forwarding provider headers to a different scheme, host, or port."""
    return urllib.request.build_opener(_ProviderRedirects)


def redact_api_key(detail: object, api_key: str) -> str:
    """Mask exact occurrences of a full API key before showing or saving provider error text."""
    message = str(detail)
    return message.replace(api_key, "[redacted]") if api_key else message


def retry_transient[Result](
    operation: Callable[[], Result],
    *,
    attempts: int,
    backoff_seconds: float,
    retryable_errors: tuple[type[Exception], ...],
) -> Result:
    """The operation must be idempotent, and `attempts` counts the first try.

    An HTTPError is retried according to its status code alone, even when retryable_errors includes its URLError base.
    Waits grow linearly, `backoff_seconds` times the attempt number, unless an HTTPError carries a numeric Retry-After header.
    """
    if attempts <= 0:
        raise ValueError("retry attempts must be greater than 0")
    if backoff_seconds < 0:
        raise ValueError("retry backoff must be non-negative")

    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as error:
            if attempt == attempts or not _is_retryable_error(error, retryable_errors):
                raise
            time.sleep(_retry_delay_seconds(error, attempt, backoff_seconds))
    raise AssertionError("retry loop exhausted without returning or raising")


def _is_retryable_error(
    error: Exception,
    retryable_errors: tuple[type[Exception], ...],
) -> bool:
    if isinstance(error, urllib.error.HTTPError):
        return error.code in _RETRYABLE_HTTP_STATUS_CODES
    return isinstance(error, retryable_errors)


def _retry_delay_seconds(
    error: Exception,
    attempt: int,
    backoff_seconds: float,
) -> float:
    if isinstance(error, urllib.error.HTTPError):
        retry_after = (
            error.headers.get("Retry-After") if error.headers is not None else None
        )
        if retry_after is not None:
            try:
                return max(0.0, float(retry_after))
            except ValueError:
                pass
    return backoff_seconds * attempt


def collect_concurrently[JobKey, Job, Result](
    jobs: Mapping[JobKey, Job],
    worker: Callable[[Job], Result],
    *,
    max_workers: int,
) -> tuple[dict[JobKey, Result], dict[JobKey, Exception]]:
    """Return successes and exceptions separately, each in completion order. Reassemble by key when input order matters."""
    if max_workers <= 0:
        raise ValueError("concurrent worker count must be greater than 0")
    if not jobs:
        return {}, {}

    completed: dict[JobKey, Result] = {}
    failures: dict[JobKey, Exception] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(jobs))) as executor:
        futures = {executor.submit(worker, job): key for key, job in jobs.items()}
        try:
            for future in as_completed(futures):
                key = futures[future]
                try:
                    completed[key] = future.result()
                except Exception as error:
                    failures[key] = error
        except KeyboardInterrupt:
            # Leaving the pool would still run every queued job, so Ctrl-C cancels those first; running ones finish.
            executor.shutdown(cancel_futures=True)
            raise
    return completed, failures


@contextmanager
def machine_slot(pool: str, *, slots: int) -> Generator[None]:
    """Waits for one of the pool's `slots` and holds it for the block, so the limit binds every thread of every process that shares the temporary directory.

    Slots are OS file locks, which a killed process releases, so nothing goes stale. They live in the temporary directory because agent sandboxes that refuse writes elsewhere in the home folder allow it there; a sandbox that sets its own, such as Claude Code's, has a pool of its own.
    """
    # Commands such as help and setup never take a slot.
    from filelock import FileLock

    # Linux shares one temporary directory among users, so each uid gets its own pool, by number since a container user may have no name; Windows already gives each user a temporary directory.
    owner = f"-{os.getuid()}" if hasattr(os, "getuid") else ""
    directory = Path(tempfile.gettempdir()) / f"youtube-toolkit{owner}" / pool
    directory.mkdir(parents=True, exist_ok=True)
    lock = _acquire_any(
        pool,
        [
            # Kept lock files avoid the race where a deleted file is locked by one process and recreated by another; no soft-lock fallback, since a soft lock outlives a killed process.
            FileLock(
                directory / f"{index}.lock",
                preserve_lock_file=True,
                fallback_to_soft=False,
            )
            for index in range(slots)
        ],
    )
    try:
        yield
    finally:
        lock.release()


def _acquire_any(pool: str, locks: list[FileLock]) -> FileLock:
    from filelock import Timeout

    while True:
        for lock in locks:
            try:
                lock.acquire(blocking=False)
            except Timeout:
                continue
            return lock
        _notice_wait(pool, len(locks))
        time.sleep(_SLOT_POLL_SECONDS)


def _notice_wait(pool: str, slots: int) -> None:
    """A queued command would otherwise look hung, and an agent may rerun it, adding to the load."""
    if _wait_noticed.acquire(blocking=False):
        step("waiting for a free %s slot, all %d in use", pool, slots)
