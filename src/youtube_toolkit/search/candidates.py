"""Search candidates from yt-dlp entries, carried through filtering and ranking into public results.

A parsed candidate is its yt-dlp entry plus the canonical video `id`, its `source`, an ISO `upload_date` or None, and an ISO `approximate_upload_date` or None from the relative upload time that search listings show instead of a date.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from itertools import zip_longest
from typing import Any, Literal, NotRequired, TypedDict

from ..identity import extract_channel_identity, extract_video_id
from ..schemas import normalize_number, normalize_upload_date
from .request import ResolvedRequest

CandidateSource = Literal["youtube", "channel"]
# YouTube rounds the time since upload down ("2 months ago"), so an approximate date is never earlier than the real one; the slack covers yt-dlp counting calendar months, whose length YouTube's may not match, and costs only lookups near the cutoff.
APPROXIMATE_DATE_SLACK = timedelta(days=7)


class SearchVideoFields(TypedDict):
    title: str | None
    channel_id: str | None
    channel_handle: str | None
    upload_date: str | None
    duration: float | None
    view_count: int | None
    like_count: int | None
    thumbnail: NotRequired[str]


class VideoResult(SearchVideoFields):
    """`score` appears only for semantic search, and `warnings` only when preparation degraded."""

    type: Literal["video"]
    video_id: str
    source: CandidateSource
    score: NotRequired[float]
    warnings: NotRequired[list[str]]


class ChunkResult(TypedDict):
    type: Literal["chunk"]
    video_id: str
    chunk_index: int
    text: str
    score: float
    video: SearchVideoFields
    warnings: NotRequired[list[str]]


def parse_candidates(
    entries: list[dict[str, Any]], *, source: CandidateSource
) -> list[dict[str, Any]]:
    """Entries without a recognizable video ID are dropped, and a repeated video keeps its first entry."""
    parsed: dict[str, dict[str, Any]] = {}
    for entry in entries:
        video_id = _video_id(entry)
        if video_id is not None and video_id not in parsed:
            parsed[video_id] = {
                **entry,
                "id": video_id,
                "source": source,
                "upload_date": normalize_upload_date(entry.get("upload_date")),
                "approximate_upload_date": _approximate_upload_date(
                    entry.get("timestamp")
                ),
            }
    return list(parsed.values())


def interlace_relevance(
    entry_lists: list[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Rank multi-query search by taking each list's next result in turn, assuming equal ranks in YouTube's relevance order are equally relevant."""
    return [
        entry
        for rank in zip_longest(*entry_lists)
        for entry in rank
        if entry is not None
    ]


def dedupe_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        unique.setdefault(candidate["id"], candidate)
    return list(unique.values())


def video_result(
    candidate: dict[str, Any],
    *,
    score: float | None = None,
    warnings: list[str] | None = None,
) -> VideoResult:
    result: VideoResult = {
        "type": "video",
        "video_id": candidate["id"],
        **video_fields(candidate),
        "source": candidate["source"],
    }
    if score is not None:
        result["score"] = score
    if warnings:
        result["warnings"] = warnings
    return result


def video_fields(candidate: dict[str, Any]) -> SearchVideoFields:
    """yt-dlp may supply the handle only under uploader_id or a channel URL, so it is extracted rather than read from channel_handle."""
    fields: SearchVideoFields = {
        "title": candidate.get("title"),
        "channel_id": candidate.get("channel_id"),
        "channel_handle": extract_channel_identity(candidate).channel_handle,
        "upload_date": candidate["upload_date"],
        "duration": candidate.get("duration"),
        "view_count": candidate.get("view_count"),
        "like_count": candidate.get("like_count"),
    }
    if thumbnail := _thumbnail(candidate):
        fields["thumbnail"] = thumbnail
    return fields


def _thumbnail(candidate: dict[str, Any]) -> str | None:
    """Flat listings can provide a list of thumbnails without a preferred URL."""
    direct = candidate.get("thumbnail")
    if isinstance(direct, str) and direct.startswith(("https://", "http://")):
        return direct
    for item in reversed(candidate.get("thumbnails") or []):
        url = item.get("url") if isinstance(item, dict) else None
        if isinstance(url, str) and url.startswith(("https://", "http://")):
            return url
    return None


def rank_by_value[Value: (str, tuple[float, float])](
    candidates: list[dict[str, Any]],
    *,
    value: Callable[[dict[str, Any]], Value | None],
) -> list[dict[str, Any]]:
    """Candidates without a value follow the ranked ones in their original order."""
    keyed = [(value(candidate), candidate) for candidate in candidates]
    ranked = sorted(
        ((key, candidate) for key, candidate in keyed if key is not None),
        key=lambda item: item[0],
        reverse=True,
    )
    return [candidate for _key, candidate in ranked] + [
        candidate for key, candidate in keyed if key is None
    ]


def popularity(candidate: dict[str, Any]) -> tuple[float, float] | None:
    view_count = normalize_number(candidate.get("view_count"))
    like_count = normalize_number(candidate.get("like_count"))
    if view_count is None and like_count is None:
        return None
    return view_count or 0.0, like_count or 0.0


def filter_candidates(
    candidates: list[dict[str, Any]],
    resolved: ResolvedRequest,
    *,
    allow_missing: bool = False,
) -> list[dict[str, Any]]:
    return [
        candidate
        for candidate in candidates
        if left_out_reason(candidate, resolved, allow_missing=allow_missing) is None
    ]


def left_out_reason(
    candidate: dict[str, Any],
    resolved: ResolvedRequest,
    *,
    allow_missing: bool = False,
) -> str | None:
    """The first rule that leaves the candidate out, worded to follow a count, such as `under 10,000 views (--min-views)`, or None for one that is kept.

    With allow_missing, absent view counts, durations, and upload dates are no reason, so callers can fetch them before strict filtering.
    """
    request = resolved.request

    def checked(field: str) -> bool:
        return not allow_missing or candidate.get(field) is not None

    min_views, max_views = request.min_views, request.max_views
    if (min_views is not None or max_views is not None) and checked("view_count"):
        view_count = candidate.get("view_count")
        if not isinstance(view_count, int):
            options = " and ".join(
                option
                for bound, option in (
                    (min_views, "--min-views"),
                    (max_views, "--max-views"),
                )
                if bound is not None
            )
            return f"without a view count ({options})"
        if min_views is not None and view_count < min_views:
            return f"under {min_views:,} views (--min-views)"
        if max_views is not None and view_count > max_views:
            return f"over {max_views:,} views (--max-views)"

    shortest, longest = resolved.min_duration_seconds, resolved.max_duration_seconds
    if (shortest is not None or longest is not None) and checked("duration"):
        duration = candidate.get("duration")
        if not isinstance(duration, int | float):
            return "without a length (--min-duration and --max-duration)"
        if shortest is not None and duration < shortest:
            return f"shorter than {request.min_duration} (--min-duration)"
        if longest is not None and duration > longest:
            return f"longer than {request.max_duration} (--max-duration)"

    cutoff = resolved.upload_cutoff
    if cutoff is not None and not _may_be_uploaded_after(
        candidate, cutoff, allow_missing=allow_missing
    ):
        return f"not uploaded since {cutoff}"
    ceiling = resolved.upload_ceiling
    if ceiling is not None and checked("upload_date"):
        upload_date = candidate["upload_date"]
        if upload_date is None:
            return "without an upload date (--uploaded-before)"
        if upload_date > ceiling:
            return f"uploaded after {ceiling} (--uploaded-before)"

    if request.include_channel or request.exclude_channel:
        channel = channel_text(candidate)
        if not text_matches(channel, request.include_channel) or text_excluded(
            channel, request.exclude_channel
        ):
            return "by channel name"

    title = candidate.get("title")
    if not text_matches(title, request.include_title) or text_excluded(
        title, request.exclude_title
    ):
        return "by title"

    if (
        request.mode == "native"
        and candidate["source"] == "channel"
        and request.queries
        and not any(text_matches(title, (query,)) for query in request.queries)
    ):
        return "without the query in the title"
    return None


def channel_text(candidate: dict[str, Any]) -> str:
    """Channel filters match both handle and bare-handle aliases so callers can omit the at-sign."""
    values: list[str] = []
    for value in (
        candidate.get("channel"),
        candidate.get("uploader"),
        extract_channel_identity(candidate).channel_handle,
        candidate.get("channel_id"),
    ):
        if value in (None, ""):
            continue
        text = str(value)
        values.append(text)
        if text.startswith("@"):
            values.append(text[1:])
        else:
            values.append(f"@{text}")
    return " ".join(dict.fromkeys(values))


def text_matches(
    value: Any,
    needles: tuple[str, ...],
) -> bool:
    if not needles:
        return True
    haystack = str(value or "").casefold()
    return all(needle.casefold() in haystack for needle in needles)


def text_excluded(
    value: Any,
    needles: tuple[str, ...],
) -> bool:
    if not needles:
        return False
    haystack = str(value or "").casefold()
    return any(needle.casefold() in haystack for needle in needles)


def _video_id(entry: dict[str, Any]) -> str | None:
    for key in ("id", "video_id", "url", "webpage_url"):
        value = entry.get(key)
        if isinstance(value, str):
            video_id = extract_video_id(value)
            if video_id is not None:
                return video_id
    return None


def _approximate_upload_date(timestamp: Any) -> str | None:
    if not isinstance(timestamp, int | float):
        return None
    return datetime.fromtimestamp(timestamp, UTC).date().isoformat()


def _may_be_uploaded_after(
    candidate: dict[str, Any], cutoff: str, *, allow_missing: bool
) -> bool:
    """With allow_missing, a candidate without an exact date passes unless its approximate date already puts it before the cutoff."""
    upload_date = candidate["upload_date"]
    if upload_date is not None:
        return upload_date >= cutoff
    if not allow_missing:
        return False
    approximate = candidate["approximate_upload_date"]
    return (
        approximate is None
        or date.fromisoformat(approximate)
        >= date.fromisoformat(cutoff) - APPROXIMATE_DATE_SLACK
    )
