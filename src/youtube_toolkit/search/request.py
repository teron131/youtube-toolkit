"""Search request contracts validate caller policy and settle open choices before workflows touch YouTube or embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal, get_args, overload

from ..identity import ChannelRef, is_channel_id, parse_channel_ref
from ..youtube import cutoff_date_for_days

SearchMode = Literal["native", "semantic"]
SearchReturnType = Literal["video", "chunk"]
SearchSort = Literal["relevance", "recency", "popularity"]

DEFAULT_YOUTUBE_SEARCH_LIMIT = 10
DEFAULT_CHANNEL_SEARCH_LIMIT = 30


@dataclass(frozen=True, slots=True)
class ChannelTarget:
    """Either a `channel_name` that discovery resolves through YouTube search, or an exact reference: a parsed ID or handle, else the unparsed `exact_ref`."""

    youtube_channel_id: str | None = None
    channel_handle: str | None = None
    channel_name: str | None = None
    exact_ref: str | None = None

    @classmethod
    def from_ref(cls, channel_ref: ChannelRef) -> ChannelTarget:
        if not is_exact_channel_ref(channel_ref):
            channel_name = channel_ref.strip()
            if not channel_name:
                raise ValueError(
                    "channel target must include a name, handle, URL, or channel ID"
                )
            return cls(channel_name=channel_name)
        identity = parse_channel_ref(channel_ref)
        return cls(
            youtube_channel_id=identity.youtube_channel_id,
            channel_handle=identity.channel_handle,
            exact_ref=channel_ref.strip() if not identity.has_identity() else None,
        )

    def channel_ref(self) -> str:
        if self.channel_handle is not None:
            return self.channel_handle
        if self.youtube_channel_id is not None:
            return self.youtube_channel_id
        if self.exact_ref is not None:
            return self.exact_ref
        raise ValueError(
            "channel target must include a channel ID, handle, URL, or resolved name"
        )


def is_exact_channel_ref(channel_ref: ChannelRef) -> bool:
    stripped_ref = channel_ref.strip()
    stripped_path = stripped_ref.lstrip("/")
    return (
        stripped_ref.startswith(("@", "http://", "https://"))
        or stripped_path.startswith(("channel/", "user/", "c/"))
        or is_channel_id(stripped_path)
    )


@dataclass(frozen=True, slots=True)
class SearchRequest:
    """Channels choose where candidates come from: none searches all of YouTube, any searches only those channels' uploads.

    Queries are equals: across YouTube each runs as its own search, and in native channel search a title needs to contain only one of them.
    """

    queries: tuple[str, ...]
    limit: int | None = None
    mode: SearchMode = "native"
    return_type: SearchReturnType | None = None
    channels: tuple[ChannelTarget, ...] = ()
    sort: SearchSort | None = None
    min_views: int | None = None
    max_views: int | None = None
    min_duration: str | None = None
    max_duration: str | None = None
    include_channel: tuple[str, ...] = ()
    exclude_channel: tuple[str, ...] = ()
    include_title: tuple[str, ...] = ()
    exclude_title: tuple[str, ...] = ()
    uploaded_after: str | None = None
    uploaded_before: str | None = None
    uploaded_within_days: int | None = None


@dataclass(frozen=True, slots=True)
class ResolvedRequest:
    """The caller's own choices stay on `request`; the other fields hold what had to be defaulted, parsed, or combined.

    Read `limit`, `sort`, and `return_type` here, because the ones on `request` may still be unset.
    """

    request: SearchRequest
    limit: int
    sort: SearchSort
    return_type: SearchReturnType
    upload_cutoff: str | None
    upload_ceiling: str | None
    min_duration_seconds: float | None
    max_duration_seconds: float | None

    @property
    def has_upload_bounds(self) -> bool:
        return self.upload_cutoff is not None or self.upload_ceiling is not None


def resolve_request(request: SearchRequest) -> ResolvedRequest:
    if request.mode not in get_args(SearchMode):
        raise ValueError("search mode must be one of: native, semantic")
    if request.return_type is not None and request.return_type not in get_args(
        SearchReturnType
    ):
        raise ValueError("search return type must be one of: video, chunk")
    if request.sort is not None and request.sort not in get_args(SearchSort):
        raise ValueError("search sort must be one of: relevance, recency, popularity")
    query_required = request.mode == "semantic" or not request.channels
    if (query_required and not request.queries) or any(
        not query.strip() for query in request.queries
    ):
        raise ValueError("search query must be non-empty")
    if request.limit is not None and request.limit <= 0:
        raise ValueError("search limit must be greater than 0")
    if request.min_views is not None and request.min_views < 0:
        raise ValueError("--min-views cannot be negative")
    if request.max_views is not None:
        if request.max_views < 0:
            raise ValueError("--max-views cannot be negative")
        if request.min_views is not None and request.min_views > request.max_views:
            raise ValueError("--min-views cannot be greater than --max-views")
    min_duration_seconds = parse_duration(request.min_duration)
    max_duration_seconds = parse_duration(request.max_duration)
    if (
        min_duration_seconds is not None
        and max_duration_seconds is not None
        and min_duration_seconds > max_duration_seconds
    ):
        raise ValueError("--min-duration cannot be greater than --max-duration")
    if request.uploaded_within_days is not None and request.uploaded_within_days < 0:
        raise ValueError("--days cannot be negative")
    upload_cutoff = resolve_upload_cutoff(request)
    upload_ceiling = (
        normalize_filter_date(request.uploaded_before, "uploaded-before")
        if request.uploaded_before is not None
        else None
    )
    if (
        upload_cutoff is not None
        and upload_ceiling is not None
        and upload_cutoff > upload_ceiling
    ):
        raise ValueError(
            "The earliest upload date cannot be later than --uploaded-before"
        )
    if request.return_type == "chunk" and request.mode != "semantic":
        raise ValueError("chunk return requires semantic mode")
    if request.mode == "native" and not request.channels and request.sort == "recency":
        raise ValueError("native YouTube search does not support --sort recency")
    return ResolvedRequest(
        request=request,
        limit=resolve_limit(request),
        sort=resolve_sort(request),
        return_type=resolve_return_type(request),
        upload_cutoff=upload_cutoff,
        upload_ceiling=upload_ceiling,
        min_duration_seconds=min_duration_seconds,
        max_duration_seconds=max_duration_seconds,
    )


def normalize_filter_date(value: str, option: str) -> str:
    """A YYYY-MM-DD date, or a number of days before today's UTC date: `7` on 2026-12-07 → `2026-11-30`."""
    try:
        if value.isdigit():
            return cutoff_date_for_days(int(value)).isoformat()
        return date.fromisoformat(value).isoformat()
    # OverflowError: a count of days that reaches back before year 1, such as a date typed without dashes.
    except (ValueError, OverflowError) as error:
        raise ValueError(
            f"--{option} must be YYYY-MM-DD or a number of days ago"
        ) from error


@overload
def parse_duration(value: str) -> float: ...
@overload
def parse_duration(value: None) -> None: ...
def parse_duration(value: str | None) -> float | None:
    """Seconds, MM:SS, or HH:MM:SS into seconds, the seconds alone taking a decimal fraction (`1:15.25` → 75.25), for search's length filters and the video command's ranges and frame times alike."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        raise ValueError("durations must be non-empty")
    *larger, seconds = stripped.split(":")
    if (
        len(larger) > 2
        or not all(part.isdigit() for part in larger)
        or not seconds.replace(".", "", 1).isdigit()
    ):
        raise ValueError(f"Invalid duration: {value}")

    minutes = 0
    for part in larger:
        minutes = minutes * 60 + int(part)
    return minutes * 60 + float(seconds)


def resolve_limit(request: SearchRequest) -> int:
    if request.limit is not None:
        return request.limit
    if request.channels:
        return DEFAULT_CHANNEL_SEARCH_LIMIT
    return DEFAULT_YOUTUBE_SEARCH_LIMIT


def resolve_return_type(request: SearchRequest) -> SearchReturnType:
    if request.return_type is not None:
        return request.return_type
    if request.mode == "semantic":
        return "chunk"
    return "video"


def resolve_sort(request: SearchRequest) -> SearchSort:
    if request.sort is not None:
        return request.sort
    if request.channels and request.mode == "native":
        return "recency"
    return "relevance"


def resolve_upload_cutoff(request: SearchRequest) -> str | None:
    cutoffs: list[str] = []
    if request.uploaded_after is not None:
        cutoffs.append(normalize_filter_date(request.uploaded_after, "uploaded-after"))
    if request.uploaded_within_days is not None:
        cutoffs.append(cutoff_date_for_days(request.uploaded_within_days).isoformat())
    return max(cutoffs) if cutoffs else None
