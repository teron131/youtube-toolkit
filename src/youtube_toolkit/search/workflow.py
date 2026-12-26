"""Search workflow from candidate collection through filtering to native or semantic ranking.

Native relevance keeps YouTube's order, while recency and popularity sort locally.
"""

from __future__ import annotations

from collections import Counter
import logging
from typing import Any

from ..execution import collect_concurrently, step
from ..schemas import normalize_upload_date, without_media_tracks
from ..youtube import MAX_CONCURRENT_METADATA_FETCHES, YtDlpClient, lookup_warning
from .candidates import (
    ChunkResult,
    VideoResult,
    dedupe_candidates,
    filter_candidates,
    left_out_reason,
    popularity,
    rank_by_value,
    video_result,
)
from .discovery import channel_listings, youtube_candidates
from .request import ResolvedRequest, SearchRequest, resolve_request

YOUTUBE_OVERSAMPLE_FACTOR = 3
DATE_FILTER_OVERSAMPLE_FACTOR = 12

logger = logging.getLogger(__name__)


def search_videos(request: SearchRequest) -> list[VideoResult] | list[ChunkResult]:
    resolved = resolve_request(request)

    collected = dedupe_candidates(collect_candidates(resolved))
    candidates = _filter_and_report(collected, resolved)
    if request.mode == "semantic":
        from .semantic import search_transcripts

        return search_transcripts(resolved, candidates)
    if resolved.sort == "recency":
        candidates = rank_by_value(
            candidates,
            value=lambda candidate: candidate["upload_date"],
        )
    elif resolved.sort == "popularity":
        candidates = rank_by_value(
            candidates,
            value=popularity,
        )

    return [video_result(candidate) for candidate in candidates[: resolved.limit]]


def collect_candidates(resolved: ResolvedRequest) -> list[dict[str, Any]]:
    """Fetch extra channel uploads when a local date filter can discard them. Global searches send the date bounds to YouTube."""
    request = resolved.request
    fields = required_fields(resolved)
    if not request.channels:
        entries = youtube_candidates(
            resolved, fetch_limit=resolved.limit * YOUTUBE_OVERSAMPLE_FACTOR
        )
        # Results keep YouTube's relevance order, so the first `limit` candidates to pass are the results.
        wanted = (
            resolved.limit
            if request.mode == "native" and resolved.sort == "relevance"
            else None
        )
        return hydrate_candidates(entries, resolved, fields=fields, wanted=wanted)
    # Each listing is newest first, which recency keeps and relevance leaves as it is, so a channel's first `limit` candidates to pass are the most it can add to the results.
    wanted = (
        resolved.limit
        if request.mode == "native" and resolved.sort != "popularity"
        else None
    )
    candidates: list[dict[str, Any]] = []
    for listing in channel_listings(
        request,
        limit=resolved.limit * DATE_FILTER_OVERSAMPLE_FACTOR
        if resolved.has_upload_bounds
        else resolved.limit,
    ):
        candidates.extend(
            hydrate_candidates(
                listing, resolved, fields=fields, newest_first=True, wanted=wanted
            )
        )
    return candidates


def required_fields(resolved: ResolvedRequest) -> frozenset[str]:
    request = resolved.request
    native_sort = resolved.sort if request.mode == "native" else None
    fields: set[str] = set()
    if (
        request.min_views is not None
        or request.max_views is not None
        or native_sort == "popularity"
    ):
        fields.add("view_count")
    if (
        resolved.min_duration_seconds is not None
        or resolved.max_duration_seconds is not None
    ):
        fields.add("duration")
    if (request.channels and resolved.has_upload_bounds) or native_sort == "recency":
        fields.add("upload_date")
    return frozenset(fields)


def hydrate_candidates(
    candidates: list[dict[str, Any]],
    resolved: ResolvedRequest,
    *,
    fields: frozenset[str],
    newest_first: bool = False,
    wanted: int | None = None,
) -> list[dict[str, Any]]:
    """Fetch missing fields only for candidates that pass the preliminary filter with unknown values allowed.

    A newest-first listing stops after a batch crosses the upload cutoff. A requested count stops lookups after enough candidates pass.
    Preliminary rejects come last for reporting. Failed lookups carry `lookup_error` into strict filtering.
    Semantic results retain the complete lookup for caption retrieval.
    """
    survivors = filter_candidates(candidates, resolved, allow_missing=True)
    stop_before = resolved.upload_cutoff if newest_first else None
    batch_size = (
        MAX_CONCURRENT_METADATA_FETCHES
        if stop_before is not None or wanted is not None
        else len(survivors)
    )
    lookups = sum(_missing(candidate, fields) for candidate in survivors)
    if lookups:
        step("looking up %d of %d videos found", lookups, len(candidates))
    client = YtDlpClient()

    def lookup(video_id: str) -> dict[str, Any]:
        metadata = client.metadata(video_id, streams=False)
        return (
            metadata
            if resolved.request.mode == "semantic"
            else without_media_tracks(metadata, keep_captions=False)
        )

    hydrated: list[dict[str, Any]] = []
    passing = 0
    for start in range(0, len(survivors), max(batch_size, 1)):
        batch = survivors[start : start + batch_size]
        metadata_by_id, failures = collect_concurrently(
            {
                candidate["id"]: candidate["id"]
                for candidate in batch
                if _missing(candidate, fields)
            },
            lookup,
            max_workers=MAX_CONCURRENT_METADATA_FETCHES,
        )
        for candidate in batch:
            if candidate["id"] in failures:
                hydrated.append(
                    {**candidate, "lookup_error": failures[candidate["id"]]}
                )
                continue
            metadata = metadata_by_id.get(candidate["id"])
            hydrated.append(
                candidate
                if metadata is None
                else {
                    **candidate,
                    **metadata,
                    "id": candidate["id"],
                    "upload_date": normalize_upload_date(metadata.get("upload_date")),
                    "source": candidate["source"],
                    "metadata": metadata,
                }
            )
        if stop_before is not None and any(
            candidate["upload_date"] is not None
            and candidate["upload_date"] < stop_before
            for candidate in hydrated[start:]
        ):
            step("reached uploads before %s; no more lookups needed", stop_before)
            break
        if wanted is not None:
            passing += len(filter_candidates(hydrated[start:], resolved))
            if passing >= wanted:
                step("%d videos to keep; no more lookups needed", wanted)
                break
    survivor_ids = {candidate["id"] for candidate in survivors}
    return [
        *hydrated,
        *(candidate for candidate in candidates if candidate["id"] not in survivor_ids),
    ]


def _filter_and_report(
    collected: list[dict[str, Any]], resolved: ResolvedRequest
) -> list[dict[str, Any]]:
    kept = []
    reasons: Counter[str] = Counter()
    for candidate in collected:
        reason = left_out_reason(candidate, resolved)
        if reason is None:
            kept.append(candidate)
        elif "lookup_error" in candidate:
            reasons["whose lookup failed"] += 1
        else:
            reasons[reason] += 1
    _report_failed_lookups(collected, passing=len(kept))
    if reasons:
        step(
            "left out %d of %d videos: %s",
            reasons.total(),
            len(collected),
            ", ".join(f"{count} {reason}" for reason, count in reasons.most_common()),
        )
    return kept


def _report_failed_lookups(collected: list[dict[str, Any]], *, passing: int) -> None:
    """Raises when every lookup failed and no video passes the filters, which would read as a search that found nothing."""
    failures = {
        candidate["id"]: candidate["lookup_error"]
        for candidate in collected
        if "lookup_error" in candidate
    }
    if not failures:
        return
    fetched = sum("metadata" in candidate for candidate in collected)
    warning = lookup_warning(failures, attempted=len(failures) + fetched)
    if not fetched and not passing:
        raise RuntimeError(warning)
    logger.warning(warning)


def _missing(candidate: dict[str, Any], fields: frozenset[str]) -> bool:
    return any(candidate.get(field) is None for field in fields)
