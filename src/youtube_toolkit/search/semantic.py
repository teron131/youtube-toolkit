"""Semantic search ranks filtered candidates by title, then by transcript chunks, entirely within one invocation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from ..config import (
    API_EMBEDDING_CUTOFFS,
    EmbeddingCutoffs,
    config_value,
    local_embedding_cutoffs,
)
from ..embeddings import (
    EmbeddingClient,
    LocalTextEmbeddingClient,
    local_embedding_installed,
)
from ..execution import collect_concurrently, step
from ..schemas import TranscriptDocument
from ..transcript import fetch_transcript
from .candidates import ChunkResult, VideoResult, video_fields, video_result
from .request import ResolvedRequest

MAX_CONCURRENT_TRANSCRIPT_FETCHES = 16
TRANSCRIPT_CHUNK_CHARS = 1200
TRANSCRIPT_CHUNK_OVERLAP_CHARS = 200
TITLE_PREFILTER_FACTOR = 3
TITLE_PREFILTER_MIN = 15
TITLE_PREFILTER_MAX = 60


@dataclass(frozen=True, slots=True)
class PreparedChunk:
    chunk_index: int
    text: str
    candidate: dict[str, Any]

    @property
    def video_id(self) -> str:
        return self.candidate["id"]


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    prepared: PreparedChunk
    similarity: float


def search_transcripts(
    resolved: ResolvedRequest, candidates: list[dict[str, Any]]
) -> list[VideoResult] | list[ChunkResult]:
    """Individual title, caption and chunk failures become warnings. A failed query embedding or no usable chunk embeddings aborts the search."""
    request = resolved.request
    if not candidates:
        raise unprepared_embeddings_error([])
    embedder, cutoffs, cutoff_warning = text_embedder()
    with embedder:
        query_embeddings = [
            embedder.embed(query) for query in dict.fromkeys(request.queries)
        ]
        step("ranking %d titles by meaning", len(candidates))
        candidates, title_failures = shortlist_by_title(
            candidates,
            query_embeddings,
            limit=resolved.limit,
            embedder=embedder,
            min_similarity=cutoffs.search_title,
        )
        chunks, transcript_failures = fetch_transcript_chunks(candidates)
        step("embedding %d transcript chunks", len(chunks))
        vectors, chunk_failures = embedder.embed([chunk.text for chunk in chunks])
    if not vectors:
        raise unprepared_embeddings_error(
            [*transcript_failures.values(), *chunk_failures.values()]
        )
    scored = score_chunks(
        chunks, vectors, query_embeddings, min_similarity=cutoffs.search_result
    )

    shared_warnings = [
        *([cutoff_warning] if cutoff_warning else []),
        *compact_stage_failures("title embedding", title_failures),
        *compact_stage_failures("transcript preparation", transcript_failures),
    ]
    chunk_warnings = chunk_failure_warnings(chunks, chunk_failures)

    def warnings_for(video_id: str) -> list[str]:
        return [*shared_warnings, *chunk_warnings.get(video_id, [])]

    if resolved.return_type == "chunk":
        return [
            chunk_result(chunk, warnings=warnings_for(chunk.prepared.video_id))
            for chunk in scored[: resolved.limit]
        ]

    video_scores: dict[str, float] = {}
    for chunk in scored:
        video_scores.setdefault(chunk.prepared.video_id, chunk.similarity)
    ranked_candidates = sorted(
        (candidate for candidate in candidates if candidate["id"] in video_scores),
        key=lambda candidate: video_scores[candidate["id"]],
        reverse=True,
    )
    return [
        video_result(
            candidate,
            score=video_scores[candidate["id"]],
            warnings=warnings_for(candidate["id"]),
        )
        for candidate in ranked_candidates[: resolved.limit]
    ]


def text_embedder() -> tuple[
    EmbeddingClient | LocalTextEmbeddingClient, EmbeddingCutoffs, str | None
]:
    """An embedding API key wins; without one the local model runs when its libraries are installed."""
    if config_value("EMBEDDING_API_KEY") is None and local_embedding_installed():
        client = LocalTextEmbeddingClient()
        cutoffs, warning = local_embedding_cutoffs(client.model)
        return client, cutoffs, warning
    return EmbeddingClient(), API_EMBEDDING_CUTOFFS, None


def shortlist_by_title(
    candidates: list[dict[str, Any]],
    query_embeddings: list[list[float]],
    *,
    limit: int,
    embedder: EmbeddingClient | LocalTextEmbeddingClient,
    min_similarity: float,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Score titles before fetching transcripts to bound transcript and chunk-embedding work.

    Candidates below the title threshold are dropped unless none pass; untitled or unembedded candidates are dropped only when some title scored.
    """
    titles = {
        candidate["id"]: title.strip()
        for candidate in candidates
        if isinstance((title := candidate.get("title")), str) and title.strip()
    }
    vectors, text_failures = embedder.embed(list(titles.values()))
    failures = {
        video_id: text_failures[title]
        for video_id, title in titles.items()
        if title in text_failures
    }
    if not vectors:
        return candidates, failures
    scored = sorted(
        (
            (best_similarity(query_embeddings, vectors[title]), candidate)
            for candidate in candidates
            if (title := titles.get(candidate["id"])) is not None and title in vectors
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    relevant = [candidate for score, candidate in scored if score >= min_similarity]
    shortlist_size = min(
        len(candidates),
        TITLE_PREFILTER_MAX,
        max(limit * TITLE_PREFILTER_FACTOR, TITLE_PREFILTER_MIN),
    )
    shortlist = relevant or [candidate for _score, candidate in scored]
    return shortlist[:shortlist_size], failures


def fetch_transcript_chunks(
    candidates: list[dict[str, Any]],
) -> tuple[list[PreparedChunk], dict[str, str]]:
    """Fetch captions without speech-to-text and split them in shortlist order. Return failures by video ID.

    Full transcript documents leave scope before chunk embedding.
    """

    def fetch(candidate: dict[str, Any]) -> TranscriptDocument:
        return fetch_transcript(
            candidate["id"],
            stt="never",
            metadata=candidate.get("metadata"),
            fresh=False,
        ).value

    step("fetching the transcripts of %d videos", len(candidates))
    documents, failures = collect_concurrently(
        {candidate["id"]: candidate for candidate in candidates},
        fetch,
        max_workers=MAX_CONCURRENT_TRANSCRIPT_FETCHES,
    )
    # Completion order must not break ties.
    prepared: list[PreparedChunk] = []
    for candidate in candidates:
        document = documents.get(candidate["id"])
        if document is None:
            continue
        prepared.extend(
            PreparedChunk(
                chunk_index=chunk_index,
                text=text,
                candidate=candidate,
            )
            for chunk_index, text in enumerate(split_transcript_chunks(document.text))
        )
    return prepared, {video_id: str(error) for video_id, error in failures.items()}


def score_chunks(
    chunks: list[PreparedChunk],
    vectors: dict[str, list[float]],
    query_embeddings: list[list[float]],
    *,
    min_similarity: float,
) -> list[ScoredChunk]:
    scored: list[ScoredChunk] = []
    for chunk in chunks:
        vector = vectors.get(chunk.text)
        if vector is None:
            continue
        similarity = best_similarity(query_embeddings, vector)
        if similarity < min_similarity:
            continue
        scored.append(ScoredChunk(prepared=chunk, similarity=similarity))
    return sorted(scored, key=lambda chunk: chunk.similarity, reverse=True)


def chunk_result(chunk: ScoredChunk, *, warnings: list[str]) -> ChunkResult:
    result: ChunkResult = {
        "type": "chunk",
        "video_id": chunk.prepared.video_id,
        "chunk_index": chunk.prepared.chunk_index,
        "text": chunk.prepared.text,
        "score": chunk.similarity,
        "video": video_fields(chunk.prepared.candidate),
    }
    if warnings:
        result["warnings"] = warnings
    return result


def chunk_failure_warnings(
    chunks: list[PreparedChunk],
    failures: dict[str, str],
) -> dict[str, list[str]]:
    failed_by_video: dict[str, list[str]] = {}
    for chunk in chunks:
        error = failures.get(chunk.text)
        if error is not None:
            failed_by_video.setdefault(chunk.video_id, []).append(error)
    return {
        video_id: [
            f"{video_id}: {len(failed)} transcript chunk embedding(s) failed: {failed[0]}"
        ]
        for video_id, failed in failed_by_video.items()
    }


def compact_stage_failures(
    stage: str,
    failures: dict[str, str],
) -> list[str]:
    """Stage warnings attach to every result, so only the first three failures are spelled out."""
    if not failures:
        return []
    details = "; ".join(f"{key}: {error}" for key, error in list(failures.items())[:3])
    return [f"{stage} skipped {len(failures)} item(s): {details}"]


def unprepared_embeddings_error(failures: list[str]) -> RuntimeError:
    detail = "; ".join(failures[:3]) or "no transcript chunks were available"
    return RuntimeError(
        f"semantic search could not prepare transcript embeddings: {detail}"
    )


def split_transcript_chunks(transcript: str) -> list[str]:
    # Collapse whitespace before slicing overlapping character windows. `"  A  B\nC"` → `["A B C"]`.
    clean_transcript = " ".join(transcript.split())
    chunks: list[str] = []
    start = 0
    while start < len(clean_transcript):
        end = min(len(clean_transcript), start + TRANSCRIPT_CHUNK_CHARS)
        chunk = clean_transcript[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(clean_transcript):
            break
        start = end - TRANSCRIPT_CHUNK_OVERLAP_CHARS
    return chunks


def best_similarity(query_embeddings: list[list[float]], vector: list[float]) -> float:
    """Each query has equal weight. The closest one determines the score."""
    return max(cosine_similarity(query, vector) for query in query_embeddings)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        return 0.0
    norms = math.sqrt(math.sumprod(left, left) * math.sumprod(right, right))
    if not norms:
        return 0.0
    return math.sumprod(left, right) / norms
