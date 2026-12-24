"""Render transcript and summary reading copies with the same title and facts as the terminal preview, laid out so line-based tools such as grep and sed find their way through it."""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
import re
from typing import Literal

from .schemas import (
    TranscriptDocument,
    TranscriptSegment,
    TranscriptSource,
    VideoMetadata,
)
from .transcript import split_sentences
from .video_files import result_path

TRANSCRIPT_SOURCE_LABELS: dict[TranscriptSource, str] = {
    "subtitles": "manual captions",
    "automatic_captions": "automatic captions",
    "speech-to-text": "speech-to-text",
}

# Timed and sentence layouts insert chapter headings here. An article already contains its own paragraphs and headings.
type TranscriptLayout = Literal["timed", "sentences", "article"]
type TranscriptFormat = Literal["md", "txt"]

# Chapter headings, which a saved article carries in its text. `## TITLE` → `TITLE`.
HEADING_MARK = re.compile(r"^## ", re.MULTILINE)


def transcript_layout(
    document: TranscriptDocument, *, timestamps: bool
) -> TranscriptLayout:
    if timestamps and document.timed:
        return "timed"
    # Without timestamps, a rewrite takes the article route.
    if document.rewrite is not None and not timestamps:
        return "article"
    return "sentences"


def transcript_copy_path(
    source: Path, layout: TranscriptLayout, file_format: TranscriptFormat
) -> Path:
    """One original reads with or without times, so its timed copy says so, while a timed rewrite's own name already does. `sources/STEM.json` → `results/STEM.md`, or `results/STEM_timed.txt` for timed plain text."""
    timed = layout == "timed" and not source.stem.endswith("_timed")
    return result_path(source, f"{'_timed' if timed else ''}.{file_format}")


def transcript_page(
    document: TranscriptDocument,
    layout: TranscriptLayout,
    file_format: TranscriptFormat,
) -> str:
    fields = [
        *video_fields(document.metadata),
        ("Transcript source", TRANSCRIPT_SOURCE_LABELS[document.source]),
    ]
    if document.stt_model is not None:
        fields.append(("Transcribed by", document.stt_model))
    if (rewrite := document.rewrite) is not None:
        fields.append(
            ("Translation", f"{document.language} by {rewrite.model}")
            if rewrite.translated
            else ("Refined by", rewrite.model)
        )
    match layout:
        case "timed":
            # Markdown joins adjacent lines into one, so there each timed line is its own paragraph.
            separator = "\n\n" if file_format == "md" else "\n"
            body = _under_chapters(document, document.segments, _timed_line, separator)
        case "sentences":
            body = _under_chapters(
                document,
                split_sentences(document.segments),
                lambda sentence: sentence.text,
                "\n",
            )
        case "article":
            body = document.text
    title = video_title(document.metadata)
    match file_format:
        case "md":
            return markdown_page(title, fields, body)
        case "txt":
            return _plain_page(title, fields, HEADING_MARK.sub("", body))


def summary_page(metadata: VideoMetadata, summary: str, *, model: str) -> str:
    return markdown_page(
        video_title(metadata),
        [*video_fields(metadata), ("Summarized by", model)],
        summary,
    )


def markdown_page(title: str, fields: list[tuple[str, str]], body: str) -> str:
    # Two trailing spaces are Markdown's line break, so the facts render one per line without being a list.
    header = "  \n".join(f"{name}: {value}" for name, value in fields)
    return f"# {title}\n\n{header}\n\n{body}\n"


def video_title(metadata: VideoMetadata) -> str:
    return metadata.title or metadata.video_id


def video_fields(metadata: VideoMetadata) -> list[tuple[str, str]]:
    fields = []
    if metadata.channel:
        fields.append(("Author", metadata.channel))
    channel = metadata.channel_handle or metadata.channel_id
    if channel:
        fields.append(("Channel", channel))
    if metadata.upload_date:
        fields.append(("Published", metadata.upload_date))
    if metadata.duration_seconds is not None:
        fields.append(("Duration", format_timestamp(metadata.duration_seconds)))
    fields.append(("URL", metadata.url))
    return fields


def _plain_page(title: str, fields: list[tuple[str, str]], body: str) -> str:
    header = "\n".join(f"{name}: {value}" for name, value in fields)
    return f"{title}\n\n{header}\n\n{body}\n"


def _under_chapters(
    document: TranscriptDocument,
    segments: list[TranscriptSegment],
    line: Callable[[TranscriptSegment], str],
    separator: str,
) -> str:
    starts = document.chapter_starts(segments)
    blocks: list[str] = []
    for start, end in pairwise([*starts, len(segments)]):
        if title := starts[start]:
            blocks.append(f"## {title}")
        blocks.append(separator.join(line(segment) for segment in segments[start:end]))
    return "\n\n".join(blocks)


def _timed_line(segment: TranscriptSegment) -> str:
    return f"[{format_timestamp(segment.start_seconds)}] {segment.text}"


def format_timestamp(seconds: float) -> str:
    """Always HH:MM:SS, rounded down: 3725.9 → `01:02:05`."""
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, remaining_seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{remaining_seconds:02d}"
