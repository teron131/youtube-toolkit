"""The JSON results as pages to read, one per part that saves JSON, each with the text that copying it gives.

On screen a page shows as plain text, since the titles, descriptions, and comments in it are strangers' words that could otherwise be read as Markdown or markup.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from textual.content import Content

from ...artifacts import read_json
from ...identity import normalize_youtube_url, require_video_id
from ...reading_copies import (
    TRANSCRIPT_SOURCE_LABELS,
    format_timestamp,
    markdown_page,
    video_fields,
    video_title,
)
from ...schemas import VideoMetadata
from ...video_files import short_name
from ...youtube import list_languages

type JsonPart = Literal["comments", "metadata", "vision"]


@dataclass(frozen=True, slots=True)
class Section:
    heading: str
    text: str


@dataclass(frozen=True, slots=True)
class Page:
    title: str
    fields: list[tuple[str, str]]
    sections: list[Section]

    @property
    def text(self) -> str:
        body = "\n\n".join(
            f"## {section.heading}\n\n{section.text}" for section in self.sections
        )
        return markdown_page(self.title, self.fields, body)

    @property
    def content(self) -> Content:
        blocks = [_header(self.title, self.fields)]
        for section in self.sections:
            blocks.append(Content.styled(section.heading, "underline $primary"))
            blocks.append(Content(section.text))
        return Content("\n\n").join(blocks)


@dataclass(frozen=True, slots=True)
class Comment:
    text: str
    like_count: int | None

    @property
    def likes(self) -> str:
        if self.like_count is None:
            return "likes unknown"
        return f"{self.like_count:,} {'like' if self.like_count == 1 else 'likes'}"


@dataclass(frozen=True, slots=True)
class CommentsPage:
    title: str
    fields: list[tuple[str, str]]
    comments: list[Comment]

    @property
    def text(self) -> str:
        body = "\n\n".join(
            f"{comment.likes}\n{comment.text}" for comment in self.comments
        )
        return markdown_page(self.title, self.fields, body)

    @property
    def header(self) -> Content:
        return _header(self.title, self.fields)


def read_page(part: JsonPart, path: Path) -> Page | CommentsPage:
    saved = read_json(path)
    match part:
        case "comments":
            return _comments_page(saved)
        case "metadata":
            return _metadata_page(saved)
        case "vision":
            return _picks_page(saved["data"])


def _header(title: str, fields: list[tuple[str, str]]) -> Content:
    lines = [
        Content.assemble(f"{name}: ", (value, "underline" if name == "URL" else ""))
        for name, value in fields
    ]
    return Content("\n").join(
        [Content.styled(title, "bold $primary"), Content(""), *lines]
    )


def _comments_page(saved: dict[str, Any]) -> CommentsPage:
    video = VideoMetadata(
        video_id=require_video_id(saved["url"]),
        url=saved["url"],
        title=saved["title"],
        # The library also opens comments saved without these facts by toolkit 0.39.0 and earlier.
        channel=saved.get("channel"),
        channel_id=saved.get("channel_id"),
        channel_handle=saved.get("channel_handle"),
        upload_date=saved.get("upload_date"),
        duration_seconds=saved.get("duration_seconds"),
    )
    return CommentsPage(
        video_title(video),
        video_fields(video),
        [Comment(**comment) for comment in saved["comments"]],
    )


def _metadata_page(saved: dict[str, Any]) -> Page:
    # Saved without them by toolkit 0.47.0 and earlier.
    captions = saved.pop("captions", None)
    video = VideoMetadata.from_dict(saved)
    fields = video_fields(video)
    if captions is not None:
        fields += [
            (
                TRANSCRIPT_SOURCE_LABELS[source].capitalize(),
                list_languages(languages) or "none",
            )
            for source, languages in captions.items()
        ]
    if video.view_count is not None:
        fields.append(("Views", f"{video.view_count:,}"))
    if video.like_count is not None:
        fields.append(("Likes", f"{video.like_count:,}"))
    if video.width and video.height:
        fields.append(("Picture", f"{video.width}x{video.height}"))
    if video.thumbnail:
        fields.append(("Thumbnail", video.thumbnail))
    if video.tags:
        fields.append(("Tags", ", ".join(video.tags)))
    sections = []
    if video.chapters:
        chapters = [
            f"[{format_timestamp(chapter.start_seconds)}] {chapter.title}"
            for chapter in video.chapters
        ]
        sections.append(Section("Chapters", "\n".join(chapters)))
    if video.description:
        sections.append(Section("Description", video.description))
    return Page(video_title(video), fields, sections)


def _picks_page(picks: dict[str, Any]) -> Page:
    model = picks["decision_model"] or picks["embedding_model"]
    mode = picks["selection_mode"]
    fields = [
        ("URL", normalize_youtube_url(picks["video_id"])),
        ("Duration", format_timestamp(picks["duration_seconds"])),
        (
            "Frames",
            f"{picks['frame_count']} of {picks['candidate_count']} candidates",
        ),
        ("Picked by", mode if model is None else f"{mode}, {model}"),
    ]
    fields += [
        ("Warning", picks[name])
        for name in ("transcript_warning", "embedding_warning", "decision_warning")
        if picks[name]
    ]
    frames = [_frame_line(frame) for frame in picks["frames"]]
    return Page("Screenshots", fields, [Section("Frames", "\n".join(frames))])


def _frame_line(frame: dict[str, Any]) -> str:
    """Only the routes that use a model rank the frames."""
    line = f"[{format_timestamp(frame['timestamp_seconds'])}] {short_name(Path(frame['image_path']))}"
    if frame["relevance"] is None:
        return line
    return f"{line}  rank {frame['relevance']['selection_rank']}"
