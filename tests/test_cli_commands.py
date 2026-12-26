"""CLI command tests."""

import argparse
import asyncio
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any
import warnings

import httpx2
import numpy as np
from PIL import Image
import pytest
from textual.widgets import Button, Input, OptionList, Select, TabbedContent

from youtube_toolkit import config, decisions, summary
from youtube_toolkit.artifacts import Cached, save_json
from youtube_toolkit.cli import commands, health, setup
from youtube_toolkit.cli.__main__ import main
from youtube_toolkit.cli.parser import build_parser
from youtube_toolkit.cli.tui.app import ToolkitApp
from youtube_toolkit.cli.tui.library import LibraryScreen
from youtube_toolkit.cli.tui.outputs import PicksEntry, entries
from youtube_toolkit.cli.tui.pages import read_page
from youtube_toolkit.download import frames as frame_downloads, media
from youtube_toolkit.schemas import (
    TranscriptDocument,
    TranscriptRewrite,
    TranscriptSegment,
    VideoChapter,
    VideoMetadata,
)
from youtube_toolkit.search.request import ChannelTarget, SearchRequest
from youtube_toolkit.video_files import saved_videos
from youtube_toolkit.youtube import PieceStream, UnreadableStream, YtDlpClient

VIDEOS = Path(".youtube-toolkit/videos")


@pytest.fixture(autouse=True)
def working_directory(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)


def saved_part(capsys, part: str) -> dict[str, Any]:
    path = Path(json.loads(capsys.readouterr().out)[part]["path"])
    return json.loads(path.read_text(encoding="utf-8"))


def caption_track(name: str) -> dict[str, str]:
    return {
        "ext": "json3",
        "name": name,
        "url": "https://www.youtube.com/api/timedtext",
    }


def test_parser_normalizes_string_arguments_before_handlers() -> None:
    video_args = build_parser().parse_args(
        [
            "video",
            "'https://www.youtube.com/watch?v=JpSHyEIZ_bo'",
            "--comments",
            "' pricing '",
        ]
    )
    search_args = build_parser().parse_args(
        [
            "search",
            "'agent memory'",
            "'langgraph'",
            "--semantic",
            "'video'",
            "--in-channels",
            "'@OpenAI'",
            "--include-channel-names",
            "'OpenAI'",
            "--exclude-titles",
            "'shorts'",
            "--sort",
            "'popularity'",
        ]
    )
    unmatched_quote_args = build_parser().parse_args(["search", "'earnings"])

    assert video_args.video_refs == ["https://www.youtube.com/watch?v=JpSHyEIZ_bo"]
    assert video_args.comments == "pricing"
    assert search_args.queries == ["agent memory", "langgraph"]
    assert search_args.semantic == "video"
    assert search_args.channels == ["@OpenAI"]
    assert search_args.include_channel == ["OpenAI"]
    assert search_args.exclude_title == ["shorts"]
    assert search_args.sort == "popularity"
    assert unmatched_quote_args.queries == ["'earnings"]


def test_video_command_saves_metadata_alone_without_part_flags(
    monkeypatch, tmp_path, capsys
) -> None:
    class FakeClient:
        def metadata(self, video_ref: str, *, streams: bool) -> dict[str, object]:
            assert video_ref == "JpSHyEIZ_bo"
            assert not streams
            return {
                "id": "JpSHyEIZ_bo",
                "title": "Example",
                "uploader": "Example Channel",
                "channel_id": "UC1234567890123456789012",
                "channel_handle": "@example",
                "upload_date": "20260716",
                "duration": 125.5,
                "view_count": 42_000,
                "like_count": 1_200,
                "description": "Video description",
                "thumbnail": "https://example.com/thumbnail.jpg",
                "chapters": [
                    {"title": "Introduction", "start_time": 0, "end_time": 60},
                    {"title": "Demo", "start_time": 60},
                ],
                "formats": [{"format_id": "provider-internal"}],
                "subtitles": {"zh": [caption_track("Chinese")]},
                "automatic_captions": {
                    "en-orig": [caption_track("English (Original)")],
                    "en": [caption_track("English")],
                },
                "width": 2560,
                "height": 1440,
                "fps": 60,
                "tags": ["TAG"],
                "heatmap": [{"start_time": 0.0, "end_time": 1.2, "value": 1.0}],
            }

    monkeypatch.setattr(commands, "YtDlpClient", FakeClient)

    assert main(["video", "JpSHyEIZ_bo"]) == 0
    path = tmp_path / VIDEOS / "Example_JpSHyEIZ_bo/sources/Example_metadata.json"
    captions = {"subtitles": {"zh": "Chinese"}, "automatic_captions": {"en": "English"}}
    assert json.loads(capsys.readouterr().out) == {
        "metadata": {
            "path": str(path),
            "title": "Example",
            "channel": "Example Channel",
            "duration_seconds": 125.5,
            "captions": captions,
        }
    }
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "video_id": "JpSHyEIZ_bo",
        "url": "https://www.youtube.com/watch?v=JpSHyEIZ_bo",
        "title": "Example",
        "channel": "Example Channel",
        "channel_id": "UC1234567890123456789012",
        "channel_handle": "@example",
        "upload_date": "2026-07-16",
        "duration_seconds": 125.5,
        "view_count": 42_000,
        "like_count": 1_200,
        "description": "Video description",
        "thumbnail": "https://example.com/thumbnail.jpg",
        "width": 2560,
        "height": 1440,
        "fps": 60.0,
        "tags": ["TAG"],
        "chapters": [
            {"title": "Introduction", "start_seconds": 0.0, "end_seconds": 60.0},
            {"title": "Demo", "start_seconds": 60.0, "end_seconds": None},
        ],
        "most_replayed": [{"start_seconds": 0.0, "end_seconds": 1.2, "intensity": 1.0}],
        "captions": captions,
    }
    page = read_page("metadata", path)
    assert ("Subtitles", "Chinese [zh]") in page.fields
    assert ("Automatic captions", "English [en]") in page.fields


def test_several_videos_come_back_as_a_list_and_one_that_fails_leaves_the_others(
    monkeypatch, tmp_path, capsys
) -> None:
    looked_up = []

    class FakeClient:
        def metadata(self, video_ref: str, *, streams: bool) -> dict[str, object]:
            looked_up.append(video_ref)
            if video_ref == "dQw4w9WgXcQ":
                raise RuntimeError("Video unavailable")
            return {"id": video_ref, "title": "TITLE"}

    monkeypatch.setattr(commands, "YtDlpClient", FakeClient)
    refs = ["https://youtu.be/JpSHyEIZ_bo, dQw4w9WgXcQ", "JpSHyEIZ_bo 5Bmp9cz1JN8"]

    assert main(["video", *refs]) == 1

    captured = capsys.readouterr()
    first, failed, last = json.loads(captured.out)
    assert first["url"] == "https://www.youtube.com/watch?v=JpSHyEIZ_bo"
    assert Path(first["metadata"]["path"]).parts[-3] == "TITLE_JpSHyEIZ_bo"
    assert failed == {
        "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "error": "Video unavailable",
    }
    assert Path(last["metadata"]["path"]).parts[-3] == "TITLE_5Bmp9cz1JN8"
    assert sorted(looked_up) == ["5Bmp9cz1JN8", "JpSHyEIZ_bo", "dQw4w9WgXcQ"]
    assert "error: 1 of 3 videos failed" in captured.err
    assert main(["video", "dQw4w9WgXcQ", "dQw4w9WgXcQ"]) == 1
    assert "error: Video unavailable" in capsys.readouterr().err
    looked_up.clear()
    assert main(["video", "JpSHyEIZ_bo", "not a video"]) == 1
    assert "Could not find a YouTube video ID in 'not'" in capsys.readouterr().err
    assert looked_up == []


def test_all_of_several_videos_failing_still_lists_each_error(
    monkeypatch, capsys
) -> None:
    class FakeClient:
        def metadata(self, video_ref: str, *, streams: bool) -> dict[str, object]:
            raise RuntimeError(f"{video_ref} unavailable")

    monkeypatch.setattr(commands, "YtDlpClient", FakeClient)

    assert main(["video", "JpSHyEIZ_bo", "dQw4w9WgXcQ"]) == 1

    captured = capsys.readouterr()
    assert [result["error"] for result in json.loads(captured.out)] == [
        "JpSHyEIZ_bo unavailable",
        "dQw4w9WgXcQ unavailable",
    ]
    assert "error: 2 of 2 videos failed" in captured.err


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (
            ["video", "JpSHyEIZ_bo", "--transcirpt"],
            "unrecognized arguments: --transcirpt; did you mean --transcript?",
        ),
        (
            ["video", "JpSHyEIZ_bo", "-transcript"],
            "unrecognized arguments: -transcript; did you mean --transcript?",
        ),
        (
            ["video", " , "],
            "argument url: expected at least one value",
        ),
        (
            ["video", "JpSHyEIZ_bo", "--trans"],
            "unrecognized arguments: --trans; did you mean --transcript or --translate?",
        ),
        (
            ["video", "JpSHyEIZ_bo", "--transcript", "dQw4w9WgXcQ"],
            "give every url together, before the options",
        ),
        (
            ["video", "JpSHyEIZ_bo", "--transcript", "srt"],
            "choose from md, txt, json)\n",
        ),
        (
            ["video", "--at", "1:15", "JpSHyEIZ_bo", "--download", "frames"],
            "required: url; put it before the options",
        ),
        (["video", "--transcript"], "required: url"),
        (
            ["video", "JpSHyEIZ_bo", "--download", "--start", "1", "--start", "2"],
            "argument --start: given more than once",
        ),
    ],
)
def test_mistyped_misplaced_and_repeated_arguments_are_named(
    capsys, arguments, message
) -> None:
    with pytest.raises(SystemExit) as error:
        main(arguments)

    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "written",
    [
        ["A", "B"],
        ["A B"],
        ["A, B"],
        ["A,B,"],
        ["A\nB\n"],
    ],
)
def test_several_values_can_be_written_apart_or_together(written) -> None:
    parser = build_parser()

    def parse(*arguments: str, first: str, second: str) -> argparse.Namespace:
        values = [text.replace("A", first).replace("B", second) for text in written]
        return parser.parse_args([*arguments, *values])

    videos = ["JpSHyEIZ_bo", "https://youtu.be/dQw4w9WgXcQ?t=10"]
    parsed = parse("video", first=videos[0], second=videos[1])
    assert parsed.video_refs == videos
    parsed = parse("video", videos[0], "--at", first="1:15", second="4:02")
    assert parsed.at == ["1:15", "4:02"]
    parsed = parse("search", "q", "--in-channels", first="@x", second="UCy")
    assert parsed.channels == ["@x", "UCy"]
    parsed = parse("search", "q", "--in-channels", "@w", first="@x", second="UCy")
    assert parsed.channels == ["@w", "@x", "UCy"]


def test_text_that_can_hold_spaces_and_commas_stays_whole() -> None:
    parsed = build_parser().parse_args(["search", "a, b", "--include-titles", "c, d"])

    assert parsed.queries == ["a, b"]
    assert parsed.include_title == ["c, d"]


@pytest.mark.parametrize(
    "written",
    [
        ["-bSHyEIZ_bo", "dQw4w9WgXcQ"],
        ["dQw4w9WgXcQ", "-bSHyEIZ_bo"],
        ["-bSHyEIZ_bo,dQw4w9WgXcQ"],
    ],
)
def test_a_video_id_can_start_with_a_dash(written) -> None:
    parsed = build_parser().parse_args(["video", *written, "--transcript"])

    assert sorted(parsed.video_refs) == ["-bSHyEIZ_bo", "dQw4w9WgXcQ"]
    assert parsed.transcript


@pytest.fixture
def comment_response(monkeypatch):
    """Fakes only the yt-dlp process, so the real parsing and recording run."""
    payload = {"id": "JpSHyEIZ_bo"}
    calls = []

    def run(command, **_kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr("youtube_toolkit.youtube.client.subprocess.run", run)
    return payload, calls


@pytest.mark.parametrize(
    ("arguments", "expected_ids", "limit"),
    [
        (["PRICING"], ["first", "second"], 100),
        (["pricing details", "--comment-limit", "1000"], ["first"], 1000),
        (["[pricing]"], ["second"], 100),
        (["STRASSE"], ["second"], 100),
        ([], ["first", "second", "third"], 100),
        ([""], ["first", "second", "third"], 100),
        (["   "], ["first", "second", "third"], 100),
        (["unmatched"], [], 100),
    ],
)
def test_comments_search_saves_matches_and_records_the_full_sample(
    comment_response, tmp_path, capsys, arguments, expected_ids, limit
) -> None:
    payload, calls = comment_response
    payload.update(
        title="Example",
        comments=[
            {
                "id": "first",
                "parent": "root",
                "text": "Pricing details\nCosts $20.",
                "like_count": 42,
            },
            {
                "id": "second",
                "parent": "root",
                "text": "Straße [pricing] discussion",
                "is_pinned": True,
            },
            {"id": "third", "parent": "root", "author": "pricing", "text": None},
        ],
        formats=[{"format_id": "provider-internal"}],
    )

    assert main(["video", "JpSHyEIZ_bo", "--comments", *arguments]) == 0

    captured = capsys.readouterr()
    path = tmp_path / VIDEOS / "Example_JpSHyEIZ_bo/sources/Example_comments.json"
    assert json.loads(captured.out) == {
        "comments": {"path": str(path), "matches": len(expected_ids), "sampled": 3}
    }
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "title": "Example",
        "url": "https://www.youtube.com/watch?v=JpSHyEIZ_bo",
        "channel": None,
        "channel_id": None,
        "channel_handle": None,
        "upload_date": None,
        "duration_seconds": None,
        "query": arguments[0].strip() if arguments else "",
        "sampled": 3,
        "comments": [
            {"text": comment.get("text") or "", "like_count": comment.get("like_count")}
            for comment in payload["comments"]
            if comment["id"] in expected_ids
        ],
    }
    assert captured.err == f"youtube: sampling up to {limit} top comments\n"
    assert len(calls) == 1
    command = calls[0]
    assert "--skip-download" in command
    assert "--no-playlist" in command
    assert "--write-comments" in command
    assert command[command.index("--extractor-args") + 1] == (
        f"youtube:raise_incomplete_data;comment_sort=top;max_comments={limit},all,0,0,1;player_skip=js"
    )
    [record_path] = (tmp_path / ".youtube-toolkit/records/comments").glob("*.json")
    assert json.loads(record_path.read_text(encoding="utf-8")) == {
        "title": "Example",
        "url": "https://www.youtube.com/watch?v=JpSHyEIZ_bo",
        "comments": [
            {"text": "Pricing details\nCosts $20.", "like_count": 42},
            {"text": "Straße [pricing] discussion", "like_count": None},
            {"text": "", "like_count": None},
        ],
    }


@pytest.mark.parametrize("comments", [None, []])
def test_comments_search_returns_an_empty_array_when_none_are_available(
    comment_response, capsys, comments
) -> None:
    payload, _calls = comment_response
    payload["comments"] = comments

    assert main(["video", "JpSHyEIZ_bo", "--comments", "pricing"]) == 0
    assert saved_part(capsys, "comments")["comments"] == []


@pytest.mark.parametrize(
    ("query", "expected_texts"),
    [
        ("", ["A", "D match", "B match", "E", "C match", "F match"]),
        ("match", ["B match", "D match", "C match", "F match"]),
    ],
)
def test_comments_interleaves_next_unseen_ranked_matches(
    comment_response, capsys, query, expected_texts
) -> None:
    comments = [
        {"id": "a", "text": "A", "like_count": 100},
        {"id": "b", "text": "B match", "like_count": 40},
        {"id": "c", "text": "C match", "like_count": 30},
        {"id": "d", "text": "D match", "like_count": 90},
        {"id": "e", "text": "E", "like_count": 80},
        {"id": "f", "text": "F match", "like_count": 70},
    ]
    payload, _calls = comment_response
    payload["comments"] = [*comments, comments[0]]

    assert main(["video", "JpSHyEIZ_bo", "--comments", query]) == 0
    result = saved_part(capsys, "comments")
    assert [comment["text"] for comment in result["comments"]] == expected_texts


def test_comments_preserves_like_ties_and_unknown_counts(
    comment_response, capsys
) -> None:
    """Two comments share their text on purpose: only a repeated ID counts as a duplicate."""
    payload, _calls = comment_response
    payload["comments"] = [
        {"id": "a", "text": "Same text", "like_count": 1},
        {"id": "b", "text": "B", "like_count": None},
        {"id": "c", "text": "C", "like_count": 0},
        {"id": "d", "text": "D", "like_count": 0},
        {"id": "e", "text": "Same text", "like_count": 0},
    ]
    assert main(["video", "JpSHyEIZ_bo", "--comments"]) == 0
    assert saved_part(capsys, "comments")["comments"] == [
        {"text": "Same text", "like_count": 1},
        {"text": "C", "like_count": 0},
        {"text": "B", "like_count": None},
        {"text": "D", "like_count": 0},
        {"text": "Same text", "like_count": 0},
    ]


def test_comments_refetches_and_preserves_lean_record_history(
    comment_response, tmp_path
) -> None:
    payload, calls = comment_response
    payload["comments"] = [{"id": "a", "text": "A", "like_count": 1}]
    assert main(["video", "JpSHyEIZ_bo", "--comments"]) == 0
    directory = tmp_path / ".youtube-toolkit/records/comments"
    first_path = next(directory.glob("*.json"))
    first_copy = first_path.read_bytes()
    payload["comments"][0]["like_count"] = 2
    assert main(["video", "JpSHyEIZ_bo", "--comments"]) == 0
    assert len(calls) == 2
    assert first_path.read_bytes() == first_copy
    assert sorted(
        json.loads(path.read_text())["comments"][0]["like_count"]
        for path in directory.glob("*.json")
    ) == [1, 2]


@pytest.mark.parametrize("limit", ["0", "-1", "1001"])
def test_comments_rejects_out_of_range_fetch_limits_before_retrieval(
    comment_response, capsys, limit
) -> None:
    _payload, calls = comment_response

    assert (
        main(
            ["video", "JpSHyEIZ_bo", "--comments", "pricing", "--comment-limit", limit]
        )
        == 1
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--comment-limit must be between 1 and 1000" in captured.err
    assert calls == []


@pytest.fixture
def metadata_calls(monkeypatch):
    calls = []

    class Client:
        def metadata(self, video_ref, *, streams):
            calls.append(video_ref)
            return {"id": "JpSHyEIZ_bo", "title": "Ray tracing"}

    monkeypatch.setattr(commands, "YtDlpClient", Client)
    return calls


def test_video_transcript_saves_a_reading_copy_and_reuses_the_fetch(
    capsys, monkeypatch, tmp_path, metadata_calls
) -> None:
    document = TranscriptDocument(
        metadata=VideoMetadata(
            video_id="JpSHyEIZ_bo",
            url="https://www.youtube.com/watch?v=JpSHyEIZ_bo",
            title="What is DARKMATTER ?",
            channel="Example Channel",
            channel_id="UC1234567890123456789012",
            channel_handle="@example",
            upload_date="2026-07-16",
            duration_seconds=5025,
            view_count=120_000,
            like_count=4_500,
            chapters=[
                VideoChapter("Intro", 0, 60),
                VideoChapter("Dark matter", 60, None),
            ],
        ),
        language="en",
        source="subtitles",
        segments=[
            TranscriptSegment(
                start_seconds=0.0, end_seconds=2.5, text="First sentence."
            ),
            TranscriptSegment(
                start_seconds=62.0, end_seconds=65.0, text="Second sentence."
            ),
        ],
    )
    caption_fetches = []

    def fetch_captions(metadata, *, languages, chosen, auto_first):
        caption_fetches.append(metadata)
        return document

    monkeypatch.setattr(
        "youtube_toolkit.transcript.fetch.fetch_caption_transcript", fetch_captions
    )
    header = (
        "# What is DARKMATTER ?\n\n"
        "Author: Example Channel  \n"
        "Channel: @example  \n"
        "Published: 2026-07-16  \n"
        "Duration: 01:23:45  \n"
        "URL: https://www.youtube.com/watch?v=JpSHyEIZ_bo  \n"
        "Transcript source: subtitles\n"
    )

    assert main(["video", "JpSHyEIZ_bo", "--transcript", "json"]) == 0

    result = json.loads(capsys.readouterr().out)["transcript"]
    source = Path(result.pop("path"))
    assert result == {"language": "en", "source": "subtitles", "reused": False}
    assert [path.name for path in source.parent.iterdir()] == [source.name]
    assert json.loads(source.read_text(encoding="utf-8"))["data"]["segments"] == [
        {"start_seconds": 0.0, "end_seconds": 2.5, "text": "First sentence."},
        {"start_seconds": 62.0, "end_seconds": 65.0, "text": "Second sentence."},
    ]

    assert main(["video", "JpSHyEIZ_bo", "--transcript"]) == 0

    result = json.loads(capsys.readouterr().out)["transcript"]
    path = Path(result.pop("path"))
    text = (
        header + "\n## Intro\n\nFirst sentence.\n\n## Dark matter\n\nSecond sentence.\n"
    )
    assert result == {
        "characters": len(text),
        "language": "en",
        "source": "subtitles",
        "reused": True,
    }
    folder = tmp_path / VIDEOS / "Ray_tracing_JpSHyEIZ_bo"
    assert source == folder / "sources" / "Ray_tracing_transcript.json"
    assert path == folder / "results" / "Ray_tracing_transcript.md"
    assert path.read_text(encoding="utf-8") == text

    assert main(["video", "JpSHyEIZ_bo", "--transcript", "--timestamps"]) == 0
    timed = json.loads(capsys.readouterr().out)["transcript"]
    assert timed["path"] == str(path.with_name("Ray_tracing_transcript_timed.md"))
    assert timed["reused"] is True
    assert len(caption_fetches) == 1
    assert Path(timed["path"]).read_text(encoding="utf-8") == (
        header
        + "\n## Intro\n\n[00:00:00] First sentence.\n\n## Dark matter\n\n[00:01:02] Second sentence.\n"
    )

    plain_header = header.removeprefix("# ").replace("  \n", "\n")
    for flags, label, body in [
        ([], "", "First sentence.\n\nDark matter\n\nSecond sentence.\n"),
        (
            ["--timestamps"],
            "_timed",
            "[00:00:00] First sentence.\n\nDark matter\n\n[00:01:02] Second sentence.\n",
        ),
    ]:
        assert main(["video", "JpSHyEIZ_bo", "--transcript", "txt", *flags]) == 0
        plain = json.loads(capsys.readouterr().out)["transcript"]
        assert plain["path"] == str(path.with_name(f"{path.stem}{label}.txt"))
        assert plain["reused"] is True
        assert Path(plain["path"]).read_text(encoding="utf-8") == (
            f"{plain_header}\nIntro\n\n{body}"
        )
    assert len(caption_fetches) == 1
    assert path.read_text(encoding="utf-8") == text

    assert main(["video", "JpSHyEIZ_bo", "--transcript", "--fresh"]) == 0
    assert json.loads(capsys.readouterr().out)["transcript"]["reused"] is False
    assert len(caption_fetches) == 2

    monkeypatch.setenv("LLM_API_KEY", "key")
    rewrites = []

    def rewrite_transcript(original, _llm, *, language, refine, article, fresh):
        rewrites.append((language, refine, article, fresh))
        name = "_".join([language or "en", *(["refined"] if refine else [])])
        return Cached(
            replace(
                original.value,
                language=language or original.value.language,
                segments=[TranscriptSegment(0.0, 65.0, "Rewritten paragraph.")],
                rewrite=TranscriptRewrite("example/model", translated=bool(language)),
            ),
            False,
            original.path.with_name(f"{name}_article-abc.json"),
        )

    monkeypatch.setattr(
        "youtube_toolkit.rewrite.rewrite_transcript", rewrite_transcript
    )
    for flags, name, line in [
        (["--translate", "zh-TW"], "zh-TW", "Translation: zh-TW by example/model"),
        (["--refine"], "en_refined", "Refined by: example/model"),
    ]:
        assert main(["video", "JpSHyEIZ_bo", "--transcript", *flags]) == 0
        rewritten = Path(json.loads(capsys.readouterr().out)["transcript"]["path"])
        assert rewritten == path.with_name(f"{name}_article-abc.md")
        assert rewritten.read_text(encoding="utf-8").endswith(
            f"{line}\n\nRewritten paragraph.\n"
        )
    assert rewrites == [("zh-TW", False, True, False), (None, True, True, False)]


def test_a_speech_to_text_transcript_names_the_model_that_transcribed_it(
    capsys, monkeypatch, tmp_path, metadata_calls
) -> None:
    document = TranscriptDocument(
        metadata=VideoMetadata(
            video_id="JpSHyEIZ_bo", url="https://www.youtube.com/watch?v=JpSHyEIZ_bo"
        ),
        language="yue",
        source="speech-to-text",
        segments=[TranscriptSegment(0.0, 2.5, "First sentence.")],
        stt_model="grok-voice-transcribe-2.0",
    )
    monkeypatch.setattr(
        commands,
        "fetch_transcript",
        lambda _video_ref, **_options: Cached(
            document, False, tmp_path / "sources" / "TITLE_transcript_stt.json"
        ),
    )

    assert main(["video", "JpSHyEIZ_bo", "--transcript"]) == 0

    path = Path(json.loads(capsys.readouterr().out)["transcript"]["path"])
    assert path == tmp_path / "results" / "TITLE_transcript_stt.md"
    assert (
        "Transcript source: speech-to-text  \nTranscribed by: grok-voice-transcribe-2.0\n"
        in path.read_text(encoding="utf-8")
    )


@pytest.mark.parametrize(
    ("source", "end", "warned"),
    [
        ("speech-to-text", 100.0, True),
        ("speech-to-text", 270.0, False),
        ("automatic_captions", 100.0, False),
    ],
)
def test_speech_to_text_that_ends_long_before_the_video_warns(
    capsys, monkeypatch, tmp_path, metadata_calls, source, end, warned
) -> None:
    document = TranscriptDocument(
        metadata=VideoMetadata(
            video_id="JpSHyEIZ_bo",
            url="https://www.youtube.com/watch?v=JpSHyEIZ_bo",
            duration_seconds=300,
        ),
        language="en",
        source=source,
        segments=[TranscriptSegment(0.0, end, "First sentence.")],
    )
    monkeypatch.setattr(
        commands,
        "fetch_transcript",
        lambda _video_ref, **_options: Cached(
            document, True, tmp_path / "sources" / "TITLE_transcript.json"
        ),
    )

    assert main(["video", "JpSHyEIZ_bo", "--transcript"]) == 0

    transcript = json.loads(capsys.readouterr().out)["transcript"]
    assert (
        any(
            "ends at 100 of 300 seconds" in warning
            for warning in transcript.get("warnings", [])
        )
        is warned
    )


def test_video_parts_share_one_metadata_fetch_and_each_save_a_file(
    capsys, monkeypatch, tmp_path, metadata_calls
) -> None:
    from youtube_toolkit import vision as vision_package

    document = TranscriptDocument(
        metadata=VideoMetadata(
            video_id="JpSHyEIZ_bo",
            url="https://www.youtube.com/watch?v=JpSHyEIZ_bo",
            title="Ray tracing",
            channel="Example Channel",
        ),
        language="en",
        source="subtitles",
        segments=[
            TranscriptSegment(0.0, 10.0, "Intro."),
            TranscriptSegment(10.0, 20.0, "The ray tracer."),
        ],
    )
    folder = tmp_path / VIDEOS / "Ray_tracing_JpSHyEIZ_bo"
    sources = folder / "sources"
    vision = {
        "path": str(tmp_path / "sources/TITLE_screenshots.json"),
        "collages": [str(tmp_path / "results/TITLE_screenshots_page01.jpg")],
        "frames": 1,
        "selection_mode": "visual",
        "warnings": [],
        "reused": False,
    }
    received = []
    policies = []

    def fetch_transcript(
        _video_ref, *, stt, captions, auto_captions, client, metadata, fresh
    ):
        policies.append(stt)
        received.append(metadata)
        return Cached(document, False, sources / "Ray_tracing_transcript_stt.json")

    def sample_vision(_video_ref, *, metadata, document, start, end, fresh, video_path):
        received.extend([metadata, document])
        return vision

    monkeypatch.setattr(commands, "require_vision", lambda: None)
    monkeypatch.setattr(commands, "fetch_transcript", fetch_transcript)
    monkeypatch.setattr(vision_package, "sample_vision", sample_vision)
    monkeypatch.setenv("LLM_API_KEY", "key")
    monkeypatch.setattr(
        "youtube_toolkit.rewrite.rewrite_transcript",
        lambda original, _llm, *, language, refine, article, fresh: Cached(
            replace(
                original.value,
                language=language,
                segments=[TranscriptSegment(0.0, 20.0, "Translated.")],
                rewrite=TranscriptRewrite("example/model", translated=True),
            ),
            False,
            sources / "Ray_tracing_transcript_stt_ja.json",
        ),
    )

    summaries = []

    def summarize_transcript(transcript, _llm, *, language, fresh):
        summaries.append((transcript.value, language))
        return Cached("Summary.", False, sources / "Ray_tracing_summary_stt_ja.json")

    monkeypatch.setattr(summary, "summarize_transcript", summarize_transcript)

    parts = ["--vision", "--transcript", "--stt", "--translate", "ja", "--metadata"]
    assert main(["video", "JpSHyEIZ_bo", *parts, "--summary"]) == 0
    assert policies == ["always"]
    output = json.loads(capsys.readouterr().out)
    assert list(output) == ["transcript", "summary", "vision", "metadata"]
    assert output["metadata"]["title"] == "Ray tracing"
    assert output["metadata"]["path"] == str(sources / "Ray_tracing_metadata.json")
    assert output["transcript"]["path"] == str(
        folder / "results" / "Ray_tracing_transcript_stt_ja.md"
    )
    assert output["transcript"]["language"] == "ja"
    assert (
        Path(output["transcript"]["path"])
        .read_text(encoding="utf-8")
        .endswith("\n\nTranslated.\n")
    )
    summary_path = folder / "results" / "Ray_tracing_summary_stt_ja.md"
    summary_text = summary_path.read_text(encoding="utf-8")
    assert output["summary"] == {
        "path": str(summary_path),
        "characters": len(summary_text),
        "language": "ja",
        "reused": False,
    }
    assert summary_text.endswith("\n\nSummary.\n")
    assert summaries == [(document, "ja")]
    assert output["vision"] == vision
    payload = {"id": "JpSHyEIZ_bo", "title": "Ray tracing"}
    assert metadata_calls == ["JpSHyEIZ_bo"]
    assert received == [payload, payload, document]


@pytest.mark.parametrize(
    ("flags", "language", "output_language"),
    [
        (["--summary"], None, "en"),
        (["--summary", "zh-TW"], "zh-TW", "zh-TW"),
        (["--summary", "--translate", "ja"], "ja", "ja"),
        (["--summary", "--stt"], None, "en"),
    ],
)
def test_video_summary_alone_gives_only_the_summary(
    capsys, monkeypatch, tmp_path, metadata_calls, flags, language, output_language
) -> None:
    document = TranscriptDocument(
        metadata=VideoMetadata(
            video_id="JpSHyEIZ_bo", url="https://www.youtube.com/watch?v=JpSHyEIZ_bo"
        ),
        language="en",
        source="subtitles",
        segments=[TranscriptSegment(0.0, 2.5, "First sentence.")],
    )
    languages = []
    monkeypatch.setenv("LLM_API_KEY", "key")
    monkeypatch.setattr(
        commands,
        "fetch_transcript",
        lambda _video_ref, **_options: Cached(
            document, False, tmp_path / "sources" / "TITLE_transcript.json"
        ),
    )
    monkeypatch.setattr(
        summary,
        "summarize_transcript",
        lambda _transcript, _llm, *, language, fresh: (
            languages.append(language)
            or Cached("Summary.", False, tmp_path / "sources" / "TITLE_summary.json")
        ),
    )
    monkeypatch.setattr(
        "youtube_toolkit.rewrite.rewrite_transcript",
        lambda *_args, **_options: pytest.fail("no transcript is given to rewrite"),
    )

    assert main(["video", "JpSHyEIZ_bo", *flags]) == 0
    path = tmp_path / "results" / "TITLE_summary.md"
    assert json.loads(capsys.readouterr().out) == {
        "summary": {
            "path": str(path),
            "characters": len(path.read_text(encoding="utf-8")),
            "language": output_language,
            "reused": False,
        }
    }
    assert languages == [language]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--timestamps"], "--timestamps requires --transcript"),
        (["--stt"], "--stt requires --transcript or --summary"),
        (["--auto-captions"], "--auto-captions requires --transcript or --summary"),
        (["--captions", "zh"], "--captions requires --transcript or --summary"),
        (["--summary", "--stt", "--captions", "zh"], "it cannot take --captions"),
        (["--summary", "--stt", "--no-auto-captions"], "or --no-auto-captions"),
        (["--refine"], "--refine requires --transcript"),
        (["--summary", "--refine"], "--refine requires --transcript"),
        (["--translate"], "--translate requires --transcript or --summary"),
        (["--transcript", "--refine"], "and --summary need LLM_API_KEY"),
        (["--transcript", "--translate"], "and --summary need LLM_API_KEY"),
        (["--summary"], "and --summary need LLM_API_KEY"),
        (["--metadata", "--fresh"], "--fresh requires --transcript, --summary"),
        (["--comment-limit", "5"], "--comment-limit requires --comments"),
        (["--transcript", "--max-frames", "5"], "--max-frames requires --vision"),
        (["--keep-work-files"], "--keep-work-files requires --vision"),
        (["--quality", "720p"], "--quality requires --download"),
        (
            ["--download", "audio", "--quality", "720p"],
            "--quality applies only to --download video, frames, or keyframes",
        ),
        (["--start", "1:00"], "--start requires --download or --vision"),
        (["--at", "1:00"], "--at requires --download"),
        (["--every", "10"], "--every requires --download"),
        (
            ["--download", "keyframes", "--every", "10"],
            "--every applies only to --download frames",
        ),
        (
            ["--download", "frames", "--every", "10", "--at", "1:00"],
            "--at and --every each choose the frames",
        ),
        (
            ["--download", "frames", "--every", "0"],
            "--every must be longer than 0 seconds",
        ),
        (
            ["--download", "frames", "--every", "chnage"],
            "--every takes change or an interval such as 10 or 0.5 seconds, not 'chnage'",
        ),
        (["--download", "frames"], "--download frames needs to know which frames"),
        (
            ["--download", "keyframes", "--every", "change"],
            "--every applies only to --download frames",
        ),
        (["--download", "keyframes", "--at", "1:00"], "only to --download frames"),
        (["--download", "frames", "--at", "1:00", "--end", "2:00"], "--start or --end"),
        (["--download", "--start", "1::30"], "Invalid duration: 1::30"),
        (
            ["--fresh"],
            "--fresh requires --transcript, --summary, --vision, or --download",
        ),
    ],
)
def test_video_part_options_require_their_part_before_any_fetch(
    capsys, metadata_calls, arguments, message
) -> None:
    assert main(["video", "JpSHyEIZ_bo", *arguments]) == 1
    assert message in capsys.readouterr().err
    assert metadata_calls == []


DOWNLOAD_METADATA = {
    "id": "JpSHyEIZ_bo",
    "title": "Ray tracing",
    "channel": "Example Channel",
    "duration": 300,
}


@pytest.fixture
def downloads(monkeypatch):
    """The yt-dlp downloads asked for, each as the metadata it starts from, its path, and options; the fake writes the file it is given."""
    calls = []

    class Client:
        def metadata(self, video_ref, *, streams):
            assert streams
            return {**DOWNLOAD_METADATA, "id": video_ref}

        def download_media(self, metadata, path, **options):
            calls.append((metadata, path, options))
            path.write_bytes(b"media")

        def download_silent_video(self, metadata, path, **options):
            calls.append((metadata, path, options))
            path.write_bytes(b"video")

        def picture_stream(self, _metadata, *, height):
            raise UnreadableStream("no index")

        def download_silent_clips(self, metadata, directory, **options):
            calls.append((metadata, directory, options))
            clips = [directory / f"{start}.mp4" for start, _ in options["sections"]]
            for clip in clips:
                clip.write_bytes(b"clip")
            return clips

    monkeypatch.setattr(media.shutil, "which", lambda _name: "ffmpeg")
    monkeypatch.setattr(media, "frame_rate", lambda _path: 59.94)
    monkeypatch.setattr(commands, "YtDlpClient", Client)
    return calls


def results_folder(tmp_path: Path, video_id: str = "JpSHyEIZ_bo") -> Path:
    return tmp_path / VIDEOS / f"Ray_tracing_{video_id}" / "results"


def test_a_video_downloads_whole_at_1080p_into_its_own_folder(
    capsys, tmp_path, downloads
) -> None:
    assert main(["video", "JpSHyEIZ_bo", "--download"]) == 0

    path = results_folder(tmp_path) / "Ray_tracing_1080p.mp4"
    assert json.loads(capsys.readouterr().out) == {
        "download": {
            "path": str(path),
            "bytes": len(b"media"),
            "reused": False,
            "fps": 59.94,
        }
    }
    assert downloads == [
        (
            DOWNLOAD_METADATA,
            path,
            {
                "height": 1080,
                "section": None,
                "overwrite": False,
                "timeout_seconds": 600,
            },
        )
    ]


def test_a_range_of_sound_downloads_alone_and_stops_at_the_videos_end(
    capsys, tmp_path, downloads
) -> None:
    arguments = ["--download", "audio", "--start", "1:15", "--end", "9:00"]

    assert main(["video", "JpSHyEIZ_bo", *arguments]) == 0

    path = (
        results_folder(tmp_path) / "Ray_tracing_sound_00h01m15.000s_00h05m00.000s.m4a"
    )
    assert json.loads(capsys.readouterr().out) == {
        "download": {"path": str(path), "bytes": len(b"media"), "reused": False}
    }
    assert downloads[0][2] == {
        "height": None,
        "section": (75.0, 300.0),
        "overwrite": False,
        "timeout_seconds": 600,
    }


def test_an_earlier_download_comes_back_reused_unless_fresh(
    monkeypatch, capsys, tmp_path, downloads
) -> None:
    monkeypatch.setattr(
        "youtube_toolkit.ffmpeg_utils.stream_seconds",
        lambda _path: {"video": 60.0, "audio": 60.0},
    )
    earlier = (
        results_folder(tmp_path) / "Ray_tracing_720p_00h01m00.000s_00h02m00.000s.mp4"
    )
    earlier.parent.mkdir(parents=True)
    earlier.write_bytes(b"earlier")
    clip = ["video", "JpSHyEIZ_bo", "--download", "--quality", "720p"]
    clip += ["--start", "1:00", "--end", "2:00"]

    assert main(clip) == 0
    assert json.loads(capsys.readouterr().out) == {
        "download": {
            "path": str(earlier),
            "bytes": len(b"earlier"),
            "reused": True,
            "fps": 59.94,
        }
    }
    assert downloads == []
    assert main([*clip[:-1], "2:01"]) == 0
    assert main(["video", "JpSHyEIZ_bo", "--download", "--quality", "360p"]) == 0
    assert [path.name for _, path, _ in downloads] == [
        "Ray_tracing_720p_00h01m00.000s_00h02m01.000s.mp4",
        "Ray_tracing_360p.mp4",
    ]
    capsys.readouterr()
    assert main([*clip, "--fresh"]) == 0
    assert json.loads(capsys.readouterr().out)["download"]["reused"] is False
    assert downloads[-1][1] == earlier
    assert downloads[-1][2]["overwrite"] is True


def test_videos_of_one_title_download_to_their_own_folders(
    capsys, tmp_path, downloads
) -> None:
    command = ["video", "JpSHyEIZ_bo", "dQw4w9WgXcQ", "--download", "audio"]
    paths = [
        results_folder(tmp_path, video_id) / "Ray_tracing_sound.m4a"
        for video_id in ("JpSHyEIZ_bo", "dQw4w9WgXcQ")
    ]

    assert main(command) == 0

    results = json.loads(capsys.readouterr().out)
    assert [result["download"]["path"] for result in results] == list(map(str, paths))
    assert [result["download"]["reused"] for result in results] == [False, False]
    assert [path for _, path, _ in downloads] == paths
    assert main(command) == 0
    results = json.loads(capsys.readouterr().out)
    assert [result["download"]["reused"] for result in results] == [True, True]


def test_a_download_saves_where_output_names_with_the_kinds_extension(
    capsys, tmp_path, downloads
) -> None:
    clip = ["video", "JpSHyEIZ_bo", "--download", "--start", "1:00", "--end", "2:00"]

    assert main([*clip, "--output", "clips/ace.mp4"]) == 0

    path = tmp_path / "clips" / "ace.mp4"
    assert json.loads(capsys.readouterr().out)["download"]["path"] == str(path)
    assert [saved for _, saved, _ in downloads] == [path]
    assert main([*clip, "--output", "clips/ace.webm"]) == 1
    assert "must end in .mp4" in capsys.readouterr().err


def test_a_batch_downloads_each_listed_range_looking_each_video_up_once(
    monkeypatch, capsys, tmp_path, downloads
) -> None:
    looked_up = []
    lookup = commands.YtDlpClient.metadata

    def metadata(self, video_ref, *, streams):
        looked_up.append(video_ref)
        return lookup(self, video_ref, streams=streams)

    monkeypatch.setattr(commands.YtDlpClient, "metadata", metadata)
    (tmp_path / "clips.csv").write_text(
        "video,start,end,output\n"
        "JpSHyEIZ_bo,60,75.5,a.mp4\n"
        "https://youtu.be/JpSHyEIZ_bo,1:30,1:40,\n"
        "dQw4w9WgXcQ,,,b.mp4\n",
        encoding="utf-8",
    )

    assert (
        main(["video", "--download", "--quality", "720p", "--batch", "clips.csv"]) == 0
    )

    results = json.loads(capsys.readouterr().out)
    assert [(result["start"], result["end"]) for result in results] == [
        (60.0, 75.5),
        (90.0, 100.0),
        (None, None),
    ]
    assert {saved.name: options["section"] for _, saved, options in downloads} == {
        "a.mp4": (60.0, 75.5),
        "Ray_tracing_720p_00h01m30.000s_00h01m40.000s.mp4": (90.0, 100.0),
        "b.mp4": None,
    }
    assert sorted(looked_up) == ["JpSHyEIZ_bo", "dQw4w9WgXcQ"]


def test_batch_rows_saving_to_one_file_take_turns_in_row_order(
    capsys, tmp_path, downloads
) -> None:
    (tmp_path / "clips.csv").write_text(
        "video\nJpSHyEIZ_bo\nhttps://youtu.be/JpSHyEIZ_bo\n", encoding="utf-8"
    )

    assert main(["video", "--download", "--batch", "clips.csv"]) == 0

    results = json.loads(capsys.readouterr().out)
    assert [result["download"]["reused"] for result in results] == [False, True]
    assert len(downloads) == 1


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["JpSHyEIZ_bo"], "takes no url"),
        (["--start", "1"], "cannot take --start"),
        (["--transcript"], "cannot take --transcript"),
    ],
)
def test_a_batch_takes_its_videos_and_ranges_from_its_rows_alone(
    capsys, tmp_path, downloads, arguments, message
) -> None:
    (tmp_path / "clips.csv").write_text("video\nJpSHyEIZ_bo\n", encoding="utf-8")

    assert main(["video", *arguments, "--download", "--batch", "clips.csv"]) == 1

    assert message in capsys.readouterr().err
    assert downloads == []


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ("url,start\nJpSHyEIZ_bo,1\n", "header naming video"),
        ("video,output\nJpSHyEIZ_bo,a.mp4\ndQw4w9WgXcQ,a.mp4\n", "more than one row"),
        ("video,start\nJpSHyEIZ_bo,soon\n", "line 2"),
    ],
)
def test_a_batch_list_that_cannot_be_read_fails_before_any_download(
    capsys, tmp_path, downloads, rows, message
) -> None:
    (tmp_path / "clips.csv").write_text(rows, encoding="utf-8")

    assert main(["video", "--download", "--batch", "clips.csv"]) == 1

    assert message in capsys.readouterr().err
    assert downloads == []


@pytest.mark.parametrize(
    ("kind", "name", "held"),
    [
        ("video", "1080p_00h01m00.000s_00h02m00.000s.mp4", {"video": 60.0}),
        (
            "video",
            "1080p_00h01m00.000s_00h02m00.000s.mp4",
            {"video": 60.0, "audio": 12.0},
        ),
        ("audio", "sound_00h01m00.000s_00h02m00.000s.m4a", {}),
    ],
)
def test_an_earlier_range_missing_part_of_a_stream_downloads_again(
    monkeypatch, capsys, tmp_path, downloads, kind, name, held
) -> None:
    earlier = results_folder(tmp_path) / f"Ray_tracing_{name}"
    earlier.parent.mkdir(parents=True)
    earlier.write_bytes(b"earlier")
    monkeypatch.setattr(
        "youtube_toolkit.ffmpeg_utils.stream_seconds", lambda _path: held
    )
    arguments = ["--download", kind, "--start", "1:00", "--end", "2:00"]

    assert main(["video", "JpSHyEIZ_bo", *arguments]) == 0

    assert json.loads(capsys.readouterr().out)["download"]["reused"] is False
    [(_, path, options)] = downloads
    assert path == earlier
    assert options["overwrite"] is True


def test_a_range_downloads_in_bounded_requests_youtube_does_not_throttle(
    monkeypatch, tmp_path
) -> None:
    calls = []

    def fake_run(command, input, stdout, stderr, text, check, timeout):
        calls.append(command)
        Path(command[command.index("--output") + 1]).write_bytes(b"media")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr("youtube_toolkit.youtube.client.subprocess.run", fake_run)
    monkeypatch.setattr(
        "youtube_toolkit.ffmpeg_utils.stream_seconds",
        lambda _path: {"video": 75.0, "audio": 75.0},
    )

    YtDlpClient().download_media(
        {"id": "JpSHyEIZ_bo"},
        tmp_path / "clip.mp4",
        height=1080,
        section=(75.0, 150.0),
        overwrite=False,
        timeout_seconds=600,
    )

    command = calls[0]
    assert command[command.index("--download-sections") + 1] == "*75.0-150.0"
    assert command[command.index("--downloader-args") + 1].startswith(
        "ffmpeg_i:-request_size "
    )


@pytest.mark.parametrize(
    ("height", "broken"),
    [
        (1080, {"video": 75.0}),
        (1080, {"video": 75.0, "audio": 20.0}),
        (1080, {"video": 20.0, "audio": 75.0}),
        (None, {}),
    ],
)
def test_a_range_missing_part_of_a_stream_downloads_again(
    monkeypatch, tmp_path, height, broken
) -> None:
    path = tmp_path / "clip.mp4"
    whole = {"video": 74.2, "audio": 75.0}
    measured = iter([broken, whole, broken, broken, broken])

    def fake_run(command, **_options):
        path.write_bytes(b"media")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr("youtube_toolkit.youtube.client.subprocess.run", fake_run)
    monkeypatch.setattr(
        "youtube_toolkit.ffmpeg_utils.stream_seconds", lambda _path: next(measured)
    )
    monkeypatch.setattr("youtube_toolkit.execution.time.sleep", lambda _seconds: None)

    def download_range() -> None:
        YtDlpClient().download_media(
            {"id": "JpSHyEIZ_bo"},
            path,
            height=height,
            section=(75.0, 150.0),
            overwrite=False,
            timeout_seconds=600,
        )

    download_range()
    assert path.exists()
    with pytest.raises(RuntimeError, match="of 75 seconds of"):
        download_range()
    assert not path.exists()


@pytest.mark.parametrize(
    "arguments", [["--start", "4:00", "--end", "1:00"], ["--start", "5:00"]]
)
def test_a_range_that_holds_nothing_fails_before_downloading(
    capsys, downloads, arguments
) -> None:
    assert main(["video", "JpSHyEIZ_bo", "--download", *arguments]) == 1
    assert "must start before it ends" in capsys.readouterr().err
    assert downloads == []


@pytest.mark.parametrize(
    ("arguments", "reused"),
    [([], True), (["--quality", "480p"], False), (["--end", "1:00"], True)],
)
def test_vision_picks_from_a_video_downloaded_at_720p_or_more_over_its_range(
    monkeypatch, capsys, downloads, arguments, reused
) -> None:
    from youtube_toolkit import vision as vision_package

    received = []

    def sample_vision(_video_ref, *, video_path, start, end, **_options):
        received.append(video_path)
        assert (start, end) == (None, 60.0 if "--end" in arguments else None)
        return {"frame_count": 1}

    monkeypatch.setattr(commands, "require_vision", lambda: None)
    monkeypatch.setattr(vision_package, "sample_vision", sample_vision)
    arguments = ["video", "JpSHyEIZ_bo", "--download", "--vision", *arguments]

    assert main(arguments) == 0

    path = json.loads(capsys.readouterr().out)["download"]["path"]
    assert received == [Path(path) if reused else None]


@pytest.fixture
def frame_extraction(monkeypatch):
    """Each keyframe extraction asked for, as its start, duration, size, and distinct switch; the fake saves frames at 62.81275 and 70 seconds."""
    from youtube_toolkit import vision as vision_package
    from youtube_toolkit.vision.candidates import StoredFrame, VisualScores

    calls = []

    def collect_candidates(
        _video_path, _ffmpeg, *, start, duration, frame_size, directory, distinct, **_
    ):
        calls.append((start, duration, frame_size, distinct))
        directory.mkdir(parents=True, exist_ok=True)
        frames = []
        for time in (62.81275, 70.0):
            path = directory / f"frame-{round(time * 1000):09d}.jpg"
            path.write_bytes(b"jpeg")
            frames.append(StoredFrame(time, path, VisualScores(0.0, 0.0, 0.0)))
        return frames

    monkeypatch.setattr(commands, "require_vision", lambda: None)
    monkeypatch.setattr(vision_package, "collect_candidates", collect_candidates)
    return calls


def test_frames_download_into_a_folder_named_by_quality_kind_and_range(
    capsys, tmp_path, downloads, frame_extraction
) -> None:
    clip = ["video", "JpSHyEIZ_bo", "--download", "frames", "--quality", "720p"]
    clip += ["--every", "change", "--start", "1:00", "--end", "2:00"]

    assert main(clip) == 0

    video = tmp_path / VIDEOS / "Ray_tracing_JpSHyEIZ_bo"
    folder = video / "frames_720p_00h01m00.000s_00h02m00.000s"
    assert json.loads(capsys.readouterr().out) == {
        "download": {"path": str(folder), "frames": 2, "reused": False}
    }
    # Names round down to the millisecond and list in time order.
    assert sorted(path.name for path in folder.iterdir()) == [
        "Ray_tracing_00h01m02.812s.jpg",
        "Ray_tracing_00h01m10.000s.jpg",
    ]
    assert downloads[0][2] == {
        "height": 720,
        "section": (60.0, 120.0),
        "max_bytes": None,
        "timeout_seconds": 600,
    }
    assert frame_extraction == [(60.0, 60.0, (1280, 720), True)]
    assert list(video.iterdir()) == [folder]
    assert not list((tmp_path / ".youtube-toolkit/tmp").iterdir())
    assert main(clip) == 0
    assert json.loads(capsys.readouterr().out) == {
        "download": {"path": str(folder), "frames": 2, "reused": True}
    }
    assert len(downloads) == 1
    assert main(["video", "JpSHyEIZ_bo", "--download", "keyframes"]) == 0
    assert (video / "keyframes_1080p").is_dir()
    assert frame_extraction[-1] == (0.0, 300, (1920, 1080), False)


def test_frames_at_given_times_download_together_and_come_back_when_present(
    monkeypatch, capsys, tmp_path, downloads
) -> None:
    earlier = results_folder(tmp_path) / "Ray_tracing_360p_00h01m15.000s.jpg"
    earlier.parent.mkdir(parents=True)
    Image.new("RGB", (640, 360), "red").save(earlier)
    earlier_bytes = earlier.read_bytes()
    monkeypatch.setattr(commands, "require_vision", lambda: None)
    monkeypatch.setattr(
        frame_downloads,
        "decode_frame",
        lambda _clip, timestamp, _ffmpeg, *, width, height: np.full(
            (height, width, 3), timestamp, dtype=np.uint8
        ),
    )
    times = ["--at", "0:30", "1:15", "0:30", "4:59"]

    assert (
        main(
            [
                "video",
                "JpSHyEIZ_bo",
                "--download",
                "frames",
                *times,
                "--quality",
                "360p",
            ]
        )
        == 0
    )

    frames = json.loads(capsys.readouterr().out)["download"]
    assert [Path(frame["path"]).name for frame in frames] == [
        "Ray_tracing_360p_00h00m30.000s.jpg",
        "Ray_tracing_360p_00h01m15.000s.jpg",
        "Ray_tracing_360p_00h04m59.000s.jpg",
    ]
    assert [frame["reused"] for frame in frames] == [False, True, False]
    [(_, _, options)] = downloads
    assert options["sections"] == [(30.0, 31.0), (299.0, 300)]
    assert options["height"] == 360
    with Image.open(frames[0]["path"]) as image:
        assert image.size == (640, 360)
    assert earlier.read_bytes() == earlier_bytes
    assert main(["video", "JpSHyEIZ_bo", "--download", "frames", "--at", "5:00"]) == 1
    assert "Frame time 300 seconds is outside the video" in capsys.readouterr().err


@pytest.fixture
def pieces_read(monkeypatch, downloads):
    """The pieces read, in order, of a stream of three pieces whose frames, a second apart and ten shades lighter each, end at 14 seconds."""
    read = []

    class Stream(PieceStream):
        def read(self, piece: int) -> bytes:
            read.append(piece)
            return str(piece).encode()

    stream = Stream("", {}, b"", [0.0, 5.0, 10.0], [0, 1, 2, 3])
    frames = {"0": range(5), "1": range(5, 10), "2": range(10, 15)}

    def decode(path, times, _ffmpeg_path, *, width, height):
        first = {
            time: next((at for at in frames[path.read_text()] if at >= time), None)
            for time in times
        }
        return {
            time: np.full((height, width, 3), at * 10, np.uint8)
            for time, at in first.items()
            if at is not None
        }

    monkeypatch.setattr(frame_downloads, "decode_frames_after", decode)
    monkeypatch.setattr(
        commands.YtDlpClient,
        "picture_stream",
        lambda _client, _metadata, *, height: stream,
        raising=False,
    )
    return read


def test_frames_at_given_times_come_from_the_pieces_that_hold_them(
    capsys, downloads, pieces_read
) -> None:
    arguments = ["video", "JpSHyEIZ_bo", "--download", "frames", "--quality", "360p"]

    assert main([*arguments, "--at", "0:01", "0:02", "0:04.5", "0:11"]) == 0

    results = json.loads(capsys.readouterr().out)["download"]
    shades = []
    for result in results:
        with Image.open(result["path"]) as image:
            shades.append(int(np.asarray(image)[0, 0, 0]))
    assert shades == [10, 20, 50, 110]
    assert sorted(pieces_read) == [0, 1, 2]
    assert downloads == []
    assert main([*arguments, "--at", "0:14.5"]) == 1
    assert "no frame at or after 14.5 seconds" in capsys.readouterr().err


def test_frames_at_an_interval_are_fetched_again_only_once_missing_or_cropped(
    capsys, tmp_path, pieces_read
) -> None:
    command = ["video", "JpSHyEIZ_bo", "--download", "frames", "--quality", "360p"]
    command += ["--every", "2.5", "--start", "2", "--end", "20"]
    folder = (
        tmp_path
        / VIDEOS
        / "Ray_tracing_JpSHyEIZ_bo"
        / "frames_360p_every2.5s_00h00m02.000s_00h00m20.000s"
    )

    def shades() -> dict[str, int]:
        found = {}
        for path in folder.glob("*.jpg"):
            with Image.open(path) as image:
                assert image.size == (640, 360)
                found[path.stem.removeprefix("Ray_tracing_")] = int(
                    np.asarray(image)[0, 0, 0]
                )
        return found

    assert main(command) == 0

    # The last frame is at 14 seconds, so 14.5 and the times after it have none.
    result = {"path": str(folder), "frames": 5, "reused": False}
    assert json.loads(capsys.readouterr().out)["download"] == result
    saved = shades()
    assert saved == {
        "00h00m02.000s": 20,
        "00h00m04.500s": 50,
        "00h00m07.000s": 70,
        "00h00m09.500s": 100,
        "00h00m12.000s": 120,
    }
    (folder / "Ray_tracing_00h00m02.000s.jpg").unlink()
    cropped = folder / "Ray_tracing_00h00m07.000s.jpg"
    Image.new("RGB", (300, 42)).save(cropped)
    crops = folder / "crops"
    crops.mkdir()
    pieces_read.clear()

    assert main(command) == 0

    assert json.loads(capsys.readouterr().out)["download"] == result
    assert shades() == saved
    assert crops.is_dir()
    assert 1 in pieces_read
    assert (
        main([*command[:-6], "--every", "0.05", "--start", "0", "--end", "5:00"]) == 1
    )
    assert "6,000 frames, over the limit of 3,600" in capsys.readouterr().err


def test_an_interval_refused_partway_keeps_its_frames_and_is_finished_by_a_rerun(
    monkeypatch, capsys, tmp_path, pieces_read
) -> None:
    monkeypatch.setattr(frame_downloads, "sleep", lambda _seconds: None)
    readable = commands.YtDlpClient().picture_stream({}, height=360)
    refusing = Event()
    refusing.set()

    class Refusing(PieceStream):
        def read(self, piece: int) -> bytes:
            if piece == 1 and refusing.is_set():
                raise UnreadableStream("a stream request failed: HTTP Error 403")
            return readable.read(piece)

    stream = Refusing("", {}, b"", readable.starts, readable.offsets)
    monkeypatch.setattr(
        commands.YtDlpClient,
        "picture_stream",
        lambda _client, _metadata, *, height: stream,
        raising=False,
    )
    command = ["video", "JpSHyEIZ_bo", "--download", "frames", "--quality", "360p"]
    command += ["--every", "5", "--end", "15"]

    assert main(command) == 1

    assert "YouTube kept refusing" in capsys.readouterr().err
    [folder] = tmp_path.glob(f"{VIDEOS}/*/frames_360p_every5s_*")
    # One frame to a piece, so the frames left are the pieces left.
    left = [
        piece
        for piece, second in enumerate((0, 5, 10))
        if not (folder / f"Ray_tracing_00h00m{second:02d}.000s.jpg").exists()
    ]
    assert 1 in left
    pieces_read.clear()
    refusing.clear()
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["download"]["frames"] == 3
    assert sorted(pieces_read) == left
    pieces_read.clear()
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["download"]["reused"]
    assert pieces_read == []


@pytest.mark.parametrize(
    ("refusals", "clips"), [(1, []), (9, [(6.0, 7.0)])], ids=["once", "always"]
)
def test_refused_pieces_are_tried_again_and_then_downloaded_as_clips(
    monkeypatch, capsys, tmp_path, downloads, refusals, clips
) -> None:
    attempts = []
    other_requested = Event()

    class Stream(PieceStream):
        def read(self, piece: int) -> bytes:
            if piece == 0:
                other_requested.set()
                return b"piece"
            # A refusal holds back every piece not yet requested, so the other goes first.
            other_requested.wait(timeout=10)
            attempts.append(piece)
            if len(attempts) <= refusals:
                raise UnreadableStream("a stream request failed: HTTP Error 403")
            return b"piece"

    def decode(_clip, _time, _ffmpeg_path, *, width, height):
        return np.zeros((height, width, 3), np.uint8)

    def decode_all(path, times, ffmpeg_path, **size):
        return {time: decode(path, time, ffmpeg_path, **size) for time in times}

    monkeypatch.setattr(frame_downloads, "decode_frames_after", decode_all)
    monkeypatch.setattr(frame_downloads, "decode_frame", decode)
    monkeypatch.setattr(frame_downloads, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        commands.YtDlpClient,
        "picture_stream",
        lambda _client, _metadata, *, height: Stream(
            "", {}, b"", [0.0, 5.0], [0, 1, 2]
        ),
        raising=False,
    )
    arguments = ["--download", "frames", "--quality", "360p", "--at", "1", "6"]

    assert main(["video", "JpSHyEIZ_bo", *arguments]) == 0

    results = json.loads(capsys.readouterr().out)["download"]
    assert all(Path(result["path"]).exists() for result in results)
    assert [section for _, _, o in downloads for section in o["sections"]] == clips
    assert attempts == [1, 1]


def test_clips_download_in_one_run_from_fetched_metadata_and_come_back_in_order(
    monkeypatch, tmp_path
) -> None:
    calls = []
    metadata = {"id": "JpSHyEIZ_bo", "formats": []}

    def fake_run(command, input, stdout, stderr, text, check, timeout):
        calls.append((command, input))
        Path(command[command.index("--print-to-file") + 2]).write_text(
            f"75 {tmp_path}/75.mp4\n10 {tmp_path}/10.mp4\n"
        )
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr("youtube_toolkit.youtube.client.subprocess.run", fake_run)
    monkeypatch.setattr(
        "youtube_toolkit.ffmpeg_utils.stream_seconds", lambda _path: {"video": 1.0}
    )

    clips = YtDlpClient().download_silent_clips(
        metadata,
        tmp_path,
        height=720,
        sections=[(10.0, 11.0), (75.0, 76.0)],
        timeout_seconds=600,
    )

    assert clips == [tmp_path / "10.mp4", tmp_path / "75.mp4"]
    [(command, stdin)] = calls
    assert command.count("--download-sections") == 2
    assert "ffmpeg_o:-f mp4" in command
    assert command[-2:] == ["--load-info-json", "-"]
    assert json.loads(stdin) == metadata


def test_a_clip_without_a_picture_downloads_again(monkeypatch, tmp_path) -> None:
    clip = tmp_path / "10.mp4"
    measured = iter([{}, {"video": 1.0}])
    runs = []

    def fake_run(command, **_options):
        runs.append(clip.exists())
        clip.write_bytes(b"clip")
        with Path(command[command.index("--print-to-file") + 2]).open("a") as saved:
            saved.write(f"10 {clip}\n")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr("youtube_toolkit.youtube.client.subprocess.run", fake_run)
    monkeypatch.setattr(
        "youtube_toolkit.ffmpeg_utils.stream_seconds", lambda _path: next(measured)
    )
    monkeypatch.setattr("youtube_toolkit.execution.time.sleep", lambda _seconds: None)

    clips = YtDlpClient().download_silent_clips(
        {"id": "JpSHyEIZ_bo"},
        tmp_path,
        height=720,
        sections=[(10.0, 11.0)],
        timeout_seconds=600,
    )

    assert clips == [clip]
    assert runs == [False, False]


@pytest.mark.parametrize(("flags", "language"), [([], "en"), (["ja"], "ja")])
def test_video_translate_defaults_to_english(flags, language) -> None:
    arguments = ["video", "JpSHyEIZ_bo", "--transcript", "--translate", *flags]
    assert build_parser().parse_args(arguments).translate == language


def test_video_help_names_the_positional_url(capsys) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["video", "--help"])

    output = capsys.readouterr().out
    assert (
        "usage: youtube video [-h] [--transcript [{md,txt,json}]] [--timestamps]"
        in " ".join(output.split())
    )
    assert "YouTube video URLs or IDs" in output
    assert "video_ref" not in output


def test_search_command_group_parses_channel_search() -> None:
    search_args = build_parser().parse_args(
        [
            "search",
            "agents",
            "--in-channels",
            "@OpenAI",
            "UC1234567890123456789012",
            "--limit",
            "2",
            "--sort",
            "popularity",
        ]
    )

    assert search_args.command == "search"
    assert search_args.channels == ["@OpenAI", "UC1234567890123456789012"]
    assert search_args.limit == 2
    assert search_args.sort == "popularity"


def test_search_command_group_allows_channel_search_without_query() -> None:
    search_args = build_parser().parse_args(
        [
            "search",
            "--in-channels",
            "@OpenAI",
        ]
    )

    assert search_args.queries == []
    assert search_args.channels == ["@OpenAI"]


def test_search_command_group_parses_several_queries() -> None:
    search_args = build_parser().parse_args(
        [
            "search",
            "agents",
            "agent skills",
            "tool use",
        ]
    )

    assert search_args.queries == ["agents", "agent skills", "tool use"]


def test_search_command_group_collects_listed_filters() -> None:
    search_args = build_parser().parse_args(
        [
            "search",
            "agents",
            "--include-channel-names",
            "OpenAI",
            "Anthropic",
            "--exclude-channel-names",
            "shorts",
            "clips",
            "--include-titles",
            "agent",
            "tools",
            "--exclude-titles",
            "reaction",
            "drama",
        ]
    )

    assert search_args.include_channel == ["OpenAI", "Anthropic"]
    assert search_args.exclude_channel == ["shorts", "clips"]
    assert search_args.include_title == ["agent", "tools"]
    assert search_args.exclude_title == ["reaction", "drama"]


def test_search_command_builds_default_youtube_request(monkeypatch) -> None:
    requests = []

    def fake_search_videos(request: SearchRequest) -> list[dict]:
        requests.append(request)
        return [{"id": "aaaaaaaaaaa"}]

    monkeypatch.setattr(commands, "search_videos", fake_search_videos)
    payload = commands.search(
        argparse.Namespace(
            queries=["agents", "agent skills", "tool use"],
            semantic=None,
            channels=[],
            limit=None,
            sort="relevance",
            min_views=5000,
            max_views=None,
            min_duration="3:00",
            max_duration="8:00:00",
            uploaded_after="2026-07-01",
            uploaded_before=None,
            uploaded_within_days=7,
            include_channel=["OpenAI"],
            exclude_channel=[],
            include_title=[],
            exclude_title=["shorts"],
        )
    )

    assert payload == [{"id": "aaaaaaaaaaa"}]
    assert requests == [
        SearchRequest(
            queries=("agents", "agent skills", "tool use"),
            mode="native",
            return_type=None,
            sort="relevance",
            min_views=5000,
            min_duration="3:00",
            max_duration="8:00:00",
            uploaded_after="2026-07-01",
            uploaded_within_days=7,
            include_channel=("OpenAI",),
            exclude_title=("shorts",),
        )
    ]


def test_search_command_builds_channel_request(monkeypatch) -> None:
    requests = []

    def fake_search_videos(request: SearchRequest) -> list[dict]:
        requests.append(request)
        return [{"id": "aaaaaaaaaaa"}]

    monkeypatch.setattr(commands, "search_videos", fake_search_videos)
    payload = commands.search(
        argparse.Namespace(
            queries=["agents"],
            uploaded_after=None,
            uploaded_before=None,
            uploaded_within_days=None,
            semantic=None,
            channels=["@OpenAI", "UC1234567890123456789012"],
            limit=None,
            sort="popularity",
            min_views=5000,
            max_views=None,
            min_duration="3:00",
            max_duration="8:00:00",
            include_channel=[],
            exclude_channel=[],
            include_title=[],
            exclude_title=[],
        )
    )

    assert payload == [{"id": "aaaaaaaaaaa"}]
    assert requests == [
        SearchRequest(
            queries=("agents",),
            mode="native",
            return_type=None,
            channels=(
                ChannelTarget(channel_handle="@OpenAI"),
                ChannelTarget(youtube_channel_id="UC1234567890123456789012"),
            ),
            sort="popularity",
            min_views=5000,
            min_duration="3:00",
            max_duration="8:00:00",
        )
    ]


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], (10_000, None)),
        (["--min-views", "1000"], (1000, None)),
        (["--max-views", "5000"], (None, 5000)),
        (["--min-views", "1000", "--max-views", "5000"], (1000, 5000)),
    ],
)
def test_search_applies_default_view_floor_only_without_bounds(flags, expected) -> None:
    args = build_parser().parse_args(["search", "clutch", *flags])
    request = commands.search_request(args)

    assert (request.min_views, request.max_views) == expected


@pytest.mark.parametrize("command", ["db", "watchlist", "blacklist", "index", "video"])
def test_superseded_commands_are_removed(command: str) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args([command])


def test_search_source_flag_is_removed() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["search", "agents", "--source", "channel"])


def test_doctor_reports_local_artifacts_without_creating_them(
    monkeypatch, tmp_path, capsys
) -> None:
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.setattr(health, "local_stt_installed", lambda: False)
    assert main(["doctor"]) == 0
    report = capsys.readouterr().out
    assert f"  artifacts  {tmp_path / '.youtube-toolkit'}\n" in report
    assert "  embedding  Set EMBEDDING_API_KEY" in report
    assert "Set XAI_API_KEY" in report
    assert "database" not in report
    assert not (tmp_path / ".youtube-toolkit").exists()


def test_stt_check_reports_both_routes_and_bills_only_when_asked(monkeypatch) -> None:
    local_check = {"model": "example/speech-model", "device": "cpu", "working": True}
    status = {"provider": "xAI", "model": "example-model", "key_set": True}
    monkeypatch.setattr(commands, "cloud_stt_status", lambda: status)
    monkeypatch.setattr(
        commands, "check_cloud_stt", lambda: {**status, "working": True}
    )
    monkeypatch.setattr(commands, "check_local_stt", lambda: local_check)

    monkeypatch.setattr(commands, "local_stt_installed", lambda: True)
    plain = commands.stt_check(build_parser().parse_args(["stt-check"]))
    assert plain == {"cloud": status, "local": local_check}

    monkeypatch.setattr(commands, "local_stt_installed", lambda: False)
    tested = commands.stt_check(
        build_parser().parse_args(["stt-check", "--cloud-test"])
    )
    assert tested == {
        "cloud": {**status, "working": True},
        "local": {"installed": False},
    }


@pytest.mark.parametrize(
    ("environment", "installed", "downloaded", "expected"),
    [
        ({"XAI_API_KEY": "test-key"}, True, True, "Configured (xAI API)"),
        ({}, False, False, "Set XAI_API_KEY with `youtube setup --stt`"),
        ({}, True, False, "nvidia/parakeet-tdt-0.6b-v3 downloads on first use"),
        (
            {"STT_LOCAL_MODEL": "example/speech-model"},
            True,
            True,
            "Configured (local example/speech-model)",
        ),
        (
            {"STT_PROVIDER": "nobody", "XAI_API_KEY": "test-key"},
            True,
            True,
            "Configured (xAI API)",
        ),
    ],
)
def test_doctor_names_the_speech_to_text_route_or_the_next_step(
    monkeypatch, environment, installed, downloaded, expected
) -> None:
    for name in ("XAI_API_KEY", "STT_PROVIDER", "STT_LOCAL_MODEL"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(health, "local_stt_installed", lambda: installed)
    monkeypatch.setattr(health, "local_stt_downloaded", lambda _model: downloaded)

    assert expected in health.stt_health()


@pytest.mark.parametrize(
    ("environment", "installed", "expected"),
    [
        (
            {
                "DECISION_API_KEY": "key",
                "DECISION_BASE_URL": "https://openrouter.ai/api",
                "EMBEDDING_API_KEY": "key",
            },
            True,
            "available; ranks with perplexity/pplx-decider-flash-v1.3 at openrouter.ai",
        ),
        ({"EMBEDDING_API_KEY": "key"}, True, "available; ranks with Gemini embeddings"),
        (
            {},
            True,
            "available; ranks with local jinaai/jina-embeddings-v5-omni-small-retrieval",
        ),
        (
            {},
            False,
            "available; picks by time slots until `youtube setup --decisions`",
        ),
    ],
)
def test_doctor_names_the_vision_ranking_route_in_preference_order(
    monkeypatch, environment, installed, expected
) -> None:
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(config, "local_embedding_installed", lambda: installed)
    monkeypatch.setattr(health, "vision_available", lambda: True)

    assert health.vision_health().startswith(expected)


def test_doctor_reports_a_key_named_after_an_unset_variable_on_its_own_line(
    monkeypatch, capsys
) -> None:
    monkeypatch.setenv("DECISION_API_KEY", "MISSING_API_KEY")
    monkeypatch.setattr(health, "local_stt_installed", lambda: False)
    assert main(["doctor"]) == 0
    report = capsys.readouterr().out
    assert (
        "  decision   DECISION_API_KEY names MISSING_API_KEY, which is not set"
        in report
    )
    assert "  stt        Set XAI_API_KEY" in report


def test_vision_requires_dependencies_before_fetch(monkeypatch, capsys) -> None:
    def reject() -> None:
        raise RuntimeError("Vision dependencies missing")

    monkeypatch.setattr(commands, "require_vision", reject)
    assert main(["video", "JpSHyEIZ_bo", "--vision"]) == 1
    assert "Vision dependencies missing" in capsys.readouterr().err


def test_the_library_writes_a_transcript_file_only_when_saved() -> None:
    folder = VIDEOS / "Title_JpSHyEIZ_bo"
    document = TranscriptDocument(
        metadata=VideoMetadata(
            video_id="JpSHyEIZ_bo", url="https://www.youtube.com/watch?v=JpSHyEIZ_bo"
        ),
        language="en",
        source="subtitles",
        segments=[TranscriptSegment(0.0, 2.5, "First sentence.")],
    )
    saved = {"key": {"stt": "fallback"}, "data": asdict(document)}
    # The second is what semantic search leaves behind.
    for name in ("Title_transcript.json", "Title_transcript_captions.json"):
        save_json(folder / "sources" / name, saved)

    async def save() -> None:
        app = ToolkitApp()
        async with app.run_test(size=(80, 24)) as pilot:
            app.push_screen(LibraryScreen(saved_videos()[0]))
            await pilot.pause()
            outputs = app.screen.query_one("#outputs", OptionList)
            assert [str(option.prompt) for option in outputs.options] == [
                "transcript subtitles in en",
                "transcript subtitles in en, timed",
                "video      take to the video form",
            ]
            assert not app.screen.query_one("#open").display
            link = app.screen.query_one("#link", Button)
            assert str(link.label) == "…/sources/"
            await pilot.press("down")
            await pilot.click("#save-txt")
            await pilot.pause()
            assert app.screen.query_one("#open").display
            assert str(link.label) == "…/results/"

    asyncio.run(save())
    [file] = (folder / "results").iterdir()
    assert file.name == "Title_transcript_timed.txt"
    text = file.read_text(encoding="utf-8")
    assert text.endswith("\n\n[00:00:00] First sentence.\n")


def test_screenshot_results_link_to_their_collages_and_leave_the_title_out(
    tmp_path,
) -> None:
    video = tmp_path / VIDEOS / "TITLE_JpSHyEIZ_bo"
    page = str(video / "results/TITLE_screenshots_page01.jpg")
    part = {"path": str(video / "sources/TITLE_screenshots.json"), "collages": [page]}

    picks, collage = entries("video", {"vision": part}, timestamps=False)

    assert isinstance(picks, PicksEntry)
    assert picks.folder == video / "results"
    assert picks.label.split() == ["vision", "screenshots.json"]
    assert collage.label.split() == ["vision", "page01.jpg"]


def test_setup_editor_saves_only_the_visible_provider_and_section() -> None:
    initial = {
        "STT_PROVIDER": "xai",
        "XAI_API_KEY": "saved-key",
        "LLM_API_KEY": "keep-key",
    }
    config.save_config(initial)

    async def edit() -> None:
        app = ToolkitApp()
        async with app.run_test(size=(80, 24)) as pilot:
            app.query_one(TabbedContent).active = "setup"
            await pilot.pause()
            assert "saved-key" not in app.export_screenshot()
            await pilot.click("#llm")
            app.query_one("#LLM_API_KEY", Input).value = "unsaved-key"
            await pilot.click("#stt")
            app.query_one("#STT_PROVIDER", Select).value = "elevenlabs"
            await pilot.pause()
            await pilot.click("#save")
            assert config.read_config() == initial
            await pilot.click("#ELEVENLABS_API_KEY")
            await pilot.press(*"new-key")
            assert "new-key" not in app.export_screenshot()
            await pilot.press("ctrl+s")
            assert config.read_config() == {
                **initial,
                "STT_PROVIDER": "elevenlabs",
                "ELEVENLABS_API_KEY": "new-key",
            }
            await pilot.click("#llm")
            await pilot.click("#discard")
            assert app.query_one("#LLM_API_KEY", Input).value == ""

    asyncio.run(edit())


def test_setup_saves_keys_without_echoing_or_exporting_them(
    monkeypatch, capsys
) -> None:
    for name in (
        "EMBEDDING_API_KEY",
        "EMBEDDING_MODEL",
        "STT_PROVIDER",
        "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    answers = iter(
        [
            "https://embedding.example/v1",
            "example-model",
            "512",
            "",
            "",
            "",
            "",
            "vercel",
            "",
            "",
            "",
        ]
    )
    # The decision and LLM keys name the variable that speech-to-text saves, so one key serves all three.
    keys = iter(
        [
            "secret-embedding-key",
            "AI_GATEWAY_API_KEY",
            "secret-gateway-key",
            "AI_GATEWAY_API_KEY",
        ]
    )
    monkeypatch.setattr(setup.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda: next(answers))
    monkeypatch.setattr(setup.getpass, "getpass", lambda *_args, **_kwargs: next(keys))
    before = dict(os.environ)

    assert main(["setup"]) == 0

    captured = capsys.readouterr()
    saved = config.read_config()
    assert saved == {
        "EMBEDDING_API_KEY": "secret-embedding-key",
        "EMBEDDING_BASE_URL": "https://embedding.example/v1",
        "EMBEDDING_MODEL": "example-model",
        "EMBEDDING_DIMENSIONS": "512",
        "DECISION_API_KEY": "AI_GATEWAY_API_KEY",
        "STT_PROVIDER": "vercel",
        "AI_GATEWAY_API_KEY": "secret-gateway-key",
        "LLM_API_KEY": "AI_GATEWAY_API_KEY",
    }
    assert json.loads(captured.out) == {
        "config_path": str(config.config_path()),
        "saved_settings": list(saved),
    }
    assert "secret-embedding-key" not in captured.out + captured.err
    assert "secret-gateway-key" not in captured.out + captured.err
    assert dict(os.environ) == before
    assert health.embedding_health() == "Configured (example-model)"
    assert config.config_value("DECISION_API_KEY") == "secret-gateway-key"
    assert health.llm_health() == (
        "Configured (openai/gpt-6-luna at ai-gateway.vercel.sh)"
    )
    assert health.decision_health() == (
        "Configured (perplexity/pplx-decider-flash-v1.3 at ai-gateway.vercel.sh)"
    )
    assert "Configured (Vercel AI Gateway API)" in health.stt_health()


def test_setup_decisions_saves_the_key_base_url_and_model(monkeypatch) -> None:
    config.save_config({"DECISION_API_KEY": "keep-key"})
    answers = iter(["https://openrouter.ai/api", "example/decider"])
    monkeypatch.setattr(setup.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda: next(answers))
    monkeypatch.setattr(setup.getpass, "getpass", lambda *_args, **_kwargs: "")

    assert main(["setup", "--decisions"]) == 0
    assert config.read_config() == {
        "DECISION_API_KEY": "keep-key",
        "DECISION_BASE_URL": "https://openrouter.ai/api",
        "DECISION_MODEL": "example/decider",
    }


def test_setup_skips_an_apis_settings_while_its_key_is_unset(
    monkeypatch, capsys
) -> None:
    for name in ("EMBEDDING_API_KEY", "DECISION_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    config.save_config({"DECISION_MODEL": "kept/decider"})
    monkeypatch.setattr(setup.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda: "")
    monkeypatch.setattr(setup.getpass, "getpass", lambda *_args, **_kwargs: "")

    assert main(["setup", "--embeddings", "--decisions", "--llm"]) == 0
    prompts = capsys.readouterr().err
    assert "EMBEDDING_LOCAL_MODEL [" in prompts
    for skipped in (
        "EMBEDDING_BASE_URL",
        "EMBEDDING_MODEL",
        "EMBEDDING_DIMENSIONS",
        "EMBEDDING_CONCURRENCY",
        "DECISION_BASE_URL",
        "DECISION_MODEL",
        "LLM_BASE_URL",
        "LLM_MODEL",
    ):
        assert f"{skipped} [" not in prompts
    assert config.read_config() == {"DECISION_MODEL": "kept/decider"}


def test_setup_keeps_or_removes_saved_values_without_changing_other_settings(
    monkeypatch, capsys
) -> None:
    config.save_config(
        {
            "EMBEDDING_API_KEY": "keep-key",
            "EMBEDDING_BASE_URL": "https://user:url-secret@example.test/v1",
            "EMBEDDING_MODEL": "remove-model",
            "XAI_API_KEY": "unrelated-key",
        }
    )
    answers = iter(["", "-", "", "", ""])
    monkeypatch.setattr(setup.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda: next(answers))
    monkeypatch.setattr(setup.getpass, "getpass", lambda *_args, **_kwargs: "")

    assert main(["setup", "--embeddings"]) == 0
    assert config.read_config() == {
        "EMBEDDING_API_KEY": "keep-key",
        "EMBEDDING_BASE_URL": "https://user:url-secret@example.test/v1",
        "XAI_API_KEY": "unrelated-key",
    }
    captured = capsys.readouterr()
    assert "keep-key" not in captured.out + captured.err
    assert "url-secret" not in captured.out + captured.err


def test_setup_stt_uses_the_selected_providers_key(monkeypatch) -> None:
    config.save_config({"EMBEDDING_API_KEY": "keep-key"})
    answers = iter(["vercel", ""])
    monkeypatch.setattr(setup.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda: next(answers))
    monkeypatch.setattr(
        setup.getpass, "getpass", lambda *_args, **_kwargs: "gateway-key"
    )

    assert main(["setup", "--stt"]) == 0
    assert config.read_config() == {
        "EMBEDDING_API_KEY": "keep-key",
        "STT_PROVIDER": "vercel",
        "AI_GATEWAY_API_KEY": "gateway-key",
    }


@pytest.mark.parametrize("failure", [EOFError, KeyboardInterrupt])
def test_setup_cancellation_preserves_existing_config(
    monkeypatch, capsys, failure
) -> None:
    path = config.save_config({"EMBEDDING_API_KEY": "old-key"})
    before = path.read_bytes()
    monkeypatch.setattr(setup.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(
        setup.getpass, "getpass", lambda *_args, **_kwargs: "replacement-key"
    )

    def cancel() -> str:
        raise failure

    monkeypatch.setattr("builtins.input", cancel)
    assert main(["setup", "--embeddings"]) == 1
    assert path.read_bytes() == before
    assert "no settings were saved" in capsys.readouterr().err


def test_setup_rejects_invalid_settings_without_replacing_config(
    monkeypatch, capsys
) -> None:
    path = config.save_config({"EMBEDDING_API_KEY": "old-key"})
    before = path.read_bytes()
    answers = iter(["", "", "zero", "", ""])
    monkeypatch.setattr(setup.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda: next(answers))
    monkeypatch.setattr(setup.getpass, "getpass", lambda *_args, **_kwargs: "new-key")

    assert main(["setup", "--embeddings"]) == 1
    assert path.read_bytes() == before
    assert "EMBEDDING_DIMENSIONS must be a positive integer" in capsys.readouterr().err


def test_setup_requires_a_terminal_and_refuses_echoed_secret_input(
    monkeypatch, capsys
) -> None:
    monkeypatch.setattr(setup.sys.stdin, "isatty", lambda: False)
    assert main(["setup"]) == 1
    assert "interactive terminal" in capsys.readouterr().err
    monkeypatch.setattr(setup.sys.stdin, "isatty", lambda: True)

    def no_hidden_input(*_args, **_kwargs) -> str:
        warnings.warn("Cannot hide input", setup.getpass.GetPassWarning, stacklevel=2)
        pytest.fail("Must not fall back to echoing the key")

    monkeypatch.setattr(setup.getpass, "getpass", no_hidden_input)
    assert main(["setup", "--embeddings"]) == 1
    assert "Hidden key entry is unavailable" in capsys.readouterr().err
    assert not config.config_path().exists()


def test_channel_command_dispatches_listing_without_subcommand(
    monkeypatch, capsys
) -> None:
    calls = []

    def fetch(channel_ref, *, options):
        calls.append((channel_ref, options.last, options.days))
        return {"entries": [{"id": "JpSHyEIZ_bo"}]}

    monkeypatch.setattr(commands, "fetch_channel_videos", fetch)
    assert main(["channel", "'@OpenAI'", "--last", "5", "--days", "7"]) == 0
    assert calls == [("@OpenAI", 5, 7)]
    assert json.loads(capsys.readouterr().out) == {"entries": [{"id": "JpSHyEIZ_bo"}]}
    assert build_parser().parse_args(["channel", "@OpenAI"]).last == 10
    with pytest.raises(SystemExit):
        build_parser().parse_args(["channel", "videos", "@OpenAI"])


def test_decide_saves_each_requests_answers_in_order_and_fails_once_when_all_do(
    monkeypatch, tmp_path, capsys
) -> None:
    sent = []

    def host(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        sent.append(body)
        if any(asset["format"] == "png" for asset in body.get("assets", {}).values()):
            return httpx2.Response(400, json={"message": "Unsupported image."})
        answers = {"shown": {"type": "noul", "noul": 0.9}}
        usage = {"input_tokens": 10, "cost": 0.00001}
        return httpx2.Response(
            200, json={"model": "decider", "answers": answers, "usage": usage}
        )

    client = decisions.TypeSafeClient
    monkeypatch.setattr(
        decisions,
        "TypeSafeClient",
        lambda **kwargs: client(**kwargs, transport=httpx2.MockTransport(host)),
    )
    monkeypatch.setenv("DECISION_API_KEY", "key")
    monkeypatch.chdir(tmp_path)
    frames = tmp_path / "frames"
    frames.mkdir()
    for name in ("0-02.jpg", "0-00.png"):
        Image.new("RGB", (8, 8)).save(frames / name)
    (frames / "notes.txt").write_text("not an image")
    shot = tmp_path / "shot.jpeg"
    Image.new("RGB", (8, 8)).save(shot)
    questions = tmp_path / "scoreboard.json"
    questions.write_text(
        json.dumps({"shown": {"type": "noul", "instructions": "Is it shown?"}})
    )
    pair = [
        "FIRST frame:",
        {"image": "frames/0-02.jpg"},
        "SECOND frame:",
        {"image": "shot.jpeg"},
    ]
    (tmp_path / "pairs.json").write_text(json.dumps(["TEXT", pair]))

    assert main(["decide", str(questions), "frames", str(shot), "pairs.json"]) == 1

    captured = capsys.readouterr()
    output = json.loads(captured.out)
    saved = Path(output.pop("path"))
    assert saved.parent == tmp_path / ".youtube-toolkit" / "decisions"
    assert saved.name.endswith("-scoreboard.json")
    assert output == {"requests": 5, "failed": 1, "cost_usd": pytest.approx(0.00004)}
    answered = {
        "answers": {"shown": {"type": "noul", "noul": 0.9}},
        "cost_usd": 0.00001,
    }
    assert json.loads(saved.read_text()) == [
        {
            "input": [{"image": str(frames / "0-00.png")}],
            "error": "ai-gateway.vercel.sh decision request failed: POST https://ai-gateway.vercel.sh/typesafe/v1/systemone: 400 Unsupported image.",
        },
        {"input": [{"image": str(frames / "0-02.jpg")}], **answered},
        {"input": [{"image": str(shot)}], **answered},
        {"input": "TEXT", **answered},
        {
            "input": [
                "FIRST frame:",
                {"image": str(frames / "0-02.jpg")},
                "SECOND frame:",
                {"image": str(shot)},
            ],
            **answered,
        },
    ]
    assert "error: 1 of 5 requests failed" in captured.err
    [text] = [body for body in sent if body["state"] == "TEXT"]
    assert not text.get("assets")
    [compared] = [
        body
        for body in sent
        if isinstance(body["state"], list) and len(body["state"]) == 4
    ]
    # Each image goes as an asset under the reference that stands in its place.
    assert compared["state"][0::2] == ["FIRST frame:", "SECOND frame:"]
    assert sorted(compared["assets"]) == sorted(compared["state"][1::2])
    assert sent[0]["questions"] == {
        "shown": {"type": "noul", "instructions": "Is it shown?"}
    }
    png = str(frames / "0-00.png")
    assert main(["decide", str(questions), png, png]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.count("Unsupported image.") == 1
    assert "error: all 2 requests failed, the first with: " in captured.err
    assert [*saved.parent.iterdir()] == [saved]
    sent.clear()
    (tmp_path / "missing.json").write_text(json.dumps([[{"image": "gone.jpg"}]]))
    assert main(["decide", str(questions), "missing.json"]) == 1
    assert "missing.json names gone.jpg, which is not a file" in capsys.readouterr().err
    questions.write_text(
        json.dumps({"shown": {"type": "noul", "instruction": "Is it shown?"}})
    )
    assert main(["decide", str(questions), str(shot)]) == 1
    assert (
        "question 'shown': noul.instruction: Extra inputs are not permitted"
        in capsys.readouterr().err
    )
    assert sent == []
