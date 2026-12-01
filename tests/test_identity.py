"""YouTube reference parsing."""

import pytest

from youtube_toolkit.identity import (
    extract_channel_id,
    extract_video_id,
    is_channel_id,
    is_video_id,
    normalize_channel_url,
    normalize_youtube_url,
    parse_video_ids,
)


def test_extract_video_id_from_common_url_shapes() -> None:
    assert extract_video_id("JpSHyEIZ_bo") == "JpSHyEIZ_bo"
    assert extract_video_id("https://youtu.be/JpSHyEIZ_bo?t=10") == "JpSHyEIZ_bo"
    assert (
        extract_video_id("https://www.youtube.com/watch?v=JpSHyEIZ_bo") == "JpSHyEIZ_bo"
    )
    assert (
        extract_video_id("https://www.youtube.com/shorts/JpSHyEIZ_bo") == "JpSHyEIZ_bo"
    )


def test_several_videos_come_back_once_each_and_one_that_is_none_is_named() -> None:
    refs = ["JpSHyEIZ_bo", "dQw4w9WgXcQ", "https://youtu.be/JpSHyEIZ_bo"]

    assert parse_video_ids(refs) == ["JpSHyEIZ_bo", "dQw4w9WgXcQ"]
    with pytest.raises(ValueError, match="in 'and'"):
        parse_video_ids(["JpSHyEIZ_bo", "and", "dQw4w9WgXcQ"])


def test_video_and_channel_id_detectors() -> None:
    assert is_video_id("JpSHyEIZ_bo")
    assert not is_video_id("https://youtu.be/JpSHyEIZ_bo")
    assert is_channel_id("UC1234567890123456789012")
    assert not is_channel_id("@OpenAI")
    assert extract_channel_id("UC1234567890123456789012") == "UC1234567890123456789012"
    assert extract_channel_id("@OpenAI") is None


def test_short_uc_names_are_handles_not_channel_ids() -> None:
    assert not is_channel_id("UCLA")
    assert normalize_channel_url("UCLA") == "https://www.youtube.com/@UCLA/videos"


def test_normalize_youtube_url() -> None:
    expected_url = "https://www.youtube.com/watch?v=JpSHyEIZ_bo"
    noisy_urls = [
        "JpSHyEIZ_bo",
        "https://youtu.be/JpSHyEIZ_bo?t=10",
        "https://youtu.be/JpSHyEIZ_bo?si=sharetoken&t=10",
        "https://www.youtube.com/watch?v=JpSHyEIZ_bo&t=120s&list=PL123&index=4",
        "https://www.youtube.com/watch?list=PL123&index=4&v=JpSHyEIZ_bo&feature=shared",
        "https://m.youtube.com/watch?v=JpSHyEIZ_bo&pp=tags&t=120",
        "https://music.youtube.com/watch?v=JpSHyEIZ_bo&si=sharetoken",
        "https://www.youtube.com/embed/JpSHyEIZ_bo?start=120",
        "https://www.youtube.com/live/JpSHyEIZ_bo?feature=shared",
        "https://www.youtube.com/shorts/JpSHyEIZ_bo?feature=share",
        "https://www.youtube.com/watch?v=JpSHyEIZ_bo#t=120",
    ]

    for noisy_url in noisy_urls:
        assert normalize_youtube_url(noisy_url) == expected_url
