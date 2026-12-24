"""Collage layout and encoding."""

import numpy as np
from PIL import Image, JpegImagePlugin
import pytest

from youtube_toolkit import ffmpeg_utils
from youtube_toolkit.config import (
    DEFAULT_VISION_COLUMNS,
    DEFAULT_VISION_RESOLUTION,
    DEFAULT_VISION_ROWS,
    VISION_RESOLUTIONS,
)
from youtube_toolkit.vision import candidates as frame_selection, collages


def make_frame(timestamp: float, *, value: int = 80) -> frame_selection.DecodedFrame:
    return frame_selection.DecodedFrame(
        timestamp,
        np.full(
            (frame_selection.CANDIDATE_HEIGHT, frame_selection.CANDIDATE_WIDTH, 3),
            value,
            dtype=np.uint8,
        ),
        frame_selection.VisualScores(20.0, 0.01, 0.0),
    )


def test_timestamp_footer_preserves_frame_and_renders_text() -> None:
    frame = make_frame(754.0, value=127)
    page = collages.render_page(
        [frame],
        rows=1,
        columns=1,
        frame_size=(frame_selection.CANDIDATE_WIDTH, frame_selection.CANDIDATE_HEIGHT),
        timestamp_annotation=True,
    )
    padding = collages.COLLAGE_PADDING
    timestamped = np.asarray(page)[padding:-padding, padding:-padding]

    assert timestamped.shape == (
        frame_selection.CANDIDATE_HEIGHT + collages.TIMESTAMP_FOOTER_HEIGHT,
        frame_selection.CANDIDATE_WIDTH,
        3,
    )
    assert np.array_equal(timestamped[: frame_selection.CANDIDATE_HEIGHT], frame.image)
    text_color = np.array((211, 216, 224), dtype=np.uint8)
    assert np.any(
        np.all(timestamped[frame_selection.CANDIDATE_HEIGHT :] == text_color, axis=2)
    )


def test_collage_renderer_uses_six_540p_frames_per_progressive_jpeg(
    monkeypatch, tmp_path
) -> None:
    frames = [make_frame(float(index), value=index * 20) for index in range(7)]
    monkeypatch.setattr(
        ffmpeg_utils,
        "_decode",
        lambda *_args, **_kwargs: pytest.fail("renderer must not decode"),
    )
    paths = [tmp_path / f"results/page{number}.jpg" for number in range(1, 3)]
    collages.render_collages(
        frames,
        paths,
        rows=DEFAULT_VISION_ROWS,
        columns=DEFAULT_VISION_COLUMNS,
        frame_size=VISION_RESOLUTIONS[DEFAULT_VISION_RESOLUTION],
        timestamp_annotation=True,
    )
    assert sorted((tmp_path / "results").iterdir()) == paths
    with Image.open(paths[0]) as image:
        assert image.size == (1938, 1716)
        assert image.info["progressive"] == 1
        assert JpegImagePlugin.get_sampling(image) == 1


@pytest.mark.parametrize(
    ("rows", "columns", "frame_size", "timestamp_annotation", "pages", "page_size"),
    [
        (1, 1, (640, 360), True, 7, (652, 396)),
        (1, 1, (640, 360), False, 7, (652, 372)),
        (3, 3, (960, 540), True, 1, (2904, 1716)),
    ],
)
def test_collage_pages_hold_the_grid_at_full_frame_size(
    tmp_path, rows, columns, frame_size, timestamp_annotation, pages, page_size
) -> None:
    frames = [make_frame(float(index)) for index in range(7)]
    paths = [tmp_path / f"results/page{number}.jpg" for number in range(1, pages + 1)]
    collages.render_collages(
        frames,
        paths,
        rows=rows,
        columns=columns,
        frame_size=frame_size,
        timestamp_annotation=timestamp_annotation,
    )
    assert collages.page_count(len(frames), rows=rows, columns=columns) == pages
    with Image.open(paths[0]) as image:
        assert image.size == page_size
