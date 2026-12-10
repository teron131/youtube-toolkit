"""Lay selected frames out as JPEG pages named `pageN.jpg`, in a grid of the requested frame size, each frame with its time printed beneath unless annotation is off.

A page is deliberately not fitted to vision models' image limits: the frame resolution is the caller's choice, and a model downscales an oversized page itself.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .candidates import DecodedFrame, StoredFrame

TIMESTAMP_FOOTER_HEIGHT = 24
COLLAGE_PADDING = 6
JPEG_QUALITY = 80
JPEG_SUBSAMPLING = "4:2:2"
TIMESTAMP_FONT = ImageFont.load_default(size=16)
# Pillow releases the GIL while resizing and JPEG-encoding, so multi-page collages scale across a few threads.
COLLAGE_WORKERS = 4


def render_collages(
    frames: Sequence[DecodedFrame | StoredFrame],
    directory: Path,
    *,
    rows: int,
    columns: int,
    frame_size: tuple[int, int],
    timestamp_annotation: bool,
) -> list[Path]:
    """Stored frames are read as their page is drawn, so a run of picks never sits in memory whole."""
    width, height = frame_size
    tile_height = height + (TIMESTAMP_FOOTER_HEIGHT if timestamp_annotation else 0)
    collage_width = columns * width + COLLAGE_PADDING * (columns + 1)
    collage_height = rows * tile_height + COLLAGE_PADDING * (rows + 1)
    frames_per_page = rows * columns
    directory.mkdir(parents=True, exist_ok=True)
    offsets = range(0, len(frames), frames_per_page)

    def render_page(page: int, offset: int) -> Path:
        collage = Image.new("RGB", (collage_width, collage_height), (10, 12, 15))
        for index, selected in enumerate(frames[offset : offset + frames_per_page]):
            tile = _tile_image(selected)
            if tile.size != frame_size:
                tile = tile.resize(frame_size, Image.Resampling.LANCZOS)
            row, column = divmod(index, columns)
            x = COLLAGE_PADDING + column * (width + COLLAGE_PADDING)
            y = COLLAGE_PADDING + row * (tile_height + COLLAGE_PADDING)
            collage.paste(tile, (x, y))
            if timestamp_annotation:
                collage.paste(
                    _timestamp_footer(width, selected.timestamp_seconds),
                    (x, y + height),
                )

        output_path = directory / f"page{page}.jpg"
        # Saved pages are reused as they are, so each is written under a unique name and renamed, leaving no partial page under its final name.
        partial = output_path.with_name(f"{output_path.name}.{uuid4().hex}.part")
        collage.save(
            partial,
            "JPEG",
            quality=JPEG_QUALITY,
            subsampling=JPEG_SUBSAMPLING,
            optimize=True,
            progressive=True,
        )
        partial.replace(output_path)
        return output_path

    with ThreadPoolExecutor(COLLAGE_WORKERS) as executor:
        return list(executor.map(render_page, range(1, len(offsets) + 1), offsets))


def _tile_image(frame: DecodedFrame | StoredFrame) -> Image.Image:
    if isinstance(frame, StoredFrame):
        with Image.open(frame.image_path) as image:
            return image.convert("RGB")
    return Image.fromarray(frame.image)


def add_timestamp_footer(
    frame: np.ndarray,
    timestamp_seconds: float,
) -> np.ndarray:
    footer = _timestamp_footer(frame.shape[1], timestamp_seconds)
    return np.concatenate((frame, np.asarray(footer)), axis=0)


def _timestamp_footer(width: int, timestamp_seconds: float) -> Image.Image:
    image = Image.new("RGB", (width, TIMESTAMP_FOOTER_HEIGHT), (15, 17, 21))
    draw = ImageDraw.Draw(image)
    draw.line((0, 0, width - 1, 0), fill=(47, 52, 61))
    text = format_timestamp(timestamp_seconds)
    draw.text(
        (10, TIMESTAMP_FOOTER_HEIGHT // 2),
        text,
        fill=(211, 216, 224),
        font=TIMESTAMP_FONT,
        anchor="lm",
    )
    return image


def format_timestamp(timestamp_seconds: float) -> str:
    """Hours show only from one hour on, and seconds round to the nearest: 65.4 → `01:05`, 3725.9 → `1:02:06`."""
    total_seconds = round(timestamp_seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, remaining_seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{remaining_seconds:02d}"
    return f"{minutes:02d}:{remaining_seconds:02d}"
