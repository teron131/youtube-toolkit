"""Render selected frames as numbered JPEG pages with optional timestamp footers. Keep the requested tile resolution even if the receiving model will downscale a large page."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageDraw, ImageFont

from .candidates import DecodedFrame, StoredFrame

TIMESTAMP_FOOTER_HEIGHT = 24
COLLAGE_PADDING = 6
JPEG_QUALITY = 80
JPEG_SUBSAMPLING = "4:2:2"
TIMESTAMP_FONT = ImageFont.load_default(size=16)
# Pillow releases the GIL while resizing and JPEG-encoding, so multi-page collages scale across a few threads.
COLLAGE_WORKERS = 4


def page_paths(directory: Path, count: int, *, rows: int, columns: int) -> list[Path]:
    """All pages of this layout, in presentation order, even when some have yet to be drawn."""
    offsets = range(0, count, rows * columns)
    return [directory / f"page{number}.jpg" for number in range(1, len(offsets) + 1)]


def render_collages(
    frames: Sequence[DecodedFrame | StoredFrame],
    directory: Path,
    *,
    rows: int,
    columns: int,
    frame_size: tuple[int, int],
    timestamp_annotation: bool,
) -> list[Path]:
    """Stored frames load as each page is drawn. Several pages can be in flight at once."""
    frames_per_page = rows * columns
    directory.mkdir(parents=True, exist_ok=True)
    pages = page_paths(directory, len(frames), rows=rows, columns=columns)

    def save_page(page: int) -> Path:
        offset = page * frames_per_page
        output_path = pages[page]
        collage = render_page(
            frames[offset : offset + frames_per_page],
            rows=rows,
            columns=columns,
            frame_size=frame_size,
            timestamp_annotation=timestamp_annotation,
        )
        # A later run trusts any completed page, so publish it only after encoding finishes.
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
        return list(executor.map(save_page, range(len(pages))))


def render_page(
    frames: Sequence[DecodedFrame | StoredFrame],
    *,
    rows: int,
    columns: int,
    frame_size: tuple[int, int],
    timestamp_annotation: bool,
) -> Image.Image:
    """Lay out one page in row order, keeping unused cells on the final page blank."""
    width, height = frame_size
    tile_height = height + (TIMESTAMP_FOOTER_HEIGHT if timestamp_annotation else 0)
    collage_width = columns * width + COLLAGE_PADDING * (columns + 1)
    collage_height = rows * tile_height + COLLAGE_PADDING * (rows + 1)
    collage = Image.new("RGB", (collage_width, collage_height), (10, 12, 15))
    for index, selected in enumerate(frames):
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
    return collage


def _tile_image(frame: DecodedFrame | StoredFrame) -> Image.Image:
    if isinstance(frame, StoredFrame):
        with Image.open(frame.image_path) as image:
            return image.convert("RGB")
    return Image.fromarray(frame.image)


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
