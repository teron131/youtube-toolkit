"""Measures of a frame's small gray copy that picking compares frames by: how sharp it is, how much of it is drawn, how much it changed from another, how alike two look, whether it fades between its neighbours, and whether one drawing builds on another."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DETECTOR_WIDTH = 320
DETECTOR_HEIGHT = 180
THUMBNAIL_WIDTH = 160
THUMBNAIL_HEIGHT = 90
GLANCE_WIDTH = 16
GLANCE_HEIGHT = 9
INK_EDGE_THRESHOLDS = (80, 160)
# A frame that a mix of the frames on either side fits with under this share of the nearer one's pixel error is a cross-fade or fade.
CROSS_FADE_FIT_RATIO = 0.4
# Outside this mix range the frame is mostly one neighbour, which the fit ratio already compares against.
CROSS_FADE_MIX_RANGE = (0.2, 0.8)
# A later frame builds on an earlier one only when it keeps at least this share of the earlier one's edges, an edge counting as kept when the later frame has one within two pixels; without it, a sparse frame would join any much busier one after it, whose growth would excuse any loss.
BUILD_KEPT = 0.9
# Its ink must also grow by at least this many times the share it loses. Lower joins frames that replace part of a drawing, such as a label giving way to the next step, so the replaced idea loses its own pick; higher leaves half-drawn stages that also lose a stroke or a subtitle competing with their finished frame.
BUILD_GROWTH_PER_LOSS = 3.0


def small_gray(image: np.ndarray) -> np.ndarray:
    """The RGB frame shrunk to the detector size in gray, the input every other measure takes."""
    return cv2.cvtColor(
        cv2.resize(image, (DETECTOR_WIDTH, DETECTOR_HEIGHT)), cv2.COLOR_RGB2GRAY
    )


def clarity(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def pixel_change(before: np.ndarray, after: np.ndarray) -> float:
    """The mean change of a pixel as a share of the gray range."""
    return float(cv2.absdiff(before, after).mean() / 255)


def ink_share(gray: np.ndarray) -> float:
    """The share of edge pixels, which grows as a drawing, slide, or page fills in and shrinks as it fades."""
    return float(edges(gray).mean())


def edges(gray: np.ndarray) -> np.ndarray:
    return cv2.Canny(gray, *INK_EDGE_THRESHOLDS) > 0


def thumbnail(gray: np.ndarray) -> np.ndarray:
    return cv2.resize(
        gray, (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT), interpolation=cv2.INTER_AREA
    )


def glance(gray: np.ndarray) -> np.ndarray:
    """The frame shrunk until only its layout of light and dark is left, where motion blur and a subject moving within one shot barely register."""
    return cv2.resize(gray, (GLANCE_WIDTH, GLANCE_HEIGHT), interpolation=cv2.INTER_AREA)


def builds_on(earlier: np.ndarray, later: np.ndarray) -> bool:
    """Whether the edges `later` show the drawing in the edges `earlier` further along, as a build that keeps what was drawn and adds to it does."""
    if not earlier.any():
        return False
    lost = 1 - kept_share(earlier, later)
    growth = later.mean() / earlier.mean() - 1
    return bool(lost <= 1 - BUILD_KEPT and growth >= BUILD_GROWTH_PER_LOSS * lost)


def kept_share(drawing: np.ndarray, other: np.ndarray) -> float:
    """The share of the edges in `drawing` that `other` has an edge within two pixels of, 1.0 when `drawing` has none."""
    if not drawing.any():
        return 1.0
    near = cv2.dilate(other.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return float((drawing & near).sum() / drawing.sum())


def is_cross_fade(frame: np.ndarray, before: np.ndarray, after: np.ndarray) -> bool:
    """Fit the frame's thumbnail as mix * before + (1 - mix) * after by least squares and compare the fit's error with the nearer neighbour's."""
    frame, before, after = (
        image.astype(np.float32).ravel() for image in (frame, before, after)
    )
    difference = before - after
    spread = float(difference @ difference)
    if spread == 0:
        return False
    mix = float((frame - after) @ difference) / spread
    if not CROSS_FADE_MIX_RANGE[0] < mix < CROSS_FADE_MIX_RANGE[1]:
        return False
    residual = frame - (mix * before + (1 - mix) * after)
    nearest = min(
        float(np.square(frame - before).mean()),
        float(np.square(frame - after).mean()),
    )
    return float(np.square(residual).mean()) < CROSS_FADE_FIT_RATIO**2 * nearest


@dataclass(frozen=True, slots=True)
class BlockStats:
    """Prepare block moments and centered pixels once for repeated duplicate comparisons."""

    mean: np.ndarray
    variance: np.ndarray
    centered_blocks: np.ndarray

    @classmethod
    def from_gray(cls, gray: np.ndarray) -> BlockStats:
        image = thumbnail(gray)
        usable_height = THUMBNAIL_HEIGHT - THUMBNAIL_HEIGHT % 8
        usable_width = THUMBNAIL_WIDTH - THUMBNAIL_WIDTH % 8
        blocks = (
            image[:usable_height, :usable_width]
            .reshape(usable_height // 8, 8, usable_width // 8, 8)
            .transpose(0, 2, 1, 3)
            .reshape(-1, 64)
        )
        mean = blocks.mean(axis=1)
        return cls(
            mean=mean,
            variance=blocks.var(axis=1),
            centered_blocks=blocks - mean[:, None],
        )

    def ssim(self, other: BlockStats) -> float:
        """Approximate FFmpeg SSIM over non-overlapping eight-pixel blocks from prepared moments."""
        covariance = (self.centered_blocks * other.centered_blocks).mean(axis=1)
        luminance_constant = (0.01 * 255) ** 2
        structure_constant = (0.03 * 255) ** 2
        similarity = (
            (2 * self.mean * other.mean + luminance_constant)
            * (2 * covariance + structure_constant)
            / (
                (self.mean**2 + other.mean**2 + luminance_constant)
                * (self.variance + other.variance + structure_constant)
            )
        )
        return float(similarity.mean())
