"""Masking and cropping of LDR and HDR images.

A mask file is an ordinary image: white (bright) is kept, black is removed.

Photographs store "no data" as transparency (PNG files); see
:func:`opicmap.core.imio.read_photograph`.

HDR files cannot store "no data", so removed HDR pixels are written as a very
large value (``MASK_SENTINEL``), exactly as the old application did. Existing
masked files therefore keep working. Every function that reads an HDR image
uses :func:`hdr_valid_mask` to leave those pixels out.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from . import imio

MASK_SENTINEL = 9_999_999.0
MASK_THRESHOLD = 999_999.0
MASK_GRAY_THRESHOLD = 100  # same threshold as the old application

BACKGROUNDS = ("black", "white", "transparent")


class MaskError(Exception):
    """The mask cannot be used with this image."""


def load_mask(path, shape: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Load a mask file as a boolean array (True = keep).

    ``shape`` is the (height, width) of the image it will be applied to. A
    mask with the same proportions but another resolution is scaled to fit;
    a mask with other proportions is refused with a clear message.
    """
    gray = imio.read_gray(path)
    mask = gray > MASK_GRAY_THRESHOLD
    if shape is not None:
        mask = fit_mask(mask, shape, name=Path(path).name)
    if not mask.any():
        raise MaskError(f"The mask {Path(path).name} is completely black: nothing would be kept.")
    return mask


def fit_mask(mask: np.ndarray, shape: Tuple[int, int], name: str = "mask") -> np.ndarray:
    height, width = int(shape[0]), int(shape[1])
    if mask.shape[:2] == (height, width):
        return mask
    mask_h, mask_w = mask.shape[:2]
    if abs(mask_w / mask_h - width / height) > 0.01 * (width / height):
        raise MaskError(
            f"The {name} is {mask_w}x{mask_h} pixels but the image is {width}x{height}. "
            "They must have the same proportions."
        )
    resized = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
    return resized.astype(bool)


def bounding_box(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """(top, bottom, left, right) of the kept region; bottom and right are exclusive."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        raise MaskError("The mask is empty.")
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def apply_mask_ldr(image: np.ndarray, mask: np.ndarray, background: str = "black", crop: bool = False,
                   kept: Optional[np.ndarray] = None) -> np.ndarray:
    """Mask an 8-bit BGR image. Returns BGR, or BGRA for a transparent background.

    ``kept`` marks what an already masked photograph still holds: a second mask
    can only take more away. The image is cropped to the boundary of ``mask``.
    """
    if background not in BACKGROUNDS:
        raise MaskError(f"Unknown background: {background}")
    fitted = mask = fit_mask(mask, image.shape[:2])
    if kept is not None:
        mask = mask & kept
        if not mask.any():
            raise MaskError("Nothing is left: this mask only keeps parts that are transparent already.")
    if background == "transparent":
        result = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        result[~mask] = imio.NO_DATA_BGRA
    else:
        result = image.copy()
        result[~mask] = 255 if background == "white" else 0
    if crop:
        top, bottom, left, right = bounding_box(fitted)
        result = np.ascontiguousarray(result[top:bottom, left:right])
    return result


def apply_mask_hdr(hdr: np.ndarray, mask: np.ndarray, crop: bool = False) -> np.ndarray:
    """Mask a ``float32`` HDR image; removed pixels become ``MASK_SENTINEL``."""
    mask = fit_mask(mask, hdr.shape[:2])
    result = hdr.astype(np.float32, copy=True)
    result[~mask] = MASK_SENTINEL
    if crop:
        top, bottom, left, right = bounding_box(mask)
        result = np.ascontiguousarray(result[top:bottom, left:right])
    return result


def hdr_valid_mask(hdr: np.ndarray) -> np.ndarray:
    """True where an HDR pixel holds real data (not masked, not NaN/inf)."""
    finite = np.isfinite(hdr)
    below = np.less(hdr, MASK_THRESHOLD, where=finite, out=np.zeros(hdr.shape, dtype=bool))
    if hdr.ndim == 3:
        return below.all(axis=2)
    return below


# --------------------------------------------------------------------------
# building masks from shapes drawn on an image
# --------------------------------------------------------------------------
def mask_from_rectangle(shape, x0, y0, x1, y1) -> np.ndarray:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    left, right = sorted((int(round(x0)), int(round(x1))))
    top, bottom = sorted((int(round(y0)), int(round(y1))))
    cv2.rectangle(mask, (left, top), (right, bottom), 255, thickness=-1)
    return mask


def mask_from_ellipse(shape, x0, y0, x1, y1) -> np.ndarray:
    """Ellipse inscribed in the rectangle (x0, y0)-(x1, y1)."""
    mask = np.zeros(shape[:2], dtype=np.uint8)
    center = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
    axes = (abs(x1 - x0) / 2.0, abs(y1 - y0) / 2.0)
    cv2.ellipse(mask, (center, (axes[0] * 2.0, axes[1] * 2.0), 0.0), 255, thickness=-1)
    return mask


def mask_from_circle(shape, center_x, center_y, radius) -> np.ndarray:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.circle(mask, (int(round(center_x)), int(round(center_y))), int(round(radius)), 255, thickness=-1)
    return mask


def mask_from_polygon(shape, points: Sequence[Tuple[float, float]]) -> np.ndarray:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    if len(points) >= 3:
        polygon = np.array([[int(round(x)), int(round(y))] for x, y in points], dtype=np.int32)
        cv2.fillPoly(mask, [polygon], 255)
    return mask


def circle_from_two_points(p0, p1) -> Tuple[float, float, float]:
    """Circle whose diameter is the segment p0-p1: (center_x, center_y, radius)."""
    center_x = (p0[0] + p1[0]) / 2.0
    center_y = (p0[1] + p1[1]) / 2.0
    radius = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])) / 2.0
    return center_x, center_y, radius


def circle_from_three_points(p0, p1, p2) -> Tuple[float, float, float]:
    """Circle through three points: (center_x, center_y, radius).

    Raises :class:`MaskError` when the points lie on one line.
    """
    (ax, ay), (bx, by), (cx, cy) = (map(float, p) for p in (p0, p1, p2))
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    scale = max(abs(ax), abs(ay), abs(bx), abs(by), abs(cx), abs(cy), 1.0)
    if abs(d) < 1e-9 * scale * scale:
        raise MaskError("The three points are on one line, so they do not define a circle.")
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    center_x = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    center_y = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    radius = float(np.hypot(ax - center_x, ay - center_y))
    return center_x, center_y, radius
