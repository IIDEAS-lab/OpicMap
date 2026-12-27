"""Light at the eye: illuminance from a fisheye HDR image.

A fisheye image taken at the eye's position shows the luminance L of every
direction of the view. Adding up L * cos(angle to the viewing direction) * solid
angle over all pixels gives the illuminance on a plane at the eye that faces the
viewing direction. The same sum over the melanopic map gives equivalent
melanopic lux (EML).

The solid angle of a pixel follows from the lens projection. With r = f * g(a)
(r: distance from the image center, a: angle from the viewing direction), a
pixel of area 1 covers sin(a) / (f * f * g(a) * g'(a)).
"""
from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from . import masking, photobiology
from .photobiology import Calibration

PROJECTIONS = {
    "equidistant": "Equidistant (most common)",
    "equisolid": "Equisolid angle",
    "orthographic": "Orthographic (hemispherical)",
    "stereographic": "Stereographic",
}
# Equivalent melanopic lux (WELL) to melanopic equivalent daylight illuminance (CIE S 026)
EML_TO_EDI = 0.9058
# International consensus (Brown et al. 2022; CIE TN 015:2023): at least this much during the day,
# at most 10 lx in the three hours before bed, at most 1 lx while sleeping.
DAYTIME_EDI = 250.0
EVENING_EDI = 10.0


@dataclass(frozen=True)
class EyeSettings:
    center_x: float
    center_y: float
    radius: float                       # pixels, at the edge of the field of view
    projection: str = "equidistant"
    field_of_view: float = 180.0        # degrees across the circle

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "EyeSettings":
        projection = str(data.get("projection", "equidistant"))
        return cls(float(data["center_x"]), float(data["center_y"]), float(data["radius"]),
                   projection if projection in PROJECTIONS else "equidistant",
                   min(max(float(data.get("field_of_view", 180.0)), 10.0), 180.0))


@dataclass(frozen=True)
class EyeResult:
    settings: EyeSettings
    illuminance: float      # lx
    eml: float              # equivalent melanopic lux
    coverage: float         # 0 to 1: share of the view (weighted) that the image shows

    @property
    def edi(self) -> float:
        """Melanopic equivalent daylight illuminance in lx."""
        return self.eml * EML_TO_EDI

    @property
    def der(self) -> float:
        """Melanopic daylight efficacy ratio: melanopic EDI per lux."""
        return self.edi / self.illuminance if self.illuminance > 0 else float("nan")


def _g(projection: str, angle):
    """g(a) and its derivative."""
    if projection == "equisolid":
        return 2.0 * np.sin(angle / 2.0), np.cos(angle / 2.0)
    if projection == "orthographic":
        return np.sin(angle), np.cos(angle)
    if projection == "stereographic":
        return 2.0 * np.tan(angle / 2.0), 1.0 / np.cos(angle / 2.0) ** 2
    return angle, np.ones_like(angle)


def _angle(projection: str, g):
    """The angle that belongs to g = r / f."""
    if projection == "equisolid":
        return 2.0 * np.arcsin(np.clip(g / 2.0, 0.0, 1.0))
    if projection == "orthographic":
        return np.arcsin(np.clip(g, 0.0, 1.0))
    if projection == "stereographic":
        return 2.0 * np.arctan(g / 2.0)
    return g


def projected_solid_angles(shape: Tuple[int, int], settings: EyeSettings) -> np.ndarray:
    """cos(a) * solid angle of every pixel (steradian); zero outside the circle."""
    height, width = int(shape[0]), int(shape[1])
    widest = math.radians(settings.field_of_view) / 2.0
    edge, _slope = _g(settings.projection, np.float64(widest))
    focal = settings.radius / float(edge)
    y = (np.arange(height, dtype=np.float32) + 0.5 - np.float32(settings.center_y))[:, None]
    x = (np.arange(width, dtype=np.float32) + 0.5 - np.float32(settings.center_x))[None, :]
    distance = np.sqrt(x * x + y * y)
    outside = distance > settings.radius
    if settings.projection == "orthographic":
        weight = np.full(distance.shape, 1.0 / focal ** 2, dtype=np.float32)      # cos(a) cancels exactly
    else:
        # at the very center sin(a) / g(a) is 1; a tiny angle gives the same without dividing by zero
        angle = np.clip(_angle(settings.projection, distance / np.float32(focal)), 1e-4, widest).astype(np.float32)
        g, slope = _g(settings.projection, angle)
        weight = np.cos(angle) * np.sin(angle) / (np.float32(focal) ** 2 * g * slope)
    weight[outside] = 0.0
    return np.maximum(weight, 0.0)


class EyeImage:
    """The photopic and melanopic map of one HDR image, ready to be measured with different settings."""

    def __init__(self, hdr_bgr: np.ndarray, calibration: Calibration) -> None:
        photopic = photobiology.compute_quantity(hdr_bgr, "photopic", calibration)
        melanopic = photobiology.compute_quantity(hdr_bgr, "melanopic", calibration)
        self.shape = photopic.shape[:2]
        self._known = np.isfinite(photopic) & np.isfinite(melanopic)
        self._photopic = np.where(self._known, photopic, 0.0).astype(np.float32)
        self._melanopic = np.where(self._known, melanopic, 0.0).astype(np.float32)

    def measure(self, settings: EyeSettings) -> EyeResult:
        if settings.radius < 4:
            raise ValueError("The circle of the fisheye view is too small.")
        weight = projected_solid_angles(self.shape, settings)
        whole = math.pi * math.sin(math.radians(settings.field_of_view) / 2.0) ** 2
        return EyeResult(
            settings=settings,
            illuminance=float(np.sum(self._photopic * weight, dtype=np.float64)),
            eml=float(np.sum(self._melanopic * weight, dtype=np.float64)),
            coverage=min(1.0, float(np.sum(weight * self._known, dtype=np.float64)) / whole),
        )


def light_at_eye(hdr_bgr: np.ndarray, calibration: Calibration, settings: EyeSettings) -> EyeResult:
    """Illuminance and equivalent melanopic lux at the position of the camera."""
    return EyeImage(hdr_bgr, calibration).measure(settings)


# --------------------------------------------------------------------------
# finding the circle of the fisheye view
# --------------------------------------------------------------------------
def _fit_circle(points: np.ndarray) -> Tuple[float, float, float]:
    """Least-squares circle through points (N x 2)."""
    matrix = np.column_stack([2.0 * points, np.ones(len(points))])
    solution, *_ = np.linalg.lstsq(matrix, (points ** 2).sum(axis=1), rcond=None)
    cx, cy, c = solution
    return float(cx), float(cy), float(math.sqrt(max(0.0, c + cx * cx + cy * cy)))


def _circle_of(bright: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """The circle around the bright part of a yes/no image, in its pixels."""
    height, width = bright.shape
    step = max(1.0, max(height, width) / 700.0)
    small = cv2.resize(bright.astype(np.uint8) * 255, (max(8, int(width / step)), max(8, int(height / step))),
                       interpolation=cv2.INTER_AREA)
    small = cv2.morphologyEx((small > 127).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours = cv2.findContours(small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
    if not contours:
        return None
    points = cv2.convexHull(max(contours, key=cv2.contourArea)).reshape(-1, 2).astype(np.float64)
    # more points along the hull, so that long straight parts do not count less than curved ones
    closed = np.vstack([points, points[:1]])
    dense = np.vstack([a + (b - a) * np.linspace(0, 1, max(2, int(np.hypot(*(b - a)))), endpoint=False)[:, None]
                       for a, b in zip(closed[:-1], closed[1:])])
    h, w = small.shape
    # points on the frame belong to the photograph, not to the lens
    free = dense[(dense[:, 0] > 2) & (dense[:, 0] < w - 3) & (dense[:, 1] > 2) & (dense[:, 1] < h - 3)]
    if len(free) < 60:
        return None
    for _round in range(6):
        cx, cy, radius = _fit_circle(free)
        error = np.abs(np.hypot(free[:, 0] - cx, free[:, 1] - cy) - radius)
        keep = error <= max(1.5, 2.5 * float(np.median(error)))
        if keep.all() or keep.sum() < 60:
            break
        free = free[keep]
    centered = abs(cx - w / 2.0) <= 0.2 * w and abs(cy - h / 2.0) <= 0.2 * h
    if not centered or not (0.3 * min(h, w) <= radius <= 0.62 * math.hypot(h, w)) \
            or float(np.median(error)) > 0.02 * radius:
        return None
    # the points have to go around at least a third of the circle, or they say little about it
    angles = np.degrees(np.arctan2(free[:, 1] - cy, free[:, 0] - cx))
    if np.unique((angles // 10).astype(int)).size < 9:
        return None
    scale_x, scale_y = width / float(w), height / float(h)
    return (cx + 0.5) * scale_x, (cy + 0.5) * scale_y, radius * 0.5 * (scale_x + scale_y)


def find_circle(hdr_bgr: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """(center x, center y, radius) of the bright disk of a fisheye image, or None.

    The disk may be cut off by the frame: points on the frame are left out and
    the circle is fitted to the rest. It is a proposal; the user can correct it.
    """
    valid = masking.hdr_valid_mask(hdr_bgr)
    if valid.mean() < 0.99:                       # a masked image: the edge of the mask
        return _circle_of(valid)
    light = hdr_bgr.max(axis=2)
    middle = float(np.percentile(light, 60))
    for share in (0.03, 0.08, 0.15, 0.22, 0.3):   # the edge of some lenses is a gradual fall
        circle = _circle_of(light > share * middle)
        if circle is not None:
            return circle
    return None


def save_result(path, image, result: EyeResult, calibration: Calibration) -> Path:
    """The numbers of one image as a small CSV table."""
    rows = [("Image", str(image)), ("Illuminance (lx)", f"{result.illuminance:.6g}"),
            ("Melanopic EDI (lx)", f"{result.edi:.6g}"), ("Equivalent melanopic lux", f"{result.eml:.6g}"),
            ("Melanopic DER", f"{result.der:.4g}"), ("Share of the view in the image", f"{result.coverage:.4g}"),
            ("Projection", result.settings.projection), ("Field of view (degrees)", f"{result.settings.field_of_view:g}"),
            ("Center x (px)", f"{result.settings.center_x:.1f}"), ("Center y (px)", f"{result.settings.center_y:.1f}"),
            ("Radius (px)", f"{result.settings.radius:.1f}"), ("Calibration", calibration.summary())]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        csv.writer(handle).writerows(rows)
    return path


def advice(result: EyeResult, calibrated: bool = True) -> str:
    """The result next to the recommended values, in one or two sentences."""
    if not calibrated:
        return "The calibration is not set, so these numbers are relative and cannot be compared with recommended values."
    if result.edi >= DAYTIME_EDI:
        return (f"Reaches the {DAYTIME_EDI:.0f} lx melanopic EDI recommended at the eye during the day. In the three hours "
                f"before bed the advice is at most {EVENING_EDI:.0f} lx.")
    if result.edi <= EVENING_EDI:
        return (f"Below the {DAYTIME_EDI:.0f} lx melanopic EDI recommended at the eye during the day; within the "
                f"{EVENING_EDI:.0f} lx advised for the three hours before bed.")
    return (f"Below the {DAYTIME_EDI:.0f} lx melanopic EDI recommended at the eye during the day, and above the "
            f"{EVENING_EDI:.0f} lx advised for the three hours before bed.")


def default_settings(hdr_bgr: np.ndarray) -> Tuple[EyeSettings, bool]:
    """Settings to start with, and whether the circle was found in the image."""
    circle = find_circle(hdr_bgr)
    if circle is not None:
        return EyeSettings(*circle), True
    height, width = hdr_bgr.shape[:2]
    return EyeSettings(width / 2.0, height / 2.0, 0.5 * max(width, height)), False
