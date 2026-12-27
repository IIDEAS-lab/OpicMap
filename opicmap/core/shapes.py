"""Shapes drawn on an image: masks and measured areas.

A :class:`Shape` never changes. Moving it or pulling at one of its handles
gives a new shape, which makes the drawing code simple and the geometry easy
to test. Coordinates are image pixels.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from . import masking, photobiology

KINDS = ("rectangle", "ellipse", "circle", "polygon")
SMALLEST = 2.0      # pixels; a shape cannot be pulled smaller than this


@dataclass(frozen=True)
class Shape:
    """``data`` is (x0, y0, x1, y1) for a rectangle or an ellipse,
    (center x, center y, radius) for a circle, ((x, y), ...) for a polygon."""

    kind: str
    data: tuple

    @classmethod
    def make(cls, kind: str, data) -> "Shape":
        if kind not in KINDS:
            raise ValueError(f"Unknown shape: {kind}")
        if kind == "polygon":
            points = tuple((float(x), float(y)) for x, y in data)
            if len(points) < 3:
                raise ValueError("A polygon needs at least three corners.")
            return cls(kind, points)
        numbers = tuple(float(value) for value in data)
        if len(numbers) != (3 if kind == "circle" else 4):
            raise ValueError(f"Wrong number of values for a {kind}")
        if kind != "circle":
            x0, y0, x1, y1 = numbers
            numbers = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        return cls(kind, numbers)

    # ------------------------------------------------------------ geometry
    def bounds(self) -> Tuple[float, float, float, float]:
        if self.kind == "circle":
            x, y, radius = self.data
            return x - radius, y - radius, x + radius, y + radius
        if self.kind == "polygon":
            xs, ys = zip(*self.data)
            return min(xs), min(ys), max(xs), max(ys)
        return self.data

    def center(self) -> Tuple[float, float]:
        x0, y0, x1, y1 = self.bounds()
        return 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    def contains(self, x: float, y: float) -> bool:
        if self.kind == "circle":
            return math.hypot(x - self.data[0], y - self.data[1]) <= self.data[2]
        x0, y0, x1, y1 = self.bounds()
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            return False
        if self.kind == "rectangle":
            return True
        if self.kind == "ellipse":
            cx, cy = self.center()
            return ((x - cx) / max(1e-9, 0.5 * (x1 - x0))) ** 2 + ((y - cy) / max(1e-9, 0.5 * (y1 - y0))) ** 2 <= 1.0
        inside = False
        previous = self.data[-1]
        for corner in self.data:
            if (corner[1] > y) != (previous[1] > y):
                crossing = (previous[0] - corner[0]) * (y - corner[1]) / (previous[1] - corner[1]) + corner[0]
                if x < crossing:
                    inside = not inside
            previous = corner
        return inside

    def moved(self, dx: float, dy: float, size: Optional[Tuple[int, int]] = None) -> "Shape":
        """Shifted shape. With ``size`` (width, height) its middle stays on the image."""
        if size is not None:
            cx, cy = self.center()
            dx = min(max(cx + dx, 0.0), float(size[0])) - cx
            dy = min(max(cy + dy, 0.0), float(size[1])) - cy
        if self.kind == "circle":
            return Shape(self.kind, (self.data[0] + dx, self.data[1] + dy, self.data[2]))
        if self.kind == "polygon":
            return Shape(self.kind, tuple((x + dx, y + dy) for x, y in self.data))
        x0, y0, x1, y1 = self.data
        return Shape(self.kind, (x0 + dx, y0 + dy, x1 + dx, y1 + dy))

    def handles(self) -> List[Tuple[float, float]]:
        """The points that can be pulled: corners and sides, four points of a circle, or the corners of a polygon."""
        if self.kind == "circle":
            x, y, radius = self.data
            return [(x, y - radius), (x + radius, y), (x, y + radius), (x - radius, y)]
        if self.kind == "polygon":
            return list(self.data)
        x0, y0, x1, y1 = self.data
        cx, cy = self.center()
        return [(x0, y0), (cx, y0), (x1, y0), (x1, cy), (x1, y1), (cx, y1), (x0, y1), (x0, cy)]

    def with_handle(self, index: int, x: float, y: float) -> "Shape":
        """The shape after handle ``index`` was pulled to (x, y)."""
        if self.kind == "circle":
            cx, cy, _radius = self.data
            return Shape(self.kind, (cx, cy, max(SMALLEST, math.hypot(x - cx, y - cy))))
        if self.kind == "polygon":
            points = list(self.data)
            points[index] = (float(x), float(y))
            return Shape(self.kind, tuple(points))
        x0, y0, x1, y1 = self.data
        if index in (0, 6, 7):
            x0 = min(x, x1 - SMALLEST)
        if index in (2, 3, 4):
            x1 = max(x, x0 + SMALLEST)
        if index in (0, 1, 2):
            y0 = min(y, y1 - SMALLEST)
        if index in (4, 5, 6):
            y1 = max(y, y0 + SMALLEST)
        return Shape(self.kind, (float(x0), float(y0), float(x1), float(y1)))

    def scaled(self, scale_x: float, scale_y: float) -> "Shape":
        """The same shape on a picture of another size."""
        if self.kind == "polygon":
            return Shape(self.kind, tuple((x * scale_x, y * scale_y) for x, y in self.data))
        if self.kind == "circle":
            x, y, radius = self.data
            if abs(scale_x - scale_y) <= 0.005 * scale_x:
                return Shape(self.kind, (x * scale_x, y * scale_y, radius * 0.5 * (scale_x + scale_y)))
            return Shape("ellipse", ((x - radius) * scale_x, (y - radius) * scale_y,
                                     (x + radius) * scale_x, (y + radius) * scale_y))
        x0, y0, x1, y1 = self.data
        return Shape(self.kind, (x0 * scale_x, y0 * scale_y, x1 * scale_x, y1 * scale_y))

    # ------------------------------------------------------------ use
    def mask(self, size: Tuple[int, int]) -> np.ndarray:
        """255 inside, 0 outside, as an array of ``size`` = (height, width)."""
        size = (int(size[0]), int(size[1]))
        if self.kind == "rectangle":
            return masking.mask_from_rectangle(size, *self.data)
        if self.kind == "ellipse":
            return masking.mask_from_ellipse(size, *self.data)
        if self.kind == "circle":
            return masking.mask_from_circle(size, *self.data)
        return masking.mask_from_polygon(size, self.data)

    def text(self) -> str:
        """Short description, for example "Circle, 420 px across"."""
        x0, y0, x1, y1 = self.bounds()
        if self.kind == "circle":
            return f"Circle, {x1 - x0:.0f} px across"
        return f"{self.kind.capitalize()}, {x1 - x0:.0f} x {y1 - y0:.0f} px"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "data": [list(p) for p in self.data] if self.kind == "polygon" else list(self.data)}

    @classmethod
    def from_dict(cls, data: dict) -> "Shape":
        return cls.make(str(data["kind"]), data["data"])


def area_stats(values: np.ndarray, shape: Shape) -> photobiology.Stats:
    """Statistics of the pixels of a map inside a shape."""
    inside = shape.mask(values.shape[:2]) > 0
    return photobiology.compute_stats(values[inside])
