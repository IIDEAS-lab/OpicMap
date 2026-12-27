"""Comparing the maps of two images: both on one color scale, and what changed."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from . import falsecolor, photobiology
from .falsecolor import RenderResult
from .photobiology import Calibration
from .plotsettings import PlotSettings

DIFFERENCE, RATIO = "difference", "ratio"


@dataclass
class Comparison:
    first: RenderResult
    second: RenderResult
    change: RenderResult
    mode: str
    resized: bool       # the second image had another size and was fitted to the first


def _same_size(values: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Resize a map with missing pixels; a pixel stays missing when most of it was missing."""
    known = np.isfinite(values).astype(np.float32)
    size = (int(shape[1]), int(shape[0]))
    way = cv2.INTER_AREA if values.shape[0] >= shape[0] else cv2.INTER_LINEAR
    weight = cv2.resize(known, size, interpolation=way)
    filled = cv2.resize(np.where(known > 0, values, 0.0).astype(np.float32), size, interpolation=way)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = filled / weight
    result[weight < 0.5] = np.nan
    return result


def compare(first_hdr: np.ndarray, second_hdr: np.ndarray, key: str, calibration: Calibration, settings: PlotSettings,
            mode: str = DIFFERENCE, paths=(None, None)) -> Comparison:
    """Maps of both images on one range, and the change from the first to the second."""
    first = photobiology.compute_quantity(first_hdr, key, calibration)
    second = photobiology.compute_quantity(second_hdr, key, calibration)
    resized = first.shape != second.shape
    if resized:
        second = _same_size(second, first.shape)
    limits = None
    if settings.range_mode == "auto":
        both = np.concatenate([photobiology.finite_values(first), photobiology.finite_values(second)])
        low, high, _ticks = falsecolor.resolve_range(both, settings)
        limits = (low, high)
    result_a = falsecolor.render_values(first, key, settings, paths[0], calibration, limits)
    result_b = falsecolor.render_values(second, key, settings, paths[1], calibration, limits)

    name = settings.title or photobiology.QUANTITIES[key].legacy_name
    look = settings.copy()
    look.palette, look.reversed, look.discrete, look.draw_edges = "RdBu", True, False, False
    look.range_mode, look.ticks = "auto", []
    with np.errstate(divide="ignore", invalid="ignore"):
        if mode == RATIO:
            change = second / first
            change[~(np.isfinite(change) & (change > 0))] = np.nan
            data = photobiology.finite_values(change)
            reach = float(np.percentile(np.abs(np.log(data)), 99.0)) if data.size else 0.0
            top = math.exp(max(reach, math.log(1.1)))
            look.scale, look.title = "log", f"B / A: {name}"
            limits = (1.0 / top, top)
        else:
            change = second - first
            data = photobiology.finite_values(change)
            reach = float(np.percentile(np.abs(data), 99.0)) if data.size else 0.0
            reach = reach if reach > 0 else 1.0
            look.scale, look.title = "linear", f"B - A: {name}"
            limits = (-reach, reach)
    result_c = falsecolor.render_values(change, key, look, None, calibration, limits)
    return Comparison(result_a, result_b, result_c, mode, resized)


def comparison_picture(comparison: Comparison, names=("A", "B")) -> np.ndarray:
    """The two maps and the change side by side, with color bars and names (RGB)."""
    parts = []
    background = comparison.first.settings.background
    for result, name in ((comparison.first, f"A: {names[0]}"), (comparison.second, f"B: {names[1]}"),
                         (comparison.change, "Change from A to B")):
        height, width = result.rgb.shape[:2]
        scale = 1100.0 / width
        rgb = cv2.resize(result.rgb_on(background), (1100, max(1, int(round(height * scale)))),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        below = result.settings.copy()
        below.orientation = "horizontal"
        flat = falsecolor.with_settings(result, below)
        thick = int(math.ceil(falsecolor.colorbar_thickness(flat) * 2.0))
        bar = falsecolor.colorbar_image(flat, (1100, thick), dpi=200.0)[:, :, :3]
        head = falsecolor.text_image(name, (1100, 64), result.settings, dpi=200.0)
        parts.append(np.vstack([head, rgb, bar]))
    tallest = max(part.shape[0] for part in parts)
    ground = np.array(falsecolor._hex_to_rgb(background), dtype=np.uint8)
    padded = []
    for index, part in enumerate(parts):
        full = np.empty((tallest, part.shape[1] + (24 if index < 2 else 0), 3), dtype=np.uint8)
        full[:] = ground
        full[:part.shape[0], :part.shape[1]] = part
        padded.append(full)
    return np.hstack(padded)


def save_comparison(comparison: Comparison, path, names=("A", "B")) -> Path:
    from . import imio

    return imio.write_ldr(path, comparison_picture(comparison, names)[:, :, ::-1].copy())
