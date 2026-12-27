"""Shifting the exposures of a series onto each other before they are merged.

The method is that of Ward (2003), "Fast, robust image registration for
compositing high dynamic range photographs from hand-held exposures": every
exposure becomes a bitmap of "brighter than the median", which hardly depends on
the exposure, and the shift with the fewest differing pixels is searched from
coarse to fine.

OpenCV has this method too (``AlignMTB``), and the old application used it. It
fails when a large part of the frame is black, as around the circle of a fisheye
lens, or white: the median is then black or white as well, nothing is left to
compare, and it answers with its largest shift, 63 pixels. The HDR image becomes
a double image. This version

* looks only at pixels that show the scene: not masked, and not dark in all exposures,
* compares neighboring exposures, at a brightness that is well exposed in both,
* shifts only when the exposures agree better with the shift than without it.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

DARK_LEVEL = 24                             # not brighter than this in any exposure: shows no scene
NEAR_THRESHOLD = 4                          # pixels this close to the threshold are noise and do not count
QUANTILES = (0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8, 0.1, 0.9)      # brightness to compare at; the median when possible
MOST_NEAR = 0.7                             # share of the pixels that may be close to the threshold (black or white areas)
STEPS = 6                                   # halvings of the size: shifts up to 63 pixels are found
SMALLEST_SIDE = 24                          # pixels of the smallest picture that is still compared
FEWEST_PIXELS = 200                         # that must be left to compare

Shift = Tuple[int, int]                     # (to the right, down) in pixels


def align(images: Sequence[np.ndarray], times: Sequence[float], masks: Optional[Sequence[np.ndarray]] = None
          ) -> Tuple[List[np.ndarray], Optional[List[np.ndarray]]]:
    """Shift BGR ``uint8`` exposures onto the middle one. Returns ``(images, masks)``.

    ``masks`` says for each image where it holds data; each mask moves with its image.
    """
    images = list(images)
    masks = None if masks is None else list(masks)
    shifts = find_shifts(images, times, masks)
    for index, shift in enumerate(shifts):
        if any(shift):
            images[index] = move(images[index], shift)
            if masks is not None:           # what comes in at the border is no data
                masks[index] = move(masks[index].astype(np.uint8), shift).astype(bool)
    return images, masks


def find_shifts(images: Sequence[np.ndarray], times: Sequence[float],
                masks: Optional[Sequence[np.ndarray]] = None) -> List[Shift]:
    """The shift that puts each exposure onto the middle one; (0, 0) when nothing can be compared."""
    shifts: List[Shift] = [(0, 0)] * len(images)
    grays = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images]
    telling = np.maximum.reduce(grays) > DARK_LEVEL
    if masks is not None:
        telling &= np.logical_and.reduce(masks)
    if np.count_nonzero(telling) < FEWEST_PIXELS:
        return shifts
    counts = [np.bincount(gray[telling], minlength=256) for gray in grays]
    levels = [np.cumsum(count) / count.sum() for count in counts]
    order = [int(index) for index in np.argsort(np.asarray(times, dtype=float), kind="stable")]
    middle = len(order) // 2
    for walk in (order[middle:], order[middle::-1]):       # from the middle exposure outwards, both ways
        for neighbor, index in zip(walk, walk[1:]):
            step = _find_shift(grays[neighbor], grays[index], levels[neighbor], levels[index], telling)
            if step is None:
                continue
            total = (shifts[neighbor][0] + step[0], shifts[neighbor][1] + step[1])
            # then directly against the middle exposure, so that small errors do not add up
            exact = _find_shift(grays[order[middle]], grays[index], levels[order[middle]], levels[index],
                                telling, start=total, steps=1)
            shifts[index] = total if exact is None else exact
    return shifts


def move(image: np.ndarray, shift: Shift) -> np.ndarray:
    """The image moved by whole pixels; what comes in at the border is zero."""
    result = np.zeros_like(image)
    to, source = _overlap(image.shape, shift)
    result[to] = image[source]
    return result


def _overlap(shape, shift: Shift):
    """Slices of the target and of the source that cover each other after the shift."""
    (right, down), (height, width) = shift, shape[:2]
    return ((slice(max(0, down), height + min(0, down)), slice(max(0, right), width + min(0, right))),
            (slice(max(0, -down), height + min(0, -down)), slice(max(0, -right), width + min(0, -right))))


def _thresholds(first: np.ndarray, second: np.ndarray) -> Optional[Tuple[int, int]]:
    """The levels that the same share of both exposures lies below.

    Close to a good threshold there are few pixels. Many of them mean that it lies
    in a part of the scene that is black or white (overexposed) in that exposure.
    None when there is no usable threshold.
    """
    def near(levels: np.ndarray, level: int) -> float:
        below = level - NEAR_THRESHOLD - 1
        return float(levels[min(255, level + NEAR_THRESHOLD)] - (levels[below] if below >= 0 else 0.0))

    best, chosen = MOST_NEAR, None
    for quantile in QUANTILES:
        pair = int(np.searchsorted(first, quantile)), int(np.searchsorted(second, quantile))
        score = max(near(first, pair[0]), near(second, pair[1])) + 0.2 * abs(quantile - 0.5)
        if score < best:
            best, chosen = score, pair
    return chosen


def _bitmaps(gray: np.ndarray, threshold: int, telling: np.ndarray, steps: int):
    """(brighter than the threshold, pixels that count) for each size, the full size first."""
    gray = np.where(telling, gray, np.uint8(threshold))    # what says nothing is as bright as the threshold: ignored
    result = []
    for step in range(steps):
        if step:
            gray = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA)
        result.append((cv2.compare(gray, threshold, cv2.CMP_GT),
                       cv2.compare(cv2.absdiff(gray, np.full_like(gray, threshold)), NEAR_THRESHOLD, cv2.CMP_GT)))
    return result


def _disagreement(base, other, shift: Shift, fewest: float) -> float:
    """Share of the compared pixels that are brighter in one bitmap and darker in the other (1: nothing to compare)."""
    to, source = _overlap(base[0].shape, shift)
    if min(part.stop - part.start for part in to) <= 0:
        return 1.0
    compared = cv2.bitwise_and(base[1][to], other[1][source])
    count = cv2.countNonZero(compared)
    if count < max(1.0, fewest):
        return 1.0
    return cv2.countNonZero(cv2.bitwise_and(cv2.bitwise_xor(base[0][to], other[0][source]), compared)) / count


def _find_shift(base: np.ndarray, gray: np.ndarray, base_levels: np.ndarray, gray_levels: np.ndarray,
                telling: np.ndarray, start: Shift = (0, 0), steps: int = STEPS) -> Optional[Shift]:
    """The shift of ``gray``, near ``start``, with which it agrees best with ``base``; None: nothing to compare."""
    thresholds = _thresholds(base_levels, gray_levels)
    if thresholds is None:
        return None
    steps = max(1, min(steps, int(np.log2(max(1.0, min(gray.shape) / SMALLEST_SIDE))) + 1))
    base_maps = _bitmaps(base, thresholds[0], telling, steps)
    gray_maps = _bitmaps(gray, thresholds[1], telling, steps)
    shift = start if steps == 1 else (0, 0)
    for step in range(steps - 1, -1, -1):
        if step < steps - 1:
            shift = (shift[0] * 2, shift[1] * 2)
        fewest = FEWEST_PIXELS / 4.0 ** step
        best, best_shift = _disagreement(base_maps[step], gray_maps[step], shift, fewest), shift
        for down in (-1, 0, 1):
            for right in (-1, 0, 1):
                near = (shift[0] + right, shift[1] + down)
                value = _disagreement(base_maps[step], gray_maps[step], near, fewest)
                if value < best:            # when equal, the smaller change stays
                    best, best_shift = value, near
        shift = best_shift
    unmoved = _disagreement(base_maps[0], gray_maps[0], start, FEWEST_PIXELS)
    return shift if best < unmoved else start
