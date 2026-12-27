"""Calibration with a light meter.

Luminance in a map is proportional to one factor, the calibration's
``luminance`` coefficient. So one measured value is enough to find it: the
factor is the measured value divided by the value of the map at that spot.
With several readings the geometric mean of these ratios is used, which weighs
bright and dark spots equally, and the differences that remain show how well
the readings agree.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import List, Sequence

from .photobiology import Calibration


class MeterError(ValueError):
    """The readings cannot be used; the text is shown to the user."""


@dataclass(frozen=True)
class Reading:
    name: str
    shown: float       # value of the map with the present calibration
    measured: float    # value of the light meter


def factor(readings: Sequence[Reading]) -> float:
    """What the map has to be multiplied with to agree with the meter."""
    ratios = []
    for reading in readings:
        if not (math.isfinite(reading.shown) and reading.shown > 0):
            raise MeterError(f"{reading.name} has no value in the map.")
        if not (math.isfinite(reading.measured) and reading.measured > 0):
            raise MeterError(f"The measured value of {reading.name} has to be larger than zero.")
        ratios.append(reading.measured / reading.shown)
    if not ratios:
        raise MeterError("Type at least one measured value.")
    return math.exp(sum(math.log(ratio) for ratio in ratios) / len(ratios))


def differences(readings: Sequence[Reading], scale: float) -> List[float]:
    """Percent by which the calibrated map differs from each reading."""
    return [100.0 * (reading.shown * scale / reading.measured - 1.0) for reading in readings]


def calibrated(calibration: Calibration, scale: float) -> Calibration:
    """The calibration with its luminance coefficient multiplied by ``scale``."""
    return replace(calibration, luminance=float(f"{calibration.luminance * scale:.6g}"))
