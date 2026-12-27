"""Per-pixel photobiological quantities of an HDR image.

The formulas and constants are the ones of the old application
(LibFunctionsPhotobiology): linear RGB -> XYZ with calibration coefficients,
back to RGB, then photopic and melanopic weights, their ratio, and a McCamy
style correlated color temperature.

The old code applied these steps one after another on full images. Because
every step except the ratio and the CCT is linear, the same result is obtained
here with one small matrix per quantity, which is much faster and needs far
less memory.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import masking

log = logging.getLogger(__name__)

# --- constants kept from the old application --------------------------------
RGB_TO_XYZ = np.array(
    [
        [0.412453, 0.357580, 0.180423],
        [0.212671, 0.715160, 0.072169],
        [0.019334, 0.119193, 0.950227],
    ],
    dtype=np.float64,
)
XYZ_TO_RGB = np.array(
    [
        [3.240479, -1.53715, -0.498535],
        [-0.969256, 1.875991, 0.041556],
        [0.055648, -0.204043, 1.057311],
    ],
    dtype=np.float64,
)
PHOTOPIC_WEIGHTS = np.array([0.212671, 0.715160, 0.072169], dtype=np.float64)  # R, G, B
MELANOPIC_WEIGHTS = np.array([0.0013, 0.3812, 0.6175], dtype=np.float64)  # R, G, B
# CCT = A n^3 + B n^2 + C n + D with n = (x - 0.3320) / (0.1858 - y).
# These four numbers are the ones the old code used for its CCT map. (The
# constant usually published with McCamy's formula is 5520.33; the 1.5 K
# difference is kept so that new maps match the old ones.)
CCT_POLYNOMIAL = (449.0, 3525.0, 6823.3, 5518.87)
CCT_EPICENTRE = (0.3320, 0.1858)
CCT_LIMITS = (1000.0, 50000.0)


@dataclass(frozen=True)
class Quantity:
    key: str            # used in code and settings file names
    legacy_name: str    # used in output file names, as in the old application
    menu_text: str
    scale: str          # default color scale: "log" or "linear"


QUANTITIES: Dict[str, Quantity] = {
    q.key: q
    for q in (
        Quantity("photopic", "Photopic", "Photopic false color map", "log"),
        Quantity("melanopic", "Melanopic", "Equivalent Melanopic false color map", "log"),
        Quantity("mp_ratio", "MPratio", "M/P Ratio false color map", "linear"),
        Quantity("cct", "CCT", "Color temperature (CCT) false color map", "linear"),
        Quantity("red", "Red channel", "Red-channel false color map", "log"),
        Quantity("green", "Green channel", "Green-channel false color map", "log"),
        Quantity("blue", "Blue channel", "Blue-channel false color map", "log"),
    )
}


# --------------------------------------------------------------------------
# calibration
# --------------------------------------------------------------------------
@dataclass
class Calibration:
    """Calibration coefficients (all 1.0 = uncalibrated)."""

    r: float = 1.0
    g: float = 1.0
    b: float = 1.0
    x: float = 1.0
    y: float = 1.0
    z: float = 1.0
    illuminance: float = 1.0
    luminance: float = 1.0

    _LEGACY_KEYS = {
        "CalibrationCoeff_R": "r",
        "CalibrationCoeff_G": "g",
        "CalibrationCoeff_B": "b",
        "CalibrationCoeff_X": "x",
        "CalibrationCoeff_Y": "y",
        "CalibrationCoeff_Z": "z",
        "CalibrationCoeff_Ill": "illuminance",
        "CalibrationCoeff_Lum": "luminance",
    }

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Calibration":
        calibration = cls()
        for item in fields(cls):
            if item.name in data:
                try:
                    value = float(data[item.name])
                except (TypeError, ValueError):
                    continue
                if np.isfinite(value):
                    setattr(calibration, item.name, value)
        return calibration

    @classmethod
    def load(cls, path) -> "Calibration":
        path = Path(path)
        if not path.is_file():
            return cls()
        try:
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            log.exception("Could not read the calibration file %s; using 1.0 for every coefficient", path)
            return cls()

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_legacy_file(cls, path) -> "Calibration":
        """Read a ``CalibrationCoeffFile.txt`` written by the old application."""
        data = {}
        for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
            if "," not in line:
                continue
            key, value = (part.strip() for part in line.split(",", 1))
            if key in cls._LEGACY_KEYS:
                data[cls._LEGACY_KEYS[key]] = value
        if not data:
            raise ValueError(f"No calibration coefficients were found in {path}")
        return cls.from_dict(data)

    def is_identity(self) -> bool:
        return all(abs(getattr(self, item.name) - 1.0) < 1e-12 for item in fields(self))

    def summary(self) -> str:
        return (
            f"R {self.r:g}, G {self.g:g}, B {self.b:g} | X {self.x:g}, Y {self.y:g}, Z {self.z:g} | "
            f"illuminance {self.illuminance:g}, luminance {self.luminance:g}"
        )


def _matrices(calibration: Calibration) -> Tuple[np.ndarray, np.ndarray]:
    """(raw RGB -> calibrated XYZ, raw RGB -> calibrated RGB), both 3x3."""
    gain = calibration.luminance * calibration.illuminance
    rgb_gain = np.diag([calibration.r * gain, calibration.g * gain, calibration.b * gain])
    xyz_gain = np.diag([calibration.x, calibration.y, calibration.z])
    to_xyz = xyz_gain @ RGB_TO_XYZ @ rgb_gain
    to_rgb = XYZ_TO_RGB @ to_xyz
    return to_xyz, to_rgb


def _bgr(matrix_for_rgb: np.ndarray) -> np.ndarray:
    """Reorder matrix columns so it can be applied to OpenCV's B, G, R order."""
    return np.ascontiguousarray(np.atleast_2d(matrix_for_rgb)[:, ::-1], dtype=np.float32)


def compute_quantity(hdr_bgr: np.ndarray, key: str, calibration: Optional[Calibration] = None) -> np.ndarray:
    """Return the requested quantity for every pixel as ``float32`` (H x W).

    Masked pixels, and pixels where the quantity is not defined, are NaN.
    """
    if key not in QUANTITIES:
        raise KeyError(f"Unknown quantity: {key}")
    calibration = calibration or Calibration()
    hdr_bgr = np.ascontiguousarray(hdr_bgr, dtype=np.float32)
    valid = masking.hdr_valid_mask(hdr_bgr)
    to_xyz, to_rgb = _matrices(calibration)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if key == "photopic":
            result = cv2.transform(hdr_bgr, _bgr(PHOTOPIC_WEIGHTS @ to_rgb))
        elif key == "melanopic":
            result = cv2.transform(hdr_bgr, _bgr(MELANOPIC_WEIGHTS @ to_rgb))
        elif key in ("red", "green", "blue"):
            row = {"red": 0, "green": 1, "blue": 2}[key]
            result = cv2.transform(hdr_bgr, _bgr(to_rgb[row]))
        elif key == "mp_ratio":
            both = cv2.transform(hdr_bgr, _bgr(np.vstack([MELANOPIC_WEIGHTS @ to_rgb, PHOTOPIC_WEIGHTS @ to_rgb])))
            melanopic, photopic = both[..., 0], both[..., 1]
            result = melanopic / photopic
            result[~(photopic > 0)] = np.nan
        else:  # cct
            xyz = cv2.transform(hdr_bgr, _bgr(to_xyz))
            total = xyz.sum(axis=2)
            x = xyz[..., 0] / total
            y = xyz[..., 1] / total
            n = (x - CCT_EPICENTRE[0]) / (CCT_EPICENTRE[1] - y)
            a, b, c, d = CCT_POLYNOMIAL
            result = ((a * n + b) * n + c) * n + d
            undefined = ~np.isfinite(result) | ~(total > 0)
            np.clip(result, CCT_LIMITS[0], CCT_LIMITS[1], out=result)
            result[undefined] = np.nan
    result = np.asarray(result, dtype=np.float32)
    result[~valid] = np.nan
    return result


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
@dataclass
class Stats:
    minimum: float = float("nan")
    p25: float = float("nan")
    mean: float = float("nan")
    median: float = float("nan")
    std: float = float("nan")
    p75: float = float("nan")
    maximum: float = float("nan")
    count: int = 0  # number of pixels with a value

    HEADERS = ("Min", "25th", "Mean", "Median", "SD", "75th", "Max")

    def as_row(self) -> List[float]:
        return [self.minimum, self.p25, self.mean, self.median, self.std, self.p75, self.maximum]


def finite_values(values: np.ndarray) -> np.ndarray:
    """All finite values of an array as a flat ``float32`` vector."""
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    return flat[np.isfinite(flat)]


def compute_stats(values: np.ndarray, already_finite: bool = False) -> Stats:
    data = values if already_finite else finite_values(values)
    if data.size == 0:
        return Stats()
    p25, median, p75 = np.percentile(data, [25.0, 50.0, 75.0])
    return Stats(
        minimum=float(data.min()),
        p25=float(p25),
        mean=float(data.mean(dtype=np.float64)),
        median=float(median),
        std=float(data.std(dtype=np.float64)),
        p75=float(p75),
        maximum=float(data.max()),
        count=int(data.size),
    )
