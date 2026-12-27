"""Exposure metadata (EXIF) without any external program.

The old application started ExifTool once per image. Reading the same tags
with Pillow needs no extra installation and only parses the file header.
"""
from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

# EXIF tag numbers
_EXIF_IFD = 0x8769
_ORIENTATION = 0x0112
_MAKE = 0x010F
_MODEL = 0x0110
_X_RESOLUTION = 0x011A
_Y_RESOLUTION = 0x011B
_RESOLUTION_UNIT = 0x0128
_EXPOSURE_TIME = 0x829A
_F_NUMBER = 0x829D
_ISO = 0x8827
_SHUTTER_SPEED_VALUE = 0x9201
_APERTURE_VALUE = 0x9202
_COLOR_SPACE = 0xA001

_COLOR_SPACES = {1: "sRGB", 2: "Adobe RGB", 65535: "Uncalibrated"}
_RESOLUTION_UNITS = {1: "none", 2: "inches", 3: "cm"}


@dataclass
class ExposureInfo:
    """What the application needs to know about one photograph."""

    path: Path
    width: int = 0
    height: int = 0
    exposure_time: Optional[float] = None  # seconds
    f_number: Optional[float] = None
    iso: Optional[float] = None
    orientation: int = 1
    color_space: str = ""
    make: str = ""
    model: str = ""
    x_resolution: Optional[float] = None
    y_resolution: Optional[float] = None
    resolution_unit: str = ""
    error: str = ""

    @property
    def usable(self) -> bool:
        """True when the image can take part in an HDR merge."""
        return not self.error and self.exposure_time is not None and self.exposure_time > 0

    @property
    def exposure_value(self) -> Optional[float]:
        """EV = log2(N^2 / t), as shown in the old table."""
        if self.usable and self.f_number:
            return math.log2(self.f_number ** 2 / self.exposure_time)
        return None


def _to_float(value) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        if not value:
            return None
        value = value[0]
    try:
        number = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("latin-1", "replace")
    return str(value).strip("\x00 ").strip()


def _sub_ifd(exif) -> dict:
    try:
        return dict(exif.get_ifd(_EXIF_IFD))
    except Exception:  # very old Pillow versions return the dictionary directly
        value = exif.get(_EXIF_IFD)
        return dict(value) if isinstance(value, dict) else {}


def read_exposure_info(path) -> ExposureInfo:
    """Read size and exposure data of one image. Never raises."""
    path = Path(path)
    info = ExposureInfo(path=path)
    try:
        with Image.open(str(path)) as image:
            width, height = image.size
            exif = image.getexif()
            base = dict(exif)
            sub = _sub_ifd(exif)
    except Exception as exc:
        info.error = f"not a readable image ({exc.__class__.__name__})"
        return info

    orientation = base.get(_ORIENTATION, 1)
    info.orientation = orientation if isinstance(orientation, int) and 1 <= orientation <= 8 else 1
    if info.orientation >= 5:
        width, height = height, width
    info.width, info.height = int(width), int(height)

    info.exposure_time = _to_float(sub.get(_EXPOSURE_TIME))
    if not info.exposure_time:
        apex = _to_float(sub.get(_SHUTTER_SPEED_VALUE))
        info.exposure_time = 2.0 ** (-apex) if apex is not None else None
    info.f_number = _to_float(sub.get(_F_NUMBER))
    if not info.f_number:
        apex = _to_float(sub.get(_APERTURE_VALUE))
        info.f_number = math.sqrt(2.0) ** apex if apex is not None else None
    info.iso = _to_float(sub.get(_ISO))

    color_space = sub.get(_COLOR_SPACE)
    info.color_space = _COLOR_SPACES.get(color_space, "" if color_space is None else str(color_space))
    info.make = _text(base.get(_MAKE))
    info.model = _text(base.get(_MODEL))
    info.x_resolution = _to_float(base.get(_X_RESOLUTION))
    info.y_resolution = _to_float(base.get(_Y_RESOLUTION))
    info.resolution_unit = _RESOLUTION_UNITS.get(base.get(_RESOLUTION_UNIT), "")
    return info


def read_orientation(path) -> int:
    try:
        with Image.open(str(path)) as image:
            orientation = image.getexif().get(_ORIENTATION, 1)
    except Exception:
        return 1
    return orientation if isinstance(orientation, int) and 1 <= orientation <= 8 else 1


def read_many(paths: Sequence, progress=None) -> List[ExposureInfo]:
    """Read the exposure data of many images in parallel, keeping the order."""
    paths = list(paths)
    results: List[Optional[ExposureInfo]] = [None] * len(paths)
    if not paths:
        return []
    with ThreadPoolExecutor(max_workers=min(8, len(paths))) as pool:
        for index, info in enumerate(pool.map(read_exposure_info, paths)):
            results[index] = info
            if progress is not None:
                progress(index + 1, len(paths), Path(paths[index]).name)
    return results  # type: ignore[return-value]


def equivalent_exposure_times(infos: Sequence[ExposureInfo]) -> np.ndarray:
    """Exposure times for the HDR merge, corrected for aperture and ISO.

    With a fixed aperture and ISO this is simply the shutter time. When the
    bracket was made by changing the aperture or the ISO instead, every time
    is converted to the median aperture and median ISO of the set::

        t_equivalent = t * (N_ref / N)^2 * (ISO / ISO_ref)

    (The old code only handled aperture brackets, and only when every shutter
    time was identical.)
    """
    times = np.array([info.exposure_time for info in infos], dtype=np.float64)
    apertures = [info.f_number for info in infos]
    isos = [info.iso for info in infos]
    if all(a and a > 0 for a in apertures) and len(set(apertures)) > 1:
        apertures_array = np.array(apertures, dtype=np.float64)
        reference = float(np.sort(apertures_array)[len(apertures_array) // 2])
        times = times * (reference / apertures_array) ** 2
    if all(i and i > 0 for i in isos) and len(set(isos)) > 1:
        iso_array = np.array(isos, dtype=np.float64)
        reference = float(np.sort(iso_array)[len(iso_array) // 2])
        times = times * (iso_array / reference)
    return times.astype(np.float32)


def build_exif_bytes(info: Optional[ExposureInfo]) -> Optional[bytes]:
    """EXIF block for a processed copy of ``info``'s image.

    Only the exposure data is carried over. The orientation is reset because
    processed images are stored upright, and the embedded thumbnail of the
    original is deliberately not copied.
    """
    if info is None or info.error:
        return None
    exif = Image.Exif()
    exif[_ORIENTATION] = 1
    if info.make:
        exif[_MAKE] = info.make
    if info.model:
        exif[_MODEL] = info.model
    if info.x_resolution and info.y_resolution:
        exif[_X_RESOLUTION] = float(info.x_resolution)
        exif[_Y_RESOLUTION] = float(info.y_resolution)
        unit = {v: k for k, v in _RESOLUTION_UNITS.items()}.get(info.resolution_unit)
        if unit:
            exif[_RESOLUTION_UNIT] = unit
    sub = {}
    if info.exposure_time:
        sub[_EXPOSURE_TIME] = float(info.exposure_time)
    if info.f_number:
        sub[_F_NUMBER] = float(info.f_number)
    if info.iso:
        sub[_ISO] = int(round(info.iso))
    color_space = {v: k for k, v in _COLOR_SPACES.items()}.get(info.color_space)
    if color_space:
        sub[_COLOR_SPACE] = color_space
    if sub:
        exif[_EXIF_IFD] = sub
    try:
        return exif.tobytes()
    except Exception:  # never let metadata stop the image from being saved
        log.exception("Could not build EXIF data for %s", info.path)
        return None


def format_exposure_time(seconds: Optional[float]) -> str:
    """'1/125' style text for the table."""
    if not seconds or seconds <= 0:
        return ""
    if seconds >= 1:
        return f"{seconds:g}"
    denominator = 1.0 / seconds
    if abs(denominator - round(denominator)) < 0.02 * denominator:
        return f"1/{int(round(denominator))}"
    return f"{seconds:.6g}"
