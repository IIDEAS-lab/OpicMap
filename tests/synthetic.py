"""Small synthetic test images for the tests and the self-test.

A smooth scene spanning about three decades of radiance is "photographed"
with several exposure times by a camera with a gamma 2.2 response. The files
carry real EXIF exposure data, exactly like photographs from a camera.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

import locate  # noqa: F401  (makes the program importable)
from opicmap.core import exif, imio

EXPOSURES = [1 / 800, 1 / 200, 1 / 50, 1 / 13, 0.3, 1.2]


def scene(height: int = 96, width: int = 128) -> np.ndarray:
    """Scene radiance as ``float64`` RGB (H x W x 3)."""
    y, x = np.mgrid[0:height, 0:width]
    base = 0.02 * 10.0 ** (3.0 * x / (width - 1))
    tint = np.stack([1.0 + 0.3 * y / height, np.ones((height, width)), 1.3 - 0.3 * y / height], axis=2)
    return (base[..., None] * tint).astype(np.float64)


def write_bracket(folder, radiance: Optional[np.ndarray] = None, exposures: Sequence[float] = EXPOSURES,
                  extension: str = ".jpg") -> List[Path]:
    """Write one bracketed series into ``folder`` and return the files."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    radiance = scene() if radiance is None else radiance
    files = []
    for number, seconds in enumerate(exposures, start=1):
        pixels = np.clip(radiance * seconds, 0.0, 1.0) ** (1 / 2.2)
        bgr = (pixels[..., ::-1] * 255.0 + 0.5).astype(np.uint8)
        info = exif.ExposureInfo(path=folder / f"Image_{number}{extension}", exposure_time=float(seconds),
                                 f_number=2.8, iso=100, color_space="sRGB")
        files.append(imio.write_ldr(info.path, bgr, exif.build_exif_bytes(info), quality=98))
    return files
