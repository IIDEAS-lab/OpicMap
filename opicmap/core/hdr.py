"""HDR merging (Debevec) and tone mapping."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import alignment, imio, masking, paths, resize

log = logging.getLogger(__name__)

RESPONSE_FILE_NAME = "CRF.txt"
HDR_FILE_NAME = paths.MERGED_HDR_NAME
SMALLEST_KEPT = 1000       # pixels of masked photographs; the response curve needs about 70 good samples


class HdrError(Exception):
    """The HDR image could not be created."""


# --------------------------------------------------------------------------
# camera response curve
# --------------------------------------------------------------------------
def load_response(path) -> Optional[np.ndarray]:
    """Load a camera response curve saved by this or the old application."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        values = np.loadtxt(str(path), dtype=np.float32)
        return np.ascontiguousarray(values.reshape((256, 1, 3)))
    except (OSError, ValueError) as exc:
        raise HdrError(f"The camera response file is damaged: {path} ({exc})") from exc


def save_response(path, response: np.ndarray) -> None:
    """Save in the same text layout as the old application (still readable by it)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("# Array shape: {0}\n".format(response.shape))
        for data_slice in response:
            np.savetxt(handle, data_slice, fmt="%10.7f")
            handle.write("# New slice\n")


# --------------------------------------------------------------------------
# merging
# --------------------------------------------------------------------------
def merge_hdr(
    images: Sequence[np.ndarray],
    exposure_times: Sequence[float],
    response: Optional[np.ndarray] = None,
    align: bool = True,
    kept: Optional[Sequence[Optional[np.ndarray]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Merge 8-bit BGR exposures into one HDR image.

    Returns ``(hdr, response)``. When ``response`` is ``None`` the camera
    response curve is estimated from these images (Debevec) and returned so
    the caller can store it for the other sets of the same camera.

    ``kept`` gives for each image where it holds data (see
    :func:`opicmap.core.imio.read_photograph`), or None for all of it. What is
    transparent in one of the images is masked in the HDR image, and has no
    influence on the alignment or on the camera response curve.
    """
    images = list(images)
    times = np.asarray(exposure_times, dtype=np.float32).reshape(-1)
    if len(images) < 2:
        raise HdrError("At least two exposures are needed to make an HDR image.")
    if len(images) != times.size:
        raise HdrError("The number of images and exposure times is different.")
    if not np.all(np.isfinite(times)) or np.any(times <= 0):
        raise HdrError("Every image needs a positive exposure time.")
    if np.unique(times).size < 2:
        raise HdrError("All images have the same exposure; a bracket with different exposures is needed.")
    shape = images[0].shape
    for index, image in enumerate(images):
        if image.shape != shape:
            raise HdrError(
                "The images do not have the same size: image 1 is {0}x{1}, image {2} is {3}x{4}.".format(
                    shape[1], shape[0], index + 1, image.shape[1], image.shape[0]
                )
            )
    valid = None
    if kept is not None and any(mask is not None for mask in kept):
        masks = [np.ones(shape[:2], dtype=bool) if mask is None else mask for mask in kept]
        if len(masks) != len(images):
            raise HdrError("The number of images and masks is different.")
        if np.count_nonzero(np.logical_and.reduce(masks)) < SMALLEST_KEPT:
            raise HdrError("These photographs are masked (transparent) almost everywhere, so there is nothing to merge.")
        if align:
            images, masks = alignment.align(images, times, masks)
        valid = np.logical_and.reduce(masks)
    elif align:
        images, _none = alignment.align(images, times)
    if response is None:
        samples = images if valid is None else [_only_kept(image, valid) for image in images]
        response = cv2.createCalibrateDebevec().process(samples, times)
    hdr = np.ascontiguousarray(cv2.createMergeDebevec().process(images, times, response), dtype=np.float32)
    if valid is not None:
        hdr[~valid] = masking.MASK_SENTINEL
    return hdr, np.asarray(response, dtype=np.float32)


def _only_kept(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """The kept pixels, in their order, as a picture of their own (samples are chosen from it)."""
    pixels = image[valid]
    columns = max(1, int(np.sqrt(len(pixels))))
    rows = len(pixels) // columns
    return np.ascontiguousarray(pixels[: rows * columns].reshape(rows, columns, 3))


# --------------------------------------------------------------------------
# tone mapping
# --------------------------------------------------------------------------
@dataclass
class TonemapSettings:
    """Tone-mapping operator and its parameters (same defaults as the old dialog)."""

    algorithm: str = "Reinhard"
    params: Dict[str, Dict[str, float]] = field(
        default_factory=lambda: {
            "Reinhard": {"gamma": 1.0, "intensity": 1.0, "light_adapt": 0.0, "color_adapt": 0.0},
            "Drago": {"gamma": 1.0, "saturation": 1.0, "bias": 0.85},
            "Mantiuk": {"gamma": 1.0, "scale": 0.7, "saturation": 1.0},
        }
    )

    def current(self) -> Dict[str, float]:
        return self.params[self.algorithm]

    def to_dict(self) -> dict:
        return {"algorithm": self.algorithm, "params": self.params}

    @classmethod
    def from_dict(cls, data: dict) -> "TonemapSettings":
        settings = cls()
        if data.get("algorithm") in settings.params:
            settings.algorithm = data["algorithm"]
        for name, values in (data.get("params") or {}).items():
            if name in settings.params and isinstance(values, dict):
                for key, value in values.items():
                    if key in settings.params[name]:
                        try:
                            settings.params[name][key] = float(value)
                        except (TypeError, ValueError):
                            pass
        return settings


TONEMAP_ALGORITHMS: List[str] = ["Reinhard", "Drago", "Mantiuk"]


def _create_tonemapper(settings: TonemapSettings):
    p = settings.current()
    if settings.algorithm == "Reinhard":
        return cv2.createTonemapReinhard(p["gamma"], p["intensity"], p["light_adapt"], p["color_adapt"])
    if settings.algorithm == "Drago":
        return cv2.createTonemapDrago(p["gamma"], p["saturation"], p["bias"])
    if settings.algorithm == "Mantiuk":
        return cv2.createTonemapMantiuk(p["gamma"], p["scale"], p["saturation"])
    raise HdrError(f"Unknown tone-mapping algorithm: {settings.algorithm}")


def tonemap(hdr: np.ndarray, settings: Optional[TonemapSettings] = None) -> np.ndarray:
    """Tone-map a BGR ``float32`` HDR image to BGR ``uint8``.

    Masked pixels (see :mod:`opicmap.core.masking`) do not take part in the
    operator's statistics and come out white.
    """
    settings = settings or TonemapSettings()
    valid = masking.hdr_valid_mask(hdr)
    work = np.nan_to_num(hdr.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(work, 0.0, out=work)
    all_valid = bool(valid.all())
    if not all_valid:
        if not valid.any():
            return np.full(hdr.shape, 255, dtype=np.uint8)
        work[~valid] = np.median(work[valid], axis=0)
    mapped = _create_tonemapper(settings).process(work)
    mapped = np.nan_to_num(mapped, nan=0.0, posinf=1.0, neginf=0.0)
    result = np.clip(mapped * 255.0, 0, 255).astype(np.uint8)
    if not all_valid:
        result[~valid] = 255
    return result


def quick_preview(hdr: np.ndarray, max_side: int = 1600, transparent: bool = False) -> np.ndarray:
    """Fast display version of an HDR image (BGR ``uint8``): scaled to the
    99.5th percentile and gamma 2.2. Only for looking at the image. Masked
    pixels are white, or transparent (BGRA) when ``transparent`` is set."""
    height, width = hdr.shape[:2]
    scale = max_side / float(max(height, width))
    work = hdr
    if scale < 1.0:
        size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        work = resize.resize_hdr(hdr, size)
    valid = masking.hdr_valid_mask(work)
    work = np.nan_to_num(work, nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(work, 0.0, out=work)
    if valid.any():
        white = float(np.percentile(work[valid], 99.5))
    else:
        white = 1.0
    white = white if white > 0 else 1.0
    display = np.clip(work / white, 0.0, 1.0) ** (1.0 / 2.2)
    result = (display * 255.0 + 0.5).astype(np.uint8)
    result[~valid] = 255
    return imio.with_transparency(result, valid) if transparent else result
