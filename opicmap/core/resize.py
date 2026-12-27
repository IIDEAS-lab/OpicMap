"""Resizing of LDR and HDR images."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from . import imio, masking


class ResizeError(Exception):
    """The requested size is not valid."""


@dataclass
class ResizeOptions:
    """Either ``percent``, or ``width`` and/or ``height`` in pixels.

    As in the old dialog: the percentage wins when it is given; a single
    width or height keeps the proportions; width and height together are
    used exactly as typed.
    """

    percent: Optional[float] = None
    width: Optional[float] = None
    height: Optional[float] = None
    extension: str = ".jpg"  # for LDR results; HDR results are always .hdr

    def validate(self) -> None:
        if not any(value for value in (self.percent, self.width, self.height)):
            raise ResizeError("Enter a scale percentage, a width or a height.")
        for label, value in (("percentage", self.percent), ("width", self.width), ("height", self.height)):
            if value is not None and value <= 0:
                raise ResizeError(f"The {label} must be greater than zero.")


def parse_number(text) -> Optional[float]:
    """'12.5' or '12,5' -> 12.5; empty text -> None. Raises ResizeError otherwise."""
    if text is None:
        return None
    text = str(text).strip().replace(",", ".").rstrip("%").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError as exc:
        raise ResizeError(f"'{text}' is not a number.") from exc


def target_size(width: int, height: int, options: ResizeOptions) -> Tuple[int, int]:
    """New (width, height) in pixels for an image of ``width`` x ``height``."""
    options.validate()
    if options.percent:
        factor = options.percent / 100.0
        new_width, new_height = width * factor, height * factor
    elif options.width and options.height:
        new_width, new_height = options.width, options.height
    elif options.width:
        new_width, new_height = options.width, height * options.width / width
    else:
        new_width, new_height = width * options.height / height, options.height
    return max(1, int(round(new_width))), max(1, int(round(new_height)))


def _interpolation(old_size: Tuple[int, int], new_size: Tuple[int, int], hdr: bool) -> int:
    shrinking = new_size[0] * new_size[1] < old_size[0] * old_size[1]
    if shrinking:
        return cv2.INTER_AREA
    return cv2.INTER_LINEAR if hdr else cv2.INTER_CUBIC


def _resize_kept(image: np.ndarray, kept: np.ndarray, size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Resize where some pixels hold no data: ``(float32 image, kept)`` in the new size.

    Pixels without data get zero weight, so the pixels along the edge of a mask
    are averaged from real data only.
    """
    interpolation = _interpolation((image.shape[1], image.shape[0]), size, hdr=True)
    clean = np.where(kept[..., None], image, 0).astype(np.float32)
    summed = cv2.resize(clean, size, interpolation=interpolation)
    weight = cv2.resize(kept.astype(np.float32), size, interpolation=interpolation)
    return (summed / np.maximum(weight, 1e-6)[..., None]).astype(np.float32), weight >= 0.5


def resize_ldr(image: np.ndarray, size: Tuple[int, int], kept: Optional[np.ndarray] = None) -> np.ndarray:
    """Resize an 8-bit BGR image. With transparent parts (``kept``) the result is BGRA."""
    if kept is None or kept.all():
        old_size = (image.shape[1], image.shape[0])
        return cv2.resize(image, size, interpolation=_interpolation(old_size, size, hdr=False))
    result, new_kept = _resize_kept(image, kept, size)
    return imio.with_transparency(np.clip(result + 0.5, 0, 255).astype(np.uint8), new_kept)


def resize_hdr(hdr: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Resize an HDR image without letting masked pixels leak into real ones.

    Plain resizing would average the huge "masked" value with real pixels
    along the mask edge and create false, very bright values. Here masked
    pixels get zero weight, so edge pixels are averaged from real data only.
    """
    valid = masking.hdr_valid_mask(hdr)
    if valid.all():
        return cv2.resize(hdr, size, interpolation=_interpolation((hdr.shape[1], hdr.shape[0]), size, hdr=True))
    result, new_valid = _resize_kept(hdr, valid, size)
    result[~new_valid] = masking.MASK_SENTINEL
    return result
