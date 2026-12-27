"""Reading and writing images.

Conventions used by the whole core:

* Arrays are in OpenCV channel order (blue, green, red).
* LDR images are ``uint8``; HDR images are ``float32``.
* LDR images are always returned upright: the EXIF orientation is applied on
  reading, in every operation, so previews, masks and results always agree.
* Paths may contain spaces and non-English characters.
* Transparent pixels of a photograph hold no data. :func:`read_photograph` says
  which pixels do, so that masked parts are left out everywhere.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

JPEG_EXTENSIONS = (".jpg", ".jpeg", ".jpe")
KEPT_ALPHA = 128           # a pixel that is more than half transparent holds no data
NO_DATA_BGRA = (255, 255, 255, 0)


class ImageError(Exception):
    """An image could not be read or written."""


def _decode_from_bytes(path: str, flags: int):
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError as exc:
        raise ImageError(f"Cannot open the file: {path} ({exc})") from exc
    if data.size == 0:
        return None
    try:
        return cv2.imdecode(data, flags)
    except cv2.error:
        return None


def _read(path, flags: int) -> np.ndarray:
    """Read with OpenCV. Falls back to decoding from memory, which is the only
    way OpenCV can open paths with non-ASCII characters on Windows."""
    text = str(path)
    if not Path(text).is_file():
        raise ImageError(f"File not found: {text}")
    image = None
    if text.isascii():
        try:
            image = cv2.imread(text, flags)
        except cv2.error:
            image = None
        if image is None:
            image = _decode_from_bytes(text, flags)
    else:
        image = _decode_from_bytes(text, flags)
    if image is None:
        raise ImageError(f"Not a readable image: {text}")
    return image


def apply_orientation(image: np.ndarray, orientation: int) -> np.ndarray:
    """Return ``image`` turned upright according to the EXIF orientation (1-8)."""
    if orientation == 2:
        image = image[:, ::-1]
    elif orientation == 3:
        image = image[::-1, ::-1]
    elif orientation == 4:
        image = image[::-1]
    elif orientation == 5:
        image = np.swapaxes(image, 0, 1)
    elif orientation == 6:
        image = np.rot90(image, k=3)
    elif orientation == 7:
        image = np.swapaxes(image, 0, 1)[::-1, ::-1]
    elif orientation == 8:
        image = np.rot90(image, k=1)
    else:
        return image
    return np.ascontiguousarray(image)


def read_ldr(path, orientation: Optional[int] = None) -> np.ndarray:
    """Read an 8-bit color image, upright, as BGR ``uint8``."""
    from . import exif  # local import: exif also uses this module

    if orientation is None:
        orientation = exif.read_orientation(path)
    try:
        image = _read(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except ImageError:
        # Formats OpenCV does not decode (for example some GIF or TIFF files).
        try:
            with Image.open(str(path)) as pil:
                image = cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
        except Exception as exc:  # Pillow raises many different types
            raise ImageError(f"Not a readable image: {path}") from exc
    return apply_orientation(image, orientation)


def _has_transparency(path) -> bool:
    """From the header of the file only."""
    if Path(path).suffix.lower() in JPEG_EXTENSIONS:
        return False
    try:
        with Image.open(str(path)) as pil:
            return pil.mode in ("RGBA", "LA", "PA", "RGBa", "La") or "transparency" in pil.info
    except Exception:                            # Pillow raises many different types
        return False


def _read_with_alpha(path) -> Tuple[np.ndarray, np.ndarray]:
    """(BGR ``uint8``, alpha ``uint8``) as stored in the file."""
    raw = None
    try:
        raw = _read(path, cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)
    except ImageError:
        log.debug("OpenCV cannot read %s", path)
    if raw is not None and raw.ndim == 3 and raw.shape[2] == 4 and raw.dtype in (np.uint8, np.uint16):
        if raw.dtype == np.uint16:
            raw = (raw >> 8).astype(np.uint8)
    else:                                        # for example gray with transparency
        try:
            with Image.open(str(path)) as pil:
                raw = cv2.cvtColor(np.asarray(pil.convert("RGBA")), cv2.COLOR_RGBA2BGRA)
        except Exception as exc:
            raise ImageError(f"Not a readable image: {path}") from exc
    return np.ascontiguousarray(raw[:, :, :3]), raw[:, :, 3]


def read_photograph(path, orientation: Optional[int] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """``(image, kept)``: an upright BGR ``uint8`` photograph and where it holds data.

    ``kept`` is a boolean array, False in the transparent (masked) parts. It is
    None when the whole photograph holds data.
    """
    from . import exif

    if orientation is None:
        orientation = exif.read_orientation(path)
    if not _has_transparency(path):
        return read_ldr(path, orientation), None
    image, alpha = _read_with_alpha(path)
    kept = apply_orientation(alpha, orientation) >= KEPT_ALPHA
    return apply_orientation(image, orientation), None if kept.all() else kept


def with_transparency(image: np.ndarray, kept: Optional[np.ndarray]) -> np.ndarray:
    """``image`` (BGR) as BGRA with the pixels outside ``kept`` transparent; unchanged when all are kept."""
    if kept is None or kept.all():
        return image
    result = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    result[~kept] = NO_DATA_BGRA
    return result


def read_gray(path) -> np.ndarray:
    """Read an image as upright 8-bit grayscale (used for mask files)."""
    from . import exif

    orientation = exif.read_orientation(path)
    image = _read(path, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    return apply_orientation(image, orientation)


def read_hdr(path) -> np.ndarray:
    """Read a Radiance .hdr or OpenEXR file as BGR ``float32`` with 3 channels."""
    image = _read(path, cv2.IMREAD_UNCHANGED)
    if image.ndim == 2:
        image = cv2.merge([image, image, image])
    elif image.shape[2] == 4:
        image = image[:, :, :3]
    if image.dtype != np.float32:
        image = image.astype(np.float32)
    return np.ascontiguousarray(image)


def write_image(path, image: np.ndarray) -> Path:
    """Write with OpenCV (used for .hdr, .exr and plain .png/.jpg without EXIF)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = str(target)
    if text.isascii():
        try:
            if cv2.imwrite(text, image):
                return target
        except cv2.error as exc:
            raise ImageError(f"Cannot write {text}: {exc}") from exc
    try:
        ok, buffer = cv2.imencode(target.suffix, image)
    except cv2.error as exc:
        raise ImageError(f"Cannot write {text}: {exc}") from exc
    if not ok:
        raise ImageError(f"Cannot write {text}")
    try:
        buffer.tofile(text)
    except OSError as exc:
        raise ImageError(f"Cannot write {text}: {exc}") from exc
    return target


def write_ldr(path, image: np.ndarray, exif_bytes: Optional[bytes] = None, quality: int = 95) -> Path:
    """Write an 8-bit image as JPEG or PNG and keep its exposure data.

    ``image`` is BGR or BGRA. ``exif_bytes`` comes from
    :func:`opicmap.core.exif.build_exif_bytes`; it is what lets a masked or
    resized photograph still be merged into an HDR image later.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if image.ndim == 3 and image.shape[2] == 4:
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA))
    elif image.ndim == 3:
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        pil = Image.fromarray(image)
    options = {}
    if exif_bytes:
        options["exif"] = exif_bytes
    extension = target.suffix.lower()
    try:
        if extension in JPEG_EXTENSIONS:
            if pil.mode in ("RGBA", "LA"):
                pil = pil.convert("RGB")
            pil.save(str(target), format="JPEG", quality=quality, **options)
        elif extension == ".png":
            pil.save(str(target), format="PNG", compress_level=3, **options)
        else:
            pil.save(str(target))
    except (OSError, ValueError) as exc:
        raise ImageError(f"Cannot write {target}: {exc}") from exc
    return target


def to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """BGR/BGRA -> RGB/RGBA copy for display."""
    if image_bgr.ndim == 3 and image_bgr.shape[2] == 4:
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2RGBA)
    if image_bgr.ndim == 3:
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return image_bgr
