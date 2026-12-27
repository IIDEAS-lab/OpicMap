"""Locations, file types and small path helpers.

Nothing in the application changes the working directory. Every function
receives and returns absolute paths.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Iterable, List

LDR_EXTENSIONS = (".jpg", ".jpeg", ".jpe", ".png", ".tif", ".tiff", ".bmp", ".gif")
HDR_EXTENSIONS = (".hdr", ".exr")
MERGED_HDR_ENDING = "_HDRI.hdr"          # Make HDR writes <folder>_HDRI.hdr
OLD_MERGED_HDR_NAME = "hdrDebevec.hdr"   # the name of every HDR image until 26 December 2026; they still open
HDR_FOLDER_NAME = "HDRIs"                # in a main folder: HDRIs/<series>/<series>_HDRI.hdr

_NUMBER = re.compile(r"(\d+)")
_SETTINGS_DIRS = {}  # value of OPICMAP_SETTINGS_DIR -> folder that was found writable


def is_exe() -> bool:
    """True in OpicMap.exe, False when Python runs the source code."""
    return bool(getattr(sys, "frozen", False))


def app_root() -> Path:
    """Folder that contains ``run_app.py``, or OpicMap.exe."""
    if is_exe():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def settings_dir() -> Path:
    """Folder for calibration, tone-mapping and plot settings.

    Order of preference: the ``OPICMAP_SETTINGS_DIR`` environment variable, the
    ``settings`` folder next to the application, then a folder of the user
    (used when the application folder is read-only). OpicMap.exe can be
    anywhere, for example among the downloads. It only uses a ``settings`` folder
    that is there already, and else the user's folder for application data.
    """
    override = os.environ.get("OPICMAP_SETTINGS_DIR") or ""
    known = _SETTINGS_DIRS.get(override)
    if known is not None and known.is_dir():
        return known  # checked once per run; no test file is written again
    candidates = []
    if override:
        candidates.append(Path(override))
    beside = app_root() / "settings"
    if not is_exe() or beside.is_dir():
        candidates.append(beside)
    if os.environ.get("LOCALAPPDATA") and is_exe():
        candidates.append(Path(os.environ["LOCALAPPDATA"]) / "OpicMap")
    candidates.append(Path.home() / ".opicmap")
    for folder in candidates:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            probe = folder / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
        except OSError:
            continue
        _SETTINGS_DIRS[override] = folder
        return folder
    raise RuntimeError("No writable folder is available for the settings.")


def log_file() -> Path:
    return settings_dir() / "opicmap.log"


def natural_key(name) -> list:
    """Sort key that orders ``Image_2`` before ``Image_10``."""
    text = name.name if isinstance(name, Path) else str(name)
    return [int(part) if part.isdigit() else part.lower() for part in _NUMBER.split(text)]


def natural_sorted(items: Iterable) -> List:
    return sorted(items, key=natural_key)


def is_ldr(path) -> bool:
    return Path(path).suffix.lower() in LDR_EXTENSIONS


def is_hdr(path) -> bool:
    return Path(path).suffix.lower() in HDR_EXTENSIONS


def list_files(folder, extensions) -> List[Path]:
    """Files of ``folder`` with one of ``extensions`` (any letter case), sorted naturally."""
    folder = Path(folder)
    try:
        files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in extensions]
    except OSError:
        return []
    return natural_sorted(files)


def list_subfolders(folder) -> List[Path]:
    folder = Path(folder)
    try:
        dirs = [p for p in folder.iterdir() if p.is_dir() and not p.name.startswith((".", "__"))]
    except OSError:
        return []
    return natural_sorted(dirs)


def merged_hdr_file(folder) -> Path:
    """The file Make HDR writes in ``folder``. It is named after the folder, which is the name of the scene."""
    folder = Path(folder)
    return folder / ((folder.name or "scene") + MERGED_HDR_ENDING)


def ensure_dir(path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
