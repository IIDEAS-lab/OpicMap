"""Small settings that belong to the application as a whole (one JSON file)."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from . import paths

log = logging.getLogger(__name__)

DEFAULTS = {
    "align": True,          # align photographs before merging
    "last_folder": "",
    "last_mask": "",
    "tonemap": {},
    "window_size": [1280, 800],
    "ribbon": "expanded",    # expanded (large icons), compact (small icons) or tabs (icons hidden)
    "list_visible": None,    # None: automatic (hidden while a map is on screen); True / False: as chosen
    "side_visible": True,    # the panel with the statistics and the distribution
    "side_width": 340,       # width of that panel, the same in every tab
    "tips": True,            # the line that says what to do next
    "theme": "light",        # light or dark window
    "report": {},            # maps and paper size of the last report
}


def settings_file() -> Path:
    return paths.settings_dir() / "app.json"


def calibration_file() -> Path:
    return paths.settings_dir() / "calibration.json"


def load() -> dict:
    data = dict(DEFAULTS)
    path = settings_file()
    if path.is_file():
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(stored, dict):
                data.update(stored)
        except (OSError, ValueError):
            log.exception("Could not read %s; using the default settings", path)
    return data


def save(data: dict) -> None:
    try:
        settings_file().write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        log.exception("Could not save the application settings")
