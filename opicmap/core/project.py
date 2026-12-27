"""Projects: everything that is open, in one small file.

A project file (``.opicmap``) is readable JSON. It holds paths, ticks, open
maps, measured areas, calibration and plot settings, but no images. Each path
is stored twice: relative to the project file, so a folder can be moved or
opened on another computer, and in full, for files that stay where they are.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from . import eye, photobiology, plotsettings, workspace
from .photobiology import Calibration
from .plotsettings import MAP_FIELDS, SHARED_FIELDS, PlotSettings
from .shapes import Shape
from .workspace import Workspace

EXTENSION = ".opicmap"
FORMAT = "opicmap-project"
VERSION = 1


class ProjectError(Exception):
    """The project cannot be opened; the text is shown to the user."""


@dataclass
class Project:
    ws: Workspace
    selected: int = 0
    maps: List[str] = field(default_factory=list)                    # quantities whose tabs are open
    shown: str = ""                                                  # the tab in front: "photo", "hdr" or a quantity
    areas: Dict[str, List[Shape]] = field(default_factory=dict)      # HDR file -> measured areas
    eyes: Dict[str, eye.EyeSettings] = field(default_factory=dict)   # HDR file -> fisheye circle
    last_mask: str = ""
    calibration: Calibration = field(default_factory=Calibration)
    plots: Dict[str, PlotSettings] = field(default_factory=dict)
    missing: List[Path] = field(default_factory=list)                # files that were not found again


def _stored(path, home: Path) -> dict:
    path = Path(path)
    data = {"path": str(path)}
    try:
        data["relative"] = Path(os.path.relpath(str(path), str(home))).as_posix()
    except ValueError:              # another drive
        pass
    return data


def _found(data, home: Path) -> Path:
    """The stored file: next to the project if it is there, else at its full path."""
    if isinstance(data, str):
        return Path(data)
    full = Path(str(data.get("path", "")))
    if data.get("relative"):
        near = Path(os.path.normpath(str(home / str(data["relative"]))))
        if near.exists():
            return near
    return full


def save(project: Project, path) -> Path:
    path = Path(path)
    if path.suffix.lower() != EXTENSION:
        path = path.with_name(path.name + EXTENSION)
    home = path.resolve().parent
    some = next(iter(project.plots.values()), PlotSettings()).to_dict()
    data = {
        "format": FORMAT, "version": VERSION, "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
        "kind": project.ws.kind, "root": _stored(project.ws.root, home),
        "items": [dict(_stored(item.path, home), ticked=bool(item.checked)) for item in project.ws.items],
        "selected": int(project.selected), "maps": list(project.maps), "shown": project.shown,
        "areas": [dict(_stored(file, home), shapes=[shape.to_dict() for shape in shapes])
                  for file, shapes in project.areas.items() if shapes],
        "light_at_the_eye": [dict(_stored(file, home), settings=settings.to_dict())
                             for file, settings in project.eyes.items()],
        "mask": _stored(project.last_mask, home) if project.last_mask else None,
        "calibration": project.calibration.to_dict(),
        "plot_style": {name: some[name] for name in SHARED_FIELDS},
        "plots": {key: {name: settings.to_dict()[name] for name in MAP_FIELDS} for key, settings in project.plots.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def load(path, progress=None) -> Project:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ProjectError(f"The project could not be read: {exc}") from exc
    except ValueError as exc:
        raise ProjectError(f"{path.name} is not an OpicMap project.") from exc
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ProjectError(f"{path.name} is not an OpicMap project.")
    if int(data.get("version", 1)) > VERSION:
        raise ProjectError(f"{path.name} was saved by a newer version of OpicMap.")
    home = path.resolve().parent
    try:
        return _build(data, home, progress)
    except (KeyError, TypeError, ValueError) as exc:
        raise ProjectError(f"{path.name} is damaged and could not be opened.") from exc


def _build(data: dict, home: Path, progress) -> Project:
    kind = data["kind"]
    files, ticked, missing = [], {}, []
    for entry in data["items"]:
        file = _found(entry, home)
        if file.exists():
            files.append(file)
            ticked[str(file.resolve())] = bool(entry.get("ticked", True))
        else:
            missing.append(file)
    if not files:
        raise ProjectError("None of the images of this project were found. Were they moved or deleted?")
    if kind == workspace.LDR:
        ws = workspace.open_ldr_files(files, progress)
    elif kind == workspace.HDR:
        ws = workspace.open_hdr_files(files)
    elif kind == workspace.FOLDERS:
        ws = workspace.open_series(files, _found(data["root"], home))
    else:
        raise ValueError(kind)
    for item in ws.items:
        item.checked = ticked.get(str(item.path), item.checked)
    settings = {}
    style = dict(data.get("plot_style") or {})
    for key in photobiology.QUANTITIES:
        own = dict((data.get("plots") or {}).get(key) or {})
        settings[key] = PlotSettings.from_dict({**own, **style}, base=plotsettings.default_settings(key))
    mask = data.get("mask")
    return Project(
        ws=ws, selected=min(max(0, int(data.get("selected", 0))), len(ws.items) - 1),
        maps=[key for key in data.get("maps", []) if key in photobiology.QUANTITIES], shown=str(data.get("shown", "")),
        areas={str(_found(entry, home)): [Shape.from_dict(shape) for shape in entry["shapes"]]
               for entry in data.get("areas", [])},
        eyes={str(_found(entry, home)): eye.EyeSettings.from_dict(entry["settings"])
              for entry in data.get("light_at_the_eye", [])},
        last_mask=str(_found(mask, home)) if mask else "",
        calibration=Calibration.from_dict(data.get("calibration") or {}), plots=settings, missing=missing)


def suggested_name(ws: Optional[Workspace]) -> str:
    return (ws.root.name if ws is not None and ws.root.name else "project") + EXTENSION
