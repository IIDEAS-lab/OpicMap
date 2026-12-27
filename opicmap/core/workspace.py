"""What is currently open in the application.

The old program used the table widget (and the current working directory) as
its memory. Here the open items live in a small data model with absolute
paths; the table on screen is only a view of it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from . import exif, paths
from .exif import ExposureInfo

# The three kinds of content, with the captions the old table used.
FOLDERS = "Folder list"
LDR = "LDR image list"
HDR = "HDR image list"

RESULT = "Result"   # the one column in which every command reports what it did with an item


@dataclass
class Item:
    """One row: a folder, a photograph or an HDR image."""

    path: Path
    checked: bool = True
    info: Optional[ExposureInfo] = None           # photographs only
    cells: Dict[str, str] = field(default_factory=dict)             # result column -> text
    marks: Dict[str, Optional[bool]] = field(default_factory=dict)  # result column -> ok / failed

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def title(self) -> str:
        """Name for the list. HDR images made before 27 December 2026 all have the
        same file name, so they are told apart by the folder they are in."""
        if self.path.name.lower() == paths.OLD_MERGED_HDR_NAME.lower():
            return f"{self.path.parent.name} / {self.path.name}"
        return self.path.name

    def set_result(self, column: str, text: str, ok: Optional[bool] = None) -> None:
        self.cells[column] = text
        self.marks[column] = ok


@dataclass
class Workspace:
    root: Path
    kind: str
    items: List[Item] = field(default_factory=list)
    result_columns: List[str] = field(default_factory=list)  # in the order they were first used

    @property
    def response_file(self) -> Path:
        """Camera response curve shared by everything under ``root``."""
        return self.root / "CRF.txt"

    def checked(self) -> List[Tuple[int, Item]]:
        return [(index, item) for index, item in enumerate(self.items) if item.checked]

    def add_column(self, column: str) -> None:
        if column not in self.result_columns:
            self.result_columns.append(column)

    def clear_results(self) -> None:
        self.result_columns.clear()
        for item in self.items:
            item.cells.clear()
            item.marks.clear()


def open_folder(root) -> Workspace:
    """Open a main folder: every sub-folder becomes one item."""
    root = Path(root).resolve()
    folders = paths.list_subfolders(root)
    # folders this program made for its results are not series of photographs
    series = [f for f in folders if f.name != paths.HDR_FOLDER_NAME and not f.name.startswith("FCM_")
              and not f.name.endswith("_Dirs")]
    items = [Item(path=folder) for folder in (series or folders)]
    return Workspace(root=root, kind=FOLDERS, items=items)


def open_series(folders: Sequence, root=None) -> Workspace:
    """Open chosen folders, each one a series of photographs."""
    folders = paths.natural_sorted(Path(folder).resolve() for folder in folders)
    root = Path(root).resolve() if root else folders[0].parent
    return Workspace(root=root, kind=FOLDERS, items=[Item(path=folder) for folder in folders])


def what_was_dropped(dropped: Sequence) -> Tuple[str, list]:
    """What to do with files and folders dropped on the window.

    Returns one of ("project", [file]), ("folder", [main folder]),
    ("series", [folders]), ("photos", [files]), ("hdr", [files]) or
    ("", [text that says why nothing can be opened]).
    """
    dropped = [Path(entry) for entry in dropped]
    projects = [p for p in dropped if p.suffix.lower() == ".opicmap" and p.is_file()]
    if projects:
        return "project", projects[:1]
    folders = [p for p in dropped if p.is_dir()]
    photos = [p for p in dropped if p.is_file() and paths.is_ldr(p)]
    hdrs = [p for p in dropped if p.is_file() and paths.is_hdr(p)]
    if folders and not (photos or hdrs):
        if len(folders) == 1:
            folder = folders[0]
            photos, hdrs = paths.list_files(folder, paths.LDR_EXTENSIONS), hdr_files(folder)
            if len(photos) >= 2:
                return "photos", photos
            if hdrs:
                return "hdr", hdrs
            if paths.list_subfolders(folder):
                return "folder", folders
            return ("photos", photos) if photos else ("", [f"The folder {folder.name} holds no images."])
        series = [f for f in folders if paths.list_files(f, paths.LDR_EXTENSIONS)]
        if series:
            return "series", series
        hdrs = [file for folder in folders for file in hdr_files(folder)]
        return ("hdr", hdrs) if hdrs else ("", ["These folders hold no images."])
    if photos and hdrs:
        return "", ["Drop photographs or HDR images, not both at once."]
    if photos:
        return "photos", photos
    if hdrs:
        return "hdr", hdrs
    return "", ["OpicMap opens photographs, HDR images, folders and OpicMap projects."]


def open_ldr_files(files: Sequence, progress=None) -> Workspace:
    """Open photographs and read their exposure data."""
    files = [Path(f).resolve() for f in files]
    files = paths.natural_sorted(files)
    infos = exif.read_many(files, progress)
    items = [Item(path=path, info=info, checked=info.usable) for path, info in zip(files, infos)]
    root = files[0].parent if files else Path.cwd()
    return Workspace(root=root, kind=LDR, items=items)


def open_hdr_files(files: Sequence) -> Workspace:
    files = paths.natural_sorted(Path(f).resolve() for f in files)
    root = files[0].parent if files else Path.cwd()
    return Workspace(root=root, kind=HDR, items=[Item(path=path) for path in files])


def usable_photographs(folder) -> List[ExposureInfo]:
    """Photographs of a folder that carry an exposure time, in natural order."""
    infos = exif.read_many(paths.list_files(folder, paths.LDR_EXTENSIONS))
    return [info for info in infos if info.usable]


def hdr_files(folder) -> List[Path]:
    """The HDR images of a folder.

    When an earlier ``hdrDebevec.hdr`` has been made again, only the new image
    counts. Otherwise every command would treat the same scene twice. This also
    holds for masked and resized copies, whose names contain the image's name.
    """
    files = paths.list_files(folder, paths.HDR_EXTENSIONS)
    names = [file.name.lower() for file in files]
    return [file for file in files if not _made_again(file.name.lower(), Path(folder).name.lower(), names)]


def _made_again(name: str, folder_name: str, names: Sequence[str]) -> bool:
    """Whether ``name`` has the earlier name, and ``names`` holds the same image of this folder's scene
    under its present name. All in lower case."""
    before, found, after = name.partition(Path(paths.OLD_MERGED_HDR_NAME).stem.lower())
    ending = Path(paths.MERGED_HDR_ENDING).stem.lower() + after
    if not found:
        return False
    scenes = [other[len(before):-len(ending)] for other in names if other.startswith(before) and other.endswith(ending)]
    return any(scene and folder_name.endswith(scene) for scene in scenes)


def _merged_from_photographs(folder: Path) -> List[Path]:
    """The HDR image that was made from the photographs of ``folder``, if there is one."""
    present = paths.merged_hdr_file(folder)
    if present.is_file():
        return [present]
    # the folder was renamed after Make HDR
    copies = ("masked_", "maskedcropped_", "resized_")
    others = [file for file in folder.glob("*" + paths.MERGED_HDR_ENDING) if not file.name.lower().startswith(copies)]
    if others:
        return [max(others, key=lambda file: file.stat().st_mtime)]
    earlier = folder / paths.OLD_MERGED_HDR_NAME
    return [earlier] if earlier.is_file() else []


# --------------------------------------------------------------------------
# What belongs to one row. These answers let every command (and the views)
# continue from where Make HDR stopped, without opening another folder first.
# --------------------------------------------------------------------------
def item_photographs(ws: Workspace, item: Item) -> List[Path]:
    """The photographs of a row (none for an HDR image list)."""
    if ws.kind == LDR:
        return [item.path]
    if ws.kind == FOLDERS:
        return paths.list_files(item.path, paths.LDR_EXTENSIONS)
    return []


def made_hdr_folder(ws: Workspace, item: Item) -> Path:
    """Where Make HDR stores the HDR image of a series of a main folder."""
    return ws.root / paths.HDR_FOLDER_NAME / item.name


def item_hdr_files(ws: Workspace, item: Optional[Item] = None) -> List[Path]:
    """The HDR images of a row.

    * HDR image list: the file itself.
    * Photograph list: the HDR image merged from these photographs, if it was made.
    * Folder list: HDR images in the folder, or else the one Make HDR stored
      in ``HDRIs/<folder>``.
    """
    if ws.kind == LDR:
        return _merged_from_photographs(ws.root)
    if item is None:
        return []
    if ws.kind == HDR:
        return [item.path]
    files = hdr_files(item.path)
    if not files:
        made = made_hdr_folder(ws, item)
        if made.is_dir():
            files = hdr_files(made)
    return files


def hdr_output_root(ws: Workspace, item: Item) -> Path:
    """Folder under which results made from a row's HDR images are stored.

    For a series whose HDR image lives in ``HDRIs/<folder>`` this is the
    ``HDRIs`` folder, exactly as if that folder had been opened itself.
    """
    if ws.kind == FOLDERS and not hdr_files(item.path) and made_hdr_folder(ws, item).is_dir():
        return ws.root / paths.HDR_FOLDER_NAME
    return ws.root
