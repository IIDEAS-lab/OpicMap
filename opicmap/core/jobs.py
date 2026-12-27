"""Batch operations on the open workspace.

Every menu command of the interface is one function here. A job

* receives explicit options and absolute paths (no hidden state),
* reports progress through a :class:`Reporter` and can be cancelled,
* never stops because of one bad file: the problem is written to the log
  with its full traceback, shown in that item's row, and the job goes on.

Output folder and file names are the ones the old application used, so
existing project folders keep their layout.
"""
from __future__ import annotations

import logging
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import compare, exif, eye, falsecolor, hdr, imio, masking, paths, photobiology, report, resize, shapes, workspace
from .exif import ExposureInfo
from .photobiology import Calibration
from .plotsettings import PlotSettings
from .workspace import FOLDERS, HDR, LDR, RESULT, Item, Workspace

log = logging.getLogger(__name__)

WORKERS = max(1, min(4, os.cpu_count() or 1))


class JobError(Exception):
    """The job cannot start; the text is shown to the user as it is."""


class Skip(Exception):
    """Nothing to do for this item (not an error)."""


NO_HDR_YET = "There is no HDR image yet. Choose Make HDR first."


class Reporter:
    """Receives what a job has to say. The interface subclasses this."""

    def __init__(self) -> None:
        self._cancel = threading.Event()

    def progress(self, done: int, total: int, message: str = "") -> None:
        pass

    def log(self, message: str, level: str = "info") -> None:
        getattr(log, level, log.info)(message)

    def item(self, index: int) -> None:
        """Row ``index`` of the workspace changed."""

    def result(self, value) -> None:
        """A result worth showing, for example a rendered false-color map."""

    def cancel(self) -> None:
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()


@dataclass
class Summary:
    title: str
    done: int = 0
    failed: int = 0
    skipped: int = 0
    cancelled: bool = False
    outputs: List[Path] = field(default_factory=list)
    output_folder: Optional[Path] = None

    def text(self) -> str:
        parts = [f"{self.done} done"]
        if self.failed:
            parts.append(f"{self.failed} failed")
        if self.skipped:
            parts.append(f"{self.skipped} skipped")
        text = f"{self.title}: " + ", ".join(parts)
        if self.cancelled:
            text += " (cancelled)"
        return text


def share_text(share: float) -> str:
    """0.2164 -> '22 %', and never '0 %' for a small part or '100 %' for nearly all."""
    percent = 100.0 * share
    if 0.0 < percent < 1.0:
        return "less than 1 %"
    return f"{min(99, round(percent)) if percent < 100.0 else 100} %"


def _short(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else exc.__class__.__name__
    return text if len(text) <= 140 else text[:137] + "..."


def _mark(ws: Workspace, reporter: Reporter, index: int, column: str, text: str, ok: Optional[bool]) -> None:
    ws.add_column(column)
    ws.items[index].set_result(column, text, ok)
    reporter.item(index)


def _for_each(ws: Workspace, reporter: Reporter, summary: Summary,
              action: Callable[[int, Item], str], parallel: bool = False, column: str = RESULT) -> None:
    """Run ``action(index, item) -> text`` for every ticked item.

    The text says what was done with the item; it appears in its row.
    """
    checked = ws.checked()
    if not checked:
        raise JobError("Nothing is ticked in the list.")
    total = len(checked)

    def finish(index: int, item: Item, outcome) -> None:
        if isinstance(outcome, Skip):
            _mark(ws, reporter, index, column, str(outcome), False)
            summary.skipped += 1
        elif isinstance(outcome, BaseException):
            log.error("%s failed for %s", summary.title, item.path, exc_info=outcome)
            reporter.log(f"{item.name}: {_short(outcome)}", "error")
            _mark(ws, reporter, index, column, _short(outcome), False)
            summary.failed += 1
        else:
            _mark(ws, reporter, index, column, outcome, True)
            summary.done += 1

    def guarded(index: int, item: Item):
        try:
            return action(index, item)
        except Exception as exc:  # reported per item by finish()
            return exc

    reporter.progress(0, total, "")
    if parallel and total > 1 and WORKERS > 1:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = {pool.submit(guarded, index, item): (index, item) for index, item in checked}
            for count, future in enumerate(as_completed(futures), start=1):
                index, item = futures[future]
                if future.cancelled():
                    continue
                finish(index, item, future.result())
                reporter.progress(count, total, item.name)
                if reporter.cancelled and not summary.cancelled:
                    summary.cancelled = True
                    for pending in futures:
                        pending.cancel()
    else:
        for position, (index, item) in enumerate(checked):
            if reporter.cancelled:
                summary.cancelled = True
                break
            reporter.progress(position, total, item.name)
            finish(index, item, guarded(index, item))
    reporter.progress(total, total, "")


def _map_files(function: Callable, files: Sequence, reporter: Reporter) -> list:
    """Apply ``function`` to the files of one folder, a few at a time."""
    if len(files) <= 1 or WORKERS <= 1:
        return [function(f) for f in files if not reporter.cancelled]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        return list(pool.map(function, files))


# --------------------------------------------------------------------------
# HDRI > Make HDR
# --------------------------------------------------------------------------
def _read_photographs(infos: Sequence[ExposureInfo]) -> Tuple[List[np.ndarray], List[Optional[np.ndarray]]]:
    """The photographs, and for each of them where it holds data (None: everywhere)."""
    with ThreadPoolExecutor(max_workers=min(WORKERS, len(infos))) as pool:
        pairs = list(pool.map(lambda info: imio.read_photograph(info.path, info.orientation), infos))
    return [image for image, _kept in pairs], [kept for _image, kept in pairs]


def _merge_to_file(infos: Sequence[ExposureInfo], target: Path, response, ws: Workspace, reporter: Reporter,
                   align: bool = True):
    images, kept = _read_photographs(infos)
    times = exif.equivalent_exposure_times(infos)
    merged, new_response = hdr.merge_hdr(images, times, response, align=align, kept=kept)
    imio.write_image(target, merged)
    if target.with_name(paths.OLD_MERGED_HDR_NAME).is_file():
        reporter.log(f"{target.name} is used from now on. The earlier {paths.OLD_MERGED_HDR_NAME} beside it stays, "
                     f"but is not used any more.")
    if any(mask is not None for mask in kept):
        share = 1.0 - float(masking.hdr_valid_mask(merged).mean())
        reporter.log(f"The transparent (masked) part of the photographs, {share_text(share)} of the image, is left out "
                     f"of {target.name} and of everything calculated from it.")
    if response is None:
        kept = _keep_previous(ws.response_file)
        if kept is not None:
            reporter.log(f"The previous camera response curve was kept as {kept.name}")
        hdr.save_response(ws.response_file, new_response)
        reporter.log(f"Camera response curve calculated and saved: {ws.response_file}")
    return new_response


def _keep_previous(file: Path) -> Optional[Path]:
    """Copy a file that is about to be replaced to ``<name>_before_<date>_<time><ext>``."""
    if not file.is_file():
        return None
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = file.with_name(f"{file.stem}_before_{stamp}{file.suffix}")
    try:
        if not backup.exists():
            shutil.copy2(str(file), str(backup))
        return backup
    except OSError:
        log.exception("Could not keep a copy of %s", file)
        return None


def make_hdr(ws: Workspace, reporter: Optional[Reporter] = None, recompute_response: bool = False,
             align: bool = True) -> Summary:
    """Merge photographs into HDR images (Debevec).

    * Photograph list: the ticked photographs become ``<folder>_HDRI.hdr`` next to them.
    * Folder list: each ticked folder becomes ``HDRIs/<folder>/<folder>_HDRI.hdr``.

    The camera response curve is read from ``CRF.txt`` in the main folder. If
    it does not exist (or ``recompute_response`` is set) it is calculated from
    the first set and saved there for the following ones.

    ``align`` shifts the photographs onto each other before merging (median
    threshold bitmap method), as the old application always did. For a camera
    on a fixed mount it can be switched off: it is faster and avoids the
    occasional one-pixel shift of a very dark frame.
    """
    reporter = reporter or Reporter()
    summary = Summary("Make HDR")
    column = RESULT
    if ws.kind == HDR:
        raise JobError("These are already HDR images. Import photographs or open a main folder to make HDR images.")
    try:
        response = None if recompute_response else hdr.load_response(ws.response_file)
    except hdr.HdrError as exc:
        raise JobError(str(exc)) from exc
    if response is not None:
        reporter.log(f"Using the camera response curve in {ws.response_file}")
    state = {"response": response}

    if ws.kind == LDR:
        chosen = [(index, item) for index, item in ws.checked() if item.info is not None and item.info.usable]
        if len(chosen) < 2:
            raise JobError("Tick at least two photographs that have an exposure time.")
        reporter.progress(0, 1, f"Merging {len(chosen)} photographs")
        target = paths.merged_hdr_file(ws.root)
        try:
            _merge_to_file([item.info for _, item in chosen], target, response, ws, reporter, align)
        except (hdr.HdrError, imio.ImageError) as exc:
            raise JobError(str(exc)) from exc
        for index, _item in chosen:
            _mark(ws, reporter, index, column, "used for the HDR image", True)
        summary.done = 1
        summary.outputs.append(target)
        summary.output_folder = ws.root
        reporter.progress(1, 1, "")
        return summary

    def merge_folder(_index: int, item: Item) -> str:
        infos = workspace.usable_photographs(item.path)
        if len(infos) < 2:
            raise Skip("fewer than two photographs with exposure data")
        target = paths.merged_hdr_file(workspace.made_hdr_folder(ws, item))
        state["response"] = _merge_to_file(infos, target, state["response"], ws, reporter, align)
        summary.outputs.append(target)
        return f"HDR image made from {len(infos)} photographs"

    _for_each(ws, reporter, summary, merge_folder)
    summary.output_folder = ws.root / paths.HDR_FOLDER_NAME
    return summary


# --------------------------------------------------------------------------
# HDRI > Tone mapping
# --------------------------------------------------------------------------
def tonemap_images(ws: Workspace, settings: hdr.TonemapSettings, reporter: Optional[Reporter] = None) -> Summary:
    """Save a tone-mapped ``<name>_<Algorithm>.png`` next to every HDR image. Masked parts are transparent."""
    reporter = reporter or Reporter()
    summary = Summary(f"Tone mapping ({settings.algorithm})")
    def map_file(file: Path) -> Path:
        image = imio.read_hdr(file)
        picture = imio.with_transparency(hdr.tonemap(image, settings), masking.hdr_valid_mask(image))
        return imio.write_image(file.with_name(f"{file.stem}_{settings.algorithm}.png"), picture)

    if ws.kind == LDR:
        # a photograph list: the HDR image that was merged from it
        files = workspace.item_hdr_files(ws)
        if not files:
            raise JobError(NO_HDR_YET)
        reporter.progress(0, 1, files[0].name)
        summary.outputs.append(map_file(files[0]))
        summary.done = 1
        summary.output_folder = files[0].parent
        reporter.progress(1, 1, "")
        return summary

    def action(_index: int, item: Item) -> str:
        files = workspace.item_hdr_files(ws, item)
        if not files:
            raise Skip("no HDR image yet")
        for file in files:
            if reporter.cancelled:
                break
            summary.outputs.append(map_file(file))
            summary.output_folder = file.parent if ws.kind != FOLDERS else file.parent.parent
        return f"tone mapped ({settings.algorithm})"

    _for_each(ws, reporter, summary, action)
    return summary


# --------------------------------------------------------------------------
# HDRI > Mask
# --------------------------------------------------------------------------
@dataclass
class MaskOptions:
    mask_path: Path
    target: str = "ldr"            # for folder lists: "ldr" (photographs) or "hdr"
    crop: bool = False
    # Photographs only. Transparent parts are left out of the HDR image and of
    # everything calculated from it; black or white ones count as real pixels.
    background: str = "transparent"      # or black, white
    extension: str = ".png"              # or .jpg


def mask_images(ws: Workspace, options: MaskOptions, reporter: Optional[Reporter] = None) -> Summary:
    reporter = reporter or Reporter()
    summary = Summary("Mask")
    target = "ldr" if ws.kind == LDR else "hdr" if ws.kind == HDR else options.target
    try:
        mask = masking.load_mask(options.mask_path)
    except (imio.ImageError, masking.MaskError) as exc:
        raise JobError(str(exc)) from exc
    extension = options.extension if options.extension in (".jpg", ".png") else ".jpg"
    if target == "ldr" and options.background == "transparent" and extension != ".png":
        extension = ".png"
        reporter.log("A transparent background needs PNG files, so the results are saved as .png.")
    prefix = "maskedCropped_" if options.crop else "masked_"
    crop = options.crop

    def mask_photograph(info: ExposureInfo, folder: Path) -> Path:
        image, kept = imio.read_photograph(info.path, info.orientation)
        result = masking.apply_mask_ldr(image, mask, options.background, crop, kept)
        return imio.write_ldr(folder / f"{prefix}{info.path.stem}{extension}", result, exif.build_exif_bytes(info))

    def mask_hdr(file: Path, folder: Path) -> Path:
        result = masking.apply_mask_hdr(imio.read_hdr(file), mask, crop)
        return imio.write_image(folder / f"{prefix}{file.stem}.hdr", result)

    if ws.kind == LDR:
        folder = ws.root / ("Masked_Cropped_Images" if crop else "Masked_Images")

        def action(_index: int, item: Item) -> str:
            info = item.info or exif.read_exposure_info(item.path)
            summary.outputs.append(mask_photograph(info, folder))
            return "masked"

        summary.output_folder = folder
    elif ws.kind == HDR:
        # next to each file: HDR images from different folders often share one name
        def action(_index: int, item: Item) -> str:
            summary.outputs.append(mask_hdr(item.path, item.path.parent))
            summary.output_folder = item.path.parent
            return "masked"
    elif target == "ldr":
        base = ws.root / ("Masked_Cropped_Dirs" if crop else "Masked_Dirs")

        def action(_index: int, item: Item) -> str:
            infos = workspace.usable_photographs(item.path)
            if not infos:
                raise Skip("no usable photographs")
            folder = base / (("Masked_Cropped_" if crop else "Masked_") + item.name)
            summary.outputs.extend(_map_files(lambda info: mask_photograph(info, folder), infos, reporter))
            return f"{len(infos)} photographs masked"

        summary.output_folder = base
    else:
        def action(_index: int, item: Item) -> str:
            files = workspace.item_hdr_files(ws, item)
            if not files:
                raise Skip("no HDR image yet")
            base = workspace.hdr_output_root(ws, item) / ("MaskedHDR_Cropped_Dirs" if crop else "Masked_Dirs")
            folder = base / (("Masked_Cropped_HDRIs_" if crop else "Masked_HDRIs_") + item.name)
            summary.outputs.extend(_map_files(lambda file: mask_hdr(file, folder), files, reporter))
            summary.output_folder = base
            return "HDR image masked"

    _for_each(ws, reporter, summary, action, parallel=ws.kind != FOLDERS)
    return summary


# --------------------------------------------------------------------------
# HDRI > Resize
# --------------------------------------------------------------------------
def resize_images(ws: Workspace, options: resize.ResizeOptions, reporter: Optional[Reporter] = None) -> Summary:
    reporter = reporter or Reporter()
    summary = Summary("Resize")
    try:
        options.validate()
    except resize.ResizeError as exc:
        raise JobError(str(exc)) from exc
    use_hdr = ws.kind == HDR or (ws.kind == FOLDERS and options.extension == ".hdr")
    extension = options.extension if options.extension in (".jpg", ".png") else ".jpg"

    def resize_photograph(info: ExposureInfo, folder: Path) -> Path:
        image, kept = imio.read_photograph(info.path, info.orientation)
        size = resize.target_size(image.shape[1], image.shape[0], options)
        suffix = extension if kept is None else ".png"      # a .jpg cannot store the transparent parts
        return imio.write_ldr(folder / f"resized_{info.path.stem}{suffix}", resize.resize_ldr(image, size, kept),
                              exif.build_exif_bytes(info))

    def resize_hdr_file(file: Path, folder: Path) -> Path:
        image = imio.read_hdr(file)
        size = resize.target_size(image.shape[1], image.shape[0], options)
        return imio.write_image(folder / f"resized_{file.stem}.hdr", resize.resize_hdr(image, size))

    if ws.kind == LDR:
        folder = ws.root / "Resized_Images"

        def action(_index: int, item: Item) -> str:
            info = item.info or exif.read_exposure_info(item.path)
            summary.outputs.append(resize_photograph(info, folder))
            return "resized"

        summary.output_folder = folder
    elif ws.kind == HDR:
        def action(_index: int, item: Item) -> str:
            folder = item.path.parent / "Resized_HdrImages"
            summary.outputs.append(resize_hdr_file(item.path, folder))
            summary.output_folder = folder
            return "resized"
    elif use_hdr:
        def action(_index: int, item: Item) -> str:
            files = workspace.item_hdr_files(ws, item)
            if not files:
                raise Skip("no HDR image yet")
            base = workspace.hdr_output_root(ws, item) / "ResizedHdrImages_Dirs"
            folder = base / f"ResizedHdr_{item.name}"
            summary.outputs.extend(_map_files(lambda file: resize_hdr_file(file, folder), files, reporter))
            summary.output_folder = base
            return "HDR image resized"
    else:
        base = ws.root / "ResizedImages_Dirs"

        def action(_index: int, item: Item) -> str:
            infos = workspace.usable_photographs(item.path)
            if not infos:
                raise Skip("no usable photographs")
            folder = base / f"Resized_{item.name}"
            summary.outputs.extend(_map_files(lambda info: resize_photograph(info, folder), infos, reporter))
            return f"{len(infos)} photographs resized"

        summary.output_folder = base

    _for_each(ws, reporter, summary, action, parallel=ws.kind != FOLDERS)
    return summary


# --------------------------------------------------------------------------
# Maps > false-color maps
# --------------------------------------------------------------------------
class HdrCache:
    """Remembers the HDR image that was read last.

    Looking at one image in several quantities, or with other plot settings,
    then reads the file only once. A file that changed on disk is read again.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key = None
        self._image = None

    def read(self, path) -> np.ndarray:
        path = Path(path)
        try:
            stat = path.stat()
        except OSError as exc:
            raise imio.ImageError(f"Cannot read {path}: {exc}") from exc
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        with self._lock:
            if key == self._key and self._image is not None:
                return self._image
        image = imio.read_hdr(path)
        with self._lock:
            self._key, self._image = key, image
        return image

    def clear(self) -> None:
        with self._lock:
            self._key, self._image = None, None


def render_file(path, key: str, calibration: Calibration, settings: PlotSettings,
                cache: Optional[HdrCache] = None) -> falsecolor.RenderResult:
    """Render the false-color map of one HDR file."""
    image = cache.read(path) if cache is not None else imio.read_hdr(path)
    return falsecolor.render(image, key, calibration, settings, path=path)


def false_color(ws: Workspace, key: str, calibration: Calibration, settings: PlotSettings,
                reporter: Optional[Reporter] = None, save: Optional[bool] = None) -> Summary:
    """Make the false-color map of the HDR image of every ticked row.

    With ``save`` (the default for a folder list) each map is stored as
    ``FCM_hdr/<folder>/<name>_<Quantity>.jpg`` (.png when masked) and the statistics of all
    images as ``FCM_hdr/statistics_<Quantity>.csv``. For a series whose HDR
    image is in ``HDRIs/<folder>``, these go under ``HDRIs``, where the old
    application put them. Without ``save`` the maps are only reported.
    """
    reporter = reporter or Reporter()
    quantity = photobiology.QUANTITIES[key]
    summary = Summary(quantity.menu_text)
    if save is None:
        save = ws.kind == FOLDERS
    done_text = f"{quantity.legacy_name} map " + ("saved" if save else "made")
    rows_by_root = {}

    def render_one(file: Path, root: Path, save_folder: Optional[Path], folder_name: str = "") -> None:
        result = render_file(file, key, calibration, settings)
        if save and save_folder is not None:
            summary.outputs.append(falsecolor.save_map(result, save_folder / result.file_name()))
        rows_by_root.setdefault(root, []).append(falsecolor.stats_row(result, folder_name))
        note = result.range_note(threshold=25.0)
        if note:
            reporter.log(f"{file.name}: {note}. Choose \"Fit range\" in the Plot Settings tab, "
                         "or check the calibration.", "warning")
        reporter.result(result)

    def store_of(file: Path) -> str:
        return "FCM_exr" if file.suffix.lower() == ".exr" else "FCM_hdr"

    if ws.kind == LDR:
        # a photograph list: the map of the HDR image that was merged from it
        files = workspace.item_hdr_files(ws)
        if not files:
            raise JobError(NO_HDR_YET)
        reporter.progress(0, 1, files[0].name)
        render_one(files[0], ws.root, ws.root / store_of(files[0]))
        summary.done = 1
        reporter.progress(1, 1, "")
    else:
        def action(_index: int, item: Item) -> str:
            files = workspace.item_hdr_files(ws, item)
            if not files:
                raise Skip("no HDR image yet")
            for file in files:
                if reporter.cancelled:
                    break
                if ws.kind == HDR:
                    # next to the file: HDR images from different folders often share one name
                    render_one(file, file.parent, file.parent / store_of(file), file.parent.name)
                else:
                    root = workspace.hdr_output_root(ws, item)
                    render_one(file, root, root / store_of(file) / item.name, item.name)
            return done_text

        _for_each(ws, reporter, summary, action)

    if save:
        for root, rows in rows_by_root.items():
            table = falsecolor.save_statistics(root / "FCM_hdr" / f"statistics_{quantity.legacy_name}.csv", rows)
            summary.outputs.append(table)
            summary.output_folder = root / "FCM_hdr"
            reporter.log(f"Statistics of {len(rows)} image(s) saved: {table}")
    return summary


ALL_STATISTICS = "statistics_all_maps.csv"


def _common_folder(folders: Sequence[Path]) -> Path:
    """The folder that holds all of ``folders`` (the first one's when they share none)."""
    folders = list(folders)
    try:
        return Path(os.path.commonpath([str(folder) for folder in folders]))
    except ValueError:                       # different drives
        return folders[0]


def _ticked_hdr_files(ws: Workspace) -> List[Tuple[int, Item, List[Path]]]:
    """(row, item, its HDR images) of every ticked row. A photograph list counts as one row."""
    if ws.kind == LDR:
        files = workspace.item_hdr_files(ws)
        if not files or not ws.items:
            raise JobError(NO_HDR_YET)
        return [(0, ws.items[0], files)]
    rows = [(index, item, workspace.item_hdr_files(ws, item)) for index, item in ws.checked()]
    if not rows:
        raise JobError("Nothing is ticked in the list.")
    if not any(files for _index, _item, files in rows):
        raise JobError(NO_HDR_YET)
    return rows


def save_all_maps(ws: Workspace, calibration: Calibration, settings: Dict[str, PlotSettings],
                  areas: Optional[Dict[str, list]] = None, reporter: Optional[Reporter] = None) -> Summary:
    """Save every false-color map of every ticked image, and one table with all statistics.

    What is on screen does not matter. The maps get the same names and places
    as before (``FCM_hdr/<folder>/<name>_<Quantity>.jpg``, or .png with
    transparent parts when the HDR image is masked). All statistics of all
    images and maps, and of the measured areas, go into the single table
    ``FCM_hdr/statistics_all_maps.csv``.
    """
    reporter = reporter or Reporter()
    summary = Summary("Save all maps")
    areas = areas or {}
    rows = _ticked_hdr_files(ws)
    total = sum(len(files) for _index, _item, files in rows) * len(photobiology.QUANTITIES)
    table, roots, done = [], [], 0
    reporter.progress(0, total, "")
    for index, item, files in rows:
        if reporter.cancelled:
            summary.cancelled = True
            break
        if not files:
            _mark(ws, reporter, index, RESULT, "no HDR image yet", False)
            summary.skipped += 1
            continue
        try:
            for file in files:
                store = "FCM_exr" if file.suffix.lower() == ".exr" else "FCM_hdr"
                if ws.kind == FOLDERS:
                    root = workspace.hdr_output_root(ws, item)
                    folder, name = root / store / item.name, item.name
                else:
                    root = file.parent
                    folder, name = root / store, file.parent.name
                image = imio.read_hdr(file)
                for key, quantity in photobiology.QUANTITIES.items():
                    if reporter.cancelled:
                        break
                    reporter.progress(done, total, f"{name}: {quantity.legacy_name}")
                    result = falsecolor.render(image, key, calibration, settings[key], path=file)
                    summary.outputs.append(falsecolor.save_map(result, folder / result.file_name()))
                    table.append(falsecolor.stats_row(result, name))
                    for number, shape in enumerate(areas.get(str(file), []), start=1):
                        table.append(falsecolor.stats_row(result, name, f"area {number}",
                                                          shapes.area_stats(result.values, shape)))
                    done += 1
                if root not in roots:
                    roots.append(root)
            _mark(ws, reporter, index, RESULT, "all maps saved", True)
            summary.done += 1
        except Exception as exc:  # one bad file must not stop the others
            log.exception("Save all maps failed for %s", item.path)
            reporter.log(f"{item.name}: {_short(exc)}", "error")
            _mark(ws, reporter, index, RESULT, _short(exc), False)
            summary.failed += 1
    if table:
        home = _common_folder(roots) / "FCM_hdr"
        target = falsecolor.save_statistics(home / ALL_STATISTICS, table)
        summary.outputs.append(target)
        summary.output_folder = home
        reporter.log(f"Statistics of all maps in one table: {target}")
    summary.cancelled = summary.cancelled or reporter.cancelled
    reporter.progress(total, total, "")
    return summary


def make_report(ws: Workspace, target, calibration: Calibration, settings: Dict[str, PlotSettings],
                options: report.ReportOptions, areas: Optional[Dict[str, list]] = None,
                eyes: Optional[Dict[str, eye.EyeSettings]] = None, reporter: Optional[Reporter] = None,
                only=None) -> Summary:
    """One PDF with a page for every ticked HDR image (or for the image ``only``)."""
    reporter = reporter or Reporter()
    summary = Summary("Report")
    areas, eyes = areas or {}, eyes or {}
    files = [Path(only)] if only else [f for _index, _item, files in _ticked_hdr_files(ws) for f in files]
    pages = []
    for number, file in enumerate(files):
        if reporter.cancelled:
            summary.cancelled = True
            return summary
        reporter.progress(number, len(files) + 1, file.parent.name)
        try:
            pages.append(report.make_page(file, imio.read_hdr(file), calibration, settings, options,
                                          areas.get(str(file), ()), eyes.get(str(file)), Item(file).title))
        except (imio.ImageError, ValueError) as exc:
            reporter.log(f"{file.name}: {_short(exc)}", "error")
            summary.failed += 1
    if not pages:
        raise JobError("None of the images could be read.")
    reporter.progress(len(files), len(files) + 1, "Writing the PDF")
    saved = report.save_report(pages, options, settings["photopic"], target)
    summary.done = len(pages)
    summary.outputs.append(saved)
    summary.output_folder = saved.parent
    reporter.progress(1, 1, "")
    return summary


def compare_files(first, second, key: str, calibration: Calibration, settings: PlotSettings,
                  mode: str) -> compare.Comparison:
    """Compare the maps of two HDR files."""
    return compare.compare(imio.read_hdr(first), imio.read_hdr(second), key, calibration, settings, mode,
                           (Path(first), Path(second)))


# --------------------------------------------------------------------------
# views (what is shown for the selected row)
# --------------------------------------------------------------------------
def load_preview(path, cache: Optional[HdrCache] = None) -> Tuple[np.ndarray, bool, Tuple[int, int]]:
    """(RGB ``uint8`` image for display, is_hdr, (height, width) of the file).

    HDR images get a quick tone mapping, and large ones are shown reduced, so
    the display image can be smaller than the file. An image with masked parts
    comes as RGBA in which those parts are transparent.
    """
    path = Path(path)
    if paths.is_hdr(path):
        image = cache.read(path) if cache is not None else imio.read_hdr(path)
        return (imio.to_rgb(hdr.quick_preview(image, transparent=True)), True,
                (int(image.shape[0]), int(image.shape[1])))
    image, kept = imio.read_photograph(path)
    return imio.to_rgb(imio.with_transparency(image, kept)), False, (int(image.shape[0]), int(image.shape[1]))
