"""The canvases of the window.

* :class:`ImagePanel`      - one photograph or one HDR image, on which a mask
  can be drawn. The window uses it for the "Photograph" and "HDR image" tabs.
* :class:`FalseColorPanel` - one false-color map with its color bar, color
  range, statistics, measured areas, histogram and box plot. One per map.
* :class:`ComparePanel`    - the maps of two images on one scale, and what
  changed between them.

A panel never reads files and never starts work. It shows what it is given
and tells the window (through signals) what the user asked for.
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import List, Optional

import numpy as np

from ..core import compare, falsecolor, guide, imio, photobiology, plotsettings, preview, shapes
from ..core.workspace import Item
from . import style
from .image_view import ImageView
from .qt import QtWidgets, Signal
from .widgets import (Card, EmptyState, FigureLabel, ScrollColumn, SideSplit, StartPage, StatStrip, hint_label,
                      make_button, numbers_table)

log = logging.getLogger(__name__)

FIGURE_FILTERS = "PNG image (*.png);;SVG drawing (*.svg);;PDF document (*.pdf);;JPEG image (*.jpg)"
MAP_FILTERS = "JPEG image (*.jpg);;PNG image (*.png);;TIFF image (*.tif)"
MASKED_MAP_FILTERS = "PNG image (*.png);;TIFF image (*.tif);;JPEG image, not transparent (*.jpg)"

RANGE_FIT, RANGE_FIXED = 0, 1


def _with_suffix(path: str, selected_filter: str, default: str) -> str:
    """Add the extension of the chosen file type when the user typed none."""
    if re.fullmatch(r"\.[A-Za-z]{3,5}", Path(path).suffix):      # not the ".14_HDRI" of a scene named "2.14"
        return path
    match = re.search(r"\(\*(\.\w+)", selected_filter or "")
    return path + (match.group(1) if match else default)


def _number_text(value: float) -> str:
    return f"{float(f'{float(value):.4g}'):.10g}"      # 98580, not 9.858e+04


def _parse_number(text) -> Optional[float]:
    try:
        return float(str(text).strip().replace(",", ""))
    except ValueError:
        return None


# --------------------------------------------------------------------------
class ImagePanel(QtWidgets.QWidget):
    status_text = Signal(str)
    mask_saved = Signal(str)
    action_requested = Signal(str)   # name of the command behind the button of the empty page
    step_requested = Signal(int)     # -1 / +1: the previous or next photograph of the series
    mask_changed = Signal()          # another drawing tool, or a shape was drawn, changed or removed
    side_resized = Signal(int)       # the user made the panel at the right wider or narrower

    def __init__(self, parent=None):
        super().__init__(parent)
        self._current_path: Optional[Path] = None
        self._current_rgb = None
        self._full_size = None  # (height, width) of the file; the picture on screen can be smaller
        self._histograms = None

        self._image_view = ImageView()
        self._caption_label = hint_label("")
        self._previous_button = make_button("\u2039", "quiet", "The previous photograph of this series")
        self._previous_button.clicked.connect(lambda *_args: self.step_requested.emit(-1))
        self._next_button = make_button("\u203a", "quiet", "The next photograph of this series")
        self._next_button.clicked.connect(lambda *_args: self.step_requested.emit(1))
        top_row = QtWidgets.QHBoxLayout()
        top_row.addWidget(self._caption_label, 1)
        top_row.addWidget(self._previous_button)
        top_row.addWidget(self._next_button)
        canvas = QtWidgets.QWidget()
        left = QtWidgets.QVBoxLayout(canvas)
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(6)
        left.addLayout(top_row)
        left.addWidget(self._image_view, 1)
        self._set_stepping(False)

        self._histogram_card = Card()
        self._histogram_label = FigureLabel(180)
        self._histogram_card.body().addWidget(self._histogram_label, 1)

        self._stats_card = Card("Brightness (Y), 0 to 255")
        self._stat_strip = StatStrip(["Min", "Median", "Mean", "Max"], columns=4)
        self._stats_card.body().addWidget(self._stat_strip)

        self._side_column = ScrollColumn()
        self._side_column.add(self._histogram_card)
        self._side_column.add(self._stats_card)
        self._side_column.add_stretch()
        self._side_wanted = True

        self._side_split = SideSplit(canvas, self._side_column)
        self._side_split.side_resized.connect(self.side_resized)
        content = QtWidgets.QWidget()
        content_layout = QtWidgets.QHBoxLayout(content)
        content_layout.setContentsMargins(8, 6, 8, 8)
        content_layout.addWidget(self._side_split)

        self._empty_state = EmptyState()
        self._empty_state.action_requested.connect(self.action_requested)
        self._start_page = StartPage(guide.START_CHOICES)
        self._start_page.action_requested.connect(self.action_requested)
        self._page_stack = QtWidgets.QStackedWidget()
        self._page_stack.addWidget(self._empty_state)
        self._page_stack.addWidget(content)
        self._page_stack.addWidget(self._start_page)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self._page_stack)

        self._image_view.hovered.connect(self._on_hover)
        self._image_view.shapes_changed.connect(self.mask_changed)
        self._image_view.tool_changed.connect(lambda *_args: self.mask_changed.emit())
        self._image_view.tool_message.connect(self.status_text)

    # ------------------------------------------------------------------
    def image_view(self) -> ImageView:
        return self._image_view

    def empty_state(self) -> EmptyState:
        return self._empty_state

    def current_path(self) -> Optional[Path]:
        return self._current_path

    def start_page(self) -> StartPage:
        return self._start_page

    def is_empty(self) -> bool:
        return self._current_rgb is None

    def _forget_image(self) -> None:
        self._current_path = None
        self._current_rgb = None
        self._full_size = None

    def show_start(self) -> None:
        """The ways to begin."""
        self._forget_image()
        self._page_stack.setCurrentIndex(2)

    def show_empty(self, title: str, text: str = "", button_text: str = "", action: str = "") -> None:
        """Nothing to show: say what is missing and offer the command that provides it."""
        self._forget_image()
        self._empty_state.show_message(title, text, button_text, action)
        self._page_stack.setCurrentIndex(0)

    def show_loading(self, name: str) -> None:
        if self._current_rgb is None:
            self._empty_state.show_message("Loading\u2026", str(name))
            self._page_stack.setCurrentIndex(0)
        else:
            self._caption_label.setText(f"Loading {name}\u2026")

    def show_preview(self, payload: dict) -> None:
        """``payload`` comes from :func:`opicmap.gui.main_window.load_preview_payload`."""
        self._current_path = Path(payload["path"])
        self._current_rgb = payload["rgb"]
        self._image_view.set_image(self._current_rgb)
        shown_height, shown_width = (int(v) for v in self._current_rgb.shape[:2])
        full = payload.get("full_size") or (shown_height, shown_width)
        self._full_size = (int(full[0]), int(full[1]))
        height, width = self._full_size
        kind = "HDR image, brightened for viewing only" if payload["is_hdr"] else "photograph"
        if (height, width) != (shown_height, shown_width):
            kind += f", shown at {shown_width} x {shown_height}"
        if self._current_rgb.shape[2] == 4:      # has masked parts
            kind += f"    {100.0 * float((self._current_rgb[:, :, 3] > 0).mean()):.1f} % of pixels have data"
        position = payload.get("position") or ""
        self._caption_label.setText(f"{Item(self._current_path).title}    {width} x {height} px    {kind}"
                                    + (f"    {position}" if position else ""))
        self._histograms = payload.get("histograms")
        self._draw_histogram()
        if self._histograms is not None:
            stats = payload["stats"]
            self._stat_strip.show_values([stats.minimum, stats.median, stats.mean, stats.maximum])
        else:
            self._stat_strip.clear_values()
        self._set_stepping(bool(payload.get("can_step")))
        self._page_stack.setCurrentIndex(1)
        self._show_side()

    def _draw_histogram(self) -> None:
        """The histogram of a photograph, in the look that all plots share."""
        if self._histograms is None:
            self._histogram_label.set_renderer(None)
            return
        look = plotsettings.load_settings("photopic").for_screen(style.is_dark())
        self._histogram_label.set_renderer(lambda w, h, dpi, data=self._histograms: falsecolor.figure_to_rgba(
            preview.histogram_figure(data, (w, h), dpi, look)))

    def refresh_look(self) -> None:
        """Another theme, or other settings of the plots."""
        self._image_view.refresh_theme()
        self._start_page.refresh_theme()
        self._draw_histogram()

    def set_side_width(self, width: int) -> None:
        self._side_split.set_side_width(width)

    def set_side_visible(self, visible: bool) -> None:
        self._side_wanted = bool(visible)
        self._show_side()

    def _show_side(self) -> None:
        """An HDR image has no histogram here, so its canvas gets the whole width."""
        self._side_column.setVisible(self._side_wanted and self._histograms is not None)

    def _set_stepping(self, enabled: bool) -> None:
        self._previous_button.setVisible(bool(enabled))
        self._next_button.setVisible(bool(enabled))

    def save_mask(self) -> None:
        if self._image_view.current_shape() is None:
            return
        folder = str(self._current_path.parent) if self._current_path else ""
        path, selected = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save the mask", os.path.join(folder, "mask.png"), "PNG image (*.png)")
        if not path:
            return
        try:
            self.save_mask_to(_with_suffix(path, selected, ".png"))
        except (OSError, imio.ImageError) as exc:
            QtWidgets.QMessageBox.warning(self, "The mask was not saved", str(exc))

    def save_mask_to(self, path) -> Optional[Path]:
        """Write the drawn shape as a mask image (white inside, black outside).

        The mask gets the size of the file, also when the picture on screen is
        a reduced version of it.
        """
        mask = self._image_view.shape_mask(self._full_size)
        if mask is None:
            return None
        saved = imio.write_image(path, mask)
        self.mask_saved.emit(str(saved))
        self.status_text.emit(f"Mask saved: {saved}")
        return saved

    # ------------------------------------------------------------------
    def _on_hover(self, x: float, y: float) -> None:
        if x < 0 or self._current_rgb is None:
            self.status_text.emit("")
            return
        column, row = int(x), int(y)
        if not (0 <= row < self._current_rgb.shape[0] and 0 <= column < self._current_rgb.shape[1]):
            return
        pixel = self._current_rgb[row, column]
        if self._full_size:  # report the position in the file, not in a reduced picture
            file_column = int(x * self._full_size[1] / self._current_rgb.shape[1])
            file_row = int(y * self._full_size[0] / self._current_rgb.shape[0])
        else:
            file_column, file_row = column, row
        if len(pixel) == 4 and pixel[3] == 0:
            self.status_text.emit(f"x {file_column}, y {file_row}    no data (masked)")
            return
        self.status_text.emit(
            f"x {file_column}, y {file_row}    R {int(pixel[0])}  G {int(pixel[1])}  B {int(pixel[2])}")


# --------------------------------------------------------------------------
def on_screen(result: falsecolor.RenderResult) -> falsecolor.RenderResult:
    """The result with plot colors that suit the theme. Saved files always use the user's own colors."""
    return falsecolor.with_settings(result, result.settings.for_screen(style.is_dark()))


class MapCanvas(QtWidgets.QWidget):
    """A map and its color bar in one canvas.

    The canvas places the two itself: the bar gets its room first, the map gets
    the rest. So the bar is there at every window size, complete with title and
    numbers. When little room is left, it is drawn smaller instead of cut off.
    """

    LARGEST_SHARE = 0.34      # of the canvas, for the bar

    def __init__(self, parent=None, many_shapes: bool = False):
        super().__init__(parent)
        self._bar_result: Optional[falsecolor.RenderResult] = None      # as on screen: in the colors of the theme
        self._bar_scale = 1.0
        self._map_view = ImageView(self, many_shapes)
        self._map_view.setMinimumSize(1, 1)
        self._bar_label = FigureLabel(1, parent=self)
        self._bar_label.setMinimumSize(1, 1)
        self.setMinimumSize(240, 180)

    def map_view(self) -> ImageView:
        return self._map_view

    def bar_label(self) -> FigureLabel:
        return self._bar_label

    def show_result(self, result: falsecolor.RenderResult) -> None:
        self._map_view.refresh_theme()
        self._map_view.set_image(self._pixels(result), keep_view=True)
        self._bar_result = shown = on_screen(result)
        self._place()
        self._bar_label.set_renderer(
            lambda w, h, dpi: falsecolor.colorbar_image(shown, (w, h), dpi * self._bar_scale))

    @staticmethod
    def _pixels(result: falsecolor.RenderResult) -> np.ndarray:
        """The picture on screen. Masked parts are transparent, so they look like the space around the map
        and cannot be taken for a bright part of the image."""
        return result.rgba() if result.stats.count < result.values.size else result.rgb

    def picture(self):
        """The canvas as it is on screen, for a file: around the map, and in its masked parts, is the background
        color of the plots instead of the gray that helps to judge an image on screen."""
        if self._bar_result is None:
            return self.grab()
        self._map_view.set_ground(self._bar_result.settings.background)
        try:
            return self.grab()
        finally:
            self._map_view.refresh_theme()

    def _place(self) -> None:
        width, height = max(1, int(self.width())), max(1, int(self.height()))
        result = self._bar_result
        if result is None:
            self._map_view.setGeometry(0, 0, width, height)
            return
        vertical = result.settings.orientation == "vertical"
        wanted = falsecolor.colorbar_thickness(result)
        room = int(min(wanted, self.LARGEST_SHARE * (width if vertical else height)))
        # the length counts too: a short bar gets smaller numbers
        self._bar_scale = max(0.4, min(1.0, room / wanted, (height if vertical else width) / 320.0))
        if vertical:
            self._map_view.setGeometry(0, 0, width - room, height)
            self._bar_label.setGeometry(width - room, 0, room, height)
        else:
            self._map_view.setGeometry(0, 0, width, height - room)
            self._bar_label.setGeometry(0, height - room, width, room)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place()


class FalseColorPanel(QtWidgets.QWidget):
    status_text = Signal(str)
    settings_changed = Signal(str, object)  # quantity, PlotSettings after a change of range or scale made here
    action_requested = Signal(str)          # name of the command behind a button of this panel
    areas_changed = Signal(str, object)     # HDR file, list of its measured areas
    area_selected = Signal(str, int)        # HDR file, which area the numbers are of (-1: the whole image)
    drawing_changed = Signal()              # another drawing tool, or another area is selected
    side_resized = Signal(int)

    def __init__(self, key: str, parent=None):
        super().__init__(parent)
        self._map_key = str(key)
        self._render_result: Optional[falsecolor.RenderResult] = None
        self._numbers: Optional[falsecolor.RenderResult] = None    # the same, or the one of the selected area
        self._numbers_of: Optional[tuple] = None                    # (result, area) that self._numbers was made from
        self._syncing_controls = False
        self._shown_range = ("", "")

        self._canvas = MapCanvas(many_shapes=True)
        self._map_view = self._canvas.map_view()
        self._caption_label = hint_label("")
        self._notice_frame = QtWidgets.QFrame()
        self._notice_frame.setObjectName("notice")
        notice_layout = QtWidgets.QHBoxLayout(self._notice_frame)
        notice_layout.setContentsMargins(10, 6, 6, 6)
        self._notice_label = hint_label("", "notice")
        self._fit_button = make_button("Fit the range to this image", "quiet")
        self._fit_button.clicked.connect(lambda *_args: self.choose_range(fit=True))
        notice_layout.addWidget(self._notice_label, 1)
        notice_layout.addWidget(self._fit_button)
        self._notice_frame.setVisible(False)
        canvas = QtWidgets.QWidget()
        left = QtWidgets.QVBoxLayout(canvas)
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(6)
        self._settings_button = make_button("Plot settings\u2026", "quiet",
                                            "Fonts, color bar, ticks, histogram, box plot and colors of all maps")
        self._settings_button.clicked.connect(lambda *_args: self.action_requested.emit("plot_settings"))
        top_row = QtWidgets.QHBoxLayout()
        top_row.addWidget(self._caption_label, 1)
        top_row.addWidget(self._settings_button)
        left.addLayout(top_row)
        left.addWidget(self._notice_frame)
        left.addWidget(self._canvas, 1)

        scale_card = Card("Color range")
        self._range_box = QtWidgets.QComboBox()
        self._range_box.addItem("Fit to each image")
        self._range_box.addItem("Fixed range")
        self._range_box.setToolTip("Fit: the colors span this image. Fixed: the same scale for every image, "
                                   "so that images can be compared.")
        self._minimum_edit = QtWidgets.QLineEdit()
        self._maximum_edit = QtWidgets.QLineEdit()
        range_row = QtWidgets.QHBoxLayout()
        range_row.setSpacing(6)
        range_row.addWidget(self._minimum_edit, 1)
        range_row.addWidget(hint_label("to", "field", wrap=False))
        range_row.addWidget(self._maximum_edit, 1)
        scale_card.body().addWidget(self._range_box)
        scale_card.body().addLayout(range_row)

        self._stats_card = stats_card = Card("Statistics")
        self._stat_strip = StatStrip(["Min", "25th", "Median", "75th", "Max", "Mean", "SD"], columns=4)
        stats_card.body().addWidget(self._stat_strip)

        self._areas_card = Card("Measured areas")
        self._area_table = numbers_table(["", "Mean", "Min", "Max", "SD"])
        self._area_table.setToolTip("Click a row to see its statistics, histogram and box plot")
        self._area_table.currentCellChanged.connect(self._on_area_row)
        remove_button = make_button("Delete", "quiet", "Remove the selected area (Delete key)")
        remove_button.clicked.connect(lambda *_args: self._map_view.clear_shape())
        self._remove_button = remove_button
        clear_button = make_button("Clear", "quiet", "Remove all areas of this image")
        clear_button.clicked.connect(lambda *_args: self.clear_areas())
        self._areas_card.add_to_title(remove_button)
        self._areas_card.add_to_title(clear_button)
        self._areas_card.body().addWidget(self._area_table)
        self._areas_card.setVisible(False)

        # needs no title: the axis says what it shows
        histogram_card = Card()
        self._histogram_label = FigureLabel(190)
        histogram_card.body().addWidget(self._histogram_label, 1)

        self._side_column = ScrollColumn()
        self._side_column.add(scale_card)
        self._side_column.add(self._areas_card)        # what is chosen here is shown in the two cards below it
        self._side_column.add(stats_card)
        self._side_column.add(histogram_card, 1)

        self._side_split = SideSplit(canvas, self._side_column)
        self._side_split.side_resized.connect(self.side_resized)
        content = QtWidgets.QWidget()
        content_layout = QtWidgets.QHBoxLayout(content)
        content_layout.setContentsMargins(8, 6, 8, 8)
        content_layout.addWidget(self._side_split)

        self._empty_state = EmptyState()
        self._empty_state.action_requested.connect(self.action_requested)
        self._page_stack = QtWidgets.QStackedWidget()
        self._page_stack.addWidget(self._empty_state)
        self._page_stack.addWidget(content)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self._page_stack)

        self._map_view.hovered.connect(self._on_hover)
        self._map_view.shapes_changed.connect(self._on_areas_changed)
        self._map_view.shape_selected.connect(self._on_area_selected)
        self._map_view.tool_changed.connect(lambda *_args: self.drawing_changed.emit())
        self._map_view.tool_message.connect(self.status_text)
        self._range_box.currentIndexChanged.connect(lambda *_args: self._on_range_mode_chosen())
        self._minimum_edit.editingFinished.connect(lambda *_args: self._on_range_typed())
        self._maximum_edit.editingFinished.connect(lambda *_args: self._on_range_typed())

    # ------------------------------------------------------------------ what is shown
    def current_result(self) -> Optional[falsecolor.RenderResult]:
        return self._render_result

    def empty_state(self) -> EmptyState:
        return self._empty_state

    def map_view(self) -> ImageView:
        return self._map_view

    def canvas(self) -> MapCanvas:
        return self._canvas

    def quantity_key(self) -> str:
        return self._map_key

    def set_side_visible(self, visible: bool) -> None:
        self._side_column.setVisible(bool(visible))

    def set_side_width(self, width: int) -> None:
        self._side_split.set_side_width(width)

    def show_empty(self, title: str, text: str = "", button_text: str = "", action: str = "") -> None:
        self._render_result = None
        self._empty_state.show_message(title, text, button_text, action)
        self._page_stack.setCurrentIndex(0)

    def show_loading(self, name: str) -> None:
        if self._render_result is None:
            self._empty_state.show_message("Making the map\u2026", str(name))
            self._page_stack.setCurrentIndex(0)
        else:
            self._caption_label.setText(f"Making the map of {name}\u2026")

    def show_result(self, result: falsecolor.RenderResult, areas=(), selected: int = -1) -> None:
        if self._render_result is None or self._render_result.path != result.path:
            self._map_view.set_shapes([])      # those of the image before; they are kept by the window
        self._render_result = result
        self._canvas.show_result(result)
        self.show_areas(areas, selected)
        height, width = result.rgb.shape[:2]
        name = Item(result.path).title if result.path else "image"
        share = 100.0 * result.stats.count / max(1, width * height)
        self._caption_label.setText(
            f"{name}    {self._quantity_title()}    {width} x {height} px    {share:.1f} % of pixels have data")
        note = result.range_note()
        self._notice_label.setText(note[:1].upper() + note[1:] + "." if note else "")
        self._notice_frame.setVisible(bool(note))
        self._sync_controls(result)
        self._page_stack.setCurrentIndex(1)

    def _show_numbers(self) -> None:
        """Statistics, histogram and box plot: of the selected area, else of the whole image."""
        result, index = self._render_result, self._map_view.selected_index()
        if result is None:
            return
        area = self.areas()[index] if index >= 0 else None
        if self._numbers_of is not None and self._numbers_of[0] is result and self._numbers_of[1:] == (area, index):
            return
        self._numbers_of = (result, area, index)
        self._numbers = falsecolor.of_area(result, area, f"area {index + 1}") if area is not None else result
        stats = self._numbers.stats
        self._stats_card.set_title(f"Statistics of area {index + 1}" if area is not None else
                                   "Statistics of the whole image" if self.areas() else
                                   "Statistics of the pixels with data")
        self._stat_strip.show_values(
            [stats.minimum, stats.p25, stats.median, stats.p75, stats.maximum, stats.mean, stats.std])
        self._draw_histogram()

    def shown_numbers(self) -> Optional[falsecolor.RenderResult]:
        """The result whose statistics and histogram are on screen (its ``area`` is "" for the whole image)."""
        return self._numbers

    def _draw_histogram(self) -> None:
        shown = on_screen(self._numbers)
        self._histogram_label.set_renderer(lambda w, h, dpi: falsecolor.histogram_image(shown, (w, h), dpi))

    def refresh_look(self) -> None:
        """Another theme."""
        if self._render_result is not None:
            self._canvas.show_result(self._render_result)
            self._draw_histogram()

    # ------------------------------------------------------------------ measured areas
    def areas(self) -> List[shapes.Shape]:
        return self._map_view.shapes()

    def show_areas(self, areas, selected: int = -1) -> None:
        """Show the areas of this image; what was changed or selected in another map arrives here."""
        areas = list(areas)
        if areas != self._map_view.shapes() or int(selected) != self._map_view.selected_index():
            self._map_view.set_shapes(areas, selected)
        self._fill_area_table()
        self._show_numbers()

    def show_whole_image(self) -> None:
        """Statistics and histogram of the whole image again; the areas stay."""
        self._map_view.select_shape(-1)

    def clear_areas(self) -> None:
        self._map_view.set_shapes([])
        self._on_areas_changed()

    def area_statistics(self) -> list:
        result = self._render_result
        return [shapes.area_stats(result.values, area) for area in self.areas()] if result is not None else []

    def _fill_area_table(self) -> None:
        """One row for the whole image, then one for every area. The marked row is the one shown below."""
        statistics = self.area_statistics()
        self._areas_card.setVisible(bool(statistics))
        self._syncing_controls = True
        try:
            rows = [("Whole image", self._render_result.stats)] if self._render_result is not None else []
            rows += [(f"Area {index}", stats) for index, stats in enumerate(statistics, start=1)]
            self._area_table.show_rows([[name, stats.mean, stats.minimum, stats.maximum, stats.std]
                                        for name, stats in rows])
            self._area_table.setCurrentCell(self._map_view.selected_index() + 1, 0)
        finally:
            self._syncing_controls = False
        self._remove_button.setEnabled(self._map_view.selected_index() >= 0)

    def _on_areas_changed(self) -> None:
        self._fill_area_table()
        self._show_numbers()
        result = self._render_result
        if result is not None and result.path is not None:
            self.areas_changed.emit(str(result.path), self.areas())

    def _on_area_selected(self, index: int) -> None:
        self._syncing_controls, before = True, self._syncing_controls
        try:
            if int(index) + 1 < int(self._area_table.rowCount()):      # a new area gets its row in a moment
                self._area_table.setCurrentCell(int(index) + 1, 0)
        finally:
            self._syncing_controls = before
        self._remove_button.setEnabled(int(index) >= 0)
        self._show_numbers()
        if self._render_result is not None and self._render_result.path is not None:
            self.area_selected.emit(str(self._render_result.path), int(index))
        self.drawing_changed.emit()

    def _on_area_row(self, row, _column=0, _previous_row=-1, _previous_column=0) -> None:
        if not self._syncing_controls:
            self._map_view.select_shape(int(row) - 1)          # the first row is the whole image

    def _quantity_title(self) -> str:
        result = self._render_result
        if result is None:
            return ""
        return result.settings.title or photobiology.QUANTITIES[result.key].legacy_name

    # ------------------------------------------------------------------ range and scale
    def _sync_controls(self, result: falsecolor.RenderResult) -> None:
        """Make the controls say what the map on screen uses."""
        self._syncing_controls = True
        try:
            fixed = result.settings.range_mode != "auto"
            self._range_box.setCurrentIndex(RANGE_FIXED if fixed else RANGE_FIT)
            self._shown_range = (_number_text(result.vmin), _number_text(result.vmax))
            self._minimum_edit.setText(self._shown_range[0])
            self._maximum_edit.setText(self._shown_range[1])
            self._minimum_edit.setEnabled(fixed)
            self._maximum_edit.setEnabled(fixed)
        finally:
            self._syncing_controls = False

    def choose_range(self, fit: bool, minimum: Optional[float] = None, maximum: Optional[float] = None) -> bool:
        """Change the range of the map on screen. Returns False when the values cannot be used."""
        result = self._render_result
        if result is None:
            return False
        settings = result.settings.copy()
        if fit:
            settings.range_mode = "auto"
        elif minimum is None or maximum is None:
            # back to a fixed scale: the saved tick list if there is one, else the range now on screen
            if len(settings.ticks) >= 2:
                settings.range_mode = "ticks"
            else:
                settings.range_mode = "min-max"
                settings.vmin, settings.vmax = float(_number_text(result.vmin)), float(_number_text(result.vmax))
        else:
            if not maximum > minimum:
                self.status_text.emit("The maximum of the range must be larger than the minimum.")
                self._sync_controls(result)
                return False
            if settings.scale == "log" and minimum <= 0:
                self.status_text.emit("A logarithmic scale needs a minimum above zero.")
                self._sync_controls(result)
                return False
            settings.range_mode = "min-max"
            settings.vmin, settings.vmax = float(minimum), float(maximum)
        self.settings_changed.emit(self._map_key, settings)
        return True

    def choose_log_scale(self, logarithmic: bool) -> None:
        result = self._render_result
        if result is None:
            return
        settings = result.settings.copy()
        settings.scale = "log" if logarithmic else "linear"
        self.settings_changed.emit(self._map_key, settings)

    def _on_range_mode_chosen(self) -> None:
        if not self._syncing_controls:
            self.choose_range(fit=int(self._range_box.currentIndex()) == RANGE_FIT)

    def _on_range_typed(self) -> None:
        if self._syncing_controls or self._render_result is None:
            return
        typed = (str(self._minimum_edit.text()).strip(), str(self._maximum_edit.text()).strip())
        if typed == self._shown_range:
            return  # the field only lost the focus; nothing was changed
        minimum, maximum = _parse_number(typed[0]), _parse_number(typed[1])
        if minimum is None or maximum is None:
            self.status_text.emit("Type a number for the minimum and the maximum of the range.")
            self._sync_controls(self._render_result)
            return
        self.choose_range(False, minimum, maximum)

    def _on_hover(self, x: float, y: float) -> None:
        result = self._render_result
        if x < 0 or result is None:
            self.status_text.emit("")
            return
        column, row = int(x), int(y)
        if not (0 <= row < result.values.shape[0] and 0 <= column < result.values.shape[1]):
            return
        value = float(result.values[row, column])
        text = "no data (masked)" if value != value else falsecolor.format_number(value)
        self.status_text.emit(f"x {column}, y {row}    {self._quantity_title()}: {text}")

    # ----------------------------------------------------------- saving
    def _ask_path(self, title: str, file_name: str, filters: str, default_suffix: str) -> str:
        result = self._render_result
        folder = str(result.path.parent) if (result is not None and result.path) else ""
        path, selected = QtWidgets.QFileDialog.getSaveFileName(self, title, os.path.join(folder, file_name), filters)
        return _with_suffix(path, selected, default_suffix) if path else ""

    def _file_stem(self) -> str:
        result = self._render_result
        stem = result.path.stem if result.path else "image"
        return f"{stem}_{result.legacy_name}"

    def _run_save(self, title: str, file_name: str, filters: str, suffix: str, action) -> None:
        if self._render_result is None:
            return
        path = self._ask_path(title, file_name, filters, suffix)
        if not path:
            return
        try:
            saved = action(path)
        except (OSError, ValueError, imio.ImageError) as exc:
            log.exception("Could not save %s", path)
            QtWidgets.QMessageBox.warning(self, "The file was not saved", str(exc))
            return
        self.status_text.emit(f"Saved: {saved}")

    def save_map(self) -> None:
        result = self._render_result
        if result is not None:
            self._run_save("Save the false-color map", result.file_name(),
                           MASKED_MAP_FILTERS if result.masked else MAP_FILTERS, ".png" if result.masked else ".jpg",
                           self.save_map_to)

    def save_view(self) -> None:
        self._run_save("Save the canvas as it is on screen", self._file_stem() + "_view.png",
                       "PNG image (*.png);;JPEG image (*.jpg)", ".png", self.save_view_to)

    def save_bar(self) -> None:
        self._run_save("Save the color bar", self._file_stem() + "_cb.png", FIGURE_FILTERS, ".png", self.save_bar_to)

    def save_histogram(self) -> None:
        """The histogram on screen: of the whole image or of the selected area."""
        area = self._numbers.area if self._numbers is not None else ""
        self._run_save(f"Save the histogram of {area or 'the whole image'}",
                       self._file_stem() + ("_" + area.replace(" ", "") if area else "") + "_HB.png",
                       FIGURE_FILTERS, ".png", self.save_histogram_to)

    def save_statistics(self) -> None:
        self._run_save("Save the statistics", self._file_stem() + "_stat.csv",
                       "CSV table (*.csv);;Excel workbook (*.xlsx)", ".csv", self.save_statistics_to)

    def save_map_to(self, path) -> Path:
        return falsecolor.save_map(self._render_result, path)

    def save_view_to(self, path) -> Path:
        """What the canvas shows now: this zoom, with the measured areas and the color bar."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self._canvas.picture().save(str(path), "JPG" if path.suffix.lower() in (".jpg", ".jpeg") else "PNG") is False:
            raise OSError(f"{path} could not be written.")
        return path

    def save_bar_to(self, path) -> Path:
        result = self._render_result
        thick = int(falsecolor.colorbar_thickness(result)) + 6
        size = (thick, 600) if result.settings.orientation == "vertical" else (800, thick)
        return falsecolor.save_figure(falsecolor.colorbar_figure(result, size, 100.0), path, result.settings.export_dpi)

    def save_histogram_to(self, path) -> Path:
        result = self._numbers
        return falsecolor.save_figure(falsecolor.histogram_figure(result, (820, 440), 100.0), path,
                                      result.settings.export_dpi)

    def save_statistics_to(self, path) -> Path:
        result = self._render_result
        folder = result.path.parent.name if result.path else ""
        rows = [falsecolor.stats_row(result, folder)]
        rows += [falsecolor.stats_row(result, folder, f"area {index}", stats)
                 for index, stats in enumerate(self.area_statistics(), start=1)]
        return falsecolor.save_statistics(path, rows)


# --------------------------------------------------------------------------
class ComparePanel(QtWidgets.QWidget):
    """Two images side by side on one color scale, and the change from A to B."""

    status_text = Signal(str)
    choice_changed = Signal()               # other images, another map or another kind of change were chosen
    action_requested = Signal(str)

    MODES = (("Difference (B - A)", compare.DIFFERENCE), ("Ratio (B / A)", compare.RATIO))
    NAMES = ("Min", "25th", "Median", "75th", "Max", "Mean", "SD")

    def __init__(self, parent=None):
        super().__init__(parent)
        self._comparison: Optional[compare.Comparison] = None
        self._filling = False
        self._first_box, self._second_box = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        self._map_box, self._mode_box = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        for key, quantity in photobiology.QUANTITIES.items():
            self._map_box.addItem(quantity.menu_text, key)
        for text, mode in self.MODES:
            self._mode_box.addItem(text, mode)
        choices = QtWidgets.QHBoxLayout()
        choices.setSpacing(6)
        for name, box, stretch in (("A", self._first_box, 2), ("B", self._second_box, 2), ("Map", self._map_box, 1),
                                   ("Change", self._mode_box, 1)):
            choices.addWidget(hint_label(name, "field", wrap=False))
            box.setMinimumWidth(90)
            choices.addWidget(box, stretch)
            box.currentIndexChanged.connect(lambda *_args: self._on_choice())
        self._save_button = make_button("Save\u2026", "", "The three pictures with their color bars, as one image")
        self._save_button.clicked.connect(lambda *_args: self.save())
        choices.addWidget(self._save_button)

        self._canvases, self._head_labels = [], []
        pictures = QtWidgets.QHBoxLayout()
        pictures.setSpacing(8)
        for index in range(3):
            canvas = MapCanvas()
            canvas.setMinimumSize(150, 160)
            head = hint_label("", "section", wrap=False)
            head.setMinimumWidth(1)
            column = QtWidgets.QVBoxLayout()
            column.setSpacing(4)
            column.addWidget(head)
            column.addWidget(canvas, 1)
            pictures.addLayout(column, 1)
            canvas.map_view().hovered.connect(lambda x, y, which=index: self._on_hover(which, x, y))
            self._canvases.append(canvas)
            self._head_labels.append(head)
        self._note_label = hint_label("")
        self._table = numbers_table(["", *self.NAMES], rows=3)
        content = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(content)
        layout.setContentsMargins(8, 6, 8, 8)
        layout.setSpacing(8)
        layout.addLayout(choices)
        layout.addLayout(pictures, 1)
        layout.addWidget(self._note_label)
        layout.addWidget(self._table)

        self._empty_state = EmptyState()
        self._empty_state.action_requested.connect(self.action_requested)
        self._page_stack = QtWidgets.QStackedWidget()
        self._page_stack.addWidget(self._empty_state)
        self._page_stack.addWidget(content)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self._page_stack)

    # ------------------------------------------------------------------ what to compare
    def set_files(self, files, first: int = 0, second: int = 1, key: str = "melanopic") -> None:
        """``files``: (title, path) of every HDR image that can be chosen."""
        self._filling = True
        try:
            for box, index in ((self._first_box, first), (self._second_box, second)):
                box.clear()
                for title, path in files:
                    box.addItem(title, str(path))
                box.setCurrentIndex(min(max(0, int(index)), len(files) - 1))
            self._map_box.setCurrentIndex(max(0, list(photobiology.QUANTITIES).index(key)))
        finally:
            self._filling = False

    def choice(self) -> tuple:
        """(file A, file B, quantity, mode)"""
        return (str(self._first_box.currentData() or ""), str(self._second_box.currentData() or ""),
                str(self._map_box.currentData()), str(self._mode_box.currentData()))

    def choose_mode(self, mode: str) -> None:
        self._mode_box.setCurrentIndex([entry[1] for entry in self.MODES].index(mode))

    def _on_choice(self) -> None:
        if not self._filling:
            self.choice_changed.emit()

    # ------------------------------------------------------------------ what is shown
    def show_empty(self, title: str, text: str = "", button_text: str = "", action: str = "") -> None:
        self._comparison = None
        self._empty_state.show_message(title, text, button_text, action)
        self._page_stack.setCurrentIndex(0)

    def show_loading(self) -> None:
        if self._comparison is None:
            self._empty_state.show_message("Comparing\u2026", "")
            self._page_stack.setCurrentIndex(0)
        else:
            self._note_label.setText("Comparing\u2026")

    def comparison(self) -> Optional[compare.Comparison]:
        return self._comparison

    def _results(self) -> tuple:
        shown = self._comparison
        return shown.first, shown.second, shown.change

    def show_comparison(self, comparison: compare.Comparison) -> None:
        self._comparison = comparison
        rows = []
        change = "B / A" if comparison.mode == compare.RATIO else "B - A"
        names = [f"A: {self._first_box.currentText()}", f"B: {self._second_box.currentText()}", f"Change: {change}"]
        for canvas, head, result, name in zip(self._canvases, self._head_labels, self._results(), names):
            canvas.show_result(result)
            head.setText(name)
            head.setToolTip(name)
            stats = result.stats
            rows.append([name.split(":")[0], stats.minimum, stats.p25, stats.median, stats.p75, stats.maximum,
                         stats.mean, stats.std])
        self._table.show_rows(rows)
        self._note_label.setText("The images have different sizes, so B was scaled to the size of A."
                                 if comparison.resized else "")
        self._note_label.setVisible(bool(comparison.resized))
        self._page_stack.setCurrentIndex(1)

    def refresh_look(self) -> None:
        if self._comparison is not None:
            for canvas, result in zip(self._canvases, self._results()):
                canvas.show_result(result)

    def zoom(self, how: str) -> None:
        for canvas in self._canvases:
            getattr(canvas.map_view(), how)()

    def _on_hover(self, _which: int, x: float, y: float) -> None:
        """The value of all three pictures at the same spot."""
        if x < 0 or self._comparison is None:
            self.status_text.emit("")
            return
        column, row = int(x), int(y)
        texts = []
        for name, result in zip(("A", "B", "change"), self._results()):
            if not (0 <= row < result.values.shape[0] and 0 <= column < result.values.shape[1]):
                return
            value = float(result.values[row, column])
            texts.append(f"{name}: " + ("no data" if value != value else falsecolor.format_number(value)))
        self.status_text.emit(f"x {column}, y {row}    " + "    ".join(texts))

    def save(self) -> None:
        if self._comparison is None:
            return
        first = self._comparison.first.path
        name = f"compare_{self._comparison.first.legacy_name}.png"
        path, selected = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save the comparison", str((first.parent if first else Path()) / name),
            "PNG image (*.png);;JPEG image (*.jpg)")
        if not path:
            return
        try:
            saved = self.save_to(_with_suffix(path, selected, ".png"))
        except (OSError, imio.ImageError) as exc:
            QtWidgets.QMessageBox.warning(self, "The file was not saved", str(exc))
            return
        self.status_text.emit(f"Saved: {saved}")

    def save_to(self, path) -> Path:
        names = (str(self._first_box.currentText()), str(self._second_box.currentText()))
        return compare.save_comparison(self._comparison, path, names)
