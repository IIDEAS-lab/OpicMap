"""The plot settings window.

On the left are its pages in two groups: "All plots" (text, color bar, ticks,
histogram, box plot, saving), which count for every map, and "One map" (title,
range, colors), with a box to choose which map. On the right is a preview that
follows every change.

The pages are generated from the field descriptions of
:class:`opicmap.core.plotsettings.PlotSettings`: one editor per field, chosen
by the field's type. A new field in that class appears here by itself.
"""
from __future__ import annotations

import dataclasses
import logging
from typing import Dict

import numpy as np

from ..core import falsecolor, photobiology, plotsettings
from ..core.plotsettings import MAP_FIELDS, PAGES_FOR_ALL, PAGES_FOR_MAP, PlotSettings
from .qt import Qt, QtCore, QtGui, QtWidgets, Signal
from .widgets import Card, FigureLabel, hint_label, make_button

log = logging.getLogger(__name__)


def _text_color_for(background: str) -> str:
    """Black or white, whichever is readable on ``background``."""
    red, green, blue = falsecolor._hex_to_rgb(background)
    return "#000000" if (0.299 * red + 0.587 * green + 0.114 * blue) > 150 else "#FFFFFF"


def sample_values(key: str, settings: PlotSettings) -> np.ndarray:
    """Made-up pixels for the preview of a map that is not open: two bright areas on a darker room."""
    ranges = {"mp_ratio": (0.6, 1.35), "cct": (3200.0, 9500.0)}
    low, high = ranges.get(key, (15.0, 4000.0))
    if settings.range_mode == "ticks" and len(settings.ticks) >= 2:
        low, high = settings.ticks[0], settings.ticks[-1]
    y, x = np.mgrid[0:200, 0:300] / 200.0
    light = 0.18 + 0.25 * x / 1.5 + 0.55 * np.exp(-((x - 0.45) ** 2 + (y - 0.35) ** 2) / 0.05)
    light = np.clip(light + 0.3 * np.exp(-((x - 1.1) ** 2 + (y - 0.6) ** 2) / 0.02) + 0.04 * np.sin(60 * x * y), 0.02, 1)
    if key in ranges:
        return (low + (high - low) * light).astype(np.float32)
    return (low * (high / low) ** light).astype(np.float32)


class PlotSettingsDialog(QtWidgets.QDialog):
    applied = Signal(object)  # {quantity: PlotSettings} of all maps, emitted by the Apply button

    def __init__(self, key: str, settings: Dict[str, PlotSettings], parent=None, page: str = "", values=None):
        """``settings``: those of every quantity; ``values``: {quantity: map values} of the open maps, for the preview."""
        super().__init__(parent)
        self.setWindowTitle("Plot settings")
        self._quantity_key = key if key in settings else next(iter(settings))
        self._all_settings = {name: entry.copy() for name, entry in settings.items()}
        self._open_values = dict(values or {})
        self._field_editors = {}            # field name -> (read function, write function)
        self._filling = True
        self._page_names = []               # in the order of the pages; "" for a heading of the list

        self._page_list = QtWidgets.QListWidget()
        self._page_list.setObjectName("pages")
        self._page_list.setFixedWidth(178)
        self._page_stack = QtWidgets.QStackedWidget()
        self._map_box = QtWidgets.QComboBox()
        for name in settings:
            self._map_box.addItem(photobiology.QUANTITIES[name].menu_text, name)
        self._map_box.setCurrentIndex(self._map_box.findData(self._quantity_key))
        shown = self._all_settings[self._quantity_key]
        for heading, pages in (("All plots", PAGES_FOR_ALL), ("One map", PAGES_FOR_MAP)):
            self._add_heading(heading)
            for name, text in pages.items():
                self._add_page(name, text, shown)
        self._page_list.currentRowChanged.connect(self._on_page)
        self._map_box.currentIndexChanged.connect(lambda *_args: self._on_map_chosen())

        self._map_row = QtWidgets.QWidget()
        map_layout = QtWidgets.QHBoxLayout(self._map_row)
        map_layout.setContentsMargins(0, 0, 0, 0)
        map_layout.addWidget(hint_label("Map", "field", wrap=False))
        map_layout.addWidget(self._map_box, 1)
        middle = QtWidgets.QVBoxLayout()
        middle.setSpacing(8)
        self._page_title = QtWidgets.QLabel("")
        self._page_title.setProperty("role", "section")
        self._page_text = hint_label("")
        middle.addWidget(self._page_title)
        middle.addWidget(self._page_text)
        middle.addWidget(self._map_row)
        middle.addWidget(self._page_stack, 1)

        preview = Card("Preview")
        self._bar_preview = FigureLabel(110)
        self._histogram_preview = FigureLabel(210)
        preview.body().addWidget(self._bar_preview, 1)
        preview.body().addWidget(self._histogram_preview, 3)
        preview.setMinimumWidth(300)
        self._preview_timer = QtCore.QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(200)
        self._preview_timer.timeout.connect(self._draw_preview)

        columns = QtWidgets.QHBoxLayout()
        columns.setSpacing(12)
        columns.addWidget(self._page_list)
        columns.addLayout(middle, 5)
        columns.addWidget(preview, 5)

        presets = QtWidgets.QHBoxLayout()
        for text, look, tip in (
                ("Modern style", "modern", "Quiet text and palettes whose lightness follows the value, for all maps"),
                ("Classic style", "classic", "The look of the old application, for all maps")):
            button = make_button(text, "quiet", tip)
            button.clicked.connect(lambda *_args, chosen=look: self.load_style(chosen))
            presets.addWidget(button)
        import_button = make_button("Import an old settings file\u2026", "quiet",
                                    "A PlotSetting_....txt file of the old application, for the chosen map")
        import_button.clicked.connect(lambda *_args: self._import_legacy_file())
        presets.addWidget(import_button)
        presets.addStretch(1)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel | QtWidgets.QDialogButtonBox.Apply)
        buttons.button(QtWidgets.QDialogButtonBox.Ok).setProperty("kind", "primary")
        buttons.button(QtWidgets.QDialogButtonBox.Apply).setToolTip("Use the settings and keep this window open")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QtWidgets.QDialogButtonBox.Apply).clicked.connect(
            lambda *_args: self.applied.emit(self.read_all()))
        presets.addWidget(buttons)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)
        layout.addLayout(columns, 1)
        layout.addLayout(presets)
        self.resize(980, 620)
        self._filling = False
        self.show_page(page or "Text and background")
        self._draw_preview()

    # ------------------------------------------------------------------ pages
    def _add_heading(self, text: str) -> None:
        entry = QtWidgets.QListWidgetItem(text)
        entry.setSizeHint(QtCore.QSize(10, 34))
        entry.setFlags(Qt.NoItemFlags)
        self._page_list.addItem(entry)
        self._page_names.append("")

    def _add_page(self, name: str, text: str, settings: PlotSettings) -> None:
        entry = QtWidgets.QListWidgetItem("   " + name)
        entry.setSizeHint(QtCore.QSize(10, 30))
        self._page_list.addItem(entry)
        page = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(page)
        form.setContentsMargins(0, 4, 10, 4)
        form.setVerticalSpacing(8)
        for item in dataclasses.fields(PlotSettings):
            if item.metadata["group"] != name:
                continue
            editor = self._make_editor(item, getattr(settings, item.name))
            tip = item.metadata.get("tip")
            if tip:
                editor.setToolTip(tip)
            form.addRow(item.metadata["label"], editor)
        scroll = QtWidgets.QScrollArea()           # long pages scroll on a small screen
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(page)
        self._page_stack.addWidget(scroll)
        self._page_names.append(name)

    def show_page(self, name: str) -> None:
        if name in self._page_names:
            self._page_list.setCurrentRow(self._page_names.index(name))

    def page_name(self) -> str:
        row = int(self._page_list.currentRow())
        return self._page_names[row] if 0 <= row < len(self._page_names) else ""

    def _on_page(self, row) -> None:
        name = self._page_names[int(row)] if 0 <= int(row) < len(self._page_names) else ""
        if not name:
            return
        self._page_stack.setCurrentIndex([entry for entry in self._page_names if entry].index(name))
        for_map = name in PAGES_FOR_MAP
        self._page_title.setText(name)
        self._page_text.setText(PAGES_FOR_MAP[name] if for_map else PAGES_FOR_ALL[name] + " Used by all maps.")
        self._map_row.setVisible(for_map)

    # ------------------------------------------------------------------ settings
    def read_settings(self) -> PlotSettings:
        """What the editors say, for the map that is chosen."""
        data = {name: read() for name, (read, _write) in self._field_editors.items()}
        return PlotSettings.from_dict(data, base=self._all_settings[self._quantity_key])

    def read_all(self) -> Dict[str, PlotSettings]:
        """The settings of every map: their own titles, ranges and colors, and one look."""
        shown = self.read_settings()
        result = {key: entry.copy().take(shown, "all") for key, entry in self._all_settings.items()}
        result[self._quantity_key] = shown
        return result

    def show_settings(self, settings: PlotSettings) -> None:
        self._filling = True
        try:
            for name, (_read, write) in self._field_editors.items():
                write(getattr(settings, name))
        finally:
            self._filling = False
        self._preview_timer.start()

    def choose_map(self, key: str) -> None:
        self._map_box.setCurrentIndex(self._map_box.findData(key))

    def _on_map_chosen(self) -> None:
        """Keep what was typed for the map before, and show the one that is chosen now."""
        self._all_settings = self.read_all()
        self._quantity_key = str(self._map_box.currentData())
        self.show_settings(self._all_settings[self._quantity_key])

    def load_style(self, look: str) -> None:
        self._all_settings = {key: plotsettings.default_settings(key, look) for key in self._all_settings}
        self.show_settings(self._all_settings[self._quantity_key])

    def _import_legacy_file(self) -> None:
        path, _selected = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open an old PlotSetting file", "", "Text files (*.txt);;All files (*)")
        if not path:
            return
        try:
            legacy = plotsettings.read_legacy_file(path)
            self.show_settings(plotsettings.from_legacy(legacy, base=self.read_settings()))
        except (OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Settings file", f"This file could not be read: {exc}")

    # ------------------------------------------------------------------ preview
    def _on_edit(self) -> None:
        if not self._filling:
            self._preview_timer.start()

    def _draw_preview(self) -> None:
        settings = self.read_settings()
        values = self._open_values.get(self._quantity_key)
        if values is None:
            values = sample_values(self._quantity_key, settings)
        step = max(1, int(np.sqrt(values.size / 150000.0)))
        try:
            result = falsecolor.render_values(values[::step, ::step], self._quantity_key, settings)
        except ValueError as exc:                    # half-typed numbers, for example a maximum below the minimum
            log.info("No preview: %s", exc)
            return
        flat = falsecolor.with_settings(result, settings.copy())
        flat.settings.orientation = "horizontal"     # the preview is wide, not high
        self._bar_preview.set_renderer(lambda w, h, dpi: falsecolor.colorbar_image(flat, (w, h), dpi * 0.9))
        self._histogram_preview.set_renderer(lambda w, h, dpi: falsecolor.histogram_image(result, (w, h), dpi))

    # ------------------------------------------------------------------ editors
    def _make_editor(self, item, value):
        meta = item.metadata
        kind = meta.get("kind", "")
        name = item.name
        changed = None
        if isinstance(value, bool):
            editor = QtWidgets.QCheckBox()
            changed = editor.toggled
            read, write = (lambda: bool(editor.isChecked())), (lambda v: editor.setChecked(bool(v)))
        elif kind == "color":
            editor, read, write = self._make_color_editor()
        elif kind == "numbers":
            editor = QtWidgets.QLineEdit()
            editor.setPlaceholderText("for example 10, 100, 1000")
            changed = editor.editingFinished
            read = lambda: self._parse_numbers(editor.text())                             # noqa: E731
            write = lambda v: editor.setText(", ".join(f"{number:g}" for number in v))    # noqa: E731
        elif kind == "palette" or meta.get("choices"):
            editor = QtWidgets.QComboBox()
            editor.addItems(falsecolor.available_palettes() if kind == "palette" else
                            falsecolor.available_fonts() if kind == "font" else list(meta["choices"]))
            if kind in ("palette", "font"):
                editor.setMaxVisibleItems(18)
            if kind == "font":                             # each name is written in its own font
                for index in range(editor.count()):
                    editor.setItemData(index, QtGui.QFont(str(editor.itemText(index)), 10), Qt.FontRole)
            changed = editor.currentIndexChanged

            def write(v):
                index = editor.findText(str(v))
                if index < 0 and kind == "font":           # chosen on another computer: keep it
                    editor.addItem(str(v))
                    index = editor.findText(str(v))
                if index >= 0:
                    editor.setCurrentIndex(index)

            def read():
                return str(editor.currentText())
        elif isinstance(value, int):
            editor = QtWidgets.QSpinBox()
            editor.setRange(int(meta.get("minimum", 0)), int(meta.get("maximum", 1000000)))
            changed = editor.valueChanged
            read, write = (lambda: int(editor.value())), (lambda v: editor.setValue(int(v)))
        elif isinstance(value, float):
            editor = QtWidgets.QDoubleSpinBox()
            editor.setDecimals(int(meta.get("decimals", 2)))
            editor.setRange(float(meta.get("minimum", -1e12)), float(meta.get("maximum", 1e12)))
            editor.setSingleStep(0.5)
            changed = editor.valueChanged
            read, write = (lambda: float(editor.value())), (lambda v: editor.setValue(float(v)))
        else:
            editor = QtWidgets.QLineEdit()
            changed = editor.editingFinished
            read, write = (lambda: str(editor.text())), (lambda v: editor.setText(str(v)))
        write(value)
        if changed is not None:
            changed.connect(lambda *_args: self._on_edit())
        if name in MAP_FIELDS and isinstance(editor, QtWidgets.QLineEdit):
            editor.setMinimumWidth(180)
        self._field_editors[name] = (read, write)
        return editor

    def _make_color_editor(self) -> tuple:
        button = QtWidgets.QPushButton()
        button.setFixedWidth(110)
        state = {"color": "#000000"}

        def write(value) -> None:
            color = state["color"] = str(value)
            button.setText(color)
            button.setStyleSheet(f"background-color: {color}; color: {_text_color_for(color)};")

        def choose() -> None:
            chosen = QtWidgets.QColorDialog.getColor(QtGui.QColor(state["color"]), self, "Choose a color")
            if chosen.isValid():
                write(chosen.name())
                self._on_edit()

        button.clicked.connect(lambda *_args: choose())
        return button, (lambda: state["color"]), write

    @staticmethod
    def _parse_numbers(text) -> list:
        numbers = []
        for part in str(text).replace(";", ",").split(","):
            try:
                numbers.append(float(part.strip()))
            except ValueError:
                continue
        return numbers
