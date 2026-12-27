"""The windows for light at the eye, calibration with a light meter, and the report.

Like the other dialogs they only collect what the user chooses and show
numbers that the core calculates.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import List, Optional

import numpy as np

from ..core import eye, falsecolor, hdr, imio, meter, photobiology, report, shapes
from ..core.photobiology import Calibration
from .image_view import ImageView
from .qt import QtCore, QtWidgets, Signal
from .widgets import Card, StatStrip, hint_label, make_button

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# light at the eye
# --------------------------------------------------------------------------
@dataclass
class EyeData:
    """What the dialog needs; prepared in the background."""

    path: Path
    title: str
    picture: np.ndarray             # RGB, may be smaller than the image
    image: eye.EyeImage
    settings: eye.EyeSettings
    found: bool                     # the circle comes from the image (or from the user), not from a guess
    calibration: Calibration


def prepare_eye(path, title: str, calibration: Calibration, settings: Optional[eye.EyeSettings], cache) -> EyeData:
    image = cache.read(path)
    found = settings is not None
    if settings is None:
        settings, found = eye.default_settings(image)
    return EyeData(Path(path), title, imio.to_rgb(hdr.quick_preview(image, 1000)), eye.EyeImage(image, calibration),
                   settings, found, calibration)


class EyeDialog(QtWidgets.QDialog):
    """The circle of the fisheye view, its lens, and the light that arrives at the eye."""

    save_requested = Signal(object)         # EyeResult

    def __init__(self, data: EyeData, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Light at the eye: {data.title}")
        self._data = data
        self._filling = True
        self._result: Optional[eye.EyeResult] = None
        height, width = data.image.shape
        self._scale = data.picture.shape[1] / float(width)

        self._view = ImageView()
        self._view.set_image(data.picture)
        self._view.setMinimumSize(380, 300)

        lens = Card("Fisheye view")
        self._note_label = hint_label("")
        self._projection_box = QtWidgets.QComboBox()
        for name, text in eye.PROJECTIONS.items():
            self._projection_box.addItem(text, name)
        self._projection_box.setToolTip("How the lens maps angles to the image. It is in the data sheet of the lens.")
        self._view_box = self._number(10.0, 180.0, 1, " \u00b0")
        self._view_box.setToolTip("The angle from one edge of the circle to the opposite edge.")
        self._x_box = self._number(-float(width), 2.0 * width, 0, " px")
        self._y_box = self._number(-float(height), 2.0 * height, 0, " px")
        self._radius_box = self._number(8.0, 2.0 * max(width, height), 0, " px")
        form = QtWidgets.QFormLayout()
        form.addRow("Projection", self._projection_box)
        form.addRow("Field of view", self._view_box)
        form.addRow("Center x", self._x_box)
        form.addRow("Center y", self._y_box)
        form.addRow("Radius", self._radius_box)
        lens.body().addWidget(self._note_label)
        lens.body().addLayout(form)

        light = Card("Light at the eye")
        self._numbers = StatStrip(["Illuminance (lx)", "Melanopic EDI (lx)", "Equivalent melanopic lux",
                                   "Melanopic DER"], columns=2)
        self._advice_label = hint_label("")
        self._limits_label = hint_label(
            "This counts for a fisheye image taken at the position of the eye. Parts of the view that the image does "
            "not show count as dark, and overexposed or masked spots make the result too low.")
        light.body().addWidget(self._numbers)
        light.body().addWidget(self._advice_label)
        light.body().addWidget(self._limits_label)

        side = QtWidgets.QVBoxLayout()
        side.setSpacing(10)
        side.addWidget(lens)
        side.addWidget(light)
        side.addStretch(1)
        side_widget = QtWidgets.QWidget()
        side_widget.setFixedWidth(340)
        side_widget.setLayout(side)
        side.setContentsMargins(0, 0, 0, 0)
        columns = QtWidgets.QHBoxLayout()
        columns.setSpacing(12)
        columns.addWidget(self._view, 1)
        columns.addWidget(side_widget)

        save_button = make_button("Save the numbers\u2026", "quiet")
        save_button.clicked.connect(lambda *_args: self.save_requested.emit(self._result))
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.button(QtWidgets.QDialogButtonBox.Ok).setProperty("kind", "primary")
        buttons.button(QtWidgets.QDialogButtonBox.Ok).setText("Keep for the report")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        bottom = QtWidgets.QHBoxLayout()
        bottom.addWidget(save_button)
        bottom.addStretch(1)
        bottom.addWidget(buttons)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.addLayout(columns, 1)
        layout.addLayout(bottom)
        self.resize(960, 640)

        self._timer = QtCore.QTimer(self)           # a short pause, so that dragging the circle stays smooth
        self._timer.setSingleShot(True)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._measure)
        self._note_label.setText(
            "The yellow circle has to follow the edge of the fisheye view. Drag it, or type the numbers."
            if data.found else
            "The edge of the fisheye view was not found in this image. Drag the yellow circle and its squares until it "
            "follows the edge, or type the numbers.")
        self.show_settings(data.settings)
        self._projection_box.currentIndexChanged.connect(lambda *_args: self._on_numbers())
        for box in (self._view_box, self._x_box, self._y_box, self._radius_box):
            box.valueChanged.connect(lambda *_args: self._on_numbers())
        self._view.shapes_changed.connect(self._on_circle)
        self._measure()

    @staticmethod
    def _number(low: float, high: float, decimals: int, unit: str):
        box = QtWidgets.QDoubleSpinBox()
        box.setDecimals(int(decimals))
        box.setRange(float(low), float(high))
        box.setSuffix(unit)
        return box

    # ------------------------------------------------------------------
    def view(self) -> ImageView:
        return self._view

    def measured(self) -> Optional[eye.EyeResult]:
        return self._result

    def read_settings(self) -> eye.EyeSettings:
        return eye.EyeSettings(float(self._x_box.value()), float(self._y_box.value()), float(self._radius_box.value()),
                               str(self._projection_box.currentData()), float(self._view_box.value()))

    def show_settings(self, settings: eye.EyeSettings) -> None:
        self._filling = True
        try:
            self._projection_box.setCurrentIndex(self._projection_box.findData(settings.projection))
            self._view_box.setValue(settings.field_of_view)
            self._show_circle_numbers(settings)
            self._draw_circle(settings)
        finally:
            self._filling = False

    def _show_circle_numbers(self, settings: eye.EyeSettings) -> None:
        self._x_box.setValue(settings.center_x)
        self._y_box.setValue(settings.center_y)
        self._radius_box.setValue(settings.radius)

    def _draw_circle(self, settings: eye.EyeSettings) -> None:
        circle = shapes.Shape.make("circle", (settings.center_x, settings.center_y, settings.radius))
        self._view.set_shapes([circle.scaled(self._scale, self._scale)], 0)

    def _on_numbers(self) -> None:
        if not self._filling:
            self._draw_circle(self.read_settings())
            self._timer.start()

    def _on_circle(self) -> None:
        """The circle was dragged."""
        circle = self._view.current_shape()
        if circle is None:                          # the Delete key: this circle cannot be removed
            self._draw_circle(self.read_settings())
            return
        x, y, radius = (value / self._scale for value in circle.data)
        self._filling = True
        try:
            self._show_circle_numbers(replace(self.read_settings(), center_x=x, center_y=y, radius=radius))
        finally:
            self._filling = False
        self._timer.start()

    def _measure(self) -> None:
        self._result = result = self._data.image.measure(self.read_settings())
        self._numbers.show_values([result.illuminance, result.edi, result.eml, f"{result.der:.2f}"])
        text = eye.advice(result, not self._data.calibration.is_identity())
        if result.coverage < 0.995:
            text += f" The image shows {100.0 * result.coverage:.0f} % of this view."
        self._advice_label.setText(text)


# --------------------------------------------------------------------------
# calibration with a light meter
# --------------------------------------------------------------------------
@dataclass
class MeterData:
    title: str
    luminances: List[float]                     # mean photopic value of each measured area
    illuminance: Optional[float]                # light at the eye, when its circle is known
    calibration: Calibration


def prepare_meter(path, title: str, calibration: Calibration, areas, settings: Optional[eye.EyeSettings],
                  cache) -> MeterData:
    image = cache.read(path)
    photopic = photobiology.compute_quantity(image, "photopic", calibration)
    lux = eye.light_at_eye(image, calibration, settings).illuminance if settings is not None else None
    return MeterData(title, [shapes.area_stats(photopic, area).mean for area in areas], lux, calibration)


class MeterDialog(QtWidgets.QDialog):
    """Readings of a light meter next to the values of the maps, and the factor between them."""

    def __init__(self, data: MeterData, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Calibrate with a light meter: {data.title}")
        self._data = data
        self._rows = []                         # (name, value of the map, editor, label of the difference)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 14)
        layout.setSpacing(10)
        layout.addWidget(hint_label(
            "Type what the light meter showed when the photographs were taken. All maps are then multiplied by one "
            "factor, so that they agree with the meter. Several spots of different brightness give a better result than "
            "one."))

        spots = Card("Luminance of the measured areas (spot meter, cd/m\u00b2)")
        if data.luminances:
            spots.body().addLayout(self._make_grid(
                [(f"Area {index}", value) for index, value in enumerate(data.luminances, start=1)], "cd/m\u00b2"))
        else:
            spots.body().addWidget(hint_label("Draw an area on a map around each spot that you measured (Analysis tab, "
                                              "Rectangle, Circle or Polygon), then open this window again."))
        layout.addWidget(spots)
        lens = Card("Illuminance at the lens (lux meter, facing the same direction)")
        if data.illuminance is not None:
            lens.body().addLayout(self._make_grid([("At the eye", data.illuminance)], "lx"))
        else:
            lens.body().addWidget(hint_label("For a fisheye image: open Light at the eye first, set the circle and "
                                             "choose Keep for the report. Then open this window again."))
        layout.addWidget(lens)
        self._result_label = hint_label("", "result")
        layout.addWidget(self._result_label)
        self._message_label = hint_label("", "error")
        layout.addWidget(self._message_label)
        layout.addStretch(1)

        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self._ok_button = buttons.button(QtWidgets.QDialogButtonBox.Ok)
        self._ok_button.setProperty("kind", "primary")
        self._ok_button.setText("Use this calibration")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.setMinimumWidth(560)
        self._update()

    def _make_grid(self, entries, unit: str):
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(16)
        for column, head in enumerate(("", "In the map", "Light meter", "After calibration")):
            grid.addWidget(hint_label(head, "field", wrap=False), 0, column)
        for row, (name, shown) in enumerate(entries, start=1):
            editor = QtWidgets.QLineEdit()
            editor.setPlaceholderText(unit)
            editor.setFixedWidth(110)
            difference = QtWidgets.QLabel("")
            grid.addWidget(QtWidgets.QLabel(name), row, 0)
            grid.addWidget(QtWidgets.QLabel(f"{falsecolor.format_number(shown)}"), row, 1)
            grid.addWidget(editor, row, 2)
            grid.addWidget(difference, row, 3)
            editor.editingFinished.connect(lambda *_args: self._update())
            editor.textEdited.connect(lambda *_args: self._update())
            self._rows.append((name, float(shown), editor, difference))
        return grid

    # ------------------------------------------------------------------
    def type_values(self, values) -> None:
        """Fill in readings, in the order of the rows (used by the self-test)."""
        for (_name, _shown, editor, _difference), value in zip(self._rows, values):
            editor.setText("" if value is None else f"{value:g}")
        self._update()

    def readings(self) -> List[meter.Reading]:
        result = []
        for name, shown, editor, _difference in self._rows:
            text = str(editor.text()).strip().replace(",", "")
            if not text:
                continue
            try:
                result.append(meter.Reading(name, shown, float(text)))
            except ValueError as exc:
                raise meter.MeterError(f"The measured value of {name} is not a number.") from exc
        return result

    def scale(self) -> Optional[float]:
        """The factor for all maps, or None while there is nothing to calculate it from."""
        try:
            return meter.factor(self.readings())
        except meter.MeterError:
            return None

    def read_calibration(self) -> Calibration:
        scale = self.scale()
        return meter.calibrated(self._data.calibration, scale) if scale else self._data.calibration

    def _update(self) -> None:
        for *_rest, difference in self._rows:
            difference.setText("")
        self._message_label.setText("")
        try:
            readings = self.readings()
            scale = meter.factor(readings) if readings else None
        except meter.MeterError as exc:
            self._message_label.setText(str(exc))
            scale = None
        self._ok_button.setEnabled(scale is not None)
        self._result_label.setVisible(scale is not None)
        if scale is None:
            return
        by_name = dict(zip([reading.name for reading in readings], meter.differences(readings, scale)))
        for name, shown, _editor, difference in self._rows:
            if name in by_name:
                difference.setText(f"{falsecolor.format_number(shown * scale)}  ({round(by_name[name]):+d} %)")
        self._result_label.setText(
            f"All maps x {scale:.4g}: the luminance ratio changes from {self._data.calibration.luminance:g} "
            f"to {self.read_calibration().luminance:g}.")
        if max(abs(value) for value in by_name.values()) > 20.0:
            self._message_label.setText("The readings do not agree with each other within 20 %. Check the areas and "
                                        "the values, and whether a bright spot was overexposed.")


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
class ReportDialog(QtWidgets.QDialog):
    def __init__(self, title: str, ticked: int, options: report.ReportOptions, notes: str = "", parent=None):
        """``ticked``: how many HDR images the ticked rows hold; ``notes``: what else will be in the report."""
        super().__init__(parent)
        self.setWindowTitle("Report")
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 14)
        layout.setSpacing(10)
        layout.addWidget(hint_label("A PDF with one page per image: the picture, the maps with their color bars, the "
                                    "statistics and the calibration." + (f" {notes}" if notes else "")))
        pages = Card("Images")
        self._one_radio = QtWidgets.QRadioButton(f"Only {title}")
        self._all_radio = QtWidgets.QRadioButton(f"All {ticked} ticked images, one page each")
        self._one_radio.setChecked(True)
        self._all_radio.setEnabled(ticked > 1)
        pages.body().addWidget(self._one_radio)
        pages.body().addWidget(self._all_radio)
        layout.addWidget(pages)
        maps = Card("Maps")
        maps_layout = QtWidgets.QGridLayout()
        maps.body().addLayout(maps_layout)
        self._map_boxes = {}
        for index, (key, quantity) in enumerate(photobiology.QUANTITIES.items()):
            box = QtWidgets.QCheckBox(quantity.menu_text)
            box.setChecked(key in options.maps)
            box.toggled.connect(lambda *_args: self._update())
            maps_layout.addWidget(box, index // 2, index % 2)
            self._map_boxes[key] = box
        layout.addWidget(maps)
        self._note_edit = QtWidgets.QLineEdit(options.note)
        self._note_edit.setPlaceholderText("for example room, seat, time, sky")
        self._paper_box = QtWidgets.QComboBox()
        self._paper_box.addItems(list(report.PAPERS))
        self._paper_box.setCurrentIndex(max(0, self._paper_box.findText(options.paper)))
        form = QtWidgets.QFormLayout()
        form.addRow("Note", self._note_edit)
        form.addRow("Paper", self._paper_box)
        layout.addLayout(form)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self._ok_button = buttons.button(QtWidgets.QDialogButtonBox.Ok)
        self._ok_button.setProperty("kind", "primary")
        self._ok_button.setText("Save the report\u2026")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.setMinimumWidth(480)

    def _update(self) -> None:
        self._ok_button.setEnabled(any(box.isChecked() for box in self._map_boxes.values()))

    def only_one(self) -> bool:
        return bool(self._one_radio.isChecked())

    def read_options(self) -> report.ReportOptions:
        return report.ReportOptions(maps=[key for key, box in self._map_boxes.items() if box.isChecked()],
                                    paper=str(self._paper_box.currentText()), note=str(self._note_edit.text()).strip())
