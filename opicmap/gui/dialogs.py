"""Option dialogs: calibration, tone mapping, mask and resize.

Each dialog only collects options and returns them as a plain object of the
core (``read_...``). It never processes images and never writes files.
"""
from __future__ import annotations

from pathlib import Path

from ..core import hdr, jobs, resize, workspace
from ..core.photobiology import Calibration
from .qt import QtWidgets
from .widgets import hint_label


def _button_box(dialog, ok_text: str = ""):
    """OK and Cancel. ``ok_text`` says what OK does, for example "Mask the images"."""
    buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
    ok_button = buttons.button(QtWidgets.QDialogButtonBox.Ok)
    ok_button.setProperty("kind", "primary")
    if ok_text:
        ok_button.setText(ok_text)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    return buttons


def _error_label():
    label = QtWidgets.QLabel("")
    label.setWordWrap(True)
    label.setProperty("role", "error")
    return label


# --------------------------------------------------------------------------
class CalibrationDialog(QtWidgets.QDialog):
    GROUPS = (
        ("RGB coefficients", (("r", "Red"), ("g", "Green"), ("b", "Blue"))),
        ("XYZ coefficients", (("x", "X"), ("y", "Y"), ("z", "Z"))),
        ("Overall ratios", (("illuminance", "Illuminance ratio"), ("luminance", "Luminance ratio"))),
    )

    def __init__(self, calibration: Calibration, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Calibration")
        self.setMinimumWidth(420)
        self._spin_boxes = {}
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(hint_label(
            "Every pixel of an HDR image is multiplied by these coefficients before the photopic, "
            "melanopic and color quantities are calculated. 1.0 means no correction."
        ))
        for title, entries in self.GROUPS:
            box = QtWidgets.QGroupBox(title)
            form = QtWidgets.QFormLayout(box)
            for name, label in entries:
                spin = QtWidgets.QDoubleSpinBox()
                spin.setDecimals(6)
                spin.setRange(0.000001, 1000000.0)
                spin.setSingleStep(0.1)
                spin.setMinimumHeight(24)
                form.addRow(label, spin)
                self._spin_boxes[name] = spin
            layout.addWidget(box)

        tools = QtWidgets.QHBoxLayout()
        import_button = QtWidgets.QPushButton("Import an old calibration file…")
        import_button.clicked.connect(lambda *_args: self._import_legacy_file())
        reset_button = QtWidgets.QPushButton("Reset to 1.0")
        reset_button.clicked.connect(lambda *_args: self.show_calibration(Calibration()))
        tools.addWidget(import_button)
        tools.addWidget(reset_button)
        tools.addStretch(1)
        layout.addLayout(tools)
        layout.addWidget(_button_box(self, "Use these values"))
        self.show_calibration(calibration)

    def show_calibration(self, calibration: Calibration) -> None:
        for name, spin in self._spin_boxes.items():
            spin.setValue(float(getattr(calibration, name)))

    def read_calibration(self) -> Calibration:
        return Calibration(**{name: float(spin.value()) for name, spin in self._spin_boxes.items()})

    def _import_legacy_file(self) -> None:
        path, _selected = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open CalibrationCoeffFile.txt", "", "Text files (*.txt);;All files (*)")
        if not path:
            return
        try:
            self.show_calibration(Calibration.from_legacy_file(path))
        except (OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Calibration file", str(exc))


# --------------------------------------------------------------------------
class ToneMappingDialog(QtWidgets.QDialog):
    # name, label, minimum, maximum, step
    PARAMETERS = {
        "Reinhard": (("gamma", "Gamma", 0.1, 10.0, 0.1), ("intensity", "Intensity", -8.0, 8.0, 0.2),
                     ("light_adapt", "Light adaptation", 0.0, 1.0, 0.1),
                     ("color_adapt", "Color adaptation", 0.0, 1.0, 0.1)),
        "Drago": (("gamma", "Gamma", 0.1, 10.0, 0.1), ("saturation", "Saturation", 0.0, 8.0, 0.2),
                  ("bias", "Bias", 0.0, 1.0, 0.05)),
        "Mantiuk": (("gamma", "Gamma", 0.1, 10.0, 0.1), ("scale", "Contrast scale", 0.0, 2.0, 0.1),
                    ("saturation", "Saturation", 0.0, 8.0, 0.2)),
    }

    def __init__(self, settings: hdr.TonemapSettings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Tone mapping")
        self._parameter_boxes = {}
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(hint_label(
            "A tone-mapped PNG is saved next to every ticked HDR image, named after the algorithm."))
        self._algorithm_box = QtWidgets.QComboBox()
        self._algorithm_box.addItems(list(hdr.TONEMAP_ALGORITHMS))
        top = QtWidgets.QFormLayout()
        top.addRow("Algorithm", self._algorithm_box)
        layout.addLayout(top)

        self._page_stack = QtWidgets.QStackedWidget()
        for algorithm in hdr.TONEMAP_ALGORITHMS:
            page = QtWidgets.QWidget()
            form = QtWidgets.QFormLayout(page)
            boxes = {}
            for name, label, minimum, maximum, step in self.PARAMETERS[algorithm]:
                spin = QtWidgets.QDoubleSpinBox()
                spin.setDecimals(2)
                spin.setRange(minimum, maximum)
                spin.setSingleStep(step)
                spin.setValue(float(settings.params[algorithm][name]))
                form.addRow(label, spin)
                boxes[name] = spin
            self._parameter_boxes[algorithm] = boxes
            self._page_stack.addWidget(page)
        layout.addWidget(self._page_stack)
        layout.addWidget(_button_box(self, "Tone map"))
        self._algorithm_box.currentIndexChanged.connect(self._page_stack.setCurrentIndex)
        self._algorithm_box.setCurrentIndex(hdr.TONEMAP_ALGORITHMS.index(settings.algorithm))
        self._page_stack.setCurrentIndex(hdr.TONEMAP_ALGORITHMS.index(settings.algorithm))

    def read_settings(self) -> hdr.TonemapSettings:
        settings = hdr.TonemapSettings(algorithm=str(self._algorithm_box.currentText()))
        for algorithm, boxes in self._parameter_boxes.items():
            for name, spin in boxes.items():
                settings.params[algorithm][name] = float(spin.value())
        return settings


# --------------------------------------------------------------------------
class MaskDialog(QtWidgets.QDialog):
    def __init__(self, kind: str, mask_path: str = "", start_folder: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Mask")
        self._workspace_kind = kind
        self._start_folder = start_folder
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(hint_label(
            "The mask is an image: white areas are kept and black areas are removed. You can draw one with "
            "the shapes of the Mask tab. A mask with the same proportions as the images is scaled to fit."))

        file_row = QtWidgets.QHBoxLayout()
        self._path_edit = QtWidgets.QLineEdit(mask_path)
        self._path_edit.setPlaceholderText("Mask file")
        self._path_edit.setMinimumWidth(380)
        browse_button = QtWidgets.QPushButton("Browse…")
        browse_button.clicked.connect(lambda *_args: self._browse_mask_file())
        file_row.addWidget(self._path_edit, 1)
        file_row.addWidget(browse_button)
        layout.addLayout(file_row)

        self._target_group = QtWidgets.QGroupBox("Apply to")
        target_layout = QtWidgets.QHBoxLayout(self._target_group)
        self._photo_radio = QtWidgets.QRadioButton("Photographs in each folder")
        self._hdr_radio = QtWidgets.QRadioButton("HDR images in each folder")
        target_layout.addWidget(self._photo_radio)
        target_layout.addWidget(self._hdr_radio)
        layout.addWidget(self._target_group)
        if kind == workspace.HDR:
            self._hdr_radio.setChecked(True)
        else:
            self._photo_radio.setChecked(True)
        self._target_group.setVisible(kind == workspace.FOLDERS)

        self._crop_box = QtWidgets.QCheckBox("Crop to the mask boundary")
        layout.addWidget(self._crop_box)

        self._photo_group = QtWidgets.QGroupBox("Photographs")
        photo_form = QtWidgets.QFormLayout(self._photo_group)
        self._background_box = QtWidgets.QComboBox()
        for text, value in (("Transparent", "transparent"), ("Black", "black"), ("White", "white")):
            self._background_box.addItem(text, value)
        self._background_box.setToolTip("Black or white parts count as real pixels in the maps and statistics.")
        self._format_box = QtWidgets.QComboBox()
        self._format_box.addItems([".png", ".jpg"])
        photo_form.addRow("Removed parts", self._background_box)
        photo_form.addRow("Save as", self._format_box)
        layout.addWidget(self._photo_group)
        self._background_box.currentIndexChanged.connect(lambda *_args: self._sync_background())
        self._sync_background()

        self._message_label = _error_label()
        layout.addWidget(self._message_label)
        layout.addWidget(_button_box(self, "Apply mask"))
        self._photo_radio.toggled.connect(lambda *_args: self._sync_photo_options())
        self._sync_photo_options()

    def _sync_background(self) -> None:
        transparent = str(self._background_box.currentData()) == "transparent"
        if transparent:
            self._format_box.setCurrentIndex(0)         # a .jpg cannot store transparency
        self._format_box.setEnabled(not transparent)

    def _sync_photo_options(self) -> None:
        self._photo_group.setEnabled(bool(self._photo_radio.isChecked()))

    def _browse_mask_file(self) -> None:
        start = str(self._path_edit.text()) or self._start_folder
        path, _selected = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open the mask file", start, "Images (*.png *.jpg *.jpeg *.jpe *.tif *.tiff *.bmp);;All files (*)")
        if path:
            self._path_edit.setText(path)

    def accept(self) -> None:
        path = str(self._path_edit.text()).strip()
        if not path or not Path(path).is_file():
            self._message_label.setText("Choose an existing mask file first.")
            return
        super().accept()

    def read_options(self) -> jobs.MaskOptions:
        return jobs.MaskOptions(
            mask_path=Path(str(self._path_edit.text()).strip()),
            target="ldr" if self._photo_radio.isChecked() else "hdr",
            crop=bool(self._crop_box.isChecked()),
            background=str(self._background_box.currentData()),
            extension=str(self._format_box.currentText()),
        )


# --------------------------------------------------------------------------
class ResizeDialog(QtWidgets.QDialog):
    def __init__(self, kind: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Resize")
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(hint_label(
            "Give a percentage, or a width and/or height in pixels. The percentage is used when it is filled "
            "in. With only a width or only a height the proportions are kept."))
        form = QtWidgets.QFormLayout()
        self._percent_edit = QtWidgets.QLineEdit()
        self._percent_edit.setPlaceholderText("for example 50")
        self._width_edit = QtWidgets.QLineEdit()
        self._width_edit.setPlaceholderText("pixels")
        self._height_edit = QtWidgets.QLineEdit()
        self._height_edit.setPlaceholderText("pixels")
        self._format_box = QtWidgets.QComboBox()
        if kind == workspace.HDR:
            self._format_box.addItems([".hdr"])
        elif kind == workspace.LDR:
            self._format_box.addItems([".jpg", ".png"])
        else:
            self._format_box.addItems([".jpg", ".png", ".hdr"])
        form.addRow("Scale percentage", self._percent_edit)
        form.addRow("Width", self._width_edit)
        form.addRow("Height", self._height_edit)
        form.addRow("Save as", self._format_box)
        layout.addLayout(form)
        if kind == workspace.FOLDERS:
            layout.addWidget(hint_label(
                "For a folder list: .jpg or .png resizes the photographs of each folder, .hdr resizes its "
                "HDR images."))
        self._message_label = _error_label()
        layout.addWidget(self._message_label)
        layout.addWidget(_button_box(self, "Resize"))

    def show_options(self, options: resize.ResizeOptions) -> None:
        """Fill the fields (used by the self-test)."""
        for edit, value in ((self._percent_edit, options.percent), (self._width_edit, options.width),
                            (self._height_edit, options.height)):
            edit.setText("" if value is None else f"{value:g}")

    def read_options(self) -> resize.ResizeOptions:
        return resize.ResizeOptions(
            percent=resize.parse_number(self._percent_edit.text()),
            width=resize.parse_number(self._width_edit.text()),
            height=resize.parse_number(self._height_edit.text()),
            extension=str(self._format_box.currentText()),
        )

    def accept(self) -> None:
        try:
            self.read_options().validate()
        except resize.ResizeError as exc:
            self._message_label.setText(str(exc))
            return
        super().accept()
