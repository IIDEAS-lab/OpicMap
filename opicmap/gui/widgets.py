"""Small reusable pieces of the interface."""
from __future__ import annotations

import logging

import numpy as np

from ..core.falsecolor import format_number
from . import style
from .icons import draw
from .qt import Qt, QtCore, QtGui, QtWidgets, Signal

log = logging.getLogger(__name__)

EMPTY_VALUE = "\u2013"


def to_qimage(array: np.ndarray):
    """Copy a ``uint8`` array (gray, RGB or RGBA) into a QImage."""
    array = np.ascontiguousarray(array, dtype=np.uint8)
    height, width = array.shape[:2]
    if array.ndim == 2:
        image_format, channels = QtGui.QImage.Format_Grayscale8, 1
    elif array.shape[2] == 4:
        image_format, channels = QtGui.QImage.Format_RGBA8888, 4
    else:
        image_format, channels = QtGui.QImage.Format_RGB888, 3
    data = array.tobytes()
    # .copy() gives the QImage its own memory, so ``data`` may be released.
    return QtGui.QImage(data, int(width), int(height), int(width * channels), image_format).copy()


def standard_icon(widget, name: str):
    """One of Qt's built-in icons, for example ``SP_DialogApplyButton``."""
    return widget.style().standardIcon(getattr(QtWidgets.QStyle, name))


def hint_label(text: str, role: str = "hint", wrap: bool = True):
    label = QtWidgets.QLabel(text)
    label.setWordWrap(bool(wrap))
    label.setProperty("role", role)
    return label


def make_button(text: str, kind: str = "", tip: str = ""):
    """A push button. ``kind``: "" (normal), "primary" (the next step), "quiet" (a link) or "menu"."""
    button = QtWidgets.QPushButton(text)
    if kind:
        button.setProperty("kind", kind)
    if tip:
        button.setToolTip(tip)
    return button


def bold_font(widget):
    """The widget's font, a little heavier (used for tab and column titles)."""
    font = widget.font()
    font.setWeight(QtGui.QFont.DemiBold)
    return font


class Card(QtWidgets.QFrame):
    """A white box with an optional title; ``body()`` is the layout to fill."""

    def __init__(self, title: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self._card_layout = QtWidgets.QVBoxLayout(self)
        self._card_layout.setContentsMargins(12, 10, 12, 12)
        self._card_layout.setSpacing(8)
        if title:
            self._title_label = title_label = QtWidgets.QLabel(title)
            title_label.setProperty("role", "card-title")
            self._title_row = QtWidgets.QHBoxLayout()
            self._title_row.setContentsMargins(0, 0, 0, 0)
            self._title_row.addWidget(title_label, 1)
            self._card_layout.addLayout(self._title_row)

    def body(self):
        return self._card_layout

    def title(self) -> str:
        return str(self._title_label.text())

    def set_title(self, title: str) -> None:
        self._title_label.setText(title)

    def add_to_title(self, widget) -> None:
        """Put a small button at the right end of the title."""
        self._title_row.addWidget(widget)


class ScrollColumn(QtWidgets.QScrollArea):
    """A column of cards. When the window is too low for all of them it
    scrolls; nothing is ever squeezed or drawn over something else."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._column_widget = QtWidgets.QWidget()
        self._column_layout = QtWidgets.QVBoxLayout(self._column_widget)
        self._column_layout.setContentsMargins(0, 0, 8, 0)
        self._column_layout.setSpacing(10)
        self.setWidget(self._column_widget)

    def add(self, widget, stretch: int = 0) -> None:
        self._column_layout.addWidget(widget, int(stretch))

    def add_stretch(self) -> None:
        self._column_layout.addStretch(1)


class SideSplit(QtWidgets.QSplitter):
    """The canvas on the left, the panel with the numbers on the right.

    The user drags the line between them. The panel keeps its width when the
    window changes its size; the canvas takes the rest.
    """

    side_resized = Signal(int)
    NARROWEST, WIDEST = 250, 760

    def __init__(self, canvas, side, parent=None):
        super().__init__(Qt.Horizontal, parent)
        self.setObjectName("sideSplit")
        self._side_widget = side
        self._wanted_width = 340
        side.setMinimumWidth(self.NARROWEST)
        side.setMaximumWidth(self.WIDEST)
        self.addWidget(canvas)
        self.addWidget(side)
        self.setStretchFactor(0, 1)
        self.setStretchFactor(1, 0)
        self.setHandleWidth(7)
        self.setChildrenCollapsible(False)
        self.splitterMoved.connect(lambda *_args: self._on_moved())

    def set_side_width(self, width: int) -> None:
        self._wanted_width = max(self.NARROWEST, min(self.WIDEST, int(width)))
        self._place()

    def _place(self) -> None:
        room = int(self.width()) - 7
        if room > 100:
            side = min(self._wanted_width, max(self.NARROWEST, int(room * 0.6)))
            self.setSizes([max(1, room - side), side])

    def _on_moved(self) -> None:
        self._wanted_width = max(self.NARROWEST, min(self.WIDEST, int(self._side_widget.width())))
        self.side_resized.emit(self._wanted_width)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place()


class EmptyState(QtWidgets.QWidget):
    """What a view shows when it has nothing to show: what is missing, and
    the one button that provides it."""

    action_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._action_name = ""
        self._title_label = QtWidgets.QLabel("")
        self._title_label.setProperty("role", "empty-title")
        self._title_label.setAlignment(Qt.AlignCenter)
        self._text_label = QtWidgets.QLabel("")
        self._text_label.setProperty("role", "empty-text")
        self._text_label.setAlignment(Qt.AlignCenter)
        self._text_label.setWordWrap(True)
        self._action_button = make_button("", "primary")
        self._action_button.clicked.connect(lambda *_args: self.action_requested.emit(self._action_name))
        button_row = QtWidgets.QHBoxLayout()
        button_row.addStretch(1)
        button_row.addWidget(self._action_button)
        button_row.addStretch(1)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(40, 20, 40, 20)
        layout.setSpacing(10)
        layout.addStretch(2)
        layout.addWidget(self._title_label)
        layout.addWidget(self._text_label)
        layout.addLayout(button_row)
        layout.addStretch(3)
        self.show_message("", "")

    def show_message(self, title: str, text: str = "", button_text: str = "", action: str = "") -> None:
        self._title_label.setText(str(title))
        self._text_label.setText(str(text))
        self._action_name = str(action)
        self._action_button.setText(str(button_text))
        self._action_button.setVisible(bool(button_text))

    def action_button(self):
        return self._action_button


class StartPage(QtWidgets.QWidget):
    """The empty window: every way to begin, each one a card to click."""

    action_requested = Signal(str)

    def __init__(self, choices, parent=None):
        """``choices``: (command, title, explanation) of every card."""
        super().__init__(parent)
        self._start_cards = {}        # command -> (card, picture)
        title = QtWidgets.QLabel("What do you have?")
        title.setProperty("role", "empty-title")
        hint = hint_label("Click one of these, or drop files or folders anywhere on this window.", "empty-text")
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(12)
        for index, (command, name, text) in enumerate(choices):
            grid.addWidget(self._make_card(command, name, text), index // 2, index % 2)
        middle = QtWidgets.QWidget()
        middle.setMaximumWidth(780)
        middle_layout = QtWidgets.QVBoxLayout(middle)
        middle_layout.setContentsMargins(0, 0, 0, 0)
        middle_layout.setSpacing(6)
        middle_layout.addWidget(title)
        middle_layout.addWidget(hint)
        middle_layout.addSpacing(10)
        middle_layout.addLayout(grid)
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        row.addWidget(middle, 20)
        row.addStretch(1)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(24, 16, 24, 16)
        layout.addStretch(2)
        layout.addLayout(row)
        layout.addStretch(3)
        self.refresh_theme()

    def _make_card(self, command: str, name: str, text: str):
        card = QtWidgets.QPushButton()
        card.setObjectName("startCard")
        card.setMinimumSize(250, 92)
        card.setAccessibleName(name)
        picture = QtWidgets.QLabel()
        title_label = QtWidgets.QLabel(name)
        title_label.setProperty("role", "start-title")
        text_label = QtWidgets.QLabel(text)
        text_label.setProperty("role", "start-text")
        text_label.setWordWrap(True)
        words = QtWidgets.QVBoxLayout()
        words.setSpacing(2)
        words.addWidget(title_label)
        words.addWidget(text_label, 1)
        layout = QtWidgets.QHBoxLayout(card)
        layout.setContentsMargins(16, 12, 14, 12)
        layout.setSpacing(14)
        layout.addWidget(picture)
        layout.addLayout(words, 1)
        for label in (picture, title_label, text_label):      # a click on the text is a click on the card
            label.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        card.clicked.connect(lambda *_args: self.action_requested.emit(command))
        self._start_cards[command] = (card, picture)
        return card

    def card(self, command: str):
        return self._start_cards[command][0]

    def refresh_theme(self) -> None:
        ratio = float(self.devicePixelRatioF())
        for command, (_card, picture) in self._start_cards.items():
            image = to_qimage(draw(command, int(40 * ratio), style.is_dark()))
            image.setDevicePixelRatio(ratio)
            picture.setPixmap(QtGui.QPixmap.fromImage(image))


class StatStrip(QtWidgets.QFrame):
    """Name / value pairs, for example Min, Median, Max, laid out in a grid."""

    def __init__(self, names, columns: int = 4, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setHorizontalSpacing(14)
        layout.setVerticalSpacing(8)
        self._value_labels = []
        for index, name in enumerate(names):
            cell = QtWidgets.QVBoxLayout()
            cell.setContentsMargins(0, 0, 0, 0)
            cell.setSpacing(0)
            name_label = QtWidgets.QLabel(str(name))
            name_label.setProperty("role", "stat-name")
            value_label = QtWidgets.QLabel(EMPTY_VALUE)
            value_label.setProperty("role", "stat-value")
            value_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            cell.addWidget(name_label)
            cell.addWidget(value_label)
            layout.addLayout(cell, index // int(columns), index % int(columns))
            self._value_labels.append(value_label)

    def show_values(self, values) -> None:
        for label, value in zip(self._value_labels, values):
            label.setText(value if isinstance(value, str) else format_number(value))

    def clear_values(self) -> None:
        for label in self._value_labels:
            label.setText(EMPTY_VALUE)


def _plain_number(flags):
    """A combination of Qt flags as a number: PyQt5 wants one here, and PySide6 keeps it in ``value``."""
    return flags.value if hasattr(flags, "value") else int(flags)


class _NumbersTable(QtWidgets.QTableWidget):
    """A small read-only table: a name and numbers in every row."""

    ROW, LARGEST = 26, 7

    def __init__(self, heads, parent=None):
        super().__init__(0, len(heads), parent)
        self._head_texts = [str(head) for head in heads]
        self.setHorizontalHeaderLabels(self._head_texts)
        self.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.setShowGrid(False)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(self.ROW)
        self.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)     # the names
        self.horizontalHeader().setHighlightSections(False)
        self.horizontalHeader().setMinimumSectionSize(24)
        self.horizontalHeader().setDefaultAlignment(Qt.AlignRight | Qt.AlignVCenter)      # above the numbers

    def show_rows(self, rows) -> None:
        self.setRowCount(len(rows))
        for row, cells in enumerate(rows):
            for column, value in enumerate(cells):
                cell = QtWidgets.QTableWidgetItem(value if isinstance(value, str) else format_number(value))
                side = Qt.AlignRight if column else Qt.AlignLeft
                cell.setTextAlignment(_plain_number(side | Qt.AlignVCenter))
                self.setItem(row, column, cell)
        self.setFixedHeight(34 + self.ROW * max(1, min(self.LARGEST, len(rows))))


def numbers_table(heads, rows: int = 1):
    table = _NumbersTable(heads)
    table.show_rows([[""] * len(heads)] * rows)
    return table


class FigureLabel(QtWidgets.QLabel):
    """Shows a picture produced by a function and redraws it when resized.

    ``set_renderer`` takes ``function(width_px, height_px, dpi) -> RGBA array``
    (for example a color bar or a histogram drawn with matplotlib).

    The label takes the width its column gives it. With ``fixed_height`` it is
    exactly ``height`` high; otherwise ``height`` is its minimum and it grows
    with the room there is. It never asks for the size of its own picture, so
    it can always shrink again.
    """

    def __init__(self, height: int = 180, fixed_height: bool = False, parent=None):
        super().__init__(parent)
        self._render_function = None
        self._redraw_timer = QtCore.QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.setInterval(150)
        self._redraw_timer.timeout.connect(self.redraw_now)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumWidth(120)
        if fixed_height:
            self.setFixedHeight(int(height))
        else:
            self.setMinimumHeight(int(height))
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)

    def set_renderer(self, function) -> None:
        self._render_function = function
        if function is None or self.isVisible():
            self.redraw_now()
        else:                               # it gets its final size when it is shown; drawing now would be for nothing
            self.clear()
            self._redraw_timer.start()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._render_function is not None:
            self._redraw_timer.start()

    def redraw_now(self) -> None:
        if self._render_function is None:
            self.clear()
            return
        ratio = float(self.devicePixelRatioF())
        width = max(64, int(self.width() * ratio))
        height = max(48, int(self.height() * ratio))
        try:
            pixels = self._render_function(width, height, 100.0 * ratio)
        except Exception:  # a drawing problem must not take the window down
            log.exception("Could not draw a figure")
            self.setText("This figure could not be drawn. Details are in the log file.")
            return
        image = to_qimage(pixels)
        image.setDevicePixelRatio(ratio)
        self.setPixmap(QtGui.QPixmap.fromImage(image))
