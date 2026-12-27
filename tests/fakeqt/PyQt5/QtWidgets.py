import html
import re

from . import QtCore, QtGui
from ._fake import Auto, FakeObject, module_getattr, pyqtSignal


def _need(value, kinds, what):
    """The real PyQt5 refuses a value of the wrong type; so does the stand-in."""
    if not isinstance(value, kinds):
        raise TypeError(f"{what} got {type(value).__name__}")


class QApplication(FakeObject):
    _the_instance = None

    def __init__(self, *args):
        QApplication._the_instance = self

    @classmethod
    def instance(cls):
        return cls._the_instance

    def processEvents(self):
        pass


class QWidget(FakeObject):
    """The event handlers exist, so that ``super().mousePressEvent(event)`` works."""

    def resizeEvent(self, event):
        pass

    def closeEvent(self, event):
        pass

    def wheelEvent(self, event):
        pass

    def keyPressEvent(self, event):
        pass

    def mousePressEvent(self, event):
        pass

    def mouseMoveEvent(self, event):
        pass

    def mouseReleaseEvent(self, event):
        pass

    def mouseDoubleClickEvent(self, event):
        pass


class QMainWindow(QWidget):
    def width(self):
        return 1400

    def height(self):
        return 860

    def close(self):
        self.closeEvent(Auto())
        return True


class QDialog(QWidget):
    def accept(self):
        self._dialog_result = 1

    def reject(self):
        self._dialog_result = 0


class QFrame(QWidget):
    pass


class _Viewport(QWidget):
    """The inner widget of a view; it remembers which view it belongs to."""

    def __init__(self, owner):
        self._owner_widget = owner


class QGraphicsView(QWidget):
    """Viewport and image coordinates are the same here (no zoom)."""

    def viewport(self):
        if "_view_port" not in self.__dict__:
            self._view_port = _Viewport(self)
        return self._view_port

    def mapToScene(self, point):
        return QtCore.QPointF(float(point.x()), float(point.y()))

    def mapFromScene(self, point):
        return QtCore.QPoint(int(round(point.x())), int(round(point.y())))


class _TextHolder(QWidget):
    editingFinished = pyqtSignal()     # only QLineEdit has it; sent by the user, never by setText

    def __init__(self, text="", *args):
        _need(text, (str, FakeObject, type(None)), f"{type(self).__name__}()")
        self._text_value = text if isinstance(text, str) else ""

    def setText(self, text):
        _need(text, str, f"{type(self).__name__}.setText")
        self._text_value = text

    def text(self):
        return self._text_value

    def clear(self):
        self._text_value = ""


class QLabel(_TextHolder):
    pass


class QLineEdit(_TextHolder):
    textEdited = pyqtSignal(str)       # sent by the user, never by setText


class _Checkable(_TextHolder):
    """Buttons, check boxes and menu actions: their signals really work."""

    toggled = pyqtSignal(bool)
    clicked = pyqtSignal(bool)
    triggered = pyqtSignal(bool)
    _always_checkable = False

    def __init__(self, text="", *args):
        super().__init__(text)
        self._checked_state = False
        self._checkable_flag = self._always_checkable
        self._enabled_flag = True

    def setCheckable(self, checkable):
        self._checkable_flag = bool(checkable)

    def setChecked(self, checked):
        checked = bool(checked)
        if checked != self._checked_state:
            self._checked_state = checked
            self.toggled.emit(checked)

    def isChecked(self):
        return self._checked_state

    def setEnabled(self, enabled):
        self._enabled_flag = bool(enabled)

    def isEnabled(self):
        return self._enabled_flag

    def click(self):
        """What a mouse click does."""
        if not self._enabled_flag:
            return
        if self._checkable_flag:
            self.setChecked(not self._checked_state)
        self.clicked.emit(self._checked_state)

    def trigger(self):
        """What choosing a menu command does."""
        if not self._enabled_flag:
            return
        if self._checkable_flag:
            self.setChecked(not self._checked_state)
        self.triggered.emit(self._checked_state)


class QPushButton(_Checkable):
    pass


class QToolButton(_Checkable):
    pass


class QCheckBox(_Checkable):
    _always_checkable = True


class QRadioButton(_Checkable):
    _always_checkable = True


class QAction(_Checkable):
    pass


class _Number(QWidget):
    valueChanged = pyqtSignal(object)

    def __init__(self, *args):
        self._number_value = 0

    def _keep(self, value):
        if value != self._number_value:
            self._number_value = value
            self.valueChanged.emit(value)

    def setValue(self, value):
        self._keep(value)

    def value(self):
        return self._number_value


class QSpinBox(_Number):
    def setRange(self, minimum, maximum):
        _need(minimum, int, "QSpinBox.setRange")
        _need(maximum, int, "QSpinBox.setRange")

    def setValue(self, value):
        _need(value, int, "QSpinBox.setValue")
        self._keep(value)


class QDoubleSpinBox(_Number):
    def setRange(self, minimum, maximum):
        _need(minimum, (int, float), "QDoubleSpinBox.setRange")
        _need(maximum, (int, float), "QDoubleSpinBox.setRange")

    def setValue(self, value):
        _need(value, (int, float), "QDoubleSpinBox.setValue")
        self._keep(float(value))


class QProgressBar(_Number):
    def setRange(self, minimum, maximum):
        _need(minimum, int, "QProgressBar.setRange")
        _need(maximum, int, "QProgressBar.setRange")

    def setValue(self, value):
        _need(value, int, "QProgressBar.setValue")
        self._number_value = value


class QComboBox(QWidget):
    currentIndexChanged = pyqtSignal(int)

    def __init__(self, *args):
        self._combo_items = []
        self._combo_index = -1

    def addItem(self, text, data=None):
        _need(text, str, "QComboBox.addItem")
        self._combo_items.append((text, data))
        if self._combo_index < 0:
            self.setCurrentIndex(0)

    def count(self):
        return len(self._combo_items)

    def clear(self):
        self._combo_items = []
        self.setCurrentIndex(-1)

    def itemText(self, index):
        return self._combo_items[index][0]

    def findData(self, data):
        for index, (_name, stored) in enumerate(self._combo_items):
            if stored == data:
                return index
        return -1

    def addItems(self, texts):
        for text in texts:
            self.addItem(text)

    def findText(self, text):
        for index, (name, _data) in enumerate(self._combo_items):
            if name == text:
                return index
        return -1

    def setCurrentIndex(self, index):
        _need(index, int, "QComboBox.setCurrentIndex")
        if index != self._combo_index:
            self._combo_index = index
            self.currentIndexChanged.emit(index)

    def currentIndex(self):
        return self._combo_index

    def currentText(self):
        return self._combo_items[self._combo_index][0] if 0 <= self._combo_index < len(self._combo_items) else ""

    def currentData(self):
        return self._combo_items[self._combo_index][1] if 0 <= self._combo_index < len(self._combo_items) else None


class QFontComboBox(QWidget):
    def __init__(self, *args):
        self._font_value = QtGui.QFont("")

    def setCurrentFont(self, font):
        self._font_value = font

    def currentFont(self):
        return self._font_value


class QPlainTextEdit(QWidget):
    def __init__(self, *args):
        self._text_lines = []

    def appendHtml(self, text):
        self._text_lines.append(html.unescape(re.sub(r"<[^>]+>", "", str(text))))

    def toPlainText(self):
        return "\n".join(self._text_lines)


class QStackedWidget(QWidget):
    def __init__(self, *args):
        self._stack_index = 0

    def setCurrentIndex(self, index):
        _need(index, int, "QStackedWidget.setCurrentIndex")
        self._stack_index = index

    def currentIndex(self):
        return self._stack_index


class QListWidgetItem(_TextHolder):
    pass


class QListWidget(QWidget):
    currentRowChanged = pyqtSignal(int)

    def __init__(self, *args):
        self._list_entries = []
        self._list_row = -1

    def addItem(self, entry):
        _need(entry, (str, QListWidgetItem), "QListWidget.addItem")
        self._list_entries.append(entry)

    def count(self):
        return len(self._list_entries)

    def currentRow(self):
        return self._list_row

    def setCurrentRow(self, row):
        _need(row, int, "QListWidget.setCurrentRow")
        if row != self._list_row:
            self._list_row = row
            self.currentRowChanged.emit(row)


class QSplitter(QWidget):
    splitterMoved = pyqtSignal(int, int)

    def setSizes(self, sizes):
        for size in sizes:
            _need(size, int, "QSplitter.setSizes")


class QTabWidget(QWidget):
    currentChanged = pyqtSignal(int)

    def __init__(self, *args):
        self._tab_pages = []
        self._tab_index = -1

    def addTab(self, page, text):
        _need(text, str, "QTabWidget.addTab")
        self._tab_pages.append(page)
        if self._tab_index < 0:
            self.setCurrentIndex(0)
        return len(self._tab_pages) - 1

    def count(self):
        return len(self._tab_pages)

    def indexOf(self, page):
        for index, stored in enumerate(self._tab_pages):
            if stored is page:
                return index
        return -1

    def currentIndex(self):
        return self._tab_index

    def currentWidget(self):
        return self._tab_pages[self._tab_index] if 0 <= self._tab_index < len(self._tab_pages) else None

    def setCurrentIndex(self, index):
        _need(index, int, "QTabWidget.setCurrentIndex")
        if 0 <= index < len(self._tab_pages) and index != self._tab_index:
            self._tab_index = index
            self.currentChanged.emit(index)

    def setCurrentWidget(self, page):
        self.setCurrentIndex(self.indexOf(page))

    def widget(self, index):
        return self._tab_pages[index] if 0 <= index < len(self._tab_pages) else None

    def removeTab(self, index):
        if not 0 <= index < len(self._tab_pages):
            return
        current = self.currentWidget()
        del self._tab_pages[index]
        if current in self._tab_pages:
            self._tab_index = self._tab_pages.index(current)
        else:
            self._tab_index = min(index, len(self._tab_pages) - 1)
            self.currentChanged.emit(self._tab_index)


class QTabBar(QWidget):
    currentChanged = pyqtSignal(int)
    tabBarClicked = pyqtSignal(int)
    tabBarDoubleClicked = pyqtSignal(int)

    def __init__(self, *args):
        self._bar_names = []
        self._bar_index = -1

    def addTab(self, text):
        _need(text, str, "QTabBar.addTab")
        self._bar_names.append(text)
        if self._bar_index < 0:
            self.setCurrentIndex(0)
        return len(self._bar_names) - 1

    def currentIndex(self):
        return self._bar_index

    def setCurrentIndex(self, index):
        _need(index, int, "QTabBar.setCurrentIndex")
        if index != self._bar_index:
            self._bar_index = index
            self.currentChanged.emit(index)


class QTableWidgetItem(_TextHolder):
    def __init__(self, text="", *args):
        super().__init__(text)
        self._check_state = None
        self._table_owner = None
        self._cell_position = (-1, -1)

    def setCheckState(self, state):
        self._check_state = state
        if self._table_owner is not None:   # like Qt: changing a cell of a table announces itself
            self._table_owner.itemChanged.emit(self)

    def checkState(self):
        return self._check_state

    def row(self):
        return self._cell_position[0]

    def column(self):
        return self._cell_position[1]


class QTableWidget(QWidget):
    itemChanged = pyqtSignal(object)
    currentCellChanged = pyqtSignal(int, int, int, int)

    def __init__(self, rows=0, columns=0, *args):
        self._table_shape = [int(rows), int(columns)]
        self._table_cells = {}
        self._current_cell = (-1, -1)

    def clear(self):
        self._table_cells = {}
        self._current_cell = (-1, -1)

    def currentRow(self):
        return self._current_cell[0]

    def setCurrentCell(self, row, column):
        _need(row, int, "QTableWidget.setCurrentCell")
        _need(column, int, "QTableWidget.setCurrentCell")
        previous = self._current_cell
        if not (0 <= row < self._table_shape[0] and 0 <= column < self._table_shape[1]):
            row, column = -1, -1
        self._current_cell = (row, column)
        if previous != self._current_cell:
            self.currentCellChanged.emit(row, column, previous[0], previous[1])

    def rowAt(self, _y):
        return self._current_cell[0]

    def setRowCount(self, rows):
        self._table_shape[0] = int(rows)

    def setColumnCount(self, columns):
        self._table_shape[1] = int(columns)

    def rowCount(self):
        return self._table_shape[0]

    def columnCount(self):
        return self._table_shape[1]

    def setItem(self, row, column, cell):
        if not (0 <= row < self._table_shape[0] and 0 <= column < self._table_shape[1]):
            raise IndexError(f"table cell ({row}, {column}) is outside {self._table_shape}")
        cell._table_owner = self
        cell._cell_position = (row, column)
        self._table_cells[(row, column)] = cell

    def item(self, row, column):
        return self._table_cells.get((row, column))


__getattr__ = module_getattr(globals())
