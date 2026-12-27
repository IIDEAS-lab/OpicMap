"""The one place that decides which Qt binding is used.

The interface is written for PyQt5. It also runs on PySide6 (LGPL licence),
which matters if the program is ever distributed without its source code:
install PySide6 and set the environment variable ``QT_API=pyside6``.
Everything else imports Qt from this module and never from a binding directly.
"""
from __future__ import annotations

import importlib
import os

_KNOWN = {"pyqt5": "PyQt5", "pyside6": "PySide6"}
_wanted = os.environ.get("QT_API", "").strip().lower()
_candidates = [_KNOWN[_wanted]] if _wanted in _KNOWN else ["PyQt5", "PySide6"]

BINDING = ""
_last_error = None
for _name in _candidates:
    try:
        QtCore = importlib.import_module(_name + ".QtCore")
        QtGui = importlib.import_module(_name + ".QtGui")
        QtWidgets = importlib.import_module(_name + ".QtWidgets")
    except ImportError as exc:  # try the next binding
        _last_error = exc
        continue
    BINDING = _name
    break
if not BINDING:
    raise ImportError(
        "The interface needs PyQt5 (or PySide6). Install it with:  pip install PyQt5"
    ) from _last_error

Qt = QtCore.Qt
if BINDING == "PyQt5":
    Signal = QtCore.pyqtSignal
    QAction = QtWidgets.QAction
else:
    Signal = QtCore.Signal
    QAction = QtGui.QAction


def load_qt_test():
    """Qt's helper for simulated mouse clicks and key presses, or None when it is not installed."""
    try:
        return importlib.import_module(BINDING + ".QtTest").QTest
    except (ImportError, AttributeError):
        return None


def run_modal(target) -> int:
    """Call ``exec`` on a dialog, menu, event loop or application."""
    runner = getattr(target, "exec", None) or getattr(target, "exec_")
    return runner()


def accepted(dialog) -> bool:
    """Show a dialog and return True when it was confirmed."""
    result = run_modal(dialog)
    try:
        return int(result) == 1
    except (TypeError, ValueError):
        return result == QtWidgets.QDialog.Accepted
