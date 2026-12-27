"""Runs one job of the processing core in a background thread.

The window stays responsive while images are processed, and nothing in the
worker touches a widget: it only emits signals, which Qt delivers to the
window in the interface thread.
"""
from __future__ import annotations

import logging
import traceback

from ..core import jobs
from .qt import QtCore, Signal

log = logging.getLogger(__name__)


class _SignalReporter(jobs.Reporter):
    """Turns the reports of a job into Qt signals."""

    def __init__(self, thread: "JobThread") -> None:
        super().__init__()
        self._job_thread = thread

    def progress(self, done: int, total: int, message: str = "") -> None:
        self._job_thread.progress.emit(int(done), int(total), str(message))

    def log(self, message: str, level: str = "info") -> None:
        super().log(message, level)
        self._job_thread.message.emit(str(message), str(level))

    def item(self, index: int) -> None:
        self._job_thread.item_changed.emit(int(index))

    def result(self, value) -> None:
        self._job_thread.result.emit(value)


class JobThread(QtCore.QThread):
    progress = Signal(int, int, str)      # done, total, text
    message = Signal(str, str)            # text, level ("info", "warning", "error")
    item_changed = Signal(int)            # row of the workspace
    result = Signal(object)               # something to show while the job runs
    succeeded = Signal(object)            # return value of the job
    failed = Signal(str, str)             # short text, traceback ("" = a message for the user)

    def __init__(self, function, *args, pass_reporter: bool = True, parent=None, **kwargs) -> None:
        super().__init__(parent)
        self._job_function = function
        self._job_args = args
        self._job_kwargs = kwargs
        self._pass_reporter = pass_reporter
        self._job_reporter = _SignalReporter(self)

    def cancel_job(self) -> None:
        """Ask the job to stop after the item it is working on."""
        self._job_reporter.cancel()

    def run(self) -> None:
        try:
            if self._pass_reporter:
                value = self._job_function(*self._job_args, reporter=self._job_reporter, **self._job_kwargs)
            else:
                value = self._job_function(*self._job_args, **self._job_kwargs)
        except jobs.JobError as exc:
            self.failed.emit(str(exc), "")
        except Exception as exc:  # everything else is unexpected: keep the details
            log.exception("A command stopped with an error")
            self.failed.emit(f"{exc.__class__.__name__}: {exc}", traceback.format_exc())
        else:
            self.succeeded.emit(value)
