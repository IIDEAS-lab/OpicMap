"""Starting the application."""
from __future__ import annotations

import logging
import logging.handlers
import os
import sys
import time
import traceback

from .. import APP_SUBTITLE, APP_TITLE, __version__
from ..core import appsettings, paths

log = logging.getLogger("opicmap")


def setup_logging() -> None:
    """Write everything to a log file in the settings folder (and warnings to the console)."""
    root = logging.getLogger()
    if any(getattr(handler, "_opicmap_handler", False) for handler in root.handlers):
        return
    root.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        file_handler = logging.handlers.RotatingFileHandler(
            str(paths.log_file()), maxBytes=1_000_000, backupCount=2, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler._opicmap_handler = True
        root.addHandler(file_handler)
    except OSError:
        pass
    if sys.stderr is not None:            # started without a command window there is no console
        console = logging.StreamHandler()
        console.setLevel(logging.WARNING)
        console.setFormatter(formatter)
        console._opicmap_handler = True
        root.addHandler(console)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("fontTools").setLevel(logging.WARNING)      # it reports every glyph of a PDF
    logging.getLogger("PIL").setLevel(logging.WARNING)


def create_application(argv):
    """Create the QApplication with the application's look."""
    from . import style
    from .qt import BINDING, Qt, QtGui, QtWidgets

    if BINDING == "PyQt5":  # Qt 6 always scales for high-resolution screens
        QtWidgets.QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        QtWidgets.QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    try:
        QtGui.QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    except AttributeError:  # Qt older than 5.14
        pass
    app = QtWidgets.QApplication(list(argv))
    app.setApplicationName(APP_TITLE)
    app.setApplicationVersion(__version__)
    app.setStyle("Fusion")  # the same flat look on every Windows version
    style.apply(app, str(appsettings.load().get("theme") or style.LIGHT))
    return app


def _use_own_taskbar_icon() -> None:
    """Without this, Windows shows Python's icon in the task bar."""
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("OpicMap.App")
        except (AttributeError, OSError):
            pass


def _show_splash(app):
    """A small picture while the libraries are loaded, because there is no command window to watch."""
    from .icons import draw
    from .qt import Qt, QtGui, QtWidgets
    from .widgets import to_qimage

    picture = QtGui.QPixmap(420, 150)
    picture.fill(QtGui.QColor("#0D2F3A"))
    painter = QtGui.QPainter(picture)
    painter.drawPixmap(24, 27, QtGui.QPixmap.fromImage(to_qimage(draw("app", 96))))
    painter.setPen(QtGui.QColor("#FFFFFF"))
    for text, left, bottom, size in ((APP_TITLE, 140, 72, 29), (APP_SUBTITLE, 142, 98, 13)):
        font = QtGui.QFont("Segoe UI")
        font.setPixelSize(size)              # in pixels: the text fits at every text size of Windows
        painter.setFont(font)
        painter.drawText(left, bottom, text)
    painter.end()
    splash = QtWidgets.QSplashScreen(picture)
    splash.show()
    splash.showMessage("Starting\u2026", int(Qt.AlignBottom | Qt.AlignRight), QtGui.QColor("#BFD8DD"))
    app.processEvents()
    return splash


def install_exception_hook(window=None) -> None:
    """Unexpected errors are logged with their traceback and shown, never swallowed."""
    from .qt import QtWidgets

    def handle(kind, value, trace):
        if issubclass(kind, KeyboardInterrupt):
            sys.__excepthook__(kind, value, trace)
            return
        details = "".join(traceback.format_exception(kind, value, trace))
        log.error("Unexpected error\n%s", details)
        if window is not None and getattr(window, "quiet_mode", False):
            return
        try:
            QtWidgets.QMessageBox.critical(
                window, "Unexpected error",
                f"{kind.__name__}: {value}\n\nThe full details were written to the log file:\n{paths.log_file()}")
        except Exception:
            pass

    sys.excepthook = handle


def check() -> int:
    """Open the window and write every kind of file once: 0 when nothing is missing. The user's settings are not used.

    It shows whether a built OpicMap.exe holds all libraries; some of them are only loaded when they are needed.
    """
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory(prefix="opicmap_check_", ignore_cleanup_errors=True) as folder:
        report_file = Path(os.environ.get("OPICMAP_CHECK_REPORT") or Path(tempfile.gettempdir()) / "opicmap_check.txt")
        os.environ["OPICMAP_SETTINGS_DIR"] = str(Path(folder) / "settings")
        try:
            import numpy as np

            from ..core import falsecolor, hdr, imio, plotsettings, report
            from ..core.photobiology import QUANTITIES, Calibration
            from .main_window import MainWindow

            app = create_application(sys.argv[:1])
            window = MainWindow(quiet_mode=True)
            window.show()
            app.processEvents()
            out = Path(folder)
            light = np.linspace(0.1, 90.0, 96 * 128 * 3, dtype=np.float32).reshape(96, 128, 3)
            image = imio.read_hdr(imio.write_image(out / "check.hdr", light))
            looks = {key: plotsettings.default_settings(key) for key in QUANTITIES}
            result = falsecolor.render(image, "photopic", Calibration(), looks["photopic"], path=out / "check.hdr")
            for suffix in (".png", ".jpg", ".tif"):
                falsecolor.save_map(result, out / f"map{suffix}")
            for suffix in (".png", ".jpg", ".svg", ".pdf"):
                falsecolor.save_figure(falsecolor.histogram_figure(result), out / f"histogram{suffix}", 100)
            falsecolor.save_statistics(out / "table.xlsx", [falsecolor.stats_row(result)])
            options = report.ReportOptions()
            page = report.make_page(out / "check.hdr", image, Calibration(), looks, options)
            report.save_report([page], options, looks["photopic"], out / "report.pdf")
            for algorithm in hdr.TONEMAP_ALGORITHMS:
                hdr.tonemap(image, hdr.TonemapSettings(algorithm=algorithm))
            made = sorted(file.name for file in out.iterdir() if file.is_file())
            window.close()
            text, code = f"{APP_TITLE} {__version__}: OK\n" + ", ".join(made), 0
        except Exception:
            text, code = f"{APP_TITLE} {__version__}: FAILED\n" + traceback.format_exc(), 1
        report_file.write_text(text + "\n", encoding="utf-8")
        if sys.stdout is not None:
            print(text)
    return code


def main(argv=None) -> int:
    started = time.monotonic()
    argv = list(sys.argv if argv is None else argv)
    setup_logging()
    log.info("Starting %s %s", APP_TITLE, __version__)
    _use_own_taskbar_icon()
    try:
        from .qt import run_modal

        app = create_application(argv)
        try:
            splash = _show_splash(app)
        except Exception:                 # a picture must never stop the program from starting
            log.exception("The start picture could not be shown")
            splash = None
        from .main_window import MainWindow

        window = MainWindow()
    except Exception:
        # also in the log file, so that the reason can be read after the console window has closed
        log.exception("The window could not be created")
        raise
    install_exception_hook(window)
    window.show_on_screen()
    if splash is not None:
        splash.finish(window)
    log.info("The window was ready after %.1f s", time.monotonic() - started)
    return int(run_modal(app) or 0)
