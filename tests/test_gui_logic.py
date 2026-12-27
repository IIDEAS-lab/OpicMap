"""Runs the interface's own logic without a display.

The application's self-test is executed against a stand-in for PyQt5
(tests/fakeqt). This catches broken wiring between menus, jobs, panels and
dialogs. It cannot tell whether Qt itself is called correctly: on a computer
with PyQt5 run ``python tests/selftest.py`` for that.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

SCRIPT = """
import os
import sys
os.environ["OPICMAP_SELFTEST_REPORT"] = {report!r}   # the usual place is for the real Qt
sys.path.insert(0, {fake!r})
sys.path.insert(1, {here!r})
import PyQt5
assert "fakeqt" in PyQt5.__file__, "the stand-in for PyQt5 was not used"
import selftest
sys.exit(selftest.run(["selftest"]))
"""


def test_interface_logic_with_stand_in_qt(tmp_path):
    script = SCRIPT.format(fake=str(HERE / "fakeqt"), here=str(HERE),
                           report=str(tmp_path / "selftest_report.txt"))
    # a separate process, so the stand-in can never leak into a real session
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=str(tmp_path),
                            timeout=600)
    report = result.stdout + result.stderr
    assert "SELF-TEST PASSED" in report, report
    assert result.returncode == 0, report


BROKEN_WINDOW = """
import selftest
from opicmap.gui import main_window


class Broken:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("no window today")


main_window.MainWindow = Broken
sys.exit(selftest.run(["selftest"]))
"""


def test_self_test_reports_a_window_that_cannot_be_built(tmp_path):
    report_file = tmp_path / "selftest_report.txt"
    script = SCRIPT.format(fake=str(HERE / "fakeqt"), here=str(HERE), report=str(report_file))
    script = script.replace("import selftest\nsys.exit(selftest.run([\"selftest\"]))\n", BROKEN_WINDOW)
    assert "Broken" in script
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=str(tmp_path),
                            timeout=600)
    assert result.returncode == 1, result.stdout + result.stderr
    saved = report_file.read_text(encoding="utf-8")
    assert "RuntimeError: no window today" in saved
    assert "SELF-TEST FAILED: the window could not be built" in saved
