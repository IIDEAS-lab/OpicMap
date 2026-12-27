"""Self-test: uses every command of OpicMap once.   python tests/selftest.py

Builds a small project of synthetic photographs in a temporary folder, opens
the real window and uses it the way a person would: opens the folder, makes
HDR images with the button of the empty page, draws masks with (simulated)
mouse clicks and adjusts them, looks at every false-color map, measures areas,
compares two images, saves maps, a report and a project, and opens every dialog
in both themes. It never touches your images or your settings.

When the folder ``test scene`` holds photographs, a copy of it is analyzed too:
the check that masked (transparent) parts are left out runs with those
photographs instead of the synthetic ones.

It prints PASSED or the step that failed with its traceback, and writes

* ``selftest_report.txt``   - the same text, with the versions and the screen size
* ``selftest_screens/``     - pictures of the window at each stage

into the folder above ``tests``. The pictures show only the test images.
"""
from __future__ import annotations

import os
import platform
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import locate
from opicmap import APP_TITLE, __version__


def _versions() -> str:
    import cv2
    import matplotlib
    import numpy
    import PIL

    from opicmap.gui.qt import BINDING, QtCore

    return (f"Python {platform.python_version()}, {BINDING} (Qt {QtCore.qVersion()}), NumPy {numpy.__version__}, "
            f"OpenCV {cv2.__version__}, Pillow {PIL.__version__}, Matplotlib {matplotlib.__version__}, "
            f"{platform.system()} {platform.release()}")


def _report_no_window(report_file: Path, details: str) -> int:
    """Print and save the report of a self-test that could not even build the window."""
    try:
        versions = _versions()
    except Exception:
        versions = f"Python {platform.python_version()}, {platform.system()} {platform.release()}"
    lines = [f"{APP_TITLE} {__version__} self-test", versions, "", "FAILED  build the window"]
    lines.extend("        " + line for line in details.rstrip().splitlines())
    lines.extend(["", "SELF-TEST FAILED: the window could not be built"])
    text = "\n".join(lines)
    print(text)
    try:
        report_file.write_text(text + "\n", encoding="utf-8")
    except OSError:
        pass
    return 1


def run(argv=None) -> int:
    # resolved, as the app does with every folder: Windows may give the short form, such as C:\\Users\\RUNNER~1
    scratch = Path(tempfile.mkdtemp(prefix="opicmap_selftest_")).resolve()
    # the self-test uses its own settings folder, never the user's
    os.environ["OPICMAP_SETTINGS_DIR"] = str(scratch / "settings")

    import numpy as np

    import synthetic
    from opicmap.core import (
        eye, hdr, imio, jobs, masking, paths, photobiology, plotsettings, report, resize, workspace,
    )
    from opicmap.core.photobiology import Calibration

    report_file = Path(os.environ.get("OPICMAP_SELFTEST_REPORT") or (locate.HOME / "selftest_report.txt"))
    screens_folder = report_file.parent / "selftest_screens"
    try:
        from opicmap.gui import dialogs, measure_dialogs, style
        from opicmap.gui.app import create_application
        from opicmap.gui.main_window import MainWindow
        from opicmap.gui.qt import Qt, QtCore, QtGui, QtWidgets, load_qt_test
        from opicmap.gui.settings_dialog import PlotSettingsDialog

        app = QtWidgets.QApplication.instance() or create_application(argv or sys.argv)
        window = MainWindow(quiet_mode=True)
    except Exception:
        # the window itself could not be built: report it like a failed step
        shutil.rmtree(scratch, ignore_errors=True)
        return _report_no_window(report_file, traceback.format_exc())
    stand_in = "fake" in str(QtCore.qVersion())      # the tests run this against a stand-in for Qt

    # With the real Qt, an error inside a signal handler does not reach the code
    # that caused it: Qt hands it to sys.excepthook. Collect those, so that the
    # step in which they happen is reported as failed.
    handler_errors = []
    previous_hook = sys.excepthook

    def collect_error(kind, value, trace) -> None:
        handler_errors.append("".join(traceback.format_exception(kind, value, trace)))

    sys.excepthook = collect_error
    window.show_on_screen()
    app.processEvents()

    results = []                             # (step, traceback or "", reason it was skipped or "")
    screens = []
    notes = []
    try:                                     # pictures of an earlier run would only confuse
        for old_picture in screens_folder.glob("[0-9][0-9]_*.png"):
            old_picture.unlink()
    except OSError:
        pass
    main_folder = scratch / "main folder"   # the space in the name is deliberate
    hdr_folder = main_folder / "HDRIs"
    state = {}
    photo_panel, hdr_panel = window._photo_panel, window._hdr_panel
    tabs = window._view_tabs

    class Skipped(Exception):
        """A step that cannot run on this computer."""

    def pause(seconds: float) -> None:
        end = time.monotonic() + (0.0 if stand_in else seconds)
        while True:
            app.processEvents()
            if time.monotonic() >= end:
                break
            time.sleep(0.01)

    def wait(started=True) -> None:
        """Until the running command and the loading of the views have finished."""
        if started is False:
            raise RuntimeError("the command did not start")
        deadline = time.monotonic() + 240.0
        settle = 0.0 if stand_in else 0.3    # a finished command starts to reload the views
        idle_since = None
        while True:
            app.processEvents()
            if window.is_busy() or window.is_loading():
                idle_since = None
            elif idle_since is None:
                idle_since = time.monotonic()
            if idle_since is not None and time.monotonic() - idle_since >= settle:
                break
            if time.monotonic() > deadline:
                raise TimeoutError("the command did not finish within four minutes")
            time.sleep(0.01)
        app.processEvents()
        ws = window.work_space
        failed = [f"{item.name}: {item.cells.get(column)}" for item in (ws.items if ws is not None else [])
                  for column, mark in item.marks.items() if mark is False]
        if failed:
            raise RuntimeError("items failed: " + "; ".join(failed))

    def current_map():
        """The canvas of the map tab that is open."""
        panel = window._current_map_panel()
        if panel is None:
            raise RuntimeError("no map tab is open")
        return panel

    def command(name: str) -> None:
        """Press a button of the ribbon."""
        window.menu_action(name).trigger()
        wait()

    def bar_is_whole(panel) -> None:
        """The color bar has to be inside the canvas, whatever the size of the window."""
        if stand_in:
            return
        area, bar = panel.canvas().rect(), panel.canvas().bar_label().geometry()
        expect(area.contains(bar) and bar.width() >= 40 and bar.height() >= 40,
               f"the color bar is not completely visible: {bar.width()} x {bar.height()}")

    def choices() -> list:
        """The commands that the instruction line offers now, also the ones that a narrow window has no room for."""
        return [command for _label, command in window._guide_step.choices]

    def expect_step(title: str, *wanted) -> None:
        """The instruction line has to be about ``title`` and to offer the commands."""
        expect(title in window._guide_label.text() and all(name in choices() for name in wanted),
               f"expected the instruction '{title}' with {wanted}; it is '{window._guide_label.text()}' with {choices()}")

    def show_tab(panel) -> None:
        tabs.setCurrentWidget(panel)
        wait()

    def must_exist(*files) -> None:
        missing = [str(f) for f in files if not Path(f).is_file()]
        if missing:
            raise FileNotFoundError("expected output is missing: " + ", ".join(missing))

    def expect(condition, text: str) -> None:
        if not condition:
            raise RuntimeError(text)

    def shot(name: str, widget=None) -> None:
        """Save a picture of the window (or of a dialog) for a look at the layout."""
        try:
            screens_folder.mkdir(parents=True, exist_ok=True)
            pause(0.35)                      # let the charts redraw at their final size
            target = screens_folder / f"{len(screens) + 1:02d}_{name}.png"
            (widget or window).grab().save(str(target), "PNG")
            if target.is_file():
                screens.append(target)
        except Exception as problem:         # a missing picture must never fail the test
            notes.append(f"No picture of '{name}': {problem}")

    def step(name: str, action) -> None:
        errors_before, messages_before = len(handler_errors), len(window.quiet_log)
        try:
            action()
            app.processEvents()
            problems = handler_errors[errors_before:]
            problems += [f"{title}: {text}" for title, text in window.quiet_log[messages_before:]]
            if problems:
                raise RuntimeError("the window reported a problem:\n" + "\n".join(problems))
        except Skipped as reason:
            results.append((name, "", str(reason)))
        except Exception:
            causes = handler_errors[errors_before:]          # often the real reason
            causes += [f"{title}: {text}" for title, text in window.quiet_log[messages_before:]]
            results.append((name, "\n".join([traceback.format_exc(), *causes]), ""))
        else:
            results.append((name, "", ""))

    # ------------------------------------------------------------------ steps
    def start_empty() -> None:
        synthetic.write_bracket(main_folder / "set_1")
        synthetic.write_bracket(main_folder / "set_2", radiance=synthetic.scene() * 2.0)
        expect(photo_panel.is_empty() and not window._map_panels, "the views are not empty at the start")
        for name in ("open_photos", "open_folder", "open_hdr", "open_project"):
            expect(photo_panel.start_page().card(name) is not None, f"the start page does not offer {name}")
        shot("start")
        command("theme_dark")
        expect(style.is_dark() and window.app_settings["theme"] == "dark", "the dark theme is not in use")
        shot("start_dark")
        command("theme_light")
        expect(not style.is_dark(), "the light theme is not in use again")

    def open_main() -> None:
        expect(window.open_dropped([str(main_folder)]), "a folder that was dropped on the window was not opened")
        wait()
        expect_step("Make the HDR images", "make_hdr", "draw_mask")
        expect(len(window.work_space.items) == 2, f"expected 2 series, found {len(window.work_space.items)}")
        expect(tabs.currentWidget() is photo_panel, "the Photograph tab is not shown after opening a folder")
        shown = photo_panel.current_path()
        expect(shown is not None and shown.parent.name == "set_1", f"the first series is not shown: {shown}")
        expect(window._item_table.item(0, 1).text() == str(len(synthetic.EXPOSURES)),
               "the list does not show the number of photographs")
        expect(shown.name == "Image_4.jpg", f"a series should open on its middle exposure, not {shown.name}")
        photo_panel._next_button.click()                     # the arrows step through the series
        wait()
        expect(photo_panel.current_path().name == "Image_5.jpg", "the next photograph is not shown")
        photo_panel._previous_button.click()
        wait()
        photo_panel._previous_button.click()
        wait()
        expect(photo_panel.current_path().name == "Image_3.jpg", "the previous photograph is not shown")
        shot("folder_opened")

    def make_hdr_from_empty_page() -> None:
        show_tab(hdr_panel)
        expect(hdr_panel.is_empty(), "the HDR image tab should say that there is no HDR image yet")
        shot("no_hdr_yet")
        hdr_panel.empty_state().action_button().click()      # the "Make HDR" button of the empty page
        wait()
        must_exist(hdr_folder / "set_1" / "set_1_HDRI.hdr", hdr_folder / "set_2" / "set_2_HDRI.hdr",
                   main_folder / "CRF.txt")
        expect(tabs.currentWidget() is hdr_panel and not hdr_panel.is_empty(),
               "the new HDR image is not shown after Make HDR")
        expect(hdr_panel.current_path() == hdr_folder / "set_1" / "set_1_HDRI.hdr",
               f"the wrong file is shown: {hdr_panel.current_path()}")
        expect(window._item_table.item(0, 2).text() == "yes", "the list does not show that the HDR image exists")
        expect("HDR image made" in window._item_table.item(0, 3).text(), "the list does not show the result")
        expect_step("Import the HDR images", "import_made")
        shot("hdr_made")

    def select_rows() -> None:
        window._item_table.setCurrentCell(1, 0)              # what a click on the second row does
        pause(0.4)
        wait()
        expect(hdr_panel.current_path() == hdr_folder / "set_2" / "set_2_HDRI.hdr",
               f"selecting the second row did not show it: {hdr_panel.current_path()}")
        window.select_row(0)
        wait()
        expect(hdr_panel.current_path() == hdr_folder / "set_1" / "set_1_HDRI.hdr", "the first row is not shown again")

    def tone_mapping() -> None:
        wait(window.start_tonemap(hdr.TonemapSettings(algorithm="Mantiuk")))
        must_exist(hdr_folder / "set_1" / "set_1_HDRI_Mantiuk.png")
        expect_step("Pictures saved", "results", "go_on")
        window.run_command("go_on")

    def draw_mask() -> None:
        show_tab(hdr_panel)
        window._ribbon.show_page("Mask")
        expect_step("Draw a mask", "tool_circle2", "tool_polygon")
        view = hdr_panel.image_view()
        width, height = view.image_size()
        expect(width > 0, "the HDR image tab did not load an image")
        view.set_shape("circle", (width / 2.0, height / 2.0, min(width, height) * 0.4))
        expect_step("Adjust the shape", "save_shape", "clear_shape")
        state["mask"] = hdr_panel.save_mask_to(scratch / "mask.png")
        must_exist(state["mask"])
        expect(view.current_shape() is not None, "the shape should stay after saving, so that it can be adjusted")
        expect_step("Mask saved", "mask", "save_shape")
        view.nudge(1, 0)
        expect_step("Adjust the shape", "save_shape")        # changed after saving: it has to be saved again
        double = view.shape_mask((height * 2, width * 2))   # a mask for a file twice the size on screen
        expect(double is not None and double.shape[:2] == (height * 2, width * 2) and double.any()
               and not double.all(), "the mask for a larger file is wrong")
        command("clear_shape")
        expect(view.current_shape() is None, "the shape was not removed")
        for tool in ("rectangle", "ellipse", "circle2", "circle3", "polygon", ""):
            view.set_tool(tool)

    def draw_with_mouse() -> None:
        qtest = load_qt_test()
        if qtest is None:
            raise Skipped("QtTest is not installed, so mouse clicks could not be simulated")
        view = hdr_panel.image_view()
        viewport = view.viewport()
        width, height = (float(v) for v in view.image_size())

        def at(x, y):
            return view.mapFromScene(QtCore.QPointF(float(x), float(y)))

        def mouse(action, x, y) -> None:
            getattr(qtest, action)(viewport, Qt.LeftButton, Qt.NoModifier, at(x, y))
            app.processEvents()

        def expect_shape(kind, numbers) -> None:
            shape = view.current_shape()
            expect(shape is not None and shape.kind == kind, f"expected a {kind}, the view has {shape}")
            found = [float(v) for pair in shape.data for v in pair] if kind == "polygon" else [float(v) for v in shape.data]
            expect(len(found) == len(numbers) and all(abs(a - b) <= 2.5 for a, b in zip(found, numbers)),
                   f"the {kind} is at {found}; expected about {[round(v, 1) for v in numbers]}")
            expect(not view.active_tool(), f"the drawing tool stayed active after the {kind} was finished")

        for tool in ("rectangle", "ellipse"):                      # drag from corner to corner
            view.set_tool(tool)
            mouse("mousePress", 0.20 * width, 0.25 * height)
            mouse("mouseRelease", 0.70 * width, 0.80 * height)
            expect_shape(tool, (0.20 * width, 0.25 * height, 0.70 * width, 0.80 * height))
        view.set_tool("circle2")                                   # drag along the diameter
        mouse("mousePress", 0.30 * width, 0.50 * height)
        mouse("mouseRelease", 0.70 * width, 0.50 * height)
        expect_shape("circle", (0.50 * width, 0.50 * height, 0.20 * width))
        view.set_tool("circle3")                                   # three points on the edge
        radius = 0.30 * height
        for x, y in ((0.5 * width + radius, 0.5 * height), (0.5 * width, 0.5 * height + radius),
                     (0.5 * width - radius, 0.5 * height)):
            mouse("mouseClick", x, y)
        expect_shape("circle", (0.5 * width, 0.5 * height, radius))
        view.set_tool("polygon")                                   # corners, closed with the Enter key
        corners = ((0.20 * width, 0.20 * height), (0.80 * width, 0.30 * height), (0.50 * width, 0.80 * height))
        for x, y in corners:
            mouse("mouseClick", x, y)
        qtest.keyClick(view, Qt.Key_Return)
        app.processEvents()
        expect_shape("polygon", [v for corner in corners for v in corner])
        mask = view.shape_mask()
        expect(mask is not None and mask.any() and not mask.all(), "the polygon did not give a usable mask")
        shot("mask_drawn")
        view.set_tool("rectangle")                                 # Escape leaves a tool
        qtest.keyClick(view, Qt.Key_Escape)
        app.processEvents()
        expect(not view.active_tool(), "the Escape key did not leave the drawing tool")
        for tool in ("rectangle", "ellipse"):                      # a new shape starts on a clean image
            view.set_shape("rectangle", (1.0, 1.0, 9.0, 9.0))
            command("tool_" + tool)
            expect(view.current_shape() is None, "the old shape is still there after choosing another one")
            expect(view.active_tool() == tool and window.menu_action("tool_" + tool).isChecked(),
                   f"the tool {tool} is not active")
        expect_step("Draw the mask", "stop_drawing")
        command("tool_ellipse")                                    # the same button again: stop drawing
        expect(not view.active_tool(), "the second click did not switch the tool off")

    def adjust_with_mouse() -> None:
        qtest = load_qt_test()
        if qtest is None:
            raise Skipped("QtTest is not installed, so mouse clicks could not be simulated")
        view = hdr_panel.image_view()
        width, height = (float(v) for v in view.image_size())

        def drag(x0, y0, x1, y1) -> None:
            def at(x, y):
                return view.mapFromScene(QtCore.QPointF(float(x), float(y)))

            def move(point) -> None:
                if stand_in:
                    qtest.mouseMove(view.viewport(), point)
                    return
                # QTest moves the pointer of the computer, which is not possible everywhere: send the event itself
                there = view.viewport().mapToGlobal(point)
                event = QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(point.x(), point.y()),
                                          QtCore.QPointF(there.x(), there.y()), Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
                app.sendEvent(view.viewport(), event)

            qtest.mousePress(view.viewport(), Qt.LeftButton, Qt.NoModifier, at(x0, y0))
            move(at(0.5 * (x0 + x1), 0.5 * (y0 + y1)))
            move(at(x1, y1))
            qtest.mouseRelease(view.viewport(), Qt.LeftButton, Qt.NoModifier, at(x1, y1))
            app.processEvents()

        def near(numbers) -> None:
            found = view.current_shape().data
            expect(all(abs(a - b) <= 2.5 for a, b in zip(found, numbers)), f"the shape is at {found}, not {numbers}")

        x, y, radius = 0.4 * width, 0.5 * height, 0.2 * height
        view.set_shape("circle", (x, y, radius))
        shot("mask_adjust")
        drag(x + 0.3 * radius, y, x + 0.3 * radius + 0.1 * width, y)             # inside: move
        x += 0.1 * width
        near((x, y, radius))
        drag(x + radius, y, x + 1.5 * radius, y)                                 # a square: larger
        near((x, y, 1.5 * radius))
        before = view.current_shape().data
        for key in (Qt.Key_Right, Qt.Key_Down):
            qtest.keyClick(view, key)
        after = view.current_shape().data
        expect((after[0] - before[0], after[1] - before[1]) == (1.0, 1.0), "the arrow keys did not move the shape")
        command("edit_shape")
        view.set_shape("rectangle", (0.2 * width, 0.2 * height, 0.6 * width, 0.6 * height))
        drag(0.6 * width, 0.6 * height, 0.8 * width, 0.7 * height)               # a corner
        near((0.2 * width, 0.2 * height, 0.8 * width, 0.7 * height))
        qtest.keyClick(view, Qt.Key_Delete)
        expect(view.current_shape() is None, "the Delete key did not remove the shape")

    def tick_and_point() -> None:
        table = window._item_table
        for state_value, wanted in ((Qt.Unchecked, False), (Qt.Checked, True)):
            table.item(0, 0).setCheckState(state_value)
            app.processEvents()
            expect(window.work_space.items[0].checked is wanted, "ticking a row in the list did not reach the item")
        window.set_all_checked(False)
        expect(not any(item.checked for item in window.work_space.items), "untick all did not work")
        window.set_all_checked(True)
        seen = []
        hdr_panel.status_text.connect(seen.append)
        hdr_panel._on_hover(3.0, 2.0)
        hdr_panel._on_hover(-1.0, -1.0)
        expect(len(seen) == 2 and seen[0].startswith("x 3, y 2") and seen[1] == "", f"the pixel read-out is wrong: {seen}")

    def mask_and_resize_hdr() -> None:
        wait(window.start_mask(jobs.MaskOptions(mask_path=state["mask"], target="hdr", crop=True)))
        must_exist(hdr_folder / "MaskedHDR_Cropped_Dirs" / "Masked_Cropped_HDRIs_set_1" / "maskedCropped_set_1_HDRI.hdr")
        wait(window.start_resize(resize.ResizeOptions(percent=50, extension=".hdr")))
        must_exist(hdr_folder / "ResizedHdrImages_Dirs" / "ResizedHdr_set_1" / "resized_set_1_HDRI.hdr")
        expect_step("Images resized", "open_made", "results", "go_on")
        window.run_command("go_on")

    def false_color() -> None:
        for count, (key, quantity) in enumerate(photobiology.QUANTITIES.items(), start=1):
            command("map_" + key)                                # the icon in the Maps tab
            panel = window.map_panel(key)
            expect(panel is not None and tabs.currentWidget() is panel, f"the map of {key} did not open its own tab")
            shown = panel.current_result()
            expect(shown is not None and shown.key == key, f"the map of {key} is not shown")
            expect(tabs.count() == 2 + count, f"{tabs.count()} tabs are open, expected {2 + count}")
            expect(shown.path == hdr_folder / "set_1" / "set_1_HDRI.hdr", f"the map is of the wrong file: {shown.path}")
            expect(not (hdr_folder / "FCM_hdr").exists(), f"looking at the map of {quantity.menu_text} saved something")
            bar_is_whole(panel)
            if key in ("photopic", "mp_ratio"):
                shot("map_" + key)
        expect(stand_in or not window._list_box.isVisible(), "the image list should hide itself beside a map")
        expect_step("Blue channel map", "save_maps", "save_map")
        seen = []
        panel.status_text.connect(seen.append)
        panel._on_hover(3.0, 2.0)
        expect(len(seen) == 1 and seen[0].startswith("x 3, y 2"), f"the value read-out of the map is wrong: {seen}")
        window._close_buttons[key].click()                       # the small x on the tab
        wait()
        expect(window.map_panel(key) is None and tabs.count() == 8, "the map tab was not closed")

    def save_everything() -> None:
        window.run_command("save_maps")                          # what is open on screen does not matter
        wait()
        root = hdr_folder / "FCM_hdr"
        must_exist(*[root / name / f"{name}_HDRI_{quantity.legacy_name}.jpg" for name in ("set_1", "set_2")
                     for quantity in photobiology.QUANTITIES.values()])
        table = (root / jobs.ALL_STATISTICS).read_text(encoding="utf-8-sig").splitlines()
        expect(len(table) == 1 + 2 * len(photobiology.QUANTITIES), f"the combined table has {len(table)} lines")
        expect_step("All maps saved", "results", "report", "go_on")
        shot("all_maps_saved")
        window.run_command("go_on")

    def measure_areas() -> None:
        show_tab(window.map_panel("photopic"))
        panel = current_map()
        window._ribbon.show_page("Analysis")
        expect_step("Analysis", "area_rectangle", "area_polygon")
        view = panel.map_view()
        width, height = (float(v) for v in view.image_size())
        command("area_rectangle")
        expect(view.active_tool() == "rectangle" and window.menu_action("area_rectangle").isChecked(),
               "the tool for areas is not active")
        expect_step("Draw an area to measure", "stop_drawing")
        window.run_command("stop_drawing")
        expect(not view.active_tool(), "drawing was not stopped")
        whole = panel.shown_numbers()
        expect(whole is panel.current_result(), "the numbers should be those of the whole image")
        view.set_shape("rectangle", (0.05 * width, 0.55 * height, 0.35 * width, 0.9 * height))
        expect(panel.shown_numbers().area == "area 1" and "area 1" in panel._stats_card.title(),
               "statistics and histogram do not show the new area")
        view.set_shape("circle", (0.7 * width, 0.4 * height, 0.15 * height))
        expect(len(panel.areas()) == 2 and panel._area_table.rowCount() == 3, "the areas are not in the table")
        numbers = panel.area_statistics()
        expect(numbers[0].mean != numbers[1].mean, "both areas have the same mean")
        expect(panel.shown_numbers().stats == numbers[1], "the numbers are not those of area 2")
        expect_step("Area 2", "whole_image", "clear_areas")
        shot("areas")
        must_exist(panel.save_histogram_to(scratch / "area.png"))
        panel._area_table.setCurrentCell(1, 0)                   # the row of area 1
        expect(view.selected_index() == 0 and panel.shown_numbers().area == "area 1", "the row does not select its area")
        window.run_command("whole_image")
        expect(panel.shown_numbers() is whole and panel._area_table.currentRow() == 0, "the whole image is not shown")
        expect_step("2 areas measured", "area_rectangle")
        view.select_shape(1)
        show_tab(window.map_panel("melanopic"))
        expect(len(current_map().areas()) == 2, "the areas are not on the other map of the image")
        expect(current_map().shown_numbers().area == "area 2", "the other map does not show the selected area")
        saved = current_map().save_statistics_to(scratch / "areas.csv").read_text(encoding="utf-8-sig").splitlines()
        expect(len(saved) == 4 and ",area 2," in saved[3], "the areas are not in the saved statistics")
        current_map().map_view().clear_shape()                   # delete area 2
        show_tab(window.map_panel("photopic"))
        expect(len(panel.areas()) == 1 and panel.shown_numbers() is whole,
               "an area that was deleted on one map is still on the other")
        area = panel.areas()[0]
        command("clear_areas")
        expect(not panel.areas() and panel.shown_numbers() is whole and "area" not in panel._stats_card.title(),
               "after clearing the areas the numbers are not those of the whole image")
        qtest = load_qt_test()
        if qtest is not None:                                    # draw, click beside it, and drag beside it
            def spot(x, y):
                return view.mapFromScene(QtCore.QPointF(float(x), float(y)))

            view.set_shape(area.kind, area.data)
            for end, wanted in (((0.61, 0.21), "area 1"), ((0.8, 0.1), "")):
                qtest.mousePress(view.viewport(), Qt.LeftButton, Qt.NoModifier, spot(0.8 * width, 0.1 * height))
                qtest.mouseRelease(view.viewport(), Qt.LeftButton, Qt.NoModifier, spot(end[0] * width, end[1] * height))
                app.processEvents()
                expect(panel.shown_numbers().area == wanted, f"beside the areas: expected '{wanted}'")
            view.select_shape(0)
        else:
            view.set_shape(area.kind, area.data)

    def light_and_meter() -> None:
        path = hdr_folder / "set_1" / "set_1_HDRI.hdr"
        command("eye")
        dialog = window._quiet_dialog
        expect(isinstance(dialog, measure_dialogs.EyeDialog), "the window for the light at the eye did not open")
        first = dialog.measured()
        expect(first.illuminance > 0 and first.edi > 0, f"the light at the eye is {first}")
        shot("light_at_the_eye", dialog)
        dialog._view_box.setValue(120.0)
        dialog._measure()
        expect(dialog.measured().illuminance != first.illuminance, "the field of view has no effect")
        circle = dialog.view().current_shape()
        dialog.view().set_shape("circle", (circle.data[0], circle.data[1], 0.5 * circle.data[2]))
        dialog._measure()
        expect(abs(dialog.read_settings().radius - 0.5 * first.settings.radius) < 2.0, "the circle has no effect")
        dialog.show_settings(first.settings)
        window.keep_eye(path, first)
        dialog.close()
        must_exist(eye.save_result(scratch / "eye.csv", path, first, window.calibration_data))
        command("meter")
        dialog = window._quiet_dialog
        expect(isinstance(dialog, measure_dialogs.MeterDialog), "the window for the light meter did not open")
        shown = dialog._data
        expect(len(shown.luminances) == 1 and shown.illuminance is not None, "area or light at the eye is missing")
        dialog.type_values([2.0 * shown.luminances[0], 2.0 * shown.illuminance])
        expect(abs(dialog.scale() - 2.0) < 0.01, f"the factor is {dialog.scale()}, not 2")
        shot("light_meter", dialog)
        before = window.calibration_data
        window.apply_calibration(dialog.read_calibration())
        wait()
        now = current_map().area_statistics()[0].mean
        expect(abs(now / shown.luminances[0] - 2.0) < 0.01, "the map does not agree with the light meter")
        window.apply_calibration(before)
        wait()
        dialog.close()

    def compare_images() -> None:
        command("compare")
        panel = window._compare_panel
        expect(panel is not None and tabs.currentWidget() is panel, "the tab for comparing did not open")
        shown = panel.comparison()
        expect(shown is not None and shown.first.path != shown.second.path, "two images should be compared")
        expect(shown.first.vmin == shown.second.vmin and shown.first.vmax == shown.second.vmax,
               "the two maps do not have the same color scale")
        shot("compare")
        panel.choose_mode("ratio")
        wait()
        middle = panel.comparison().change.stats.median
        expect(1.5 < middle < 2.6, f"set 2 is twice as bright as set 1, but the ratio is {middle}")
        must_exist(panel.save_to(scratch / "compare.png"))
        window._close_buttons["compare"].click()
        wait()
        expect(window._compare_panel is None, "the tab was not closed")

    def make_reports() -> None:
        command("report")
        dialog = window._quiet_dialog
        expect(isinstance(dialog, measure_dialogs.ReportDialog), "the window for the report did not open")
        shot("report", dialog)
        options = dialog.read_options()
        dialog.close()
        expect(list(options.maps) == list(report.DEFAULT_MAPS), f"the report would have {options.maps}")
        wait(window.start_report(options, scratch / "report.pdf"))
        must_exist(scratch / "report.pdf")
        expect((scratch / "report.pdf").read_bytes()[:5] == b"%PDF-", "the report is not a PDF")
        expect_step("Report saved", "open_report", "go_on")

    def projects() -> None:
        show_tab(window.map_panel("photopic"))
        areas, calibration = current_map().areas(), window.calibration_data
        saved = window.save_project_file(scratch / "my project")
        must_exist(saved)
        expect(saved.suffix == ".opicmap", f"the project is called {saved.name}")
        command("start_over")
        window.apply_calibration(Calibration(y=3.0))
        expect(window.open_dropped([str(saved)]), "the project was not opened")
        wait()
        expect(len(window.work_space.items) == 2 and current_map().quantity_key() == "photopic",
               "the project did not bring back the images and the map")
        expect(current_map().areas() == areas and window.calibration_data == calibration,
               "the project did not bring back areas and calibration")
        expect(len(window._map_panels) == 6 and len(window._eyes) == 1, "the project did not bring back everything")
        current_map().clear_areas()

    def dark_theme() -> None:
        command("theme_dark")
        pause(0.3)
        shot("dark_map")
        show_tab(hdr_panel)
        shot("dark_hdr")
        dialog = PlotSettingsDialog("melanopic", window._all_plot_settings(), window)
        dialog.show()
        shot("dark_settings", dialog)
        dialog.close()
        command("theme_light")
        show_tab(window.map_panel("photopic"))

    def range_and_scale() -> None:
        show_tab(window.map_panel("photopic"))
        map_panel = current_map()
        shown = map_panel.current_result()
        expect(shown.key == "photopic" and shown.settings.range_mode == "auto",
               "the photopic map should fit its range to the image by default")
        command("range_fixed")                                  # the saved scale 10 to 3000
        shown = map_panel.current_result()
        expect(shown.settings.range_mode == "ticks" and (shown.vmin, shown.vmax) == (10.0, 3000.0),
               f"the fixed range is {shown.vmin} to {shown.vmax}")
        expect(window.menu_action("range_fixed").isChecked() and not window.menu_action("range_fit").isChecked(),
               "the ribbon does not show the range in use")
        map_panel._minimum_edit.setText("5")                    # typing a range
        map_panel._maximum_edit.setText("50")
        map_panel._maximum_edit.editingFinished.emit()
        wait()
        shown = map_panel.current_result()
        expect((shown.vmin, shown.vmax) == (5.0, 50.0), f"the typed range was not used: {shown.vmin} to {shown.vmax}")
        map_panel._maximum_edit.setText("1")                    # a maximum below the minimum is refused
        map_panel._maximum_edit.editingFinished.emit()
        wait()
        expect(map_panel.current_result() is shown and map_panel._maximum_edit.text() == "50",
               "a range that cannot be used was not refused")
        command("log_scale")                                    # linear scale
        expect(map_panel.current_result().settings.scale == "linear", "the scale did not become linear")
        command("log_scale")
        map_panel.choose_range(False, 1e-9, 1e-8)               # everything above the range: the notice appears
        wait()
        expect(map_panel.current_result().range_note() != "", "a map of one color should say so")
        shot("range_notice")
        map_panel._fit_button.click()                           # "Fit the range to this image"
        wait()
        shown = map_panel.current_result()
        expect(shown.settings.range_mode == "auto" and shown.range_note() == "", "fitting the range did not work")
        expect(plotsettings.load_settings("photopic").range_mode == "auto", "the choice of range was not saved")

    def save_outputs() -> None:
        map_panel = current_map()
        out = scratch / "saved"
        must_exist(map_panel.save_map_to(out / "map.jpg"), map_panel.save_bar_to(out / "bar.png"),
                   map_panel.save_bar_to(out / "bar.svg"), map_panel.save_histogram_to(out / "histogram.png"),
                   map_panel.save_statistics_to(out / "statistics.csv"))
        view = map_panel.save_view_to(out / "view.png")
        expect(stand_in or view.is_file(), "the view was not saved")

    def plot_settings() -> None:
        map_panel = current_map()
        shown = map_panel.current_result()
        command("plot_settings")
        dialog = window._quiet_dialog
        expect(isinstance(dialog, PlotSettingsDialog) and dialog.page_name() == "Text and background",
               "the plot settings did not open")
        for page in ("Text and background", "Color bar", "Histogram", "Title and range", "Colors of the map"):
            dialog.show_page(page)
            expect(dialog.page_name() == page, f"there is no page {page}")
            shot("settings_" + page.replace(" ", "_").lower(), dialog)
        fonts = dialog._field_editors["title_font"][1]           # one font for all plots of all maps
        fonts("Verdana")
        dialog._field_editors["major_length"][1](9.0)
        dialog.choose_map("cct")
        dialog._field_editors["title"][1]("Color temperature")
        dialog.choose_map(shown.key)
        window.apply_all_settings(dialog.read_all())
        wait()
        kept = plotsettings.load_settings("cct")
        expect(kept.title == "Color temperature" and kept.title_font == "Verdana" and kept.major_length == 9.0,
               "the settings do not count for the other maps")
        expect(plotsettings.load_settings(shown.key).title != "Color temperature", "the title of one map went to another")
        expect(map_panel.current_result().settings.title_font == "Verdana", "the map was not redrawn")
        for look in ("classic", "modern"):
            dialog.load_style(look)
            window.apply_all_settings(dialog.read_all())
            wait()
        dialog.close()
        expect(map_panel.current_result().settings.palette == plotsettings.default_settings(shown.key).palette,
               "the modern style was not restored")
        changed = plotsettings.load_settings(shown.key)          # every option of histogram and box plot at once
        changed.orientation = "vertical"
        changed.hist_fill, changed.hist_y, changed.hist_bins = "single color", "number of pixels", 40
        changed.box_whiskers, changed.median_color, changed.box_fill = "5 to 95 %", "#0000FF", "#FFE0A0"
        window.apply_plot_settings(changed, shown.key)
        wait()
        kept = map_panel.current_result().settings
        expect((kept.hist_bins, kept.box_whiskers, kept.orientation) == (40, "5 to 95 %", "vertical"),
               "the settings of histogram and box plot were not used")
        bar_is_whole(map_panel)
        shot("vertical_bar")
        show_tab(window.map_panel("melanopic"))
        expect(current_map().current_result().settings.orientation == "vertical", "the color bars are not alike")
        window.apply_plot_settings(plotsettings.default_settings("melanopic"), "melanopic")
        wait()
        show_tab(window.map_panel("photopic"))

    def side_panel_width() -> None:
        split = current_map()._side_split
        split.set_side_width(430)
        pause(0.2)
        expect(stand_in or abs(current_map()._side_column.width() - 430) <= 12,
               f"the panel is {current_map()._side_column.width()} wide, not 430")
        shot("wide_side_panel")
        window._on_side_resized(430)
        expect(window.app_settings["side_width"] == 430, "the width is not remembered")
        split.set_side_width(340)
        window._on_side_resized(340)

    def other_dialogs() -> None:
        map_panel = current_map()
        calibration = dialogs.CalibrationDialog(window.calibration_data, window)
        calibration.show()
        shot("calibration", calibration)
        calibration.close()
        window.apply_calibration(Calibration(y=2.0))            # the map on screen is made again
        wait()
        expect(map_panel.current_result().calibration.y == 2.0, "the map was not made again with the new calibration")
        window.apply_calibration(calibration.read_calibration())
        wait()
        tone = dialogs.ToneMappingDialog(window.tonemap_settings, window)
        tone.show()
        shot("tone_mapping", tone)
        tone.read_settings()
        tone.close()
        for kind in (workspace.FOLDERS, workspace.LDR, workspace.HDR):
            mask_dialog = dialogs.MaskDialog(kind, str(state.get("mask", "")), str(scratch), window)
            mask_dialog.read_options()
            resize_dialog = dialogs.ResizeDialog(kind, window)
            resize_dialog.show_options(resize.ResizeOptions(percent=12.5))
            expect(resize_dialog.read_options().percent == 12.5,
                   "the resize dialog did not return the percentage that was typed")
            expect(mask_dialog.read_options().background == "transparent" and mask_dialog.read_options().extension == ".png",
                   "the mask dialog does not propose transparent parts")
            if kind == workspace.FOLDERS:
                mask_dialog.show()
                shot("mask", mask_dialog)
                resize_dialog.show()
                shot("resize", resize_dialog)
            mask_dialog.close()
            resize_dialog.close()

    def photograph_list() -> None:
        window.open_photographs(paths.list_files(main_folder / "set_1", paths.LDR_EXTENSIONS))
        wait()
        expect(tabs.currentWidget() is photo_panel and photo_panel.current_path() is not None,
               "the first photograph is not shown")
        window.select_row(3)
        wait()
        expect(photo_panel.current_path().name == "Image_4.jpg", f"row 4 shows {photo_panel.current_path()}")
        shot("photograph_list")
        expect(not window._map_panels, "the maps of the last folder are still open")
        expect_step("Make the HDR image", "make_hdr", "draw_mask")
        window.run_command("draw_mask")
        expect(photo_panel.image_view().active_tool() == "circle2" and window._ribbon.page_name() == "Mask",
               "Draw a mask first did not start the drawing")
        window.run_command("stop_drawing")
        window._ribbon.show_page("HDRI")
        window.menu_action("make_hdr").trigger()
        wait()
        merged = main_folder / "set_1" / "set_1_HDRI.hdr"
        must_exist(merged)
        expect(tabs.currentWidget() is hdr_panel and hdr_panel.current_path() == merged,
               "the merged HDR image is not shown")
        wait(window.start_mask(jobs.MaskOptions(mask_path=state["mask"], background="white", extension=".jpg")))
        expect_step("Mask applied", "open_made", "results", "go_on")
        shot("mask_applied")
        wait(window.start_resize(resize.ResizeOptions(width=64, extension=".png")))
        must_exist(main_folder / "set_1" / "Masked_Images" / "masked_Image_1.jpg",
                   main_folder / "set_1" / "Resized_Images" / "resized_Image_1.png")
        window.run_command("go_on")
        expect_step("Import the HDR image", "import_made")
        window._guide_buttons[0].click()                        # "Import for analysis"
        wait()
        expect(window.work_space.kind == workspace.HDR and hdr_panel.current_path() == merged,
               "the HDR image was not imported for the analysis")
        expect(window._ribbon.page_name() == "Maps", "the ribbon does not show the Maps tab")
        shot("imported")
        command("map_melanopic")
        expect(current_map().current_result().path == merged, "the map of the imported HDR image is not shown")
        window.open_photographs(paths.list_files(main_folder / "set_1", paths.LDR_EXTENSIONS))
        wait()
        wait(window.start_mask(jobs.MaskOptions(mask_path=state["mask"], crop=True)))
        window.run_command("open_made")                         # the masked copies, to go on with them
        wait()
        expect(window.work_space.root.name == "Masked_Cropped_Images", "the masked images were not opened")

    def masked_photographs() -> None:
        """Transparent parts must not count anywhere: photograph, HDR image, maps and statistics."""
        own = workspace.usable_photographs(locate.TEST_SCENE) if locate.TEST_SCENE.is_dir() else []
        folder = scratch / "test scene"
        if len(own) >= 2:                                       # the user's own test case; only a copy is used
            folder.mkdir()
            for info in own:
                shutil.copy2(str(info.path), str(folder / info.path.name))
            notes.append(f"The masked photographs were {len(own)} copies from the folder '{locate.TEST_SCENE.name}'")
        else:
            shutil.copytree(str(main_folder / "set_1" / "Masked_Cropped_Images"), str(folder))
        window.open_photographs(paths.list_files(folder, paths.LDR_EXTENSIONS))
        wait()
        kept = np.logical_and.reduce([
            np.ones(image.shape[:2], bool) if data is None else data
            for image, data in (imio.read_photograph(file) for file in paths.list_files(folder, paths.LDR_EXTENSIONS))])
        masked = not bool(kept.all())
        expect(masked or len(own) >= 2, "the masked photographs have no transparent part")
        if masked:
            expect(photo_panel._current_rgb.shape[2] == 4, "the photograph is not shown with its transparent part")
        shot("masked_photograph")
        window.menu_action("make_hdr").trigger()
        wait()
        merged = paths.merged_hdr_file(folder)
        must_exist(merged)
        valid = masking.hdr_valid_mask(imio.read_hdr(merged))
        expect(not (valid & ~kept).any(), "transparent pixels of the photographs hold data in the HDR image")
        expect(valid.sum() >= 0.9 * kept.sum(), "too much of the photographs is missing in the HDR image")
        shot("masked_hdr")
        for key in ("photopic", "melanopic"):
            command("map_" + key)
            result = current_map().current_result()
            expect(result.path == merged and result.stats.count == int(valid.sum()),
                   f"the {key} statistics count {result.stats.count} pixels, but {int(valid.sum())} hold data")
            expect(np.array_equal(np.isfinite(result.values), valid), f"masked pixels have a value in the {key} map")
        shot("masked_map")
        if masked:
            view = current_map().save_view_to(scratch / "masked_view.png")
            if not stand_in:
                corner = imio.read_ldr(view)[4, 4].tolist()
                expect(min(corner) > 240, f"the space around the map is not white in the saved view: {corner}")
        command("save_maps")
        saved = [folder / "FCM_hdr" / f"{merged.stem}_{quantity.legacy_name}.{'png' if masked else 'jpg'}"
                 for quantity in photobiology.QUANTITIES.values()]
        must_exist(*saved)
        data = imio.read_photograph(saved[0])[1]                # map with its color bar below it
        expect(np.array_equal(np.ones(valid.shape, bool) if data is None else data[:valid.shape[0], :valid.shape[1]], valid),
               "the masked part of a saved map is not transparent")
        window.run_command("go_on")
        wait(window.start_tonemap(hdr.TonemapSettings()))
        toned = imio.read_photograph(folder / f"{merged.stem}_Reinhard.png")[1]
        expect(np.array_equal(np.ones(valid.shape, bool) if toned is None else toned, valid),
               "the tone-mapped picture does not leave out the masked part")
        window.run_command("go_on")

    def hdr_list() -> None:
        window.open_hdr_images([hdr_folder / "set_1" / "set_1_HDRI.hdr", hdr_folder / "set_2" / "set_2_HDRI.hdr"])
        wait()
        expect(tabs.currentWidget() is hdr_panel and not hdr_panel.is_empty(), "the first HDR image is not shown")
        command("map_photopic")
        map_panel = current_map()
        window._image_box.setCurrentIndex(1)                    # another image, chosen above the canvas
        wait()
        expect(map_panel.current_result().path == hdr_folder / "set_2" / "set_2_HDRI.hdr", "image 2 is not shown")
        expect(window._item_table.currentRow() == 1, "the list does not follow the choice above the canvas")
        command("save_maps")                                    # all maps of all ticked rows
        must_exist(*[hdr_folder / name / "FCM_hdr" / f"{name}_HDRI_{quantity.legacy_name}.jpg"
                     for name in ("set_1", "set_2") for quantity in photobiology.QUANTITIES.values()],
                   hdr_folder / "FCM_hdr" / jobs.ALL_STATISTICS)
        window.run_command("go_on")
        shot("hdr_list")

    def window_sizes() -> None:
        window.showNormal()
        for name, width, height in (("small", 1000, 620), ("tiny", 760, 480), ("tall", 800, 900), ("wide", 1360, 560)):
            window.resize(width, height)
            pause(0.5)
            bar_is_whole(current_map())
            shot(f"window_{name}")
        window.resize(1360, 820)

    def ribbon_looks() -> None:
        ribbon = window._ribbon
        for page in ("File", "HDRI", "Mask", "Maps", "Analysis", "Plot Settings", "Export", "View", "Help"):
            ribbon.show_page(page)
            expect(ribbon.page_name() == page, f"the ribbon has no tab {page}")
            shot("ribbon_" + page.lower().replace(" ", "_"))
        expect(len(ribbon._ribbon_pages) == 9, "the ribbon has a tab that is not checked")
        ribbon.show_page("Maps")
        tall = ribbon.height()
        command("ribbon_small")
        pause(0.3)
        expect(stand_in or ribbon.height() < 0.75 * tall, "the ribbon with small icons is not lower")
        expect(ribbon.look() == "compact" and window.app_settings["ribbon"] == "compact", "the icons did not get small")
        shot("ribbon_small_icons")
        command("ribbon_tabs")
        shot("ribbon_only_tabs")
        command("ribbon_large")
        expect(ribbon.look() == "expanded", "the icons did not get large again")

    def show_and_hide() -> None:
        for name, widget in (("show_list", window._list_box), ("show_log", window._log_view)):
            command(name)
            expect(window.menu_action(name).isChecked() and (stand_in or widget.isVisible()), f"{name} did not show it")
            if name == "show_log":
                shot("list_and_log")
            command(name)
            expect(stand_in or not widget.isVisible(), f"{name} did not hide it")
        command("show_side")
        shot("only_the_map")
        command("show_side")
        command("zoom_full")
        command("zoom_fit")

    def begin_again() -> None:
        command("start_over")
        expect(window.work_space is None and not window._map_panels and tabs.count() == 2, "the window was not emptied")
        expect(photo_panel.is_empty() and hdr_panel.is_empty(), "an image is still on a canvas")
        expect(photo_panel.image_view().current_shape() is None, "a mask shape is still there")
        expect(window._item_table.rowCount() == 0 and window._image_box.count() == 0, "the list is not empty")
        expect("open_photos" in choices() and "open_project" in choices(), "the instructions do not start again")
        must_exist(hdr_folder / "set_1" / "set_1_HDRI.hdr")     # files stay
        shot("started_over")
        window.open_main_folder(main_folder)                    # and everything works again
        wait()
        expect(not photo_panel.is_empty(), "nothing can be opened after starting over")

    def finish() -> None:
        window.show_guide()
        shot("quick_guide", window._guide_dialog)
        window._guide_dialog.close()
        window.show_about()
        window.save_app_settings()

    steps = [
        ("start with an empty window", start_empty), ("open a main folder that was dropped", open_main),
        ("make HDR images with the button of the empty page", make_hdr_from_empty_page),
        ("select rows", select_rows), ("tone mapping", tone_mapping), ("draw and save a mask", draw_mask),
        ("draw every mask shape with the mouse", draw_with_mouse),
        ("move and adjust a shape with mouse and keys", adjust_with_mouse),
        ("tick rows and read pixel values", tick_and_point), ("mask and resize HDR images", mask_and_resize_hdr),
        ("false-color maps of all seven quantities", false_color),
        ("save all maps with one table", save_everything),
        ("range and scale of a map", range_and_scale), ("measure areas", measure_areas),
        ("light at the eye and light meter", light_and_meter), ("compare two images", compare_images),
        ("report", make_reports), ("save and open a project", projects),
        ("save map, view, color bar, histogram and statistics", save_outputs), ("plot settings", plot_settings),
        ("width of the panel at the right", side_panel_width), ("dark theme", dark_theme),
        ("calibration, tone-mapping, mask and resize dialogs", other_dialogs),
        ("photograph list: make HDR, mask, resize, import the result", photograph_list),
        ("masked photographs: transparent parts are left out", masked_photographs),
        ("HDR image list: views and saving all maps", hdr_list),
        ("color bar at every window size", window_sizes), ("large and small icons", ribbon_looks),
        ("show and hide list, log and side panel", show_and_hide), ("start over", begin_again),
        ("about box and saving the settings", finish),
    ]
    for name, action in steps:
        step(name, action)

    try:
        screen = app.primaryScreen()
        area = screen.availableGeometry()
        screen_text = (f"Screen {int(area.width())} x {int(area.height())} available, "
                       f"scale {float(screen.devicePixelRatio()):.2f}")
    except Exception:
        screen_text = "Screen size unknown"

    window.close()
    app.processEvents()
    sys.excepthook = previous_hook
    if handler_errors and not any(error for _name, error, _skipped in results):
        results.append(("closing the window", handler_errors[-1], ""))

    failures = [entry for entry in results if entry[1]]
    skipped = [entry for entry in results if entry[2]]
    lines = [f"{APP_TITLE} {__version__} self-test", _versions(), screen_text, ""]
    for name, error, reason in results:
        lines.append(("FAILED  " if error else "skipped " if reason else "ok      ") + name)
        if reason:
            lines.append("        " + reason)
        if error:
            lines.extend("        " + line for line in error.rstrip().splitlines())
    lines.append("")
    lines.extend(notes)
    if screens:
        lines.append(f"{len(screens)} pictures of the window were saved in {screens_folder.name}")
    if failures:
        lines.append(f"SELF-TEST FAILED: {len(failures)} of {len(results)} steps")
    elif skipped:
        lines.append(f"SELF-TEST PASSED: {len(results) - len(skipped)} steps, {len(skipped)} skipped")
    else:
        lines.append(f"SELF-TEST PASSED: all {len(results)} steps")
    text = "\n".join(lines)
    print(text)
    try:
        report_file.write_text(text + "\n", encoding="utf-8")
    except OSError:
        pass
    shutil.rmtree(scratch, ignore_errors=True)
    return 1 if failures else 0


if __name__ == "__main__":
    import run_app

    run_app.find_conda_libraries()
    sys.exit(run(sys.argv))
