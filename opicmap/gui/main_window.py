"""The main window.

It owns the open workspace and the settings, asks for options through the
dialogs, starts jobs of the processing core in a background thread and shows
what they report. It contains no image processing of its own.

From top to bottom:

* the ribbon with every command, in the order of the work;
* one line that says what can be done next, with the buttons for it (the texts
  come from :mod:`opicmap.core.guide`);
* the canvases as tabs: the photograph, the HDR image, and one tab per map,
  named after the map. The image list is beside them only while it is needed;
* the status bar with the progress and the calibration in use.

Every command exists twice: ``ask_...`` shows a dialog, ``start_...`` runs
with given options. The self-test (and any future scripting) uses the
``start_...`` half directly.
"""
from __future__ import annotations

import html
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

from .. import APP_SUBTITLE, APP_TITLE, __version__
from ..core import (appsettings, eye, falsecolor, guide, hdr, jobs, paths, photobiology, plotsettings, preview, project,
                    report, resize, workspace)
from ..core.exif import format_exposure_time
from ..core.photobiology import Calibration
from . import dialogs, measure_dialogs, shortcut, style
from .icons import icon
from .image_view import TOOL_HINTS
from .panels import ComparePanel, FalseColorPanel, ImagePanel
from .qt import QAction, Qt, QtCore, QtGui, QtWidgets, accepted, run_modal
from .ribbon import COMPACT, EXPANDED, TABS_ONLY, Ribbon
from .settings_dialog import PlotSettingsDialog
from .widgets import EMPTY_VALUE, bold_font, hint_label, make_button, standard_icon
from .worker import JobThread

log = logging.getLogger(__name__)

IMAGE_FILTER = "Images (*.jpg *.jpeg *.jpe *.png *.tif *.tiff *.bmp *.gif);;All files (*)"
HDR_FILTER = "HDR images (*.hdr *.exr);;All files (*)"
PROJECT_FILTER = "OpicMap project (*.opicmap)"

# What the list is called, and its columns, for each kind of content.
LIST_TITLES = {workspace.FOLDERS: "Series", workspace.LDR: "Photographs", workspace.HDR: "HDR images"}
LIST_COLUMNS = {
    workspace.FOLDERS: ["Series", "Photographs", "HDR image", "Result"],
    workspace.LDR: ["Photograph", "Exposure (s)", "F-number", "ISO", "Result"],
    workspace.HDR: ["HDR image", "Result"],
}
# quantity -> (label under its icon, name of its tab)
MAP_NAMES = {
    "photopic": ("Photopic", "Photopic"),
    "melanopic": ("Melanopic", "Melanopic"),
    "mp_ratio": ("M/P\nratio", "M/P ratio"),
    "cct": ("Color\ntemperature", "CCT"),
    "red": ("Red\nchannel", "Red channel"),
    "green": ("Green\nchannel", "Green channel"),
    "blue": ("Blue\nchannel", "Blue channel"),
}
MASK_TOOLS = ("rectangle", "ellipse", "circle2", "circle3", "polygon")
AREA_TOOLS = ("rectangle", "circle2", "polygon")
START_TEXT = "Import photographs, open a main folder, import HDR images or open a project first (File tab)."
# title of a job -> what the instructions call it when it has finished
FINISHED = {"Mask": "mask", "Resize": "resize", "Save all maps": "maps", "Report": "report"}
GUIDE_TEXT = """
<p style="font-size:11pt"><b>From photographs to maps and a report</b></p>
<ol>
<li><b>File:</b> import the photographs of one series: the same view, taken with a fixed camera at different
exposure times. For several series, open the main folder that holds one sub-folder per series. You can also drop
files or folders on the window.</li>
<li><b>Mask</b> (optional): draw a shape on the photograph, for example a circle around a fisheye view. Drag it, pull
its squares or use the arrow keys until it fits. <i>Save mask</i> stores it, <i>Apply mask</i> cuts the images.</li>
<li><b>HDRI:</b> <i>Make HDR</i> merges the photographs into one HDR image. Import it with the button that appears.</li>
<li><b>Analysis, Calibrate:</b> the maps are only as right as these coefficients. <i>With a light meter</i> finds
the factor from your own readings.</li>
<li><b>Maps:</b> click a map, for example <i>Melanopic</i>. Each opens in its own tab.</li>
<li><b>Analysis</b> (optional): draw areas on a map; statistics, histogram and box plot then show the selected area.
Also light at the eye, and comparing two images.</li>
<li><b>Plot Settings:</b> the color range, and the look of all maps, color bars and histograms.</li>
<li><b>Export:</b> the PDF report of the whole scene, with your measured areas when there are any. <i>Save this map</i> saves
the map you see; <i>Save all maps</i> saves all seven maps of all ticked images and one table with all statistics. Also the
view, the color bar, the histogram and the statistics as files.</li>
</ol>
<p><b>Good to know</b></p>
<ul>
<li>Mouse wheel: zoom. Drag: move the image. Point at a map to read its value at the bottom of the window.</li>
<li>Drag the line beside the image list or the panel at the right to make them wider or narrower.</li>
<li><i>View</i> has the light and the dark theme, and shows or hides the parts of the window.</li>
<li><i>File, Save project</i> keeps everything that is open, to go on another day.</li>
<li>Masked parts are left out of the maps, the statistics, histograms and everything else. For photographs this means
transparent parts (PNG files); parts that a mask made black or white count as real pixels.</li>
<li>Your own files are never changed or deleted.</li>
</ul>
"""


def load_preview_payload(path, cache=None, position: str = "", can_step: bool = False) -> dict:
    """Everything an image tab shows for one file (runs in a background thread)."""
    rgb, is_hdr, full_size = jobs.load_preview(path, cache)
    payload = {"path": str(path), "rgb": rgb, "is_hdr": is_hdr, "full_size": full_size, "position": position,
               "can_step": can_step, "histograms": None, "stats": None}
    if not is_hdr:
        payload["histograms"], payload["stats"] = preview.channel_histograms(rgb)
    return payload


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, quiet_mode: bool = False):
        super().__init__()
        self.quiet_mode = quiet_mode  # True in the self-test: messages go to the log, not to pop-ups
        self.quiet_log = []           # (title, text) of every message that would have been a pop-up
        self.work_space: Optional[workspace.Workspace] = None
        self.app_settings = appsettings.load()
        self.calibration_data = Calibration.load(appsettings.calibration_file())
        self.tonemap_settings = hdr.TonemapSettings.from_dict(self.app_settings.get("tonemap") or {})
        stored = self.app_settings.get("report") or {}
        self._report_options = report.ReportOptions(
            maps=[key for key in stored.get("maps", report.DEFAULT_MAPS) if key in photobiology.QUANTITIES],
            paper=str(stored.get("paper", "Letter")))
        self._hdr_cache = jobs.HdrCache()
        self._running_job: Optional[JobThread] = None
        self._job_title = ""
        self._job_started_at = 0.0
        self._job_result_callback = None
        self._job_success_callback = None
        self._view_thread: Optional[JobThread] = None
        self._view_request = None     # (view name, function, arguments, deliver) waiting for the view thread
        self._view_deliver = None
        self._view_name = ""          # the view the view thread is working for
        self._view_keys = {}          # view name -> what that view shows now
        self._map_panels = {}         # quantity -> its canvas (one tab each)
        self._compare_panel: Optional[ComparePanel] = None
        self._areas: Dict[str, List] = {}                   # HDR file -> its measured areas
        self._area_shown: Dict[str, int] = {}               # HDR file -> the area whose numbers are shown (-1: none)
        self._eyes: Dict[str, eye.EyeSettings] = {}         # HDR file -> the circle of its fisheye view
        self._photo_row = ""          # the series whose photographs are being looked at
        self._photo_step = 0          # which one of them, counted from the middle exposure
        self._pending_tool = ""       # a mask tool chosen before its image was on screen
        self._mask_saved_now = False  # a mask was saved in this session: "Apply mask" is the next step
        self._guide_buttons = []
        self._guide_step = guide.Step("", "")
        self._made_now = 0            # how many HDR images belong to the ticked photographs or series
        self._after_job = None        # something to do as soon as the running job has ended
        self._finished = ""           # the command that has just finished, until the user goes on
        self._last_summary: Optional[jobs.Summary] = None
        self._project_file: Optional[Path] = None
        self._table_updating = False
        self._results_folder: Optional[Path] = None
        self._menu_actions = {}
        self._action_pictures = {}    # name of a command -> its icon, to draw it again in another theme
        self._job_actions = []
        # what the buttons of the instruction line can do besides the commands of the ribbon
        self._guide_commands = {
            "cancel": self.cancel_job, "stop_drawing": self.stop_drawing, "go_on": self.go_on,
            "import_made": self.import_made_hdr, "open_made": self.open_made_images, "open_report": self.open_report,
            "draw_mask": self.draw_mask, "save_compare": self.save_comparison,
            "whole_image": self.show_whole_image}

        self.setAcceptDrops(True)
        self.setWindowIcon(icon("app"))
        self.setContextMenuPolicy(Qt.NoContextMenu)
        self._ok_icon = standard_icon(self, "SP_DialogApplyButton")
        self._fail_icon = standard_icon(self, "SP_MessageBoxWarning")
        self._select_timer = QtCore.QTimer(self)   # a short pause, so that moving through the list stays smooth
        self._select_timer.setSingleShot(True)
        self._select_timer.setInterval(80)
        self._select_timer.timeout.connect(self._refresh_view)
        self._build_actions()
        self._build_central()
        self._build_status_bar()
        self._refresh_table()
        self._update_calibration_label()
        self._refresh_view()
        self._update_title()
        self._update_window()
        self._log_line(f"{APP_TITLE} {__version__} is ready.")

    # ================================================================ building
    def _make_action(self, name, text, handler, shortcut_keys="", tip="", checkable=False, checked=False,
                     job=False, picture=""):
        action = QAction(text, self)
        self._action_pictures[name] = picture or name
        action.setIcon(icon(picture or name))
        if shortcut_keys:
            action.setShortcut(QtGui.QKeySequence(shortcut_keys))
            self.addAction(action)            # the keys work whichever tab of the ribbon is open
        if checkable:
            action.setCheckable(True)
            action.setChecked(checked)
        help_text = text.replace("\u2026", "") + (f" ({shortcut_keys})" if shortcut_keys else "")
        action.setToolTip(f"<p><b>{help_text}</b></p><p>{tip}</p>" if tip else help_text)
        action.setStatusTip(tip)
        if handler is not None:
            action.triggered.connect(lambda *_args, call=handler: call())
        if job:
            self._job_actions.append(action)
        self._menu_actions[name] = action
        return action

    def menu_action(self, name: str):
        """The action behind a command, for example ``menu_action("make_hdr")``."""
        return self._menu_actions[name]

    def _build_actions(self) -> None:
        make = self._make_action
        self._ribbon = ribbon = Ribbon()

        ribbon.add_page("File", [
            ("Open", [
                (make("open_photos", "Import photographs\u2026", self.ask_photographs, "Ctrl+I",
                      "The photographs of one series: the same view at different exposures.", job=True),
                 "Import\nphotographs"),
                (make("open_folder", "Open main folder\u2026", self.ask_main_folder, "Ctrl+O",
                      "A folder with one sub-folder per series, to work on many series at once.", job=True),
                 "Open main\nfolder"),
                (make("open_hdr", "Import HDR images\u2026", self.ask_hdr_images, "Ctrl+H",
                      "HDR images (.hdr, .exr) for the analysis.", job=True),
                 "Import HDR\nimages")]),
            ("Project", [
                (make("open_project", "Open a project\u2026", self.ask_project, "Ctrl+Shift+O",
                      "Everything as it was when the project was saved: images, maps, areas and settings.", job=True),
                 "Open\nproject"),
                (make("save_project", "Save the project\u2026", self.ask_save_project, "Ctrl+S",
                      "Keep all that is open in one small file, to go on another day."), "Save\nproject")]),
            ("Results", [
                (make("results", "Open the results folder", self.open_results_folder,
                      tip="The folder of the files that were saved last."), "Results\nfolder")]),
            ("Session", [
                (make("start_over", "Start over", self.start_over, "Ctrl+N",
                      "Close all images and maps and begin with an empty window. No file is deleted.", job=True),
                 "Start\nover"),
                (make("close", "Exit", self.close, "Ctrl+Q"), "Exit")]),
        ])
        ribbon.add_page("HDRI", [
            ("Merge", [
                (make("make_hdr", "Make HDR", self.start_make_hdr, "Ctrl+M",
                      "Merge the ticked photographs into one HDR image (one per series for a main folder).", job=True),
                 "Make\nHDR"),
                (make("align", "Align photographs", None, checkable=True,
                      checked=bool(self.app_settings.get("align", True)),
                      tip="Correct small camera movements (up to 63 pixels) before merging. Masked parts and the black "
                          "frame around a fisheye view are ignored."),
                 "Align\nphotographs"),
                (make("recompute", "New camera response", None, checkable=True,
                      tip="Calculate the response curve again instead of using CRF.txt. "
                          "The old CRF.txt is kept under a new name."), "New camera\nresponse")]),
            ("Edit", [
                (make("tonemap", "Tone mapping\u2026", self.ask_tonemap,
                      tip="Save an ordinary picture (PNG) of each HDR image, for reports and slides.", job=True),
                 "Tone\nmapping"),
                (make("resize", "Resize\u2026", self.ask_resize, tip="Save smaller or larger copies.", job=True),
                 "Resize")]),
        ])
        shapes = {"rectangle": ("Rectangle", "Rectangle"), "ellipse": ("Ellipse", "Ellipse"),
                  "circle2": ("Circle, 2 points", "Circle\n2 points"),
                  "circle3": ("Circle, 3 points", "Circle\n3 points"), "polygon": ("Polygon", "Polygon")}
        ribbon.add_page("Mask", [
            ("1  Draw on the image", [
                (make("tool_" + tool, shapes[tool][0], lambda chosen=tool: self.choose_mask_tool(chosen),
                      checkable=True, tip=TOOL_HINTS[tool] + " A shape that is still on the image is removed first."),
                 shapes[tool][1]) for tool in MASK_TOOLS]),
            ("2  Adjust it", [
                (make("edit_shape", "Move and adjust the shape", self.edit_mask_shape,
                      tip="Drag inside the shape to move it, drag a white square to change its size. The arrow keys "
                          "move it by one pixel, with Shift by ten."), "Move,\nadjust"),
                (make("clear_shape", "Remove shape", self.clear_mask_shape), "Remove\nshape")]),
            ("3  Keep it", [
                (make("save_shape", "Save mask\u2026", self.save_mask_shape,
                      tip="Store the shape as a black and white mask image."), "Save\nmask")]),
            ("4  Use it", [
                (make("mask", "Apply mask\u2026", self.ask_mask, job=True,
                      tip="Keep only the area inside the mask, in every ticked image."), "Apply\nmask")]),
        ])
        ribbon.add_page("Maps", [
            ("Maps", [
                (make("map_" + key, quantity.menu_text, lambda chosen=key: self.show_quantity(chosen), job=True,
                      tip="Opens in its own tab. Nothing is saved until you choose it in the Export tab."),
                 MAP_NAMES[key][0]) for key, quantity in photobiology.QUANTITIES.items()]),
        ])
        areas = {"rectangle": "Rectangle", "circle2": "Circle", "polygon": "Polygon"}
        ribbon.add_page("Analysis", [
            ("Area on the map", [
                (make("area_" + tool, f"Measure an area: {areas[tool].lower()}",
                      lambda chosen=tool: self.choose_area_tool(chosen), checkable=True,
                      tip=TOOL_HINTS[tool] + " Its statistics, histogram and box plot appear at the right."),
                 areas[tool]) for tool in AREA_TOOLS]
             + [(make("clear_areas", "Remove all areas", self.clear_areas, tip="Of the image on screen."),
                 "Clear\nareas")]),
            ("At the eye", [
                (make("eye", "Light at the eye\u2026", self.ask_eye, job=True,
                      tip="Illuminance and melanopic EDI at the position of the camera, from a fisheye HDR image."),
                 "Light at\nthe eye")]),
            ("Calibrate", [
                (make("calibrate", "Calibration\u2026", self.ask_calibration,
                      tip="Coefficients that turn pixel values into real quantities. All maps use them."),
                 "Coefficients"),
                (make("meter", "Calibrate with a light meter\u2026", self.ask_meter, job=True,
                      tip="Find the factor from what a spot meter or a lux meter showed."), "With a\nlight meter")]),
            ("Compare", [
                (make("compare", "Compare two images", self.show_compare,
                      tip="The same map of two HDR images on one color scale, and the difference."),
                 "Two\nimages")]),
        ])
        ribbon.add_page("Plot Settings", [
            ("Color range", [
                (make("range_fit", "Fit range", lambda: self._change_range(True), checkable=True,
                      tip="The colors span the image on screen."), "Fit\nrange"),
                (make("range_fixed", "Fixed range", lambda: self._change_range(False), checkable=True,
                      tip="The same scale for every image, so that images can be compared."), "Fixed\nrange"),
                (make("log_scale", "Logarithmic scale", self._change_scale, checkable=True,
                      tip="Useful when bright and dark areas are far apart."), "Log\nscale")]),
            ("Look of all plots", [
                (make("plot_settings", "Plot settings\u2026", self.ask_plot_settings,
                      tip="Fonts, color bar, ticks, histogram and box plot of all maps; title, range and colors of each map."),
                 "All\nsettings")]),
        ])
        ribbon.add_page("Export", [
            ("Report", [
                (make("report", "Report\u2026", self.ask_report, job=True,
                      tip="A PDF with one page per image: picture, maps, statistics and calibration, and the measured "
                          "areas and the light at the eye when there are any."), "PDF\nreport")]),
            ("Maps", [
                (make("save_map", "Save this map\u2026", lambda: self._save_of_map("save_map"),
                      tip="Only the map on screen, at full resolution, with its color bar."), "Save\nthis map"),
                (make("save_maps", "Save all maps", self.start_save_all, job=True,
                      tip="All seven maps of every ticked image, and one table with all their statistics. "
                          "It does not matter which maps are open."), "Save\nall maps")]),
            ("From the map on screen", [
                (make("save_view", "Save the canvas as it is on screen\u2026", lambda: self._save_of_map("save_view"),
                      tip="With the present zoom, the measured areas and the color bar."), "View"),
                (make("save_bar", "Save color bar\u2026", lambda: self._save_of_map("save_bar")), "Color\nbar"),
                (make("save_histogram", "Save histogram\u2026", lambda: self._save_of_map("save_histogram"),
                      tip="Histogram and box plot."), "Histogram"),
                (make("save_statistics", "Save statistics\u2026", lambda: self._save_of_map("save_statistics"),
                      tip="Of the whole image and of the measured areas."), "Statistics")]),
        ])
        looks = [
            make("ribbon_large", "Large icons", lambda: self._ribbon.set_look(EXPANDED), checkable=True),
            make("ribbon_small", "Small icons", lambda: self._ribbon.set_look(COMPACT), checkable=True),
            make("ribbon_tabs", "Only the tab names", lambda: self._ribbon.set_look(TABS_ONLY), checkable=True,
                 tip="Click a tab to see its icons. Double-click a tab to bring them back.")]
        ribbon.add_page("View", [
            ("Show", [
                (make("show_list", "Image list", self._toggle_list, "F2", checkable=True,
                      tip="The list of open images. It hides itself while you look at a map."), "Image\nlist"),
                (make("show_side", "Side panel", self._toggle_side, "F3", checkable=True,
                      checked=bool(self.app_settings.get("side_visible", True)),
                      tip="Range, statistics, histogram and box plot beside the canvas."), "Side\npanel"),
                (make("show_log", "Activity log", self._toggle_log, "F4", checkable=True,
                      tip="What was done, and how long it took."), "Activity\nlog"),
                (make("show_tips", "Instructions", self._toggle_tips, checkable=True,
                      checked=bool(self.app_settings.get("tips", True)),
                      tip="The line that says what can be done next."), "Instructions")]),
            ("Theme", [
                (make("theme_light", "Light theme", lambda: self.set_theme(style.LIGHT), checkable=True), "Light"),
                (make("theme_dark", "Dark theme", lambda: self.set_theme(style.DARK), checkable=True,
                      tip="Only the window. Saved maps, color bars and reports keep the colors of the plot settings."),
                 "Dark")]),
            ("Zoom", [
                (make("zoom_fit", "Fit in window", lambda: self._zoom("fit_view"), "Ctrl+0"), "Fit in\nwindow"),
                (make("zoom_full", "Actual size", lambda: self._zoom("actual_size"), "Ctrl+1"), "Actual\nsize")]),
            ("Ribbon", [(looks[0], "Large\nicons"), (looks[1], "Small\nicons"), (looks[2], "Only\ntabs")]),
        ])
        ribbon.add_page("Help", [
            ("Learn", [(make("guide", "Quick guide", self.show_guide, "F1", "All steps on one page."), "Quick\nguide")]),
            ("Set up", [
                (make("shortcut", "Create a desktop shortcut", self.create_shortcut,
                      tip="An OpicMap icon on the desktop. It opens the app without a command window."),
                 "Desktop\nshortcut"),
                (make("settings_folder", "Open the settings folder", self.open_settings_folder), "Settings\nfolder"),
                (make("log_file", "Open the log file", self.open_log_file), "Log\nfile")]),
            ("Program", [(make("about", "About", self.show_about), "About")]),
        ])
        ribbon.set_look_menu(looks)
        ribbon.look_changed.connect(self._on_ribbon_look)
        ribbon.page_changed.connect(lambda *_args: self._update_window())
        ribbon.set_look(str(self.app_settings.get("ribbon") or EXPANDED))

    def set_theme(self, name: str) -> None:
        """Change the colors of the whole window, now and for the next start."""
        self.app_settings["theme"] = name
        app = QtWidgets.QApplication.instance()
        if style.theme != name:
            style.apply(app, name)
            for command, action in self._menu_actions.items():
                action.setIcon(icon(self._action_pictures[command]))
            self._ribbon.refresh_theme()
            self._list_button.setIcon(icon("show_list"))
            for index in range(self._view_tabs.count()):
                self._view_tabs.setTabIcon(index, icon(self._tab_picture(self._view_tabs.widget(index))))
            for button in self._close_buttons.values():
                button.setIcon(icon("close_tab"))
            self._refresh_looks()
        self._update_window()

    def _refresh_looks(self) -> None:
        """Draw every plot on screen again, after a change of the theme or of the shared plot settings."""
        for panel in self._all_panels():
            panel.refresh_look()

    def _on_ribbon_look(self, look) -> None:
        self.app_settings["ribbon"] = str(look)
        for name, value in (("ribbon_large", EXPANDED), ("ribbon_small", COMPACT), ("ribbon_tabs", TABS_ONLY)):
            self._menu_actions[name].setChecked(value == look)

    def _build_central(self) -> None:
        # ---- one line that says what can be done next, with the buttons for it
        self._guide_frame = QtWidgets.QFrame()
        self._guide_frame.setObjectName("guide")
        guide_layout = QtWidgets.QHBoxLayout(self._guide_frame)
        guide_layout.setContentsMargins(12, 5, 8, 5)
        guide_layout.setSpacing(6)
        self._guide_label = hint_label("", "guide")
        self._guide_label.setTextFormat(Qt.RichText)
        guide_layout.addWidget(self._guide_label, 1)
        self._guide_choices = []                       # (label, command) of the buttons that are shown
        for index in range(4):
            button = make_button("", "primary" if index == 0 else "guide")
            button.clicked.connect(lambda *_args, which=index: self._on_guide_button(which))
            guide_layout.addWidget(button)
            self._guide_buttons.append(button)

        # ---- the list of open images
        self._list_title = QtWidgets.QLabel("Nothing is open")
        self._list_title.setProperty("role", "section")
        self._count_label = hint_label("")
        self._count_label.setWordWrap(False)
        tick_all = make_button("All", "quiet", "Tick every row")
        tick_all.clicked.connect(lambda *_args: self.set_all_checked(True))
        tick_none = make_button("None", "quiet", "Untick every row")
        tick_none.clicked.connect(lambda *_args: self.set_all_checked(False))
        list_header = QtWidgets.QHBoxLayout()
        list_header.addWidget(self._list_title)
        list_header.addWidget(self._count_label, 1)
        list_header.addWidget(tick_all)
        list_header.addWidget(tick_none)
        list_hint = hint_label("Commands work on the ticked rows. Click a row to see it.")

        self._item_table = QtWidgets.QTableWidget(0, 1)
        self._item_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self._item_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self._item_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self._item_table.setAlternatingRowColors(True)
        self._item_table.setShowGrid(False)
        self._item_table.verticalHeader().setVisible(False)
        self._item_table.verticalHeader().setDefaultSectionSize(28)
        self._item_table.horizontalHeader().setStretchLastSection(True)
        self._item_table.horizontalHeader().setHighlightSections(False)
        self._item_table.horizontalHeader().setFont(bold_font(self._item_table.horizontalHeader()))
        self._item_table.setContextMenuPolicy(Qt.CustomContextMenu)
        self._item_table.itemChanged.connect(self._on_item_changed)
        self._item_table.currentCellChanged.connect(self._on_current_cell_changed)
        self._item_table.customContextMenuRequested.connect(self._on_table_menu)

        self._list_box = QtWidgets.QWidget()
        list_layout = QtWidgets.QVBoxLayout(self._list_box)
        list_layout.setContentsMargins(10, 4, 4, 8)
        list_layout.setSpacing(6)
        list_layout.addLayout(list_header)
        list_layout.addWidget(list_hint)
        list_layout.addWidget(self._item_table, 1)
        self._list_box.setMinimumWidth(260)

        # ---- the canvases
        self._photo_panel = ImagePanel()
        self._hdr_panel = ImagePanel()
        self._view_tabs = QtWidgets.QTabWidget()
        self._close_buttons = {}                       # map or "compare" -> the small x on its tab
        self._view_tabs.setMovable(False)
        self._view_tabs.setIconSize(QtCore.QSize(16, 16))
        self._view_tabs.addTab(self._photo_panel, "Photograph")
        self._view_tabs.addTab(self._hdr_panel, "HDR image")
        for index, name in ((0, "open_photos"), (1, "open_hdr")):
            self._view_tabs.setTabIcon(index, icon(name))
        self._view_tabs.currentChanged.connect(lambda *_args: self._on_tab_changed())
        self._photo_panel.step_requested.connect(self._on_photo_step)
        for panel in (self._photo_panel, self._hdr_panel):
            panel.status_text.connect(self._show_status)
            panel.mask_saved.connect(self._on_mask_saved)
            panel.mask_changed.connect(self._update_window)
            panel.image_view().shapes_changed.connect(self._on_shape_changed)
            panel.action_requested.connect(self._on_panel_action)
            panel.side_resized.connect(self._on_side_resized)
            panel.set_side_width(self._side_width())

        # ---- which image: at the right end of the tabs, so the list itself may be hidden
        self._list_button = QtWidgets.QToolButton()
        self._list_button.setText("Images")
        self._list_button.setIcon(icon("show_list"))
        self._list_button.setCheckable(True)
        self._list_button.setToolTip("Show or hide the image list (F2)")
        self._list_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._list_button.clicked.connect(lambda *_args: self._menu_actions["show_list"].trigger())
        self._image_box = QtWidgets.QComboBox()
        self._image_box.setMinimumWidth(190)
        self._image_box.setMaximumWidth(300)
        self._image_box.setToolTip("The image that all tabs show")
        self._image_box.currentIndexChanged.connect(self._on_image_chosen)
        corner = QtWidgets.QWidget()
        corner_layout = QtWidgets.QHBoxLayout(corner)
        corner_layout.setContentsMargins(4, 2, 8, 2)
        corner_layout.setSpacing(6)
        corner_layout.addWidget(self._list_button)
        corner_layout.addWidget(self._image_box)
        self._view_tabs.setCornerWidget(corner, Qt.TopRightCorner)

        self._list_splitter = QtWidgets.QSplitter(Qt.Horizontal)
        self._list_splitter.addWidget(self._list_box)
        self._list_splitter.addWidget(self._view_tabs)
        self._list_splitter.setStretchFactor(0, 0)
        self._list_splitter.setStretchFactor(1, 1)
        self._list_splitter.setSizes([330, 950])
        self._list_splitter.setChildrenCollapsible(False)
        self._list_splitter.setHandleWidth(7)

        # ---- what happened (hidden until it is wanted)
        self._log_view = QtWidgets.QPlainTextEdit()
        self._log_view.setReadOnly(True)
        self._log_view.setMaximumBlockCount(3000)
        self._log_view.setVisible(False)
        work_area = QtWidgets.QSplitter(Qt.Vertical)
        work_area.addWidget(self._list_splitter)
        work_area.addWidget(self._log_view)
        work_area.setStretchFactor(0, 1)
        work_area.setStretchFactor(1, 0)
        work_area.setSizes([700, 130])
        work_area.setChildrenCollapsible(False)
        work_area.setHandleWidth(7)

        central = QtWidgets.QWidget()
        central_layout = QtWidgets.QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addWidget(self._ribbon)
        central_layout.addWidget(self._guide_frame)
        central_layout.addWidget(work_area, 1)
        self.setCentralWidget(central)
        self._apply_side_visibility()

    def _build_status_bar(self) -> None:
        bar = self.statusBar()
        self._progress_bar = QtWidgets.QProgressBar()
        self._progress_bar.setFixedWidth(200)
        self._progress_bar.setTextVisible(False)
        self._progress_bar.setVisible(False)
        self._cancel_button = make_button("Cancel", "quiet", "Stop after the item that is being processed")
        self._cancel_button.setVisible(False)
        self._cancel_button.clicked.connect(lambda *_args: self.cancel_job())
        self._calibration_button = make_button("", "chip", "Calibration coefficients in use. Click to change them.")
        self._calibration_button.clicked.connect(lambda *_args: self.ask_calibration())
        bar.addPermanentWidget(self._progress_bar)
        bar.addPermanentWidget(self._cancel_button)
        bar.addPermanentWidget(self._calibration_button)

    def show_on_screen(self) -> None:
        """Show the window at a size that fits the screen (maximized on a small one)."""
        saved = self.app_settings.get("window_size") or [1360, 860]
        width, height = int(saved[0]), int(saved[1])
        try:
            area = QtWidgets.QApplication.primaryScreen().availableGeometry()
            room_w, room_h = int(area.width()), int(area.height())
        except AttributeError:
            room_w, room_h = width, height
        if room_w < 1500 or room_h < 900 or width > room_w or height > room_h - 40:
            self.resize(max(640, min(width, room_w - 40)), max(480, min(height, room_h - 80)))
            self.showMaximized()
        else:
            self.resize(width, height)
            self.show()

    # ================================================================ messages
    def _log_line(self, text, level="info") -> None:
        stamp = time.strftime("%H:%M:%S")
        body = html.escape(str(text))
        color = {"error": style.ERROR, "warning": style.WARNING}.get(str(level))
        if color:
            body = f'<span style="color:{color}">{body}</span>'
        self._log_view.appendHtml(f'<span style="color:{style.MUTED}">{stamp}</span>&nbsp;&nbsp;{body}')
        if level == "error":
            log.error("%s", text)

    def _show_status(self, text) -> None:
        self.statusBar().showMessage(str(text))

    def _show_message(self, title: str, text: str) -> None:
        self._log_line(f"{title}: {text}", "warning")
        if self.quiet_mode:
            self.quiet_log.append((title, text))
        else:
            QtWidgets.QMessageBox.information(self, title, text)

    def _show_error(self, title: str, text: str) -> None:
        self._log_line(f"{title}: {text}", "error")
        if self.quiet_mode:
            self.quiet_log.append((title, text))
        else:
            QtWidgets.QMessageBox.critical(self, title, text)

    def _ask_yes_no(self, title: str, text: str) -> bool:
        if self.quiet_mode:
            return True
        buttons = QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No
        answer = QtWidgets.QMessageBox.question(self, title, text, buttons, QtWidgets.QMessageBox.No)
        return answer == QtWidgets.QMessageBox.Yes

    def _update_calibration_label(self) -> None:
        calibration = self.calibration_data
        if calibration.is_identity():
            self._calibration_button.setText("Calibration: none")
        else:
            parts = [f"{name.upper()} {getattr(calibration, name):g}" for name in ("r", "g", "b", "x", "y", "z")
                     if abs(getattr(calibration, name) - 1.0) > 1e-12]
            for name, label in (("illuminance", "illuminance"), ("luminance", "luminance")):
                if abs(getattr(calibration, name) - 1.0) > 1e-12:
                    parts.append(f"{label} {getattr(calibration, name):g}")
            self._calibration_button.setText("Calibration: " + ", ".join(parts))

    # ================================================================ what to do next
    def _state(self) -> guide.State:
        """Where the work stands, for the instructions."""
        ws = self.work_space
        view = self._drawing_view()
        tool = view.active_tool() if view is not None else ""
        map_panel, image_panel = self._current_map_panel(), self._image_panel()
        current = self._view_tabs.currentWidget()
        tab = ("map" if map_panel is not None else "compare" if current is self._compare_panel and current is not None
               else "hdr" if current is self._hdr_panel else "photo")
        state = guide.State(
            tab=tab, page=self._ribbon.page_name(), busy=self._job_title if self.is_busy() else "",
            tool_hint=TOOL_HINTS.get(tool, ""), drawing="area" if map_panel is not None else "mask",
            shape=image_panel is not None and image_panel.image_view().current_shape() is not None,
            mask_saved=self._mask_saved_now, finished=self._finished,
            calibrated=not self.calibration_data.is_identity())
        if ws is not None:
            state.kind, state.root, state.items = ws.kind, ws.root.name, len(ws.items)
            state.ticked = sum(1 for item in ws.items if item.checked)
            state.usable = sum(1 for item in ws.items if item.info and item.info.usable)
            state.made = self._made_now
        if map_panel is not None:
            state.map_name = MAP_NAMES[map_panel.quantity_key()][1]
            state.areas = len(map_panel.areas())
            state.selected_area = map_panel.map_view().selected_index() + 1
        return state

    @staticmethod
    def _count(number: int, one: str, many: str = "") -> str:
        return guide.count(number, one, many)

    def _on_guide_button(self, index: int = 0) -> None:
        if 0 <= index < len(self._guide_choices):
            self.run_command(self._guide_choices[index][1])

    def run_command(self, name: str) -> None:
        """A command by its name: of the ribbon, or one that only the instruction line offers."""
        if name in self._guide_commands:
            self._guide_commands[name]()
        else:
            self._menu_actions[name].trigger()

    def _show_guide(self) -> None:
        step = self._guide_step = guide.advise(self._state())
        self._guide_label.setText(f"<b>{html.escape(step.title)}</b>&nbsp;&nbsp; {html.escape(step.text)}")
        # the start page says the same with more room
        started = self.work_space is not None or self.is_busy()
        self._guide_frame.setVisible(started and bool(self._menu_actions["show_tips"].isChecked()))
        self._show_guide_buttons()

    def _show_guide_buttons(self) -> None:
        """As many of the commands as the width of the window allows."""
        step = self._guide_step
        room = int(self.width())
        most = 4 if room >= 1180 else 3 if room >= 960 else 2      # a narrow window keeps its room for the text
        self._guide_choices = [(label, command) for label, command in step.choices
                               if command in self._guide_commands or self._menu_actions[command].isEnabled()][:most]
        for index, button in enumerate(self._guide_buttons):
            shown = index < len(self._guide_choices)
            button.setText(self._guide_choices[index][0] if shown else "")
            button.setVisible(shown)

    def go_on(self) -> None:
        """The user has read what a finished command did."""
        self._finished = ""
        self._update_window()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._guide_buttons:
            self._show_guide_buttons()

    def _update_window(self) -> None:
        """Make the state of the commands and the instruction line fit the work."""
        actions = self._menu_actions
        ws = self.work_space
        busy = self.is_busy()
        has_items = ws is not None and bool(ws.items)
        for name in ("make_hdr", "tonemap", "resize", "mask"):
            actions[name].setEnabled(has_items and not busy)
        if has_items and ws.kind == workspace.HDR:
            actions["make_hdr"].setEnabled(False)       # these are HDR images already
        for key in photobiology.QUANTITIES:
            actions["map_" + key].setEnabled(has_items and not busy)
        actions["start_over"].setEnabled(ws is not None and not busy)
        actions["save_project"].setEnabled(has_items)
        for name in ("open_photos", "open_folder", "open_hdr", "open_project"):
            actions[name].setEnabled(not busy)

        panel = self._image_panel()
        shape = panel is not None and panel.image_view().current_shape() is not None
        tool = panel.image_view().active_tool() if panel is not None else ""
        for name in MASK_TOOLS:
            actions["tool_" + name].setEnabled(has_items)
            actions["tool_" + name].setChecked(name == tool)
        for name in ("edit_shape", "clear_shape", "save_shape"):
            actions[name].setEnabled(shape)

        map_panel = self._current_map_panel()
        result = self._current_map_result()
        tool = map_panel.map_view().active_tool() if map_panel is not None else ""
        self._made_now = len(self._made_hdr_files())
        has_hdr = has_items and (ws.kind == workspace.HDR or self._made_now > 0)
        for name in AREA_TOOLS:
            actions["area_" + name].setEnabled(result is not None)
            actions["area_" + name].setChecked(name == tool)
        actions["clear_areas"].setEnabled(result is not None and bool(map_panel.areas()))
        for name in ("eye", "meter", "report", "save_maps"):
            actions[name].setEnabled(has_hdr and not busy)
        actions["compare"].setEnabled(has_hdr)
        for name in ("range_fit", "range_fixed", "log_scale", "save_map", "save_view", "save_bar", "save_histogram",
                     "save_statistics"):
            actions[name].setEnabled(result is not None)
        actions["range_fit"].setChecked(result is not None and result.settings.range_mode == "auto")
        actions["range_fixed"].setChecked(result is not None and result.settings.range_mode != "auto")
        actions["log_scale"].setChecked(result is not None and result.settings.scale == "log")
        actions["results"].setEnabled(self._results_folder is not None)
        actions["theme_light"].setChecked(not style.is_dark())
        actions["theme_dark"].setChecked(style.is_dark())
        self._show_guide()
        self._apply_list_visibility()

    # ================================================================ what is visible
    def _apply_list_visibility(self) -> None:
        """The list shows while images are chosen and hides beside a map, unless the user decided otherwise."""
        wanted = self.app_settings.get("list_visible")
        if wanted is None:
            wanted = self._image_panel() is not None
        visible = bool(wanted) and self.work_space is not None
        self._list_box.setVisible(visible)
        self._menu_actions["show_list"].setChecked(visible)
        self._list_button.setChecked(visible)
        self._image_box.setVisible(self.work_space is not None)
        self._list_button.setVisible(self.work_space is not None)

    def _toggle_list(self) -> None:
        self.app_settings["list_visible"] = bool(self._menu_actions["show_list"].isChecked())
        self._apply_list_visibility()

    def _apply_side_visibility(self) -> None:
        visible = bool(self._menu_actions["show_side"].isChecked())
        for panel in self._side_panels():
            panel.set_side_visible(visible)

    def _side_panels(self) -> list:
        return [self._photo_panel, self._hdr_panel, *self._map_panels.values()]

    def _all_panels(self) -> list:
        return self._side_panels() + ([self._compare_panel] if self._compare_panel is not None else [])

    def _side_width(self) -> int:
        try:
            return int(self.app_settings.get("side_width") or 340)
        except (TypeError, ValueError):
            return 340

    def _on_side_resized(self, width) -> None:
        """The panel at the right has the same width in every tab."""
        self.app_settings["side_width"] = int(width)
        for panel in self._side_panels():
            if panel is not self._view_tabs.currentWidget():
                panel.set_side_width(int(width))

    def _toggle_side(self) -> None:
        self.app_settings["side_visible"] = bool(self._menu_actions["show_side"].isChecked())
        self._apply_side_visibility()

    def _toggle_log(self) -> None:
        self._log_view.setVisible(bool(self._menu_actions["show_log"].isChecked()))

    def _toggle_tips(self) -> None:
        self.app_settings["tips"] = bool(self._menu_actions["show_tips"].isChecked())
        self._update_window()

    def _zoom(self, how: str) -> None:
        panel = self._view_tabs.currentWidget()
        if panel is self._compare_panel and panel is not None:
            panel.zoom(how)
            return
        view = panel.image_view() if panel in (self._photo_panel, self._hdr_panel) else panel.map_view()
        getattr(view, how)()

    # ================================================================ workspace
    def set_work_space(self, ws: workspace.Workspace, row: int = 0) -> None:
        self._close_all_maps()
        self.work_space = ws
        self._forget_views()
        self._mask_saved_now = False
        self._finished = ""
        self._project_file = None
        self._update_title()
        self._set_results_folder(None)
        for panel in (self._photo_panel, self._hdr_panel):       # a shape belongs to the images it was drawn on
            panel.image_view().set_tool("")
            panel.image_view().clear_shape()
        self._refresh_table(select_row=int(row))
        self.app_settings["last_folder"] = str(ws.root)
        self._log_line(f"Opened {self._count(len(ws.items), 'item')} as a {ws.kind.lower()}: {ws.root}")
        self._show_photo_tab(ws.kind != workspace.HDR)
        self._ribbon.show_page("Maps" if ws.kind == workspace.HDR else "HDRI")
        wanted = self._hdr_panel if ws.kind == workspace.HDR else self._photo_panel
        if self._view_tabs.currentWidget() is not wanted:
            self._view_tabs.setCurrentWidget(wanted)   # shows the first row through currentChanged
        else:
            self._refresh_view(force=True)
        self._update_window()

    def _forget_views(self) -> None:
        """Nothing that is still being loaded may appear any more."""
        self._view_request = None
        self._view_deliver = None
        self._view_keys.clear()
        self._hdr_cache.clear()
        self._photo_row, self._photo_step = "", 0
        self._pending_tool = ""

    def _show_photo_tab(self, visible: bool) -> None:
        """A list of HDR images has no photographs, so it has no tab for them."""
        self._view_tabs.setTabVisible(self._view_tabs.indexOf(self._photo_panel), bool(visible))

    def start_over(self) -> None:
        """Close all images and maps. Files on the disk stay as they are."""
        if self.is_busy():
            self._show_message("Please wait", "A command is still running. Wait until it has finished, or cancel it.")
            return
        self._close_all_maps()
        self.work_space = None
        self._forget_views()
        self._mask_saved_now = False
        self._finished = ""
        self._project_file = None
        self._update_title()
        self._areas.clear()
        self._area_shown.clear()
        self._eyes.clear()
        for panel in (self._photo_panel, self._hdr_panel):
            panel.image_view().set_tool("")
            panel.image_view().clear_shape()
        self._set_results_folder(None)
        self._refresh_table()
        self._show_photo_tab(True)
        self._view_tabs.setCurrentWidget(self._photo_panel)
        self._refresh_view()
        self._ribbon.show_page("File")
        self._update_window()
        self._log_line("Started over with an empty window. No file was deleted.")
        self._show_status("The window is empty again. No file was deleted.")

    def _require_work_space(self) -> bool:
        if self.work_space is None or not self.work_space.items:
            self._show_message("Nothing is open", START_TEXT)
            return False
        return True

    def _start_folder(self) -> str:
        folder = str(self.app_settings.get("last_folder") or "")
        return folder if folder and Path(folder).is_dir() else ""

    def ask_main_folder(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Open the main directory", self._start_folder())
        if folder:
            self.open_main_folder(folder)

    def open_main_folder(self, folder) -> None:
        self.set_work_space(workspace.open_folder(folder))

    def ask_photographs(self) -> None:
        files, _selected = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Import image files", self._start_folder(), IMAGE_FILTER)
        if files:
            self.open_photographs(files)

    def open_photographs(self, files) -> None:
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            ws = workspace.open_ldr_files(files)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.set_work_space(ws)
        unusable = [item.name for item in ws.items if not (item.info and item.info.usable)]
        if unusable:
            self._log_line(f"{len(unusable)} image(s) have no exposure time and are not ticked: "
                           + ", ".join(unusable[:8]) + (" ..." if len(unusable) > 8 else ""), "warning")

    def ask_hdr_images(self) -> None:
        files, _selected = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Import HDR images", self._start_folder(), HDR_FILTER)
        if files:
            self.open_hdr_images(files)

    def open_hdr_images(self, files) -> None:
        self.set_work_space(workspace.open_hdr_files(files))

    def _made_hdr_files(self) -> list:
        """HDR images that belong to the ticked photographs or series."""
        ws = self.work_space
        if ws is None or ws.kind == workspace.HDR:
            return []
        if ws.kind == workspace.LDR:
            return workspace.item_hdr_files(ws)
        return [file for item in ws.items if item.checked for file in workspace.item_hdr_files(ws, item)]

    def import_made_hdr(self) -> bool:
        """Open the HDR images that Make HDR wrote, for the analysis."""
        files = self._made_hdr_files()
        if not files or self.is_busy():
            return False
        self.open_hdr_images(files)
        return True

    # ================================================================ dropped files
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and not self.is_busy():
            event.acceptProposedAction()

    def dropEvent(self, event):
        dropped = [url.toLocalFile() for url in event.mimeData().urls()]
        event.acceptProposedAction()
        # not inside the event: Explorer waits until this function returns
        QtCore.QTimer.singleShot(0, lambda: self.open_dropped([path for path in dropped if path]))

    def open_dropped(self, dropped) -> bool:
        """Open what was dropped on the window: photographs, HDR images, folders or a project."""
        if self.is_busy():
            self._show_message("Please wait", "A command is still running. Wait until it has finished, or cancel it.")
            return False
        kind, found = workspace.what_was_dropped(dropped)
        if kind == "project":
            return self.open_project_file(found[0])
        if kind == "folder":
            self.open_main_folder(found[0])
        elif kind == "series":
            self.set_work_space(workspace.open_series(found))
        elif kind == "photos":
            self.open_photographs(found)
        elif kind == "hdr":
            self.open_hdr_images(found)
        else:
            self._show_message("Nothing to open", found[0])
            return False
        return True

    # ================================================================ projects
    def _update_title(self) -> None:
        name = f"{self._project_file.stem} - " if self._project_file is not None else ""
        self.setWindowTitle(f"{name}{APP_TITLE}: {APP_SUBTITLE}")

    def _open_paths(self) -> set:
        """The HDR images that belong to the open list."""
        ws = self.work_space
        return {str(file) for item in ws.items for file in workspace.item_hdr_files(ws, item)} if ws is not None else set()

    def _gather_project(self) -> project.Project:
        current = self._view_tabs.currentWidget()
        shown = "hdr" if current is self._hdr_panel else "photo"
        for key, panel in self._map_panels.items():
            if panel is current:
                shown = key
        open_paths = self._open_paths()
        return project.Project(
            ws=self.work_space, selected=max(0, int(self._item_table.currentRow())), maps=list(self._map_panels),
            shown=shown, areas={path: areas for path, areas in self._areas.items() if path in open_paths},
            eyes={path: settings for path, settings in self._eyes.items() if path in open_paths},
            last_mask=str(self.app_settings.get("last_mask") or ""), calibration=self.calibration_data,
            plots={key: plotsettings.load_settings(key) for key in photobiology.QUANTITIES})

    def ask_save_project(self) -> None:
        if not self._require_work_space():
            return
        start = self._project_file or self.work_space.root / project.suggested_name(self.work_space)
        path, _selected = QtWidgets.QFileDialog.getSaveFileName(self, "Save the project", str(start), PROJECT_FILTER)
        if path:
            self.save_project_file(path)

    def save_project_file(self, path) -> Optional[Path]:
        try:
            saved = project.save(self._gather_project(), path)
        except OSError as exc:
            self._show_error("Save the project", f"The project could not be saved: {exc}")
            return None
        self._project_file = saved
        self._update_title()
        self._log_line(f"Project saved: {saved}")
        self._show_status(f"Project saved: {saved}")
        return saved

    def ask_project(self) -> None:
        path, _selected = QtWidgets.QFileDialog.getOpenFileName(self, "Open a project", self._start_folder(),
                                                                PROJECT_FILTER + ";;All files (*)")
        if path:
            self.open_project_file(path)

    def open_project_file(self, path) -> bool:
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            opened = project.load(path)
        except project.ProjectError as exc:
            opened, problem = None, str(exc)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if opened is None:
            self._show_error("Open a project", problem)
            return False
        self._areas = dict(opened.areas)
        self._area_shown = {}
        self._eyes = dict(opened.eyes)
        self._save_plot_settings(opened.plots)
        self.apply_calibration(opened.calibration)
        if opened.last_mask:
            self._remember_mask(opened.last_mask)
        self.set_work_space(opened.ws, opened.selected)
        self._project_file = Path(path)
        self._update_title()
        for key in opened.maps:
            self._open_map_tab(key)
        wanted = self._map_panels.get(opened.shown) or (self._hdr_panel if opened.shown == "hdr" else None)
        if wanted is not None:
            self._view_tabs.setCurrentWidget(wanted)
        self._refresh_looks()
        self._update_window()
        self._log_line(f"Project opened: {path}. Its calibration and plot settings are in use now.")
        if opened.missing:
            names = ", ".join(file.name for file in opened.missing[:6]) + (" ..." if len(opened.missing) > 6 else "")
            self._show_message("Some files were not found", f"{self._count(len(opened.missing), 'image')} of this project "
                                                            f"were moved or deleted: {names}")
        return True

    # ================================================================ after a command
    def open_made_images(self) -> bool:
        """Open the masked or resized copies that were made just now."""
        summary, ws = self._last_summary, self.work_space
        if summary is None or not summary.outputs or ws is None or self.is_busy():
            return False
        if paths.is_hdr(summary.outputs[0]):
            self.open_hdr_images(summary.outputs)
        elif ws.kind == workspace.FOLDERS:
            self.open_main_folder(summary.output_folder)
        else:
            self.open_photographs(summary.outputs)
        return True

    def open_report(self) -> None:
        if self._last_summary is not None and self._last_summary.outputs:
            self._open_in_system(self._last_summary.outputs[0])

    def _ask_import_made(self) -> None:
        """After Make HDR: say that the result has to be imported, and do it on request."""
        count = len(self._made_hdr_files())
        if not count or self.quiet_mode or self.is_busy():
            return
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("HDR image ready" if count == 1 else "HDR images ready")
        box.setIcon(QtWidgets.QMessageBox.Information)
        box.setText(f"<b>{self._count(count, 'HDR image')} made.</b>")
        box.setInformativeText(
            "For the photobiology analysis, the HDR images now have to be imported.\n\n"
            "Import them now? You can also do it later: File, Import HDR images.")
        now = box.addButton("Import for analysis", QtWidgets.QMessageBox.AcceptRole)
        box.addButton("Later", QtWidgets.QMessageBox.RejectRole)
        box.setDefaultButton(now)
        run_modal(box)
        if box.clickedButton() == now:
            self.import_made_hdr()

    def set_all_checked(self, checked: bool) -> None:
        if self.work_space is None:
            return
        for item in self.work_space.items:
            item.checked = bool(checked)
        self._refresh_table()
        self._update_window()

    # ================================================================ table
    def _photo_cells(self, info) -> list:
        if info is None or info.error:
            return ["", "", ""]
        if info.exposure_time:
            exposure = f"{info.exposure_time:.6g}"
            fraction = format_exposure_time(info.exposure_time)
            if fraction.startswith("1/"):
                exposure += f"  ({fraction})"
        else:
            exposure = "missing"
        return [exposure, f"{info.f_number:g}" if info.f_number else "", f"{info.iso:g}" if info.iso else ""]

    def _headers(self) -> list:
        ws = self.work_space
        return list(LIST_COLUMNS[ws.kind]) if ws is not None else ["Items"]

    def _fill_row(self, row: int) -> None:
        ws = self.work_space
        item = ws.items[row]
        table = self._item_table
        first = QtWidgets.QTableWidgetItem(item.title)
        first.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
        first.setCheckState(Qt.Checked if item.checked else Qt.Unchecked)
        first.setToolTip(str(item.path))
        cells = []
        if ws.kind == workspace.LDR:
            cells = self._photo_cells(item.info)
            if not (item.info and item.info.usable):
                first.setIcon(self._fail_icon)
                reason = item.info.error if (item.info and item.info.error) else "no exposure time in this file"
                first.setToolTip(f"{item.path}\nCannot be used for an HDR image: {reason}")
            elif item.info is not None:
                first.setToolTip(f"{item.path}\n{item.info.width} x {item.info.height} px")
        elif ws.kind == workspace.FOLDERS:
            photographs = len(workspace.item_photographs(ws, item))
            has_hdr = bool(workspace.item_hdr_files(ws, item))
            cells = [str(photographs), "yes" if has_hdr else EMPTY_VALUE]
        table.setItem(row, 0, first)
        for column, text in enumerate(cells, start=1):
            table.setItem(row, column, QtWidgets.QTableWidgetItem(text))
        result = QtWidgets.QTableWidgetItem(item.cells.get(workspace.RESULT, ""))
        mark = item.marks.get(workspace.RESULT)
        if mark is True:
            result.setIcon(self._ok_icon)
        elif mark is False:
            result.setIcon(self._fail_icon)
        result.setToolTip(item.cells.get(workspace.RESULT, ""))
        table.setItem(row, len(cells) + 1, result)

    def _refresh_table(self, select_row: Optional[int] = None) -> None:
        ws = self.work_space
        table = self._item_table
        if select_row is None:
            select_row = int(table.currentRow())
        self._table_updating = True
        try:
            table.clear()
            headers = self._headers()
            table.setColumnCount(len(headers))
            table.setHorizontalHeaderLabels(headers)
            table.setRowCount(len(ws.items) if ws is not None else 0)
            if ws is not None:
                for row in range(len(ws.items)):
                    self._fill_row(row)
                table.resizeColumnsToContents()
                if ws.items:
                    table.setCurrentCell(min(max(0, select_row), len(ws.items) - 1), 0)
            self._image_box.clear()
            if ws is not None and ws.items:
                self._image_box.addItems([item.title for item in ws.items])
                self._image_box.setCurrentIndex(max(0, int(table.currentRow())))
        finally:
            self._table_updating = False
        self._list_title.setToolTip(str(ws.root) if ws is not None else "")
        self._list_title.setText(LIST_TITLES[ws.kind] if ws is not None else "Nothing is open")
        self._update_count()

    def _update_count(self) -> None:
        ws = self.work_space
        if ws is None or not ws.items:
            self._count_label.setText("")
        else:
            ticked = sum(1 for item in ws.items if item.checked)
            self._count_label.setText(f"{ticked} of {len(ws.items)} ticked")

    def _on_item_changed(self, cell) -> None:
        ws = self.work_space
        if self._table_updating or ws is None or cell is None or int(cell.column()) != 0:
            return
        row = int(cell.row())
        if 0 <= row < len(ws.items):
            ws.items[row].checked = cell.checkState() == Qt.Checked
            self._update_count()
            self._update_window()

    def _on_current_cell_changed(self, row, _column=0, previous_row=-1, _previous_column=0) -> None:
        if self._table_updating or int(row) == int(previous_row):
            return
        self._sync_image_box()
        self._select_timer.start()

    def _sync_image_box(self) -> None:
        row = int(self._item_table.currentRow())
        if row >= 0:
            updating, self._table_updating = self._table_updating, True
            try:
                self._image_box.setCurrentIndex(row)
            finally:
                self._table_updating = updating

    def _on_image_chosen(self, index) -> None:
        if not self._table_updating and int(index) >= 0:
            self.select_row(int(index))

    def _on_job_item(self, index) -> None:
        ws = self.work_space
        index = int(index)
        if ws is None or not (0 <= index < len(ws.items)):
            return
        self._table_updating = True
        try:
            self._fill_row(index)
        finally:
            self._table_updating = False

    def current_item(self) -> Optional[workspace.Item]:
        """The selected row (the first one when nothing is selected)."""
        ws = self.work_space
        if ws is None or not ws.items:
            return None
        row = int(self._item_table.currentRow())
        return ws.items[row if 0 <= row < len(ws.items) else 0]

    def select_row(self, row: int) -> None:
        """Select a row and show it (what a click on the row does)."""
        ws = self.work_space
        if ws is None or not (0 <= row < len(ws.items)):
            return
        self._table_updating = True
        try:
            self._item_table.setCurrentCell(int(row), 0)
        finally:
            self._table_updating = False
        self._sync_image_box()
        self._refresh_view()

    def _on_table_menu(self, point) -> None:
        ws = self.work_space
        row = int(self._item_table.rowAt(point.y()))
        if ws is None or not (0 <= row < len(ws.items)):
            return
        menu = QtWidgets.QMenu(self)
        menu.addAction("Open its folder").triggered.connect(lambda *_args, chosen=row: self.open_row_folder(chosen))
        show_menu = getattr(menu, "exec", None) or getattr(menu, "exec_")
        show_menu(self._item_table.viewport().mapToGlobal(point))
        menu.deleteLater()

    def open_row_folder(self, row: int) -> None:
        ws = self.work_space
        if ws is None or not (0 <= row < len(ws.items)):
            return
        path = ws.items[row].path
        self._open_in_system(path if path.is_dir() else path.parent)

    # ================================================================ the canvases
    def _image_panel(self) -> Optional[ImagePanel]:
        """The photograph or HDR tab when it is the open one, else None."""
        panel = self._view_tabs.currentWidget()
        for image_panel in (self._photo_panel, self._hdr_panel):
            if panel is image_panel:
                return image_panel
        return None

    def _current_map_panel(self) -> Optional[FalseColorPanel]:
        panel = self._view_tabs.currentWidget()
        for map_panel in self._map_panels.values():
            if panel is map_panel:
                return map_panel
        return None

    def _current_map_result(self) -> Optional[falsecolor.RenderResult]:
        panel = self._current_map_panel()
        return panel.current_result() if panel is not None else None

    def map_panel(self, key: str) -> Optional[FalseColorPanel]:
        """The canvas of a quantity, when its tab is open."""
        return self._map_panels.get(key)

    def _open_map_tab(self, key: str) -> FalseColorPanel:
        """The tab of a quantity; it is made the first time and named after the map."""
        panel = self._map_panels.get(key)
        if panel is None:
            panel = FalseColorPanel(key)
            panel.set_side_visible(bool(self._menu_actions["show_side"].isChecked()))
            panel.status_text.connect(self._show_status)
            panel.action_requested.connect(self._on_panel_action)
            panel.settings_changed.connect(self._on_quick_settings)
            panel.areas_changed.connect(self._on_areas_changed)
            panel.area_selected.connect(self._on_area_selected)
            panel.drawing_changed.connect(self._update_window)
            panel.side_resized.connect(self._on_side_resized)
            panel.set_side_width(self._side_width())
            self._map_panels[key] = panel
            self._add_closable_tab(panel, MAP_NAMES[key][1], "map_" + key, key, lambda *_args: self._on_tab_close(key))
        return panel

    def _add_closable_tab(self, panel, title: str, picture: str, name: str, close) -> None:
        """A tab with a small x at its right end."""
        index = self._view_tabs.addTab(panel, title)
        self._view_tabs.setTabIcon(index, icon(picture))
        button = QtWidgets.QToolButton()
        button.setObjectName("tabClose")
        button.setIcon(icon("close_tab"))
        button.setIconSize(QtCore.QSize(12, 12))
        button.setFixedSize(18, 18)
        button.setFocusPolicy(Qt.NoFocus)
        button.setToolTip(f"Close {title}")
        button.clicked.connect(close)
        self._view_tabs.tabBar().setTabButton(index, QtWidgets.QTabBar.RightSide, button)
        self._close_buttons[name] = button

    def _tab_picture(self, panel) -> str:
        """The icon that belongs to a tab."""
        for key, map_panel in self._map_panels.items():
            if panel is map_panel:
                return "map_" + key
        return "open_photos" if panel is self._photo_panel else "open_hdr" if panel is self._hdr_panel else "compare"

    def close_map(self, key: str) -> None:
        panel = self._map_panels.pop(key, None)
        if panel is None:
            return
        self._remove_tab(panel, key, "map:" + key)

    def _remove_tab(self, panel, name: str, view: str) -> None:
        self._view_keys.pop(view, None)
        if self._view_request is not None and self._view_request[0] == view:
            self._view_request = None
        if self._view_name == view:
            self._view_deliver = None
        self._close_buttons.pop(name, None)
        self._view_tabs.removeTab(self._view_tabs.indexOf(panel))
        panel.deleteLater()

    def _close_all_maps(self) -> None:
        for key in list(self._map_panels):
            self.close_map(key)
        self.close_compare()

    def close_compare(self) -> None:
        panel, self._compare_panel = self._compare_panel, None
        if panel is not None:
            self._remove_tab(panel, "compare", "compare")

    def _on_tab_close(self, name: str) -> None:
        """The small x of a tab was clicked."""
        if name == "compare":
            self.close_compare()
        else:
            self.close_map(name)
        self._update_window()

    def _on_tab_changed(self) -> None:
        for panel in self._map_panels.values():
            if panel is not self._view_tabs.currentWidget() and panel.map_view().active_tool():
                panel.map_view().set_tool("")
        for panel in (self._photo_panel, self._hdr_panel):
            if panel is not self._view_tabs.currentWidget() and panel.image_view().active_tool():
                panel.image_view().set_tool("")
        self._show_areas_again()
        self._refresh_view()
        self._update_window()

    def _on_panel_action(self, name) -> None:
        """A button inside a tab was pressed."""
        self.run_command(str(name))

    @staticmethod
    def _file_key(path, *extra) -> tuple:
        try:
            stat = Path(path).stat()
            return (str(path), stat.st_mtime_ns, stat.st_size) + tuple(extra)
        except OSError:
            return (str(path), 0, 0) + tuple(extra)

    def _map_key(self, path, quantity: str, settings) -> tuple:
        return self._file_key(path, quantity, self.calibration_data.summary(),
                              json.dumps(settings.to_dict(), sort_keys=True))

    def _refresh_view(self, force: bool = False) -> None:
        """Show the selected row in the tab that is open (only if it is not shown already)."""
        ws = self.work_space
        panel = self._view_tabs.currentWidget()
        item = self.current_item()
        if ws is None or item is None:
            self._view_keys.clear()
            for image_panel in (self._photo_panel, self._hdr_panel):
                image_panel.show_start()
            return
        if panel is self._compare_panel:
            self._refresh_comparison(force)
            return
        if panel is self._photo_panel:
            files = workspace.item_photographs(ws, item)
            if not files:
                self._view_keys.pop("photo", None)
                panel.show_empty("No photographs", f"The folder {item.name} holds no photographs.")
                return
            # a series opens on its middle exposure; the arrows of the tab step through the others
            if str(item.path) != self._photo_row:
                self._photo_row, self._photo_step = str(item.path), 0
            index = min(max(0, len(files) // 2 + self._photo_step), len(files) - 1)
            many = ws.kind == workspace.FOLDERS and len(files) > 1
            position = f"photograph {index + 1} of {len(files)}" if many else ""
            key = self._file_key(files[index])
            if force or self._view_keys.get("photo") != key:
                panel.show_loading(files[index].name)
                self._request_view("photo", key, load_preview_payload, files[index], None, position, many,
                                   deliver=panel.show_preview)
            return
        files = workspace.item_hdr_files(ws, item)
        if not files:
            self._view_keys.pop("hdr" if panel is self._hdr_panel else "map:" + panel.quantity_key(), None)
            if ws.kind == workspace.LDR:
                text = "Make HDR merges the ticked photographs into one HDR image."
            else:
                text = f"{item.name} has no HDR image yet. Make HDR merges its photographs into one."
            panel.show_empty("No HDR image yet", text, "Make HDR", "make_hdr")
            return
        if panel is self._hdr_panel:
            key = self._file_key(files[0])
            if force or self._view_keys.get("hdr") != key:
                panel.show_loading(files[0].name)
                self._request_view("hdr", key, load_preview_payload, files[0], self._hdr_cache,
                                   deliver=panel.show_preview)
            return
        quantity = panel.quantity_key()
        settings = plotsettings.load_settings(quantity)
        key = self._map_key(files[0], quantity, settings)
        if force or self._view_keys.get("map:" + quantity) != key:
            panel.show_loading(files[0].name)
            self._request_view("map:" + quantity, key, jobs.render_file, files[0], quantity, self.calibration_data,
                               settings, self._hdr_cache, deliver=lambda result: self._show_map(panel, result))

    def _show_map(self, panel: FalseColorPanel, result) -> None:
        path = str(result.path)
        panel.show_result(result, self._areas.get(path, ()), self._area_shown.get(path, -1))

    def _show_areas_again(self) -> None:
        """Bring the areas of the open map up to date; they may have been changed in another map of the image."""
        panel = self._current_map_panel()
        result = panel.current_result() if panel is not None else None
        if result is not None:
            path = str(result.path)
            panel.show_areas(self._areas.get(path, ()), self._area_shown.get(path, -1))

    def _on_photo_step(self, delta) -> None:
        """Show the previous or the next photograph of the selected series."""
        ws = self.work_space
        item = self.current_item()
        if ws is None or item is None:
            return
        count = len(workspace.item_photographs(ws, item))
        middle = count // 2
        self._photo_step = min(max(self._photo_step + int(delta), -middle), max(0, count - 1 - middle))
        self._refresh_view()

    def is_loading(self) -> bool:
        return self._view_thread is not None or self._view_request is not None

    def _request_view(self, name: str, key, function, *args, deliver) -> None:
        """Load something for the tab ``name`` in the background.

        Only the newest request counts: one that is still waiting is dropped.
        ``key`` says what the tab will show, so that it is not loaded twice.
        """
        if self._view_request is not None:
            self._view_keys.pop(self._view_request[0], None)   # that tab never got its picture
        self._view_keys[name] = key
        self._view_request = (name, function, args, deliver)
        if self._view_thread is None:
            self._start_view()

    def _start_view(self) -> None:
        name, function, args, deliver = self._view_request
        self._view_request = None
        self._view_deliver = deliver
        self._view_name = name
        thread = JobThread(function, *args, pass_reporter=False, parent=self)
        thread.succeeded.connect(self._on_view_loaded)
        thread.failed.connect(self._on_view_failed)
        thread.finished.connect(self._on_view_finished)
        self._view_thread = thread
        thread.start()

    def _on_view_loaded(self, value) -> None:
        if self._view_request is None:
            if self._view_deliver is not None:
                self._view_deliver(value)
                self._start_pending_tool()
                self._update_window()
        elif self._view_request[0] != self._view_name:
            # a newer request for another tab is waiting: this result is not shown,
            # so its tab has to load again when it is opened the next time
            self._view_keys.pop(self._view_name, None)

    def _on_view_failed(self, text, _details="") -> None:
        self._view_keys.pop(self._view_name, None)
        self._log_line(f"This could not be shown: {text}", "error")
        self._show_status(f"This could not be shown: {text}")

    def _on_view_finished(self) -> None:
        thread = self._view_thread
        self._view_thread = None
        self._view_deliver = None
        if thread is not None:
            thread.wait()
            thread.deleteLater()
        if self._view_request is not None:
            self._start_view()

    # ================================================================ drawing a mask
    def choose_mask_tool(self, tool: str) -> None:
        """Start drawing a shape. A shape that is still on the image is removed."""
        action = self._menu_actions["tool_" + tool]
        if not self._require_work_space():
            action.setChecked(False)
            return
        panel = self._image_panel()
        if panel is None:                                   # a map is open: draw on the image it was made from
            self._pending_tool = tool
            self._view_tabs.setCurrentWidget(self._hdr_panel)
            self._start_pending_tool()
            return
        if panel.is_empty():
            self._show_status("There is no image in this tab to draw on.")
            self._update_window()
            return
        self._mask_saved_now = False
        self._finished = ""
        panel.image_view().set_tool("" if panel.image_view().active_tool() == tool else tool)

    def _start_pending_tool(self) -> None:
        panel = self._image_panel()
        if self._pending_tool and panel is not None and not panel.is_empty() and not self.is_loading_view("hdr"):
            tool, self._pending_tool = self._pending_tool, ""
            panel.image_view().set_tool(tool)

    def is_loading_view(self, name: str) -> bool:
        return self._view_request is not None and self._view_request[0] == name

    def draw_mask(self) -> None:
        """From the instruction line: go to the Mask tab and start with the shape that fits a fisheye view."""
        self._ribbon.show_page("Mask")
        if self._image_panel() is None:
            self._view_tabs.setCurrentWidget(self._photo_panel if self.work_space.kind != workspace.HDR
                                             else self._hdr_panel)
        self.choose_mask_tool("circle2")

    def edit_mask_shape(self) -> None:
        """Give the shape the keyboard, so that the arrow keys move it, and say how it is adjusted."""
        panel = self._image_panel()
        if panel is None or panel.image_view().current_shape() is None:
            return
        view = panel.image_view()
        view.set_shapes(view.shapes(), 0)
        view.setFocus()
        self._show_status("Drag inside the shape to move it, drag a white square to change its size. "
                          "Arrow keys: one pixel, with Shift ten pixels.")

    def clear_mask_shape(self) -> None:
        panel = self._image_panel()
        if panel is not None:
            panel.image_view().clear_shape()
        self._mask_saved_now = False
        self._update_window()

    def save_mask_shape(self) -> None:
        panel = self._image_panel()
        if panel is not None:
            panel.save_mask()

    def _on_mask_saved(self, path) -> None:
        """The shape stays on the image, so that it can still be adjusted and saved again."""
        self._remember_mask(path)
        self._mask_saved_now = True
        self._finished = ""
        self._log_line(f"Mask saved: {path}")
        self._update_window()

    def _on_shape_changed(self) -> None:
        """A shape that was changed after saving has to be saved again before it is applied."""
        self._mask_saved_now = False
        self._update_window()

    def _drawing_view(self):
        """The view of the open tab in which shapes can be drawn, or None."""
        panel = self._image_panel()
        if panel is not None:
            return panel.image_view()
        panel = self._current_map_panel()
        return panel.map_view() if panel is not None else None

    def stop_drawing(self) -> None:
        view = self._drawing_view()
        if view is not None:
            view.set_tool("")
        self._update_window()

    def choose_area_tool(self, tool: str) -> None:
        """Draw an area on the map; its statistics appear at the right."""
        panel = self._current_map_panel()
        if panel is None or panel.current_result() is None:
            self._update_window()
            return
        self._finished = ""
        if not self._menu_actions["show_side"].isChecked():
            self._menu_actions["show_side"].trigger()          # the numbers are in this panel
        panel.map_view().set_tool("" if panel.map_view().active_tool() == tool else tool)
        self._update_window()

    def clear_areas(self) -> None:
        panel = self._current_map_panel()
        if panel is not None:
            panel.clear_areas()

    def _on_areas_changed(self, path, areas) -> None:
        """Areas belong to the image: its other maps show the same ones as soon as they are opened."""
        self._areas[str(path)] = list(areas)
        if not areas:
            self._area_shown[str(path)] = -1
        self._update_window()

    def _on_area_selected(self, path, index) -> None:
        self._area_shown[str(path)] = int(index)

    def show_whole_image(self) -> None:
        panel = self._current_map_panel()
        if panel is not None:
            panel.show_whole_image()
        self._update_window()

    # ================================================================ jobs
    def is_busy(self) -> bool:
        return self._running_job is not None

    def _start_job(self, title: str, function, *args, pass_reporter: bool = True, on_result=None,
                   on_success=None, **kwargs) -> bool:
        if self._running_job is not None:
            self._show_message("Please wait",
                               "Another command is still running. Wait until it has finished, or press Cancel.")
            return False
        thread = JobThread(function, *args, pass_reporter=pass_reporter, parent=self, **kwargs)
        self._finished = ""
        self._after_job = None
        self._job_title = title
        self._job_started_at = time.monotonic()
        self._job_result_callback = on_result
        self._job_success_callback = on_success
        thread.progress.connect(self._on_job_progress)
        thread.message.connect(self._log_line)
        thread.item_changed.connect(self._on_job_item)
        thread.result.connect(self._on_job_result)
        thread.succeeded.connect(self._on_job_succeeded)
        thread.failed.connect(self._on_job_failed)
        thread.finished.connect(self._on_job_finished)
        self._running_job = thread
        self._set_busy(True)
        thread.start()
        return True

    def cancel_job(self) -> None:
        if self._running_job is not None:
            self._running_job.cancel_job()
            self._log_line("Stopping after the item that is being processed ...", "warning")

    def _set_busy(self, busy: bool) -> None:
        for action in self._job_actions:
            action.setEnabled(not busy)
        self._progress_bar.setVisible(busy)
        self._cancel_button.setVisible(busy)
        if busy:
            self._progress_bar.setRange(0, 0)  # moving bar until the first progress report
            self._show_status(f"{self._job_title} ...")
        self._update_window()

    def _on_job_progress(self, done, total, message) -> None:
        total = max(1, int(total))
        self._progress_bar.setRange(0, total)
        self._progress_bar.setValue(int(done))
        text = f"{self._job_title}: {min(int(done) + 1, total)} of {total}"
        self._show_status(text + (f"  \u2013  {message}" if message else ""))

    def _on_job_result(self, value) -> None:
        if self._job_result_callback is not None:
            self._job_result_callback(value)

    def _on_job_succeeded(self, value) -> None:
        seconds = time.monotonic() - self._job_started_at
        if isinstance(value, jobs.Summary):
            level = "warning" if (value.failed or value.cancelled) else "info"
            text = f"{value.text()} in {seconds:.1f} s"
            self._log_line(text, level)
            log.info("%s", text)
            self._last_summary = value
            if value.done:
                self._finished = FINISHED.get(value.title, "tonemap" if value.title.startswith("Tone") else "")
            if value.output_folder is not None and (value.done or value.outputs):
                self._log_line(f"Results are in {value.output_folder}")
                self._set_results_folder(value.output_folder)
            self._show_status(text)
        else:
            self._show_status("")
        if self._job_success_callback is not None:
            self._job_success_callback(value)

    def _on_job_failed(self, text, details) -> None:
        if details:
            self._show_error(
                f"{self._job_title} stopped",
                f"{text}\n\nThe full details were written to the log file:\n{paths.log_file()}")
        else:
            self._show_message(self._job_title, str(text))
        self._show_status("")

    def _on_job_finished(self) -> None:
        thread = self._running_job
        self._running_job = None
        self._job_result_callback = None
        self._job_success_callback = None
        if thread is not None:
            thread.wait()
            thread.deleteLater()
        self._set_busy(False)
        self._refresh_table()      # for example the "HDR image" column after Make HDR
        self._refresh_view()       # files that changed are shown again; empty pages are filled
        self._update_window()
        if self._after_job is not None:
            action, self._after_job = self._after_job, None
            QtCore.QTimer.singleShot(0, action)

    def _set_results_folder(self, folder) -> None:
        self._results_folder = Path(folder) if folder else None

    def open_results_folder(self) -> None:
        if self._results_folder is not None:
            self._open_in_system(self._results_folder)

    # ================================================================ commands
    def start_make_hdr(self) -> bool:
        if not self._require_work_space():
            return False
        align = bool(self._menu_actions["align"].isChecked())
        self.app_settings["align"] = align
        return self._start_job(
            "Make HDR", jobs.make_hdr, self.work_space, on_success=self._after_make_hdr,
            recompute_response=bool(self._menu_actions["recompute"].isChecked()), align=align)

    def _after_make_hdr(self, summary) -> None:
        if isinstance(summary, jobs.Summary) and summary.done:
            self._after_job = self._ask_import_made
            self._view_tabs.setCurrentWidget(self._hdr_panel)   # show what was just made

    def ask_calibration(self) -> None:
        dialog = dialogs.CalibrationDialog(self.calibration_data, self)
        if accepted(dialog):
            self.apply_calibration(dialog.read_calibration())

    def apply_calibration(self, calibration: Calibration) -> None:
        self.calibration_data = calibration
        try:
            calibration.save(appsettings.calibration_file())
        except OSError as exc:
            self._show_error("Calibration", f"The calibration could not be saved: {exc}")
        self._update_calibration_label()
        self._log_line("Calibration in use: " + calibration.summary())
        self._refresh_view()   # a map on screen is made again with the new coefficients
        self._update_window()

    def ask_tonemap(self) -> None:
        if not self._require_work_space():
            return
        dialog = dialogs.ToneMappingDialog(self.tonemap_settings, self)
        if accepted(dialog):
            self.start_tonemap(dialog.read_settings())

    def start_tonemap(self, settings: hdr.TonemapSettings) -> bool:
        if not self._require_work_space():
            return False
        self.tonemap_settings = settings
        self.app_settings["tonemap"] = settings.to_dict()
        return self._start_job(f"Tone mapping ({settings.algorithm})", jobs.tonemap_images, self.work_space, settings)

    def ask_mask(self) -> None:
        if not self._require_work_space():
            return
        dialog = dialogs.MaskDialog(self.work_space.kind, str(self.app_settings.get("last_mask") or ""),
                                    str(self.work_space.root), self)
        if accepted(dialog):
            self.start_mask(dialog.read_options())

    def start_mask(self, options: jobs.MaskOptions) -> bool:
        if not self._require_work_space():
            return False
        self._remember_mask(str(options.mask_path))
        self._mask_saved_now = False
        return self._start_job("Mask", jobs.mask_images, self.work_space, options)

    def ask_resize(self) -> None:
        if not self._require_work_space():
            return
        dialog = dialogs.ResizeDialog(self.work_space.kind, self)
        if accepted(dialog):
            self.start_resize(dialog.read_options())

    def start_resize(self, options: resize.ResizeOptions) -> bool:
        if not self._require_work_space():
            return False
        return self._start_job("Resize", jobs.resize_images, self.work_space, options)

    def _shown_hdr(self) -> Optional[Path]:
        """The HDR image of the selected row, or None (then the user is told why)."""
        if not self._require_work_space():
            return None
        files = workspace.item_hdr_files(self.work_space, self.current_item())
        if not files:
            self._show_message("No HDR image yet", "This works with HDR images. Use Make HDR in the HDRI tab first.")
            return None
        return files[0]

    def show_quantity(self, key: str) -> bool:
        """A command of the Maps tab: this map of the selected image, in its own tab."""
        if self._shown_hdr() is None:
            return False
        self._finished = ""
        if self._ribbon.page_name() in ("File", "HDRI", "Mask"):        # what comes next is in the later tabs
            self._ribbon.show_page("Maps")
        panel = self._open_map_tab(key)
        if self._view_tabs.currentWidget() is not panel:
            self._view_tabs.setCurrentWidget(panel)
        else:
            self._refresh_view()
        self._update_window()
        return True

    def start_save_all(self) -> bool:
        """All maps of all ticked images, and one table. What is open on screen does not matter."""
        if not self._require_work_space():
            return False
        self._log_line(f"Save all maps. Calibration: {self.calibration_data.summary()}")
        return self._start_job("Save all maps", jobs.save_all_maps, self.work_space, self.calibration_data,
                               self._all_plot_settings(), {path: list(areas) for path, areas in self._areas.items()})

    # ================================================================ comparing two images
    def _hdr_choices(self) -> list:
        """(title, path) of every HDR image of the open list."""
        ws = self.work_space
        if ws is None:
            return []
        if ws.kind == workspace.LDR:
            return [(workspace.Item(file).title, file) for file in workspace.item_hdr_files(ws)]
        found = []
        for item in ws.items:
            files = workspace.item_hdr_files(ws, item)
            for file in files:
                found.append((item.title if len(files) == 1 else f"{item.name} / {file.name}", file))
        return found

    def show_compare(self) -> bool:
        """Open the tab that shows two images side by side."""
        if not self._require_work_space():
            return False
        choices = self._hdr_choices()
        if len(choices) < 2:
            self._show_message("Two HDR images are needed", "Open both at once: File, Import HDR images, and hold the Ctrl "
                                                            "key to choose several files.")
            return False
        self._finished = ""
        if self._compare_panel is None:
            panel = self._compare_panel = ComparePanel()
            panel.status_text.connect(self._show_status)
            panel.choice_changed.connect(lambda: self._refresh_view())
            panel.action_requested.connect(self._on_panel_action)
            shown, map_panel = self._shown_hdr(), self._current_map_panel()
            first = next((index for index, (_title, file) in enumerate(choices) if file == shown), 0)
            panel.set_files(choices, first, first + 1 if first + 1 < len(choices) else 0,
                            map_panel.quantity_key() if map_panel is not None else "melanopic")
            self._add_closable_tab(panel, "Compare", "compare", "compare", lambda *_args: self._on_tab_close("compare"))
        self._view_tabs.setCurrentWidget(self._compare_panel)
        self._update_window()
        return True

    def _refresh_comparison(self, force: bool = False) -> None:
        panel = self._compare_panel
        first, second, quantity, mode = panel.choice()
        settings = plotsettings.load_settings(quantity)
        key = (self._map_key(first, quantity, settings), self._file_key(second), mode)
        if force or self._view_keys.get("compare") != key:
            panel.show_loading()
            self._request_view("compare", key, jobs.compare_files, first, second, quantity, self.calibration_data,
                               settings, mode, deliver=panel.show_comparison)

    def save_comparison(self) -> None:
        if self._compare_panel is not None:
            self._compare_panel.save()

    # ================================================================ light at the eye, light meter, report
    def _run_dialog(self, dialog) -> bool:
        """Show a dialog and say whether it was confirmed. The self-test only looks at it."""
        if self.quiet_mode:
            dialog.show()
            self._quiet_dialog = dialog
            return False
        return accepted(dialog)

    def _title_of(self, path) -> str:
        return workspace.Item(Path(path)).title

    def ask_eye(self) -> bool:
        path = self._shown_hdr()
        if path is None:
            return False
        return self._start_job(
            "Light at the eye", measure_dialogs.prepare_eye, path, self._title_of(path), self.calibration_data,
            self._eyes.get(str(path)), self._hdr_cache, pass_reporter=False,
            on_success=lambda data: setattr(self, "_after_job", lambda: self._show_eye(data)))

    def _show_eye(self, data) -> None:
        dialog = measure_dialogs.EyeDialog(data, self)
        dialog.save_requested.connect(lambda result: self._ask_save_eye(data, result))
        if self._run_dialog(dialog):
            self.keep_eye(data.path, dialog.measured())

    def keep_eye(self, path, result: eye.EyeResult) -> None:
        """Remember the circle: for the report, the light meter and the project."""
        self._eyes[str(path)] = result.settings
        text = (f"Light at the eye, {self._title_of(path)}: {result.illuminance:.4g} lx, melanopic EDI "
                f"{result.edi:.4g} lx, melanopic DER {result.der:.2f}")
        self._log_line(text)
        self._show_status(text)

    def _ask_save_eye(self, data, result: eye.EyeResult) -> None:
        start = str(data.path.with_name(data.path.stem + "_light_at_the_eye.csv"))
        path, _selected = QtWidgets.QFileDialog.getSaveFileName(self, "Save the numbers", start, "CSV table (*.csv)")
        if path:
            try:
                saved = eye.save_result(path, data.path, result, self.calibration_data)
            except OSError as exc:
                self._show_error("Light at the eye", f"The file could not be saved: {exc}")
                return
            self._log_line(f"Saved: {saved}")

    def ask_meter(self) -> bool:
        path = self._shown_hdr()
        if path is None:
            return False
        return self._start_job(
            "Calibrate with a light meter", measure_dialogs.prepare_meter, path, self._title_of(path),
            self.calibration_data, list(self._areas.get(str(path), ())), self._eyes.get(str(path)), self._hdr_cache,
            pass_reporter=False,
            on_success=lambda data: setattr(self, "_after_job", lambda: self._show_meter(data)))

    def _show_meter(self, data) -> None:
        dialog = measure_dialogs.MeterDialog(data, self)
        if self._run_dialog(dialog):
            self.apply_calibration(dialog.read_calibration())

    def ask_report(self) -> None:
        path = self._shown_hdr()
        if path is None:
            return
        ws = self.work_space
        files = (workspace.item_hdr_files(ws) if ws.kind == workspace.LDR else
                 [file for _index, item in ws.checked() for file in workspace.item_hdr_files(ws, item)])
        notes = []
        if self._areas.get(str(path)):
            notes.append("the measured areas")
        if str(path) in self._eyes:
            notes.append("the light at the eye")
        text = f"It also shows {' and '.join(notes)}." if notes else ""
        dialog = measure_dialogs.ReportDialog(self._title_of(path), len(files), self._report_options, text, self)
        if not self._run_dialog(dialog):
            return
        only = path if dialog.only_one() else None
        folder = path.parent if only is not None else ws.root
        start = str(folder / (f"{path.stem}_report.pdf" if only is not None else "OpicMap_report.pdf"))
        target, _selected = QtWidgets.QFileDialog.getSaveFileName(self, "Save the report", start, "PDF document (*.pdf)")
        if target:
            self.start_report(dialog.read_options(), target if target.lower().endswith(".pdf") else target + ".pdf", only)

    def start_report(self, options: report.ReportOptions, target, only=None) -> bool:
        self._report_options = options
        self.app_settings["report"] = {"maps": list(options.maps), "paper": options.paper}
        return self._start_job("Report", jobs.make_report, self.work_space, target, self.calibration_data,
                               self._all_plot_settings(), options, dict(self._areas), dict(self._eyes), only=only)

    # ================================================================ plot settings
    def _change_range(self, fit: bool) -> None:
        panel = self._current_map_panel()
        if panel is not None:
            panel.choose_range(fit=fit)
        self._update_window()

    def _change_scale(self) -> None:
        panel = self._current_map_panel()
        if panel is not None:
            panel.choose_log_scale(bool(self._menu_actions["log_scale"].isChecked()))

    def _save_of_map(self, command: str) -> None:
        panel = self._current_map_panel()
        if panel is not None:
            getattr(panel, command)()

    @staticmethod
    def _all_plot_settings() -> dict:
        return {key: plotsettings.load_settings(key) for key in photobiology.QUANTITIES}

    def ask_plot_settings(self, page: str = "") -> None:
        """The settings of all plots, opened at the map on screen."""
        panel = self._current_map_panel()
        values = {key: map_panel.current_result().values for key, map_panel in self._map_panels.items()
                  if map_panel.current_result() is not None}
        dialog = PlotSettingsDialog(panel.quantity_key() if panel is not None else "photopic", self._all_plot_settings(),
                                    self, page=str(page), values=values)
        dialog.applied.connect(self.apply_all_settings)
        if self._run_dialog(dialog):
            self.apply_all_settings(dialog.read_all())

    def _save_plot_settings(self, settings: dict) -> None:
        try:
            for key, entry in settings.items():
                plotsettings.save_settings(key, entry)
        except OSError as exc:
            self._show_error("Plot settings", f"The settings could not be saved: {exc}")

    def apply_all_settings(self, settings: dict) -> None:
        """Save the settings of all maps and draw everything on screen with them."""
        self._save_plot_settings(settings)
        for panel in (self._photo_panel, self._hdr_panel):
            panel.refresh_look()
        self._refresh_view()           # the open tab now, the others when they are opened

    def _on_quick_settings(self, key, settings) -> None:
        self.apply_plot_settings(settings, str(key))

    def apply_plot_settings(self, settings, key: str) -> None:
        """Save the settings of a quantity and redraw its map with them."""
        self._save_plot_settings({key: settings})
        panel = self._map_panels.get(key)
        shown = panel.current_result() if panel is not None else None
        if shown is None or shown.path is None:
            self._refresh_view()
            return
        # the values of the map on screen are kept; only its colors are made again
        self._request_view("map:" + key, self._map_key(shown.path, key, settings), falsecolor.render_values,
                           shown.values, key, settings, shown.path, shown.calibration,
                           deliver=lambda result: self._show_map(panel, result))

    # ================================================================ small things
    def _remember_mask(self, path) -> None:
        self.app_settings["last_mask"] = str(path)

    def _open_in_system(self, path) -> None:
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))

    def open_settings_folder(self) -> None:
        self._open_in_system(paths.settings_dir())

    def open_log_file(self) -> None:
        self._open_in_system(paths.log_file())

    def show_guide(self) -> None:
        """All steps on one page."""
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Quick guide")
        text = QtWidgets.QLabel(GUIDE_TEXT)
        text.setTextFormat(Qt.RichText)
        text.setWordWrap(True)
        text.setAlignment(Qt.AlignTop)
        page = QtWidgets.QScrollArea()             # so that it also fits on a small screen
        page.setWidgetResizable(True)
        page.setFrameShape(QtWidgets.QFrame.NoFrame)
        page.setWidget(text)
        close_button = make_button("Close", "primary")
        close_button.clicked.connect(dialog.accept)
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        row.addWidget(close_button)
        layout = QtWidgets.QVBoxLayout(dialog)
        layout.setContentsMargins(18, 12, 18, 14)
        layout.addWidget(page, 1)
        layout.addLayout(row)
        dialog.resize(720, 590)
        if self.quiet_mode:
            dialog.show()
            self._guide_dialog = dialog
        else:
            run_modal(dialog)

    def create_shortcut(self) -> None:
        problem = shortcut.create()
        if problem:
            self._show_error("Desktop shortcut", problem)
        else:
            self._show_message("Desktop shortcut", "The OpicMap icon is on your desktop. Double-click it to open the "
                                                   "app without a command window.")

    def show_about(self) -> None:
        text = (f"{APP_TITLE} {__version__}\n\n"
                "HDR images from bracketed photographs, and false-color maps of photopic and melanopic "
                "quantities, their ratio, color temperature and the color channels.\n\n"
                "Free software under the GNU General Public License, version 3, without any warranty. "
                "Built on open-source libraries: Qt (PyQt5), NumPy, OpenCV, Pillow and Matplotlib.")
        if self.quiet_mode:
            self._log_line(text.splitlines()[0])
        else:
            QtWidgets.QMessageBox.about(self, f"About {APP_TITLE}", text)

    def save_app_settings(self) -> None:
        self.app_settings["align"] = bool(self._menu_actions["align"].isChecked())
        if not self.isMaximized():
            self.app_settings["window_size"] = [int(self.width()), int(self.height())]
        appsettings.save(self.app_settings)

    def closeEvent(self, event) -> None:
        if self._running_job is not None:
            if not self._ask_yes_no("Quit", "A command is still running. Stop it and quit?"):
                event.ignore()
                return
            self._running_job.cancel_job()
            self._log_line("Stopping the running command before quitting ...", "warning")
            if not self._running_job.wait(20000):
                # still inside one long step (for example merging a large series)
                self._show_message("Quit", "The command has not stopped yet. Close the window again in a moment.")
                event.ignore()
                return
        self._view_request = None
        if self._view_thread is not None:
            self._view_thread.wait(10000)
        self.save_app_settings()
        event.accept()
