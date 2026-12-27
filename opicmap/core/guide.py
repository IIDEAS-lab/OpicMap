"""What the user can do next.

The window describes its present state with a :class:`State`; :func:`advise`
answers with a :class:`Step`: a title, one or two sentences, and the commands
that make sense now. The first command is the usual next step, the others are
alternatives, so there is a way on from every point of the work, whichever way
the user came. There is no Qt in here, so every state can be tested.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

from .workspace import FOLDERS, HDR, LDR

START_CHOICES = (
    # command, title, explanation
    ("open_photos", "Import photographs", "One series: the same view at different exposures. They become one HDR image."),
    ("open_folder", "Open main folder", "Many series at once: a folder with one sub-folder per series."),
    ("open_hdr", "Import HDR images", "You already have .hdr or .exr files and want to analyze them."),
    ("open_project", "Open a project", "Go on with work that you saved before."),
)


@dataclass
class State:
    kind: str = ""              # "" (nothing is open), or the kind of the workspace
    root: str = ""              # name of the opened folder
    items: int = 0
    ticked: int = 0
    usable: int = 0             # photographs with an exposure time
    made: int = 0               # HDR images that belong to the ticked photographs or series
    tab: str = "photo"          # photo, hdr, map or compare
    page: str = ""              # tab of the ribbon that is open, for example "Mask"
    map_name: str = ""
    busy: str = ""              # title of the running command
    tool_hint: str = ""         # how the active drawing tool works
    drawing: str = "mask"       # what is being drawn: mask or area
    shape: bool = False         # a mask shape is on the image in front
    areas: int = 0              # measured areas of the shown image
    selected_area: int = 0      # number of the area whose statistics are shown; 0 for the whole image
    mask_saved: bool = False    # a mask was saved and not applied yet
    finished: str = ""          # the last command: mask, resize, tonemap, maps, report or "" when the user went on
    calibrated: bool = False


@dataclass
class Step:
    title: str
    text: str
    choices: List[Tuple[str, str]] = field(default_factory=list)     # (label, command)


def count(number: int, one: str, many: str = "") -> str:
    return f"{number} {one if number == 1 else (many or one + 's')}"


def advise(state: State) -> Step:
    if state.busy:
        return Step(state.busy, "Please wait. The progress is at the bottom of the window.", [("Cancel", "cancel")])
    if state.tool_hint:
        what = "Draw an area to measure" if state.drawing == "area" else "Draw the mask"
        return Step(what, state.tool_hint, [("Stop drawing (Esc)", "stop_drawing")])
    if not state.kind:
        return Step("Start", "Choose what you have. You can also drop files or folders on this window.",
                    [(title, command) for command, title, _text in START_CHOICES])
    if not state.items:
        return Step("Nothing found", f"The folder {state.root} has no sub-folders. To use the images inside it, "
                    "import them as photographs.",
                    [("Import photographs", "open_photos"), ("Open another folder", "open_folder")])
    if state.finished:
        return _after(state)
    if state.shape and state.tab in ("photo", "hdr"):
        if state.mask_saved:
            return Step("Mask saved", "Apply it to cut the ticked images, or adjust the shape and save it again.",
                        [("Apply mask", "mask"), ("Save again", "save_shape"), ("Remove shape", "clear_shape")])
        return Step("Adjust the shape", "Drag inside it to move it, drag a white square to change its size. The arrow "
                    "keys move it by one pixel. The area inside is kept.",
                    [("Save mask", "save_shape"), ("Remove shape", "clear_shape")])
    if state.mask_saved:
        return Step("Mask saved", "Apply it to cut the ticked images. The originals stay as they are.",
                    [("Apply mask", "mask")])
    asked = _for_page(state)
    if asked is not None:
        return asked
    if state.tab == "compare":
        return Step("Two images side by side", "Both maps use the same color scale. The third picture shows what "
                    "changed from A to B.", [("Save the comparison", "save_compare"), ("Report", "report")])
    if state.tab == "map":
        return _with_map(state)
    if state.kind == HDR:
        text = f"{count(state.items, 'HDR image')} open. Click a map in the Maps tab; each one gets its own canvas."
        if not state.calibrated:
            text = (f"{count(state.items, 'HDR image')} open. The calibration is not set, so the maps show relative "
                    "values. Set it first for cd/m\u00b2, or make a map now.")
            return Step("Analyze the HDR images", text,
                        [("Calibration", "calibrate"), ("Melanopic map", "map_melanopic"), ("Photopic map", "map_photopic"),
                         ("Save all maps", "save_maps")])
        choices = [("Melanopic map", "map_melanopic"), ("Photopic map", "map_photopic"), ("Light at the eye", "eye"),
                   ("Save all maps", "save_maps")]
        return Step("Analyze the HDR images", text, choices)
    if state.made:
        many = state.made > 1
        return Step("Import the HDR image" + ("s" if many else ""),
                    f"{count(state.made, 'HDR image')} made from the photographs. Import {'them' if many else 'it'} to "
                    "go on with the maps and the analysis.",
                    [("Import for analysis", "import_made"), ("Tone mapping", "tonemap"), ("Make HDR again", "make_hdr")])
    if state.kind == LDR:
        if state.usable < 2:
            return Step("These photographs cannot be merged", "At least two photographs with an exposure time are needed. "
                        "Import the original files of the camera.",
                        [("Import photographs", "open_photos"), ("Import HDR images", "open_hdr")])
        return Step("Make the HDR image", f"{state.ticked} of {state.items} photographs are ticked. Untick any that is "
                    "blurred or from another series. A mask cuts off the border of a fisheye view; it is optional.",
                    [("Make HDR", "make_hdr"), ("Draw a mask first", "draw_mask"), ("Resize first", "resize")])
    if state.kind == FOLDERS:
        return Step("Make the HDR images", f"{count(state.items, 'series', 'series')} found, {state.ticked} ticked. Every "
                    "ticked series becomes one HDR image.",
                    [("Make HDR", "make_hdr"), ("Draw a mask first", "draw_mask"), ("Resize first", "resize")])
    return Step("", "")


def _for_page(state: State):
    """What the open tab of the ribbon is about, when that is not the usual next step."""
    has_hdr = state.kind == HDR or state.made > 0
    if state.page == "Mask" and state.tab in ("photo", "hdr"):
        return Step("Draw a mask", "Choose a shape and draw it on the image; you can move and adjust it afterwards. Or apply "
                    "a mask image that you have already.",
                    [("Circle", "tool_circle2"), ("Ellipse", "tool_ellipse"), ("Polygon", "tool_polygon"),
                     ("Use a mask file", "mask")])
    if state.page == "HDRI" and state.kind == HDR:
        return Step("HDR images", "Tone mapping saves an ordinary picture for slides and reports. Resize saves smaller or "
                    "larger copies.", [("Tone mapping", "tonemap"), ("Resize", "resize"), ("Melanopic map", "map_melanopic")])
    if state.page == "Analysis" and has_hdr and state.tab != "map":
        return Step("Analysis", "Areas are drawn on a map, so open one first. Light at the eye and the comparison work from "
                    "here.",
                    [("Open the photopic map", "map_photopic"), ("Light at the eye", "eye"),
                     ("Compare two images", "compare"), ("PDF report", "report")])
    if state.page == "Analysis" and state.tab == "map" and not state.areas:
        return Step("Analysis", "Draw an area on the map to read its mean, minimum and maximum. The same areas count for all "
                    "maps of this image.",
                    [("Rectangle", "area_rectangle"), ("Circle", "area_circle2"), ("Polygon", "area_polygon"),
                     ("Light at the eye", "eye")])
    if state.page == "Plot Settings" and state.tab == "map":
        return Step("Look of the maps", "Plot settings change the fonts, color bars, histograms and box plots of all maps, "
                    "and the title, range and colors of each map.",
                    [("Plot settings", "plot_settings"), ("Save this map", "save_map"), ("Save all maps", "save_maps")])
    if state.page == "Plot Settings" and has_hdr:
        return Step("Look of the maps", "Open a map to change its range, or open the plot settings for all maps.",
                    [("Melanopic map", "map_melanopic"), ("Photopic map", "map_photopic"),
                     ("Plot settings", "plot_settings")])
    if state.page == "Export" and has_hdr and state.tab != "compare":
        choices = [("PDF report", "report"), ("Save all maps", "save_maps")]
        if state.tab == "map":
            choices += [("Save this map", "save_map"), ("Save the view", "save_view")]
        else:
            choices.append(("Melanopic map", "map_melanopic"))
        return Step("Export", "The report shows the whole scene: picture, maps and statistics. Measured areas and light at "
                    "the eye are added when there are any.", choices)
    return None


def _with_map(state: State) -> Step:
    if state.areas and state.selected_area:
        return Step(f"Area {state.selected_area}", "The statistics, the histogram and the box plot show this area. Drag it to "
                    "move it, drag its squares to change it.",
                    [("Add an area", "area_rectangle"), ("Whole image", "whole_image"), ("Clear areas", "clear_areas"),
                     ("Save all maps", "save_maps")])
    if state.areas:
        return Step(count(state.areas, "area") + " measured", "The numbers at the right show the whole image. Click an area, "
                    "or its row in the table, to see its statistics, histogram and box plot.",
                    [("Add an area", "area_rectangle"), ("Calibrate with a meter", "meter"), ("Save all maps", "save_maps"),
                     ("Report", "report")])
    return Step(f"{state.map_name} map" if state.map_name else "Map ready",
                "Point at the map to read a value. Open more maps in the Maps tab.",
                [("Save all maps", "save_maps"), ("Save this map", "save_map"), ("Measure an area", "area_rectangle"),
                 ("Plot settings", "plot_settings")])


def _after(state: State) -> Step:
    """A command has just finished: where its results are, and how to go on with them."""
    if state.finished == "mask":
        return Step("Mask applied", "The masked copies are in a new folder. Open them to go on with them; the originals are "
                    "unchanged.", [("Open the masked images", "open_made"), ("Show in folder", "results"),
                                   ("Stay here", "go_on")])
    if state.finished == "resize":
        return Step("Images resized", "The copies are in a new folder. Open them to go on with them.",
                    [("Open the resized images", "open_made"), ("Show in folder", "results"), ("Stay here", "go_on")])
    if state.finished == "tonemap":
        return Step("Pictures saved", "The tone-mapped pictures are next to the HDR images.",
                    [("Show in folder", "results"), ("Continue", "go_on")])
    if state.finished == "maps":
        return Step("All maps saved", "Every map of every ticked image, and one table with all statistics "
                    "(statistics_all_maps.csv).",
                    [("Show in folder", "results"), ("Make a report", "report"), ("Continue", "go_on")])
    return Step("Report saved", "The report is ready to read or print.",
                [("Open the report", "open_report"), ("Show in folder", "results"), ("Continue", "go_on")])
