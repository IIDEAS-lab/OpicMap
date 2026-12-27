"""Settings of the plots: maps, color bars, histograms and box plots.

There are two kinds of settings, told apart by ``scope`` in the field
descriptions below:

* ``all`` - the look of the plots: text, ticks, color bar, histogram, box plot,
  saving. These are the same for every map. They are stored once, in
  ``plot_style.json``, so a change made for one map changes all of them.
* ``map`` - what belongs to one quantity: its title, range and palette. They are
  stored per quantity, in ``plot_<quantity>.json``.

A :class:`PlotSettings` object holds both, so the drawing code needs only one
object. The settings window is generated from the field descriptions: a field
added here appears there by itself.
"""
from __future__ import annotations

import ast
import json
import logging
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import List

from . import paths

log = logging.getLogger(__name__)

SCALES = ["log", "linear"]
RANGE_MODES = ["auto", "min-max", "ticks"]
TICK_FORMATS = ["auto", "decimal", "scientific"]
EXTENDS = ["neither", "both", "min", "max"]
EXTEND_SHAPES = ["triangle", "rectangle"]
ORIENTATIONS = ["horizontal", "vertical"]
DIRECTIONS = ["out", "in", "inout"]
HIST_RANGES = ["color scale", "data"]
HIST_FILLS = ["color scale", "single color"]
HIST_UNITS = ["% of pixels", "number of pixels"]
WHISKERS = ["1.5 x box length", "5 to 95 %", "minimum to maximum"]
# Fonts for charts and publications. Windows brings most of them, Office the others, and Matplotlib the DejaVu
# fonts; the settings window offers the ones that the computer has.
FONTS = ["Aptos", "Arial", "Arial Narrow", "Bahnschrift", "Book Antiqua", "Bookman Old Style", "Calibri", "Cambria",
         "Candara", "Century Gothic", "Century Schoolbook", "Consolas", "Constantia", "Corbel", "Courier New",
         "DejaVu Sans", "DejaVu Serif", "Franklin Gothic Medium", "Garamond", "Georgia", "Gill Sans MT", "Helvetica",
         "Lucida Sans Unicode", "Palatino Linotype", "Segoe UI", "Tahoma", "Times New Roman", "Trebuchet MS", "Verdana"]

# The pages of the settings window: name -> which part of the plots it changes.
PAGES_FOR_ALL = {
    "Text and background": "Letters and numbers of every plot: color bar, histogram, box plot and photograph "
                           "histogram, on screen, in saved files and in the report. The background is the area behind them.",
    "Color bar": "The bar beside or below every map: position, outline and ends.",
    "Ticks and numbers": "The small marks and the numbers along every color bar.",
    "Histogram": "The bars that show how many pixels have which value.",
    "Box plot": "The box above the histogram: the middle half of the pixels, the median and the mean.",
    "Saving": "What is written when a map, a color bar or a histogram is saved.",
}
PAGES_FOR_MAP = {
    "Title and range": "The name of this map and the values its colors stand for.",
    "Colors of the map": "The palette of this map. Color bar and histogram use the same colors.",
}


def _opt(default, label, group, **meta):
    meta.update(label=label, group=group, scope="map" if group in PAGES_FOR_MAP else "all")
    if isinstance(default, list):
        return field(default_factory=lambda: list(default), metadata=meta)
    return field(default=default, metadata=meta)


@dataclass
class PlotSettings:
    # ================ one map: its title, range and palette =================
    title: str = _opt("", "Title", "Title and range")
    scale: str = _opt("log", "Scale", "Title and range", choices=SCALES,
                      tip="log: useful when bright and dark areas are far apart.")
    range_mode: str = _opt(
        "auto", "Range", "Title and range", choices=RANGE_MODES,
        tip="auto: fits each image (0.5 to 99.5 % of its pixels).  min-max: the two values below.  "
            "ticks: from the smallest to the largest value of the tick list.",
    )
    vmin: float = _opt(0.0, "Minimum (for min-max)", "Title and range", minimum=-1e12, maximum=1e12, decimals=4)
    vmax: float = _opt(1.0, "Maximum (for min-max)", "Title and range", minimum=-1e12, maximum=1e12, decimals=4)
    tick_count: int = _opt(6, "Number of ticks (for min-max)", "Title and range", minimum=2, maximum=50)
    ticks: List[float] = _opt([], "Tick values (for ticks)", "Title and range", kind="numbers",
                              tip="Numbers separated by commas, for example 10, 100, 1000, 3000")
    palette: str = _opt("inferno", "Palette", "Colors of the map", kind="palette")
    reversed: bool = _opt(False, "Reversed", "Colors of the map")
    discrete: bool = _opt(False, "Discrete steps", "Colors of the map")
    levels: int = _opt(10, "Number of steps", "Colors of the map", minimum=2, maximum=256)
    draw_edges: bool = _opt(False, "Lines between steps", "Colors of the map",
                            tip="Only used together with discrete steps.")
    # ================ the look of all plots =================================
    # ---- text and background ----------------------------------------------
    title_font: str = _opt("Segoe UI", "Font", "Text and background", choices=FONTS, kind="font")
    title_size: float = _opt(11.0, "Title size", "Text and background", minimum=4.0, maximum=72.0)
    title_bold: bool = _opt(False, "Titles bold", "Text and background")
    title_italic: bool = _opt(False, "Titles italic", "Text and background")
    label_size: float = _opt(9.0, "Number size", "Text and background", minimum=4.0, maximum=72.0)
    label_bold: bool = _opt(False, "Numbers bold", "Text and background")
    label_italic: bool = _opt(False, "Numbers italic", "Text and background")
    text_color: str = _opt("#1F2328", "Text color", "Text and background", kind="color")
    background: str = _opt("#ffffff", "Background of the plots", "Text and background", kind="color")
    # ---- color bar ---------------------------------------------------------
    orientation: str = _opt("horizontal", "Position", "Color bar", choices=ORIENTATIONS,
                            tip="horizontal: below the map.  vertical: to the right of the map.")
    title_pad: float = _opt(6.0, "Distance of the title", "Color bar", minimum=0.0, maximum=100.0)
    border: bool = _opt(True, "Outline", "Color bar")
    border_width: float = _opt(0.6, "Outline width", "Color bar", minimum=0.0, maximum=20.0)
    edge_color: str = _opt("#5F6670", "Outline color", "Color bar", kind="color")
    extend: str = _opt("both", "Pointed ends", "Color bar", choices=EXTENDS,
                       tip="The ends stand for values outside the range.")
    extend_shape: str = _opt("triangle", "Shape of the ends", "Color bar", choices=EXTEND_SHAPES)
    # ---- ticks and numbers -------------------------------------------------
    labels: bool = _opt(True, "Numbers", "Ticks and numbers")
    tick_format: str = _opt("auto", "Number format", "Ticks and numbers", choices=TICK_FORMATS)
    decimals: int = _opt(1, "Decimals (not for auto)", "Ticks and numbers", minimum=0, maximum=8)
    label_rotation: float = _opt(0.0, "Rotation of the numbers", "Ticks and numbers", minimum=-180.0, maximum=180.0)
    tick_pad: float = _opt(4.0, "Distance of the numbers", "Ticks and numbers", minimum=0.0, maximum=100.0)
    major_ticks: bool = _opt(True, "Ticks at the numbers", "Ticks and numbers")
    major_length: float = _opt(4.0, "Their length", "Ticks and numbers", minimum=0.0, maximum=100.0)
    major_width: float = _opt(0.8, "Their width", "Ticks and numbers", minimum=0.0, maximum=20.0)
    minor_ticks: bool = _opt(True, "Small ticks in between", "Ticks and numbers")
    minor_length: float = _opt(2.5, "Length of the small ticks", "Ticks and numbers", minimum=0.0, maximum=100.0)
    minor_width: float = _opt(0.6, "Width of the small ticks", "Ticks and numbers", minimum=0.0, maximum=20.0)
    tick_direction: str = _opt("out", "Direction", "Ticks and numbers", choices=DIRECTIONS)
    tick_color: str = _opt("#5F6670", "Tick color", "Ticks and numbers", kind="color")
    # ---- histogram ---------------------------------------------------------
    show_histogram: bool = _opt(True, "Show the histogram", "Histogram")
    hist_bins: int = _opt(120, "Number of bars", "Histogram", minimum=5, maximum=2000)
    hist_range: str = _opt(
        "color scale", "Range", "Histogram", choices=HIST_RANGES,
        tip="color scale: same axis as the color bar.  data: plain scale over 0.5 to 99.5 % of the image.",
    )
    hist_fill: str = _opt("color scale", "Color of the bars", "Histogram", choices=HIST_FILLS,
                          tip="color scale: every bar has the color its pixels have in the map.")
    hist_color: str = _opt("#0F6B7A", "The single color", "Histogram", kind="color")
    hist_outline: bool = _opt(True, "Outline", "Histogram")
    hist_y: str = _opt("% of pixels", "Vertical axis", "Histogram", choices=HIST_UNITS)
    hist_y_title: bool = _opt(True, "Title of the vertical axis", "Histogram")
    hist_y_log: bool = _opt(False, "Logarithmic vertical axis", "Histogram")
    hist_grid: bool = _opt(True, "Guide lines", "Histogram")
    # ---- box plot ----------------------------------------------------------
    show_boxplot: bool = _opt(True, "Show the box plot", "Box plot")
    box_whiskers: str = _opt(
        "1.5 x box length", "Whiskers", "Box plot", choices=WHISKERS,
        tip="The box holds the middle half of the pixels (25 to 75 %). The whiskers show how far the rest reaches.",
    )
    box_size: float = _opt(14.0, "Height of the box", "Box plot", minimum=4.0, maximum=80.0)
    box_fill: str = _opt("#DCE8EB", "Fill of the box", "Box plot", kind="color")
    box_line: str = _opt("#1F2328", "Lines of the box", "Box plot", kind="color")
    box_line_width: float = _opt(1.0, "Line width", "Box plot", minimum=0.2, maximum=8.0)
    median_color: str = _opt("#B3261E", "Median line", "Box plot", kind="color")
    show_median_label: bool = _opt(True, "Write the median value", "Box plot")
    show_mean: bool = _opt(True, "Mark the mean (diamond)", "Box plot")
    # ---- saving ------------------------------------------------------------
    colorbar_in_saved_map: bool = _opt(True, "Add the color bar to saved maps", "Saving")
    export_dpi: int = _opt(200, "Resolution of saved bars and histograms (dpi)", "Saving", minimum=50, maximum=1200)

    # ---------------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict, base: "PlotSettings" = None) -> "PlotSettings":
        """Build settings from a dictionary; unknown or badly typed entries are ignored."""
        settings = base.copy() if base is not None else cls()
        for item in fields(cls):
            if item.name not in data:
                continue
            value = data[item.name]
            current = getattr(settings, item.name)
            try:
                if isinstance(current, bool):
                    value = bool(value) if not isinstance(value, str) else value.strip().lower() == "true"
                elif isinstance(current, int):
                    value = int(round(float(value)))
                elif isinstance(current, float):
                    value = float(value)
                elif isinstance(current, list):
                    value = [float(v) for v in value]
                else:
                    value = str(value)
            except (TypeError, ValueError):
                continue
            choices = item.metadata.get("choices")
            if isinstance(value, str):
                value = value.replace("colour", "color")      # settings saved by an earlier app
            if choices and value not in choices:
                continue
            setattr(settings, item.name, value)
        return settings

    def copy(self) -> "PlotSettings":
        return PlotSettings(**asdict(self))

    def take(self, other: "PlotSettings", scope: str) -> "PlotSettings":
        """Copy the settings of one scope ("all" or "map") from ``other``."""
        for name in (SHARED_FIELDS if scope == "all" else MAP_FIELDS):
            value = getattr(other, name)
            setattr(self, name, list(value) if isinstance(value, list) else value)
        return self

    def for_screen(self, dark: bool) -> "PlotSettings":
        """The same settings with colors that suit a dark window.

        Only colors that were left at their (light) default are exchanged, and
        only on screen. Saved files always have the colors of the settings.
        """
        if not dark:
            return self
        settings = self.copy()
        for name, (light, dark_color) in DARK_SCREEN.items():
            if str(getattr(settings, name)).lower() == light.lower():
                setattr(settings, name, dark_color)
        return settings


SHARED_FIELDS = tuple(item.name for item in fields(PlotSettings) if item.metadata["scope"] == "all")
MAP_FIELDS = tuple(item.name for item in fields(PlotSettings) if item.metadata["scope"] == "map")

# setting -> (its light default, what a dark window shows instead)
DARK_SCREEN = {
    "background": ("#ffffff", "#22272E"),
    "text_color": ("#1F2328", "#DDE2E8"),
    "edge_color": ("#5F6670", "#8A939E"),
    "tick_color": ("#5F6670", "#8A939E"),
    "hist_color": ("#0F6B7A", "#45A9B9"),
    "box_fill": ("#DCE8EB", "#34505A"),
    "box_line": ("#1F2328", "#CDD4DC"),
    "median_color": ("#B3261E", "#FF8A7A"),
}


# --------------------------------------------------------------------------
# style presets
#   "modern"  - the default: quiet typography, thin lines and palettes whose
#               lightness follows the value (brighter = more), so the maps also
#               read correctly in gray print and with color-vision deficiency.
#   "classic" - the look saved in the old application's PlotSetting_*.txt files.
# The look (text, ticks, outline ...) is one for all maps in both presets.
# Titles, ranges and tick values are the user's own in both.
# --------------------------------------------------------------------------
STYLES = ("modern", "classic")

_MODERN = {
    # The range of these two fits each image, because their size depends on the
    # scene and on the calibration. The tick lists are the user's old fixed
    # scales; "Fixed range" in the Plot Settings tab brings them back.
    "photopic": dict(title="Photopic (cd/m\u00b2)", scale="log", range_mode="auto",
                     ticks=[10.0, 100.0, 1000.0, 3000.0], palette="inferno"),
    "melanopic": dict(title="Melanopic (EMcd/m\u00b2)", scale="log", range_mode="auto",
                      ticks=[1000.0, 2000.0, 3000.0, 5000.0, 7000.0, 10000.0], palette="YlGnBu", reversed=True),
    "mp_ratio": dict(title="Melanopic / Photopic ratio", scale="linear", range_mode="ticks",
                     ticks=[0.55, 0.65, 0.75, 0.85, 0.95, 1.05, 1.15, 1.25, 1.35, 1.45],
                     palette="RdBu", discrete=True, levels=9),
    "cct": dict(title="CCT (K)", scale="linear", range_mode="min-max", vmin=3000.0, vmax=10000.0, tick_count=8,
                palette="RdYlBu", discrete=True, levels=14),
    "red": dict(title="Red channel (intensity)", scale="log", range_mode="auto", palette="Reds", reversed=True),
    "green": dict(title="Green channel (intensity)", scale="log", range_mode="auto", palette="Greens", reversed=True),
    "blue": dict(title="Blue channel (intensity)", scale="log", range_mode="auto", palette="Blues", reversed=True),
}

_CLASSIC_BASE = dict(
    title_font="Arial", title_size=14.0, title_bold=True, title_pad=10.0, border_width=1.0, major_length=8.0,
    major_width=1.0, minor_length=5.0, minor_width=1.0, label_size=13.0, label_bold=True, tick_pad=8.0,
    text_color="#000000", edge_color="#000000", tick_color="#000000", hist_bins=200,
)
_CLASSIC = {
    "photopic": dict(title="Photopic (cd/m2)", scale="log", range_mode="ticks",
                     ticks=[10.0, 100.0, 1000.0, 3000.0], palette="nipy_spectral"),
    "melanopic": dict(title="Melanopic (EMcd/m2)", scale="log", range_mode="ticks",
                      ticks=[1000.0, 2000.0, 3000.0, 5000.0, 7000.0, 10000.0], palette="nipy_spectral"),
    "mp_ratio": dict(title="Melanopic / Photopic ratio", scale="linear", range_mode="ticks",
                     ticks=[0.55, 0.65, 0.75, 0.85, 0.95, 1.05, 1.15, 1.25, 1.35, 1.45],
                     palette="RdBu", discrete=True, levels=9, draw_edges=True),
    "cct": dict(title="CCT (K)", scale="linear", range_mode="min-max", vmin=3000.0, vmax=10000.0, tick_count=8,
                palette="jet", reversed=True, discrete=True, levels=14, draw_edges=True),
    "red": dict(title="Red channel (intensity)", scale="log", range_mode="auto", palette="Reds", reversed=True),
    "green": dict(title="Green channel (intensity)", scale="log", range_mode="auto", palette="Greens", reversed=True),
    "blue": dict(title="Blue channel (intensity)", scale="log", range_mode="auto", palette="Blues", reversed=True),
}


def default_settings(key: str, style: str = "modern") -> PlotSettings:
    """Default settings of a quantity in the given style preset."""
    if style == "classic":
        data = dict(_CLASSIC_BASE)
        data.update(_CLASSIC.get(key, {}))
        return PlotSettings.from_dict(data)
    return PlotSettings.from_dict(_MODERN.get(key, {}))


def settings_file(key: str) -> Path:
    return paths.settings_dir() / f"plot_{key}.json"


def style_file() -> Path:
    """The look that all plots share."""
    return paths.settings_dir() / "plot_style.json"


def _read(path: Path) -> dict:
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            log.exception("Could not read %s; using the default plot settings", path)
    return {}


def load_settings(key: str) -> PlotSettings:
    """The settings of a quantity: its own title, range and palette, and the look all plots share.

    Older files also hold a look of their own per
    quantity. It is not used any more; that is what makes all maps alike.
    """
    settings = default_settings(key)
    own = {name: value for name, value in _read(settings_file(key)).items() if name in MAP_FIELDS}
    look = {name: value for name, value in _read(style_file()).items() if name in SHARED_FIELDS}
    return PlotSettings.from_dict({**own, **look}, base=settings)


def save_settings(key: str, settings: PlotSettings) -> Path:
    """Save both parts: the quantity's own settings, and the look for all plots."""
    data = settings.to_dict()
    path = settings_file(key)
    path.write_text(json.dumps({name: data[name] for name in MAP_FIELDS}, indent=2), encoding="utf-8")
    style_file().write_text(json.dumps({name: data[name] for name in SHARED_FIELDS}, indent=2), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# import of the old "key, value" text files
# --------------------------------------------------------------------------
def read_legacy_file(path) -> dict:
    data = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        key, _, value = line.partition(",")
        data[key.strip()] = value.strip()
    return data


def _is_number(text) -> bool:
    try:
        float(text)
        return True
    except (TypeError, ValueError):
        return False


def from_legacy(data: dict, base: PlotSettings = None) -> PlotSettings:
    """Convert a ``PlotSetting_*.txt`` dictionary of the old application."""
    new = {}

    def text(key):
        value = data.get(key)
        return None if value in (None, "", "None", "Default") else value

    def copy_number(key, name):
        value = text(key)
        if value is not None and _is_number(value):
            new[name] = float(value)

    def copy_text(key, name):
        value = text(key)
        if value is not None:
            new[name] = value

    new["title"] = text("ColorBar_TitleName") or ""
    copy_text("ColorBar_TitleFontName", "title_font")
    copy_number("ColorBar_TitleSize", "title_size")
    new["title_bold"] = data.get("ColorBar_TitleWeight") == "bold"
    new["title_italic"] = data.get("ColorBar_TitleStyle") == "italic"
    copy_number("ColorBar_TitlePad", "title_pad")
    copy_number("ColorBar_TicksPad", "tick_pad")

    mode = data.get("ColorBar_ValueRangeSet", "Default")
    if mode == "MinMAXInterval" and _is_number(data.get("ColorBar_MinValue")) and _is_number(data.get("ColorBar_MaxValue")):
        new["range_mode"] = "min-max"
        new["vmin"] = float(data["ColorBar_MinValue"])
        new["vmax"] = float(data["ColorBar_MaxValue"])
        copy_number("ColorBar_MajorTicks_Interval", "tick_count")
    elif mode == "Customize":
        try:
            values = ast.literal_eval(data.get("ColorBar_ImportValues", "[]"))
            ticks = [float(v) for v in values if _is_number(v)]
        except (ValueError, SyntaxError):
            ticks = []
        if len(set(ticks)) >= 2:
            new["range_mode"] = "ticks"
            new["ticks"] = sorted(set(ticks))
        else:
            new["range_mode"] = "auto"
    else:
        new["range_mode"] = "auto"

    copy_text("ColorBar_Extend", "extend")
    new["extend_shape"] = "rectangle" if data.get("ColorBar_Extendend") == "Rec" else "triangle"
    copy_text("ColorBar_Orientation", "orientation")
    copy_text("ColorBar_palette", "palette")
    new["reversed"] = data.get("ColorBar_Palette_Reversed") == "True"
    levels = text("ColorBar_Palette_boundaries")
    new["discrete"] = data.get("ColorBar_Palette_discrete") == "True" and levels is not None and _is_number(levels)
    if new["discrete"]:
        new["levels"] = float(levels)
    new["draw_edges"] = data.get("ColorBar_Palette_DrawEdges") == "True"
    new["border"] = data.get("ColorBar_Palette_Border", "True") == "True"
    copy_number("ColorBar_Palette_BorderWidth", "border_width")

    new["major_ticks"] = data.get("ColorBar_MajorTicks", "major") == "major"
    copy_number("ColorBar_MajorTicks_Length", "major_length")
    copy_number("ColorBar_MajorTicks_Width", "major_width")
    copy_text("ColorBar_MajorTicks_Direction", "tick_direction")
    new["minor_ticks"] = data.get("ColorBar_MinorTicks", "minor") == "minor"
    copy_number("ColorBar_MinorTicks_Length", "minor_length")
    copy_number("ColorBar_MinorTicks_Width", "minor_width")
    new["labels"] = data.get("ColorBar_MajorLabels", "update") == "update"
    copy_number("ColorBar_MajorLabels_Size", "label_size")
    copy_number("ColorBar_MajorLabels_Rotation", "label_rotation")
    new["label_bold"] = data.get("ColorBar_MajorLabFontWeight", "bold") == "bold"
    new["label_italic"] = data.get("ColorBar_MajorLabFontStyle") == "italic"

    copy_text("ColorBar_Color_Background_new", "background")
    copy_text("ColorBar_Color_Text_new", "text_color")
    copy_text("ColorBar_Color_Edges_new", "edge_color")
    copy_text("ColorBar_Color_Ticks_new", "tick_color")
    return PlotSettings.from_dict(new, base=base)
