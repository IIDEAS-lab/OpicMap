"""One-page PDF report of an HDR image: picture, maps, statistics, calibration."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from .. import APP_TITLE, __version__
from . import eye, falsecolor, hdr, imio, photobiology, shapes
from .falsecolor import RenderResult
from .photobiology import Calibration
from .plotsettings import PlotSettings

PAPERS = {"Letter": (8.5, 11.0), "A4": (8.27, 11.69)}
DEFAULT_MAPS = ("photopic", "melanopic", "mp_ratio", "cct")


@dataclass
class ReportOptions:
    maps: Sequence[str] = DEFAULT_MAPS
    paper: str = "Letter"
    note: str = ""                      # free text under the title


@dataclass
class ReportPage:
    path: Path
    picture: np.ndarray                 # RGB, for viewing only
    results: List[RenderResult]
    calibration: Calibration
    areas: List[shapes.Shape] = field(default_factory=list)
    light: Optional[eye.EyeResult] = None
    title: str = ""


def make_page(path, image: np.ndarray, calibration: Calibration, settings: Dict[str, PlotSettings], options: ReportOptions,
              areas=(), eye_settings: Optional[eye.EyeSettings] = None, title: str = "") -> ReportPage:
    results = []
    for key in options.maps:
        result = falsecolor.render(image, key, calibration, settings[key], path=path)
        results.append(result)
    light = eye.light_at_eye(image, calibration, eye_settings) if eye_settings is not None else None
    return ReportPage(Path(path), imio.to_rgb(hdr.quick_preview(image, 1200)), results, calibration, list(areas), light,
                      title or Path(path).name)


def eye_lines(light: eye.EyeResult) -> List[str]:
    """Light at the eye in words, for the report and the window."""
    number = falsecolor.format_number
    lines = [f"Illuminance: {number(light.illuminance)} lx", f"Melanopic EDI: {number(light.edi)} lx",
             f"Equivalent melanopic lux: {number(light.eml)}", f"Melanopic DER: {light.der:.2f}"]
    if light.coverage < 0.995:
        lines.append(f"{100.0 * light.coverage:.0f} % of the view is in the image")
    return lines


INK, QUIET, RULE = "#1F2328", "#5F6670", "#D8DCE1"
MARGIN = 0.6                # inches
ROW = 0.185                 # height of a table row in inches
ROWS_ON_FIRST_PAGE = 24     # a longer table (many areas) gets a page of its own
BAR = 0.6                   # height of a color bar in inches


class _Sheet:
    """One page of paper, measured in inches from its upper left corner."""

    def __init__(self, paper: str) -> None:
        from matplotlib.figure import Figure

        self.width, self.height = PAPERS.get(paper, PAPERS["Letter"])
        self.figure = Figure(figsize=(self.width, self.height), facecolor="#FFFFFF")

    def text(self, left, top, text, size, color=INK, bold=False, align="left") -> None:
        self.figure.text(left / self.width, 1.0 - top / self.height, text, fontsize=size, color=color, va="baseline",
                         ha=align, fontweight="bold" if bold else "normal")

    def rule(self, top) -> None:
        from matplotlib.lines import Line2D

        height = 1.0 - top / self.height
        self.figure.add_artist(Line2D([MARGIN / self.width, 1.0 - MARGIN / self.width], [height, height], color=RULE,
                                      linewidth=0.5))

    def picture(self, rgb, left, top, width, height):
        """Place an image with 300 dots per inch at most; returns its axes."""
        limit = max(1, int(300 * width))
        if rgb.shape[1] > limit:
            rgb = cv2.resize(rgb, (limit, max(1, int(round(300 * height)))), interpolation=cv2.INTER_AREA)
        axes = self.figure.add_axes([left / self.width, 1.0 - (top + height) / self.height, width / self.width,
                                     height / self.height])
        axes.imshow(rgb, interpolation="nearest", aspect="auto")
        axes.axis("off")
        return axes


def _table_rows(page: ReportPage) -> list:
    rows = []
    for result in page.results:
        rows.append([result.settings.title or result.legacy_name, falsecolor.WHOLE_IMAGE] + _numbers(result.stats))
        for index, area in enumerate(page.areas, start=1):
            rows.append(["", f"Area {index}"] + _numbers(shapes.area_stats(result.values, area)))
    return rows


def _draw_table(sheet: _Sheet, rows: list, top: float) -> None:
    heads = ["Map", "Area", "Min", "25th", "Median", "75th", "Max", "Mean", "SD"]
    first, second = 2.05, 0.8
    step = (sheet.width - 2 * MARGIN - first - second) / 7.0
    places = [MARGIN, MARGIN + first] + [MARGIN + first + second + step * (i + 1) for i in range(7)]
    for number, cells in enumerate([heads] + rows):
        baseline = top + 0.13 + number * ROW
        if number and cells[0]:
            sheet.rule(baseline - 0.135)
        for index, (place, text) in enumerate(zip(places, cells)):
            sheet.text(place, baseline, text, 7.5, INK if number else QUIET, align="left" if index < 2 else "right")


def _blocks(page: ReportPage) -> list:
    """The notes under the pictures: (title, lines)."""
    blocks = []
    if page.light is not None:
        reached = "is reached" if page.light.edi >= eye.DAYTIME_EDI else "is not reached"
        blocks.append(("Light at the eye", eye_lines(page.light)
                       + [f"The daytime advice of {eye.DAYTIME_EDI:.0f} lx melanopic", f"EDI (CIE) {reached}."]))
    calibration = page.calibration
    if calibration.is_identity():
        text = ["None. The values are relative,", "not cd/m\u00b2."]
    else:
        text = [f"R {calibration.r:g}, G {calibration.g:g}, B {calibration.b:g}",
                f"X {calibration.x:g}, Y {calibration.y:g}, Z {calibration.z:g}",
                f"Illuminance {calibration.illuminance:g}, luminance {calibration.luminance:g}"]
    blocks.append(("Calibration", text))
    if page.areas:
        lines = [f"{index}: {area.text()}" for index, area in enumerate(page.areas, start=1)]
        blocks.append(("Areas", lines if len(lines) <= 8 else lines[:7] + [f"and {len(lines) - 7} more"]))
    return blocks


def _figures(page: ReportPage, options: ReportOptions) -> list:
    """The page of one image, and a second one when the table is too long for it."""
    sheet = _Sheet(options.paper)
    sheet.text(MARGIN, 0.72, page.title, 15, bold=True)
    sheet.text(MARGIN, 0.92, str(page.path), 7, QUIET)
    top = 1.1
    if options.note.strip():
        sheet.text(MARGIN, 1.14, options.note.strip()[:110], 9)
        top = 1.32

    rows = _table_rows(page)
    here = len(rows) <= ROWS_ON_FIRST_PAGE
    blocks = _blocks(page)
    notes = 0.18 + 0.155 * max(len(lines) for _title, lines in blocks) + 0.2
    table_top = sheet.height - 0.7 - (ROW * (len(rows) + 1) if here else 0.0)
    notes_top = table_top - notes - 0.1

    # the pictures: as many columns as make them largest
    rgb_height, rgb_width = page.picture.shape[:2]
    aspect = rgb_width / float(rgb_height)
    count, gap, head = len(page.results) + 1, 0.2, 0.2
    room_w, room_h = sheet.width - 2 * MARGIN, notes_top - 0.15 - top

    def fitted(columns):
        lines = int(math.ceil(count / columns))
        width = (room_w - (columns - 1) * gap) / columns
        height = (room_h - (lines - 1) * 0.12) / lines - head - BAR
        return min(width, height * aspect)

    columns = max(range(1, min(count, 4) + 1), key=fitted)
    width = max(0.8, fitted(columns))
    height = width / aspect
    across = (room_w - width) / (columns - 1) if columns > 1 else 0.0
    across = min(across, width + 0.6)
    down = head + height + BAR + 0.12
    for index in range(count):
        left, place = MARGIN + (index % columns) * across, top + (index // columns) * down
        if index == 0:
            sheet.text(left, place + 0.13, "HDR image, for viewing", 8, QUIET)
            axes = sheet.picture(page.picture, left, place + head, width, height)
        else:
            result = page.results[index - 1]
            axes = sheet.picture(result.rgb_on("#FFFFFF"), left, place + head, width, height)
            look = result.settings.copy()
            look.orientation, look.background, look.text_color = "horizontal", "#FFFFFF", INK
            flat = falsecolor.with_settings(result, look)
            scale = min(1.0, BAR / (falsecolor.colorbar_thickness(flat) / 100.0), width / 2.6)
            bar = falsecolor.colorbar_image(flat, (int(width * 300), int(BAR * 300)), dpi=300.0 * scale)
            sheet.picture(bar[:, :, :3], left, place + head + height, width, BAR)
        _draw_areas(axes, page.areas, page.results[0].values.shape[1] if page.results else rgb_width)

    step = room_w / 3.0
    for index, (title, text) in enumerate(blocks):
        left = MARGIN + index * step
        sheet.text(left, notes_top + 0.12, title, 9, bold=True)
        for number, line in enumerate(text, start=1):
            sheet.text(left, notes_top + 0.14 + number * 0.155, line, 8)

    sheets = [sheet]
    if here:
        _draw_table(sheet, rows, table_top)
    else:
        fits = int((sheet.height - 1.2 - 0.7) / ROW) - 1
        for start in range(0, len(rows), fits):
            more = _Sheet(options.paper)
            more.text(MARGIN, 0.72, page.title, 15, bold=True)
            _draw_table(more, rows[start:start + fits], 1.05)
            sheets.append(more)
    return sheets


def _numbers(stats: photobiology.Stats) -> List[str]:
    return [falsecolor.format_number(value) for value in
            (stats.minimum, stats.p25, stats.median, stats.p75, stats.maximum, stats.mean, stats.std)]


def _draw_areas(axes, areas, full_width: int) -> None:
    """Outline and number the areas; ``full_width`` is the width they were drawn at."""
    if not areas:
        return
    shown_height, shown_width = axes.images[0].get_array().shape[:2]
    scale = shown_width / float(max(1, full_width))
    for index, area in enumerate(areas, start=1):
        outline = area.scaled(scale, scale)
        points = outline_points(outline)
        axes.plot([p[0] for p in points], [p[1] for p in points], color="#FFFFFF", linewidth=1.6)
        axes.plot([p[0] for p in points], [p[1] for p in points], color="#1F2328", linewidth=0.7)
        cx, cy = outline.center()
        axes.text(cx, cy, str(index), fontsize=7, fontweight="bold", color="#1F2328", ha="center", va="center",
                  bbox=dict(boxstyle="circle,pad=0.2", facecolor="#FFFFFF", edgecolor="none"))
    axes.set_xlim(-0.5, shown_width - 0.5)
    axes.set_ylim(shown_height - 0.5, -0.5)


def outline_points(shape: shapes.Shape) -> list:
    if shape.kind == "polygon":
        return list(shape.data) + [shape.data[0]]
    x0, y0, x1, y1 = shape.bounds()
    if shape.kind == "rectangle":
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    cx, cy = shape.center()
    return [(cx + 0.5 * (x1 - x0) * math.cos(a), cy + 0.5 * (y1 - y0) * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 73)]


@falsecolor.one_at_a_time
def save_report(pages: Sequence[ReportPage], options: ReportOptions, look: PlotSettings, path) -> Path:
    """Write one PDF with one page per image."""
    import matplotlib
    from matplotlib.backends.backend_pdf import PdfPages

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context({"font.family": falsecolor.chart_fonts(look), "pdf.fonttype": 42}), \
            open(path, "wb") as handle, PdfPages(handle) as pdf:
        sheets = [sheet for page in pages for sheet in _figures(page, options)]
        made = f"{APP_TITLE} {__version__}, {time.strftime('%d %B %Y, %H:%M')}"
        for number, sheet in enumerate(sheets, start=1):
            sheet.text(MARGIN, sheet.height - 0.35, made, 7, QUIET)
            if len(sheets) > 1:
                sheet.text(sheet.width - MARGIN, sheet.height - 0.35, f"{number} of {len(sheets)}", 7, QUIET, align="right")
            pdf.savefig(sheet.figure, dpi=300)
    return path
