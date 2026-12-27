"""False-color rendering, color bar, histogram and their export.

The map itself is produced with a color look-up table at the native
resolution of the HDR image. (The old application drew it with matplotlib's
``pcolormesh``, one small rectangle per pixel, which was the slowest step of
the whole program.) Matplotlib is only used for the color bar and the
histogram, through its off-screen Agg canvas, so no interface toolkit is
involved and nothing here depends on global matplotlib state. Drawing is
safe from a background thread (see ``one_at_a_time``).
"""
from __future__ import annotations

import csv
import functools
import logging
import math
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import imio, masking, photobiology, shapes
from .photobiology import Calibration, Stats
from .plotsettings import FONTS, PlotSettings

log = logging.getLogger(__name__)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# Ink colors of the charts (the same neutrals as the interface)
INK = "#1F2328"


def chart_fonts(settings: PlotSettings) -> List[str]:
    """The chosen font first, then fonts to fall back on when a computer does not have it."""
    return [settings.title_font] + [name for name in ("Segoe UI", "Arial", "DejaVu Sans") if name != settings.title_font]


def blend(color: str, other: str, share: float) -> str:
    """``share`` of ``color`` mixed into ``other``; used for guide lines that suit any background."""
    a, b = _hex_to_rgb(color), _hex_to_rgb(other)
    return "#" + "".join(f"{int(round(share * x + (1.0 - share) * y)):02X}" for x, y in zip(a, b))


def format_number(value: float) -> str:
    """Compact, readable number: 5,401 / 284.5 / 1.08 / 10 / 0.0123."""
    if value is None or value != value:
        return "\u2013"
    magnitude = abs(value)
    if magnitude >= 1000:
        return f"{value:,.0f}"
    if magnitude >= 1 and float(value).is_integer():
        return f"{value:.0f}"
    if magnitude >= 100:
        return f"{value:.1f}"
    if magnitude >= 1:
        return f"{value:.2f}"
    return f"{value:.3g}"


# --------------------------------------------------------------------------
# color maps
# --------------------------------------------------------------------------
def available_palettes() -> List[str]:
    """Names of all matplotlib color maps (without the reversed '_r' twins)."""
    import matplotlib

    try:
        names = list(matplotlib.colormaps)
    except AttributeError:  # matplotlib older than 3.5
        from matplotlib import cm

        names = list(cm.cmap_d)
    return sorted((n for n in names if not n.endswith("_r")), key=str.lower)


def get_colormap(name: str, reverse: bool = False, levels: Optional[int] = None):
    """A matplotlib color map, optionally reduced to ``levels`` steps and reversed."""
    import matplotlib

    try:
        cmap = matplotlib.colormaps[name]
    except AttributeError:  # matplotlib older than 3.5
        from matplotlib import cm

        cmap = cm.get_cmap(name)
    except KeyError:
        log.warning("Unknown palette '%s'; using viridis instead", name)
        cmap = matplotlib.colormaps["viridis"]
    if levels:
        cmap = cmap.resampled(int(levels)) if hasattr(cmap, "resampled") else cmap._resample(int(levels))
    if reverse:
        cmap = cmap.reversed()
    return cmap


def _hex_to_rgb(color: str) -> Tuple[int, int, int]:
    text = str(color).lstrip("#")
    if len(text) == 6:
        try:
            return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)
        except ValueError:
            pass
    return 120, 120, 120


# --------------------------------------------------------------------------
# range and ticks
# --------------------------------------------------------------------------
def nice_ticks(vmin: float, vmax: float, scale: str = "linear", target: int = 6, ends: bool = False) -> List[float]:
    """Round tick values between ``vmin`` and ``vmax``.

    Linear scale: steps of 1, 2, 2.5 or 5 times a power of ten. Logarithmic
    scale: 1, or 1 and 3, or 1, 2 and 5 in every decade, whichever gives at
    least four ticks. A logarithmic range of less than a decade gets linear steps. With ``ends``
    the two limits themselves are included when no tick is close to them.
    """
    vmin, vmax = float(vmin), float(vmax)
    if not (math.isfinite(vmin) and math.isfinite(vmax) and vmax > vmin):
        return [vmin, vmax]
    target = max(2, int(target))
    ticks: List[float] = []
    if scale == "log" and vmin > 0 and math.log10(vmax / vmin) >= 0.9:
        first = int(math.floor(math.log10(vmin)))
        last = int(math.ceil(math.log10(vmax)))
        # the fewest values per decade that still give four ticks: 1 / 1-3 / 1-2-5 / 1-2-3-5-7
        for mantissas in ((1.0,), (1.0, 3.0), (1.0, 2.0, 5.0), (1.0, 2.0, 3.0, 5.0, 7.0)):
            found = []
            for exponent in range(first, last + 1):
                for mantissa in mantissas:
                    value = mantissa * 10.0 ** exponent
                    if vmin * (1 - 1e-9) <= value <= vmax * (1 + 1e-9):
                        found.append(float(f"{value:.12g}"))
            if len(found) >= len(ticks):
                ticks = found
            if len(ticks) >= 4:
                break
        if len(ticks) > target + 2:          # a very wide range: every second (third, ...) decade
            ticks = ticks[::int(math.ceil(len(ticks) / float(target)))]
    if len(ticks) < 3:
        span = vmax - vmin
        magnitude = 10.0 ** math.floor(math.log10(span / target))
        step = magnitude
        for factor in (1.0, 2.0, 2.5, 5.0, 10.0):
            step = factor * magnitude
            if span / step <= target:
                break
        count = int(math.floor((vmax - vmin) / step + 1e-9))
        start = math.ceil(vmin / step - 1e-9) * step
        ticks = [float(f"{start + index * step:.12g}") for index in range(count + 2)]
        ticks = [value for value in ticks if vmin - step * 1e-6 <= value <= vmax + step * 1e-6]
    if ends and ticks:
        def far(a: float, b: float) -> bool:
            if scale == "log" and a > 0 and b > 0:
                return abs(math.log10(a / b)) > 0.08
            return abs(a - b) > 0.35 * (ticks[1] - ticks[0] if len(ticks) > 1 else vmax - vmin)

        if far(ticks[0], vmin):
            ticks.insert(0, vmin)
        if far(ticks[-1], vmax):
            ticks.append(vmax)
    return ticks or [vmin, vmax]


def resolve_range(finite: np.ndarray, settings: PlotSettings) -> Tuple[float, float, Optional[List[float]]]:
    """(vmin, vmax, ticks) of the color scale. ``ticks`` is None for an automatic range.

    A range that cannot be used (for example a minimum of zero on a
    logarithmic scale) falls back to the automatic range instead of failing.
    """
    log_scale = settings.scale == "log"
    ticks: Optional[List[float]] = None
    vmin: Optional[float] = None
    vmax: Optional[float] = None
    if settings.range_mode == "ticks":
        candidates = sorted({float(t) for t in settings.ticks if (t > 0 or not log_scale)})
        if len(candidates) >= 2:
            ticks = candidates
            vmin, vmax = candidates[0], candidates[-1]
    elif settings.range_mode == "min-max":
        if settings.vmax > settings.vmin and (settings.vmin > 0 or not log_scale):
            vmin, vmax = float(settings.vmin), float(settings.vmax)
            ticks = nice_ticks(vmin, vmax, settings.scale, target=max(2, int(settings.tick_count)), ends=True)
    if vmin is None or vmax is None:
        data = finite[finite > 0] if log_scale else finite
        if data.size:
            vmin, vmax = (float(v) for v in np.percentile(data, [0.5, 99.5]))
        else:
            vmin, vmax = (1e-3, 1.0) if log_scale else (0.0, 1.0)
        if not vmax > vmin:
            vmax = vmin * 10.0 if log_scale else vmin + 1.0
    return float(vmin), float(vmax), ticks


def thinned_labels(ticks: Sequence[float], width_px: float, dpi: float, label_px: float = 62.0) -> set:
    """The ticks that get a label when the drawing is ``width_px`` wide.

    Every tick keeps its mark. When there are more ticks than labels fit, every
    second (third, ...) one is labelled, so the numbers never run into each other.
    """
    ticks = list(ticks)
    room = max(2, int((float(width_px) * 100.0 / max(1.0, float(dpi))) / label_px))
    if len(ticks) <= room:
        return set(ticks)
    step = int(math.ceil(len(ticks) / float(room)))
    return set(ticks[::step])


def format_value(value: float, settings: PlotSettings) -> str:
    if settings.tick_format == "decimal":
        return f"{value:.{int(settings.decimals)}f}"
    if settings.tick_format == "scientific":
        return f"{value:.{int(settings.decimals)}e}"
    return f"{value:g}"


def colorize(values: np.ndarray, vmin: float, vmax: float, scale: str, cmap, no_data_color: str = "#FFFFFF") -> np.ndarray:
    """Map a 2-D value array to RGB ``uint8`` with a look-up table. Pixels without data get ``no_data_color``."""
    steps = int(cmap.N)
    lut = np.empty((steps + 1, 3), dtype=np.uint8)
    lut[:steps] = (np.asarray(cmap(np.arange(steps)))[:, :3] * 255.0 + 0.5).astype(np.uint8)
    lut[steps] = _hex_to_rgb(no_data_color)
    with np.errstate(divide="ignore", invalid="ignore"):
        if scale == "log":
            position = np.log10(values, dtype=np.float32)
            position -= np.float32(math.log10(vmin))
            position *= np.float32(steps / (math.log10(vmax) - math.log10(vmin)))
        else:
            position = values.astype(np.float32, copy=True)
            position -= np.float32(vmin)
            position *= np.float32(steps / (vmax - vmin))
    bad = ~np.isfinite(position)
    np.clip(position, 0, steps - 1, out=position)
    position[bad] = steps
    return lut[position.astype(np.intp)]


# --------------------------------------------------------------------------
# result of one rendering
# --------------------------------------------------------------------------
@dataclass
class RenderResult:
    key: str                       # quantity key, e.g. "photopic"
    path: Optional[Path]           # HDR file the map was made from
    values: np.ndarray             # float32 (H x W), NaN = no data
    rgb: np.ndarray                # uint8 (H x W x 3), the false-color map; the background color where there is no data
    vmin: float
    vmax: float
    ticks: Optional[List[float]]
    stats: Stats
    hist_counts: np.ndarray        # percent of pixels per bin
    hist_edges: np.ndarray
    whiskers: Tuple[float, float]  # ends of the box plot's whiskers
    outside: Tuple[float, float]   # percent of pixels below and above the histogram range
    settings: PlotSettings
    calibration: Calibration = field(default_factory=Calibration)
    clipped: Tuple[float, float] = (0.0, 0.0)  # percent of pixels below and above the color range
    area: str = ""                 # "area 2" when statistics and histogram are those of a part of the image
    masked: bool = False           # the HDR image has masked parts

    @property
    def legacy_name(self) -> str:
        return photobiology.QUANTITIES[self.key].legacy_name

    def rgb_on(self, color: str) -> np.ndarray:
        """The map with ``color`` where there is no data, for pictures that cannot be transparent."""
        rgb = self.rgb.copy()
        rgb[~np.isfinite(self.values)] = _hex_to_rgb(color)
        return rgb

    def rgba(self) -> np.ndarray:
        """The map with transparent pixels where there is no data."""
        return np.dstack([self.rgb, np.where(np.isfinite(self.values), 255, 0).astype(np.uint8)])

    def file_name(self) -> str:
        """The usual name of the saved map. Only a .png can keep the masked parts transparent."""
        return f"{self.path.stem if self.path else 'image'}_{self.legacy_name}" + (".png" if self.masked else ".jpg")

    def range_note(self, threshold: float = 10.0) -> str:
        """A sentence when a large part of the image is outside the color range, else ""."""
        below, above = self.clipped
        parts = []
        if above >= threshold:
            parts.append(f"{above:.0f} % of the pixels are above")
        if below >= threshold:
            parts.append(f"{below:.0f} % are below" if parts else f"{below:.0f} % of the pixels are below")
        if not parts:
            return ""
        return (" and ".join(parts) + f" the color range ({format_number(self.vmin)} to "
                f"{format_number(self.vmax)}), so they all get the end color")

    def colormap(self):
        s = self.settings
        return get_colormap(s.palette, s.reversed, s.levels if s.discrete else None)

    def tick_values(self) -> List[float]:
        """The labelled values of the color scale: the chosen ones, or round values for an automatic range."""
        return list(self.ticks) if self.ticks else nice_ticks(self.vmin, self.vmax, self.settings.scale)


def _distribution(finite: np.ndarray, stats: Stats, vmin: float, vmax: float, settings: PlotSettings) -> tuple:
    """(percent of pixels per bar, edges of the bars, percent outside the histogram, percent outside the colors,
    ends of the whiskers) of the values in ``finite``."""
    # Histogram. By default it shares the axis of the color bar (same range,
    # logarithmic when the color scale is), so each bar can carry the color
    # its pixels have in the map.
    bins = int(settings.hist_bins)
    if settings.hist_range == "data" and finite.size:
        low, high = (float(v) for v in np.percentile(finite, [0.5, 99.5]))
        if not high > low:
            high = low + 1.0
        edges = np.linspace(low, high, bins + 1)
    elif settings.scale == "log":
        edges = np.geomspace(vmin, vmax, bins + 1)
    else:
        edges = np.linspace(vmin, vmax, bins + 1)
    counts, edges = np.histogram(finite, bins=edges)
    if finite.size:
        percent = counts * (100.0 / finite.size)
        outside = (float(np.count_nonzero(finite < edges[0]) * 100.0 / finite.size),
                   float(np.count_nonzero(finite > edges[-1]) * 100.0 / finite.size))
        clipped = (float(np.count_nonzero(finite < vmin) * 100.0 / finite.size),
                   float(np.count_nonzero(finite > vmax) * 100.0 / finite.size))
    else:
        percent, outside, clipped = counts.astype(np.float64), (0.0, 0.0), (0.0, 0.0)

    whiskers = (stats.minimum, stats.maximum)
    if finite.size and settings.box_whiskers == "5 to 95 %":
        whiskers = tuple(float(v) for v in np.percentile(finite, [5.0, 95.0]))
    elif finite.size and settings.box_whiskers != "minimum to maximum":
        spread = 1.5 * (stats.p75 - stats.p25)
        inside_low = finite[finite >= stats.p25 - spread]
        inside_high = finite[finite <= stats.p75 + spread]
        whiskers = (
            float(inside_low.min()) if inside_low.size else stats.minimum,
            float(inside_high.max()) if inside_high.size else stats.maximum,
        )
    return percent, edges, outside, clipped, whiskers


def render_values(values: np.ndarray, key: str, settings: PlotSettings, path=None,
                  calibration: Optional[Calibration] = None,
                  limits: Optional[Tuple[float, float]] = None) -> RenderResult:
    """Make the false-color map, statistics and histogram of a value array.

    ``limits`` sets the color range from outside, for example to show two
    images on one scale.
    """
    finite = photobiology.finite_values(values)
    stats = photobiology.compute_stats(finite, already_finite=True)
    vmin, vmax, ticks = resolve_range(finite, settings) if limits is None else (float(limits[0]), float(limits[1]), None)
    cmap = get_colormap(settings.palette, settings.reversed, settings.levels if settings.discrete else None)
    rgb = colorize(values, vmin, vmax, settings.scale, cmap, settings.background)

    counts, edges, outside, clipped, whiskers = _distribution(finite, stats, vmin, vmax, settings)
    return RenderResult(
        key=key, path=Path(path) if path else None, values=values, rgb=rgb, vmin=vmin, vmax=vmax, ticks=ticks,
        stats=stats, hist_counts=counts, hist_edges=edges, whiskers=whiskers, outside=outside,
        settings=settings.copy(), calibration=calibration or Calibration(), clipped=clipped,
    )


def of_area(result: RenderResult, shape: shapes.Shape, name: str) -> RenderResult:
    """The same map with the statistics, the histogram and the box plot of one measured area.

    Colors and axis stay those of the map, so that areas can be compared with
    each other and with the whole image.
    """
    inside = shape.mask(result.values.shape[:2]) > 0
    finite = photobiology.finite_values(result.values[inside])
    stats = photobiology.compute_stats(finite, already_finite=True)
    counts, edges, outside, clipped, whiskers = _distribution(finite, stats, result.vmin, result.vmax, result.settings)
    return replace(result, stats=stats, hist_counts=counts, hist_edges=edges, outside=outside, clipped=clipped,
                   whiskers=whiskers, area=name)


def render(hdr_bgr: np.ndarray, key: str, calibration: Calibration, settings: PlotSettings, path=None) -> RenderResult:
    """Compute a quantity of an HDR image and render its false-color map."""
    values = photobiology.compute_quantity(hdr_bgr, key, calibration)
    result = render_values(values, key, settings, path=path, calibration=calibration)
    result.masked = not bool(masking.hdr_valid_mask(hdr_bgr).all())
    return result


# --------------------------------------------------------------------------
# color bar and histogram (matplotlib, off-screen)
# --------------------------------------------------------------------------
_DRAW_LOCK = threading.RLock()


def one_at_a_time(function):
    """Let only one thread at a time build or draw a matplotlib figure.

    A running command draws in a background thread while the window redraws
    the chart on screen; matplotlib is not made for two threads at once.
    """

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with _DRAW_LOCK:
            return function(*args, **kwargs)

    return wrapper


def _is_one_of(value: float, values) -> bool:
    return any(math.isclose(value, other, rel_tol=1e-9, abs_tol=1e-12) for other in values)


def _new_figure(size_px: Tuple[int, int], dpi: float, facecolor: str):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    width = max(64, int(size_px[0]))
    height = max(48, int(size_px[1]))
    figure = Figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor=facecolor)
    FigureCanvasAgg(figure)
    return figure


@functools.lru_cache(maxsize=4096)
def _width_per_point(text: str, fonts: tuple, bold: bool, italic: bool) -> float:
    """Width of a text in points when it is written 1 point high, measured in the font itself."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import text_to_path

    look = FontProperties(family=list(fonts), weight="bold" if bold else "normal",
                          style="italic" if italic else "normal", size=100.0)
    with _DRAW_LOCK:
        width, _height, _descent = text_to_path.get_text_width_height_descent(text, look, ismath=False)
    return float(width) / 100.0


def _text_width(text: str, size: float, settings: PlotSettings, title: bool = False, bold: Optional[bool] = None) -> float:
    """Width in 100-dpi pixels of a number (or of a title) in the font of the plots, with a little room to spare."""
    text = str(text)
    if bold is None:
        bold = settings.title_bold if title else settings.label_bold
    italic = settings.title_italic if title else settings.label_italic
    try:
        width = _width_per_point(text, tuple(chart_fonts(settings)), bool(bold), bool(italic))
    except Exception:                     # a damaged font: a generous guess is enough
        log.exception("Could not measure a text in %s", settings.title_font)
        width = 0.62 * len(text)
    return 1.04 * width * float(size) * 100.0 / 72.0 + 1.0


def available_fonts() -> List[str]:
    """The fonts of the plot settings that this computer has, by name."""
    from matplotlib import font_manager

    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    return [name for name in FONTS if name in installed]


def _bar_labels(result: "RenderResult") -> List[str]:
    return [format_value(value, result.settings) for value in result.tick_values()]


def colorbar_thickness(result: "RenderResult") -> float:
    """How much room the color bar needs across its length, in 100-dpi pixels.

    That is the height of a horizontal bar, or the width of a vertical one,
    with its title, ticks and labels. Whoever shows the bar gives it this room
    first; when there is less, the drawing is made at a smaller scale.
    """
    s = result.settings
    point = 100.0 / 72.0
    title = (s.title_size * 1.35 + s.title_pad) * point if s.title else 0.0
    ticks = (max(s.major_length if s.major_ticks else 0.0, s.minor_length if s.minor_ticks else 0.0) + s.tick_pad) * point
    longest = max((_text_width(text, s.label_size, s) for text in _bar_labels(result)), default=0.0)
    line = s.label_size * 1.35 * point
    turn = math.radians(abs(s.label_rotation))
    across_h = longest * math.sin(turn) + line * abs(math.cos(turn))
    if s.orientation != "vertical":
        return 10.0 + title + 20.0 + ticks + (across_h if s.labels else 0.0) + 8.0
    across_v = longest * abs(math.cos(turn)) + line * math.sin(turn)
    return 12.0 + 22.0 + ticks + (across_v if s.labels else 0.0) + (line_height(s) if s.title else 0.0) + 10.0


def line_height(settings: PlotSettings) -> float:
    """Room for the title of a vertical bar, which is written along the bar."""
    return (settings.title_size * 1.35 + settings.title_pad) * 100.0 / 72.0


@one_at_a_time
def colorbar_figure(result: RenderResult, size_px: Tuple[int, int] = (900, 150), dpi: float = 100.0):
    """Matplotlib figure with the color bar of ``result``.

    Title, bar, ticks and labels are placed in fixed distances from each
    other, so nothing is cut off as long as the picture is at least
    :func:`colorbar_thickness` thick (at 100 dpi).
    """
    import matplotlib
    from matplotlib import cm as mpl_cm
    from matplotlib import colors as mpl_colors
    from matplotlib import ticker as mpl_ticker

    s = result.settings
    horizontal = s.orientation != "vertical"
    # without discrete steps there would be a line for each of 256 colors: the bar would be all lines
    edges_shown = bool(s.draw_edges and s.discrete and s.levels <= 64)
    width = max(64.0, size_px[0] * 100.0 / dpi)       # size in 100-dpi pixels
    height = max(48.0, size_px[1] * 100.0 / dpi)
    spare = max(0.0, (height if horizontal else width) - colorbar_thickness(result))
    ends = 0.5 * max((_text_width(text, s.label_size, s) for text in _bar_labels(result)), default=0.0)
    if horizontal:
        side = min(0.2 * width, max(14.0, ends + 4.0))
        thick = 20.0 + min(20.0, 0.4 * spare)
        above = 10.0 + 0.3 * spare + (line_height(s) if s.title else 0.0)
        box = [side / width, max(0.02, 1.0 - (above + thick) / height), 1.0 - 2.0 * side / width, thick / height]
    else:
        end = min(0.2 * height, max(12.0, s.label_size * 1.2))
        thick = 22.0 + min(20.0, 0.4 * spare)
        before = 12.0 + 0.3 * spare
        box = [before / width, end / height, min(thick / width, 0.6), 1.0 - 2.0 * end / height]
    font = {
        "font.weight": "bold" if s.label_bold else "normal",
        "font.style": "italic" if s.label_italic else "normal",
        "font.family": chart_fonts(s),
    }
    with matplotlib.rc_context(font):
        figure = _new_figure(size_px, dpi, s.background)
        axes = figure.add_axes(box)
        norm = (mpl_colors.LogNorm if s.scale == "log" else mpl_colors.Normalize)(vmin=result.vmin, vmax=result.vmax)
        mappable = mpl_cm.ScalarMappable(norm=norm, cmap=result.colormap())
        options = dict(
            cax=axes, orientation="horizontal" if horizontal else "vertical", extend=s.extend,
            extendrect=(s.extend_shape == "rectangle"), drawedges=edges_shown,
        )
        ticks = result.tick_values()
        long_side = (width * box[2]) if horizontal else (height * box[3])
        room = 2.0 * ends + 10.0 if horizontal else 2.2 * s.label_size
        labelled = thinned_labels(ticks, long_side, 100.0, label_px=max(8.0, room))
        options["ticks"] = ticks
        options["format"] = mpl_ticker.FuncFormatter(
            lambda value, _pos: format_value(value, s) if _is_one_of(value, labelled) else "")
        bar = figure.colorbar(mappable, **options)

        if s.minor_ticks:
            bar.minorticks_on()
        else:
            bar.minorticks_off()
        long_axis = axes.xaxis if horizontal else axes.yaxis
        long_axis.set_minor_formatter(mpl_ticker.NullFormatter())
        axes.tick_params(
            which="major", length=s.major_length if s.major_ticks else 0.0, width=s.major_width,
            direction=s.tick_direction, color=s.tick_color, labelsize=s.label_size, labelcolor=s.text_color,
            pad=s.tick_pad, labelrotation=s.label_rotation,
        )
        axes.tick_params(
            which="minor", length=s.minor_length if s.minor_ticks else 0.0, width=s.minor_width,
            direction=s.tick_direction, color=s.tick_color,
        )
        if not s.labels:
            axes.tick_params(which="both", labelbottom=False, labelleft=False, labelright=False, labeltop=False)
        if s.title:
            look = dict(fontfamily=chart_fonts(s), color=s.text_color, fontweight="bold" if s.title_bold else "normal",
                        fontstyle="italic" if s.title_italic else "normal")
            # a title that is longer than the bar is written smaller instead of being cut off
            wanted = _text_width(s.title, s.title_size, s, title=True)
            limit = 0.96 * (width if horizontal else height)
            size = s.title_size * min(1.0, limit / max(1.0, wanted))
            if horizontal:
                axes.set_title(s.title, fontsize=size, pad=s.title_pad, **look)
            else:
                figure.text(1.0 - 5.0 / width, 0.5, s.title, fontsize=size, rotation=90, ha="right", va="center", **look)
        bar.outline.set_edgecolor(s.edge_color)
        bar.outline.set_linewidth(s.border_width if s.border else 0.0)
        if edges_shown:
            bar.dividers.set_color(s.edge_color)
            bar.dividers.set_linewidth(max(0.5, s.border_width * 0.75))
        figure.canvas.draw()
    return figure


def _quiet_axes(axes, settings: PlotSettings, scale: float = 1.0) -> None:
    """Minimal chart frame: a thin baseline, quiet guide lines, and the text of the settings."""
    color = settings.text_color
    line = blend(color, settings.background, 0.55)
    axes.set_facecolor(settings.background)
    for side in ("right", "top", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(line)
    axes.spines["bottom"].set_linewidth(0.8)
    axes.tick_params(axis="both", which="both", color=line, labelcolor=color, labelsize=settings.label_size * scale,
                     length=3, width=0.6)
    axes.tick_params(axis="y", which="both", length=0)
    if settings.hist_grid:
        axes.grid(axis="y", color=blend(color, settings.background, 0.12), linewidth=0.8)
    axes.set_axisbelow(True)


def text_scale(width_px: float) -> float:
    """Text gets a little smaller in a narrow chart (100-dpi pixels), so that it leaves room for the data."""
    return min(1.0, max(0.78, float(width_px) / 380.0))


def number_style(settings: PlotSettings) -> dict:
    return {"font.weight": "bold" if settings.label_bold else "normal",
            "font.style": "italic" if settings.label_italic else "normal",
            "font.family": chart_fonts(settings)}


def title_style(settings: PlotSettings) -> dict:
    return {"fontweight": "bold" if settings.title_bold else "normal",
            "fontstyle": "italic" if settings.title_italic else "normal"}


@one_at_a_time
def histogram_figure(result: RenderResult, size_px: Tuple[int, int] = (640, 360), dpi: float = 100.0):
    """Distribution of the map's values: a histogram with a box plot above it.

    Either part can be switched off in the settings. The box holds the middle
    half of the pixels, the line in it is the median, the diamond the mean.
    Font, text sizes and colors are the ones of the color bar.
    """
    import matplotlib
    from matplotlib import colors as mpl_colors
    from matplotlib import ticker as mpl_ticker
    from matplotlib.patches import Rectangle

    s = result.settings
    stats = result.stats
    edges = np.asarray(result.hist_edges, dtype=np.float64)
    counts = np.asarray(result.hist_counts, dtype=np.float64)
    in_pixels = s.hist_y == "number of pixels"
    if in_pixels:
        counts = counts * stats.count / 100.0
    shared = s.hist_range != "data"
    log_axis = shared and s.scale == "log"
    show_bars, show_box = bool(s.show_histogram), bool(s.show_boxplot)
    # size on screen in 100-dpi pixels: decides how much text fits
    screen_w = max(64.0, size_px[0] * 100.0 / dpi)
    screen_h = max(48.0, size_px[1] * 100.0 / dpi)
    small = screen_w < 480
    scale = text_scale(screen_w)
    number_size = s.label_size * scale
    title_size = min(s.title_size, s.label_size + 1.0) * scale      # the axis titles
    line = number_size * 1.35 * 100.0 / 72.0
    title_line = title_size * 1.35 * 100.0 / 72.0
    bottom = min(0.5, (line + title_line + 14.0) / screen_h)
    text = dict(color=s.text_color, fontsize=number_size)
    titles = dict(color=s.text_color, **title_style(s))
    with matplotlib.rc_context(number_style(s)):
        figure = _new_figure(size_px, dpi, s.background)
        if not (show_bars or show_box):
            figure.text(0.5, 0.5, "Histogram and box plot are switched off", ha="center", va="center", **text)
            figure.canvas.draw()
            return figure
        room = max(1.0, screen_h * (0.97 - bottom))
        box_room = s.box_size + 10.0 + (line + 4.0 if s.show_median_label else 0.0)
        share = min(0.45, box_room / room) if (show_bars and show_box) else 0.0 if show_bars else 1.0
        bars_h = max(20.0, room * (1.0 - share))       # height of the histogram itself
        if show_bars and show_box:
            grid = figure.add_gridspec(2, 1, height_ratios=[share, 1.0 - share], hspace=0.0)
            axes = figure.add_subplot(grid[1, 0])
            strip = figure.add_subplot(grid[0, 0], sharex=axes)
        else:
            axes = figure.add_subplot(1, 1, 1)
            strip = axes if show_box else None

        longest = 0.0                                    # width of the numbers beside the vertical axis
        if show_bars:
            if s.hist_fill == "single color":
                bar_colors = s.hist_color
            else:
                norm = (mpl_colors.LogNorm if s.scale == "log" else mpl_colors.Normalize)(
                    vmin=result.vmin, vmax=result.vmax)
                centers = np.sqrt(edges[:-1] * edges[1:]) if log_axis else (edges[:-1] + edges[1:]) / 2.0
                bar_colors = result.colormap()(norm(np.clip(centers, result.vmin, result.vmax)))
            axes.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color=bar_colors, linewidth=0)
            if s.hist_outline:   # keeps the shape readable where the palette is very light
                axes.step(edges, np.append(counts, counts[-1] if counts.size else 0.0), where="post",
                          color=s.text_color, linewidth=0.7)
            filled = counts[counts > 0]
            # notes about pixels outside the range stand above the bars, not on them
            free = min(0.4, (line + 10.0) / bars_h) if max(result.outside) >= 1.0 else 0.03
            if s.hist_y_log and filled.size:
                lowest, highest = float(filled.min()) * 0.8, float(filled.max())
                axes.set_yscale("log")
                axes.set_ylim(lowest, lowest * (highest / lowest) ** (1.0 / (1.0 - free)))
                axes.yaxis.set_minor_formatter(mpl_ticker.NullFormatter())
                longest = _text_width("10^5", number_size, s)
            else:
                axes.set_ylim(0.0, float(filled.max()) / (1.0 - free) if filled.size else 1.0)
                axes.yaxis.set_major_locator(mpl_ticker.MaxNLocator(nbins=max(2, int(bars_h / 34.0)), steps=[1, 2, 5, 10]))
                axes.yaxis.set_major_formatter(mpl_ticker.FuncFormatter(lambda value, _pos: f"{value:,.6g}"))
                top = float(axes.get_ylim()[1])
                shown = [value for value in axes.yaxis.get_major_locator().tick_values(0.0, top) if 0 <= value <= top]
                longest = max((_text_width(f"{value:,.6g}", number_size, s) for value in shown), default=0.0)
        else:
            axes.set_yticks([])
        if log_axis:
            axes.set_xscale("log")
        axes.set_xlim(float(edges[0]), float(edges[-1]))
        formatter = mpl_ticker.FuncFormatter(lambda value, _pos: format_value(value, s))
        if shared:
            ticks = result.tick_values()
            widest = max((_text_width(value, number_size, s) for value in _bar_labels(result)), default=30.0)
            labelled = thinned_labels(ticks, screen_w * 0.8, 100.0, label_px=max(24.0, widest + 12.0))
            axes.set_xticks(ticks)
            axes.xaxis.set_minor_locator(mpl_ticker.NullLocator())
            formatter = mpl_ticker.FuncFormatter(
                lambda value, _pos: format_value(value, s) if _is_one_of(value, labelled) else "")
        axes.xaxis.set_major_formatter(formatter)
        axes.xaxis.set_minor_formatter(mpl_ticker.NullFormatter())
        _quiet_axes(axes, s, scale)
        name = (s.title or result.legacy_name) + (f", {result.area}" if result.area else "")
        fits = 0.9 * screen_w / max(1.0, _text_width(name, title_size, s, title=True))
        axes.set_xlabel(name, fontsize=title_size * min(1.0, fits), labelpad=2.0, **titles)
        if show_bars:
            below, above = result.outside
            note_box = dict(facecolor=s.background, edgecolor="none", alpha=0.85, pad=2.0)
            top = 1.0 - 5.0 / bars_h
            # an automatic range leaves 0.5 % at each end by design; only say what is worth knowing
            if below >= 1.0:
                axes.text(0.012, top, f"{below:.0f} % below" if small else f"{below:.1f} % of pixels are below this range",
                          transform=axes.transAxes, ha="left", va="top", bbox=note_box, **text)
            if above >= 1.0:
                axes.text(0.988, top, f"{above:.0f} % above" if small else f"{above:.1f} % of pixels are above this range",
                          transform=axes.transAxes, ha="right", va="top", bbox=note_box, **text)

        right_px = 2.2 * number_size
        if shared and labelled:                          # half of the last number hangs over the end of the axis
            last = max(labelled)
            position = (math.log(last / edges[0]) / math.log(edges[-1] / edges[0]) if log_axis
                        else (last - edges[0]) / (edges[-1] - edges[0]))
            half = 0.5 * _text_width(format_value(last, s), number_size, s)
            right_px = max(right_px, half + 3.0 - (1.0 - position) * 0.8 * screen_w)
        left_px = 14.0
        if show_bars:
            left_px = longest + 9.0
            if s.hist_y_title:
                unit = "Number of pixels" if in_pixels else "% of pixels"
                fits = 0.98 * (bars_h + 0.6 * bottom * screen_h) / max(1.0, _text_width(unit, title_size, s, title=True))
                size = title_size * min(1.0, fits)
                figure.text((3.0 + 0.5 * title_line) / screen_w, bottom + 0.5 * bars_h / screen_h, unit, rotation=90,
                            ha="center", va="center", fontsize=size, **titles)
                left_px += title_line + 3.0
        if strip is not None and strip is not axes:
            strip.axis("off")
        if not stats.count:
            axes.text(0.5, 0.5, "No pixels with data", transform=axes.transAxes, ha="center", va="center", **text)
        if show_box and stats.count:
            strip_h = max(8.0, room * share)              # height of the box plot's own area
            strip.set_ylim(0.0, strip_h)
            half = min(s.box_size, 0.6 * strip_h) / 2.0
            middle = half + 5.0 if strip is not axes else strip_h * 0.45
            low, high = result.whiskers
            pen = dict(color=s.box_line, linewidth=s.box_line_width, solid_capstyle="butt")
            strip.plot([low, stats.p25], [middle, middle], **pen)
            strip.plot([stats.p75, high], [middle, middle], **pen)
            for end in (low, high):
                strip.plot([end, end], [middle - 0.5 * half, middle + 0.5 * half], **pen)
            strip.add_patch(Rectangle((stats.p25, middle - half), stats.p75 - stats.p25, 2.0 * half,
                                      facecolor=s.box_fill, edgecolor=s.box_line, linewidth=s.box_line_width, zorder=3))
            strip.plot([stats.median] * 2, [middle - half, middle + half], color=s.median_color,
                       linewidth=max(1.6, 1.8 * s.box_line_width), solid_capstyle="butt", zorder=5)
            if s.show_mean:
                strip.plot([stats.mean], [middle], marker="D", markersize=min(6.0, half), markerfacecolor=s.background,
                           markeredgecolor=s.box_line, markeredgewidth=0.9, linestyle="none", zorder=4)
            if s.show_median_label:
                label = f"median {format_number(stats.median)}"
                y = middle + half + 3.0
                look = dict(va="bottom", **text)
                if log_axis:
                    where = math.log(max(stats.median, 1e-300) / edges[0]) / math.log(edges[-1] / edges[0])
                else:
                    where = (stats.median - edges[0]) / (edges[-1] - edges[0])
                outside = " (above the range)" if where > 1.0 else " (below the range)" if where < 0.0 else ""
                margin = 0.5 * _text_width(label, number_size, s) / screen_w
                align = "left" if where < margin else "right" if where > 1.0 - margin else "center"
                place = {"left": 0.0, "right": 1.0}.get(align, where)
                strip.text(place, y / strip_h, label + outside, transform=strip.transAxes, ha=align, **look)
        figure.subplots_adjust(left=min(0.4, left_px / screen_w),
                               right=1.0 - min(0.2, max(0.02, right_px / screen_w)), top=0.97, bottom=bottom)
        figure.canvas.draw()
    return figure


@one_at_a_time
def figure_to_rgba(figure) -> np.ndarray:
    """Pixels of a drawn figure as ``uint8`` RGBA (H x W x 4)."""
    figure.canvas.draw()
    return np.asarray(figure.canvas.buffer_rgba()).copy()


def with_settings(result: RenderResult, settings: PlotSettings) -> RenderResult:
    """The same result drawn with another look. The map's own colors do not change."""
    return replace(result, settings=settings)


@one_at_a_time
def text_image(text: str, size_px: Tuple[int, int], settings: PlotSettings, dpi: float = 100.0) -> np.ndarray:
    """One line of text in the title font of the plots (RGB)."""
    import matplotlib

    with matplotlib.rc_context({"font.family": chart_fonts(settings)}):
        figure = _new_figure(size_px, dpi, settings.background)
        width = size_px[0] * 100.0 / dpi
        size = settings.title_size * min(1.0, 0.94 * width / max(1.0, _text_width(text, settings.title_size, settings, title=True, bold=True)))
        figure.text(0.02, 0.5, text, ha="left", va="center", color=settings.text_color, fontsize=size, fontweight="bold")
        return figure_to_rgba(figure)[:, :, :3]


def colorbar_image(result: RenderResult, size_px: Tuple[int, int] = (900, 150), dpi: float = 100.0) -> np.ndarray:
    return figure_to_rgba(colorbar_figure(result, size_px, dpi))


def histogram_image(result: RenderResult, size_px: Tuple[int, int] = (640, 420), dpi: float = 100.0) -> np.ndarray:
    return figure_to_rgba(histogram_figure(result, size_px, dpi))


# --------------------------------------------------------------------------
# export
# --------------------------------------------------------------------------
def map_with_colorbar(result: RenderResult) -> np.ndarray:
    """The map (RGBA) with its color bar attached (below it, or to the right when vertical)."""
    height, width = result.rgb.shape[:2]
    need = colorbar_thickness(result)
    vertical = result.settings.orientation == "vertical"
    dpi = max(50.0, (height / 6.0) if vertical else (width / 8.0))   # text grows with the picture
    thickness = max(48, int(math.ceil(need * dpi / 100.0)))
    size = (thickness, height) if vertical else (width, thickness)
    bar = colorbar_image(result, size, dpi=dpi)
    if (bar.shape[1], bar.shape[0]) != size:
        bar = cv2.resize(bar, size, interpolation=cv2.INTER_AREA)
    bar[:, :, 3] = 255
    return np.hstack([result.rgba(), bar]) if vertical else np.vstack([result.rgba(), bar])


def save_map(result: RenderResult, path, with_colorbar: Optional[bool] = None) -> Path:
    """Save the false-color map at the full resolution of the HDR image.

    Masked parts are transparent. A .jpg cannot store that; there they get the
    background color of the plots, which is white unless the user changed it.
    """
    if with_colorbar is None:
        with_colorbar = result.settings.colorbar_in_saved_map
    picture = map_with_colorbar(result) if with_colorbar else result.rgba()
    if Path(path).suffix.lower() in imio.JPEG_EXTENSIONS or bool((picture[:, :, 3] == 255).all()):
        return imio.write_ldr(path, cv2.cvtColor(picture, cv2.COLOR_RGBA2BGR))
    return imio.write_ldr(path, cv2.cvtColor(picture, cv2.COLOR_RGBA2BGRA))


@one_at_a_time
def save_figure(figure, path, dpi: float) -> Path:
    """Save a color bar or histogram figure (.png, .jpg, .svg, .pdf ...)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:  # a file object keeps non-English paths safe
        figure.savefig(handle, format=path.suffix.lstrip(".").lower() or "png", dpi=dpi,
                       facecolor=figure.get_facecolor())
    return path


WHOLE_IMAGE = "whole image"
STAT_COLUMNS = ["Folder", "Image", "Quantity", "Area"] + list(Stats.HEADERS) + ["Pixels", "Calibration"]


def _six_digits(value: float):
    """Six significant digits (plain rounding to decimals would turn small values into 0)."""
    return "" if value != value else float(f"{value:.6g}")


def stats_row(result: RenderResult, folder: str = "", area: str = WHOLE_IMAGE, stats: Optional[Stats] = None) -> list:
    """One line of the statistics table, for the whole image or for an area of it. The calibration is part of it, so a
    table can always be traced back to the coefficients it was made with."""
    name = result.path.name if result.path else ""
    calibration = "none" if result.calibration.is_identity() else result.calibration.summary()
    stats = result.stats if stats is None else stats
    return ([folder, name, result.legacy_name, area] + [_six_digits(v) for v in stats.as_row()]
            + [stats.count, calibration])


def save_statistics(path, rows: Sequence[Sequence]) -> Path:
    """Write statistics rows as .csv, or .xlsx when openpyxl is installed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".xlsx":
        try:
            import openpyxl
        except ImportError:
            path = path.with_suffix(".csv")
        else:
            book = openpyxl.Workbook()
            sheet = book.active
            sheet.append(STAT_COLUMNS)
            for row in rows:
                sheet.append(list(row))
            book.save(str(path))
            return path
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(STAT_COLUMNS)
        writer.writerows(rows)
    return path
