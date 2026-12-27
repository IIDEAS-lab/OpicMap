"""Histogram and brightness statistics of an ordinary (LDR) photograph."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from . import falsecolor, photobiology
from .photobiology import Stats
from .plotsettings import PlotSettings

# Red, green and blue that stay distinguishable with color-vision deficiency
# (checked with a palette validator: the usual pure red/green pair fails).
CHANNEL_COLORS = {"red": "#D55E00", "green": "#009E73", "blue": "#0072B2"}


def channel_histograms(image_rgb: np.ndarray) -> Tuple[Dict[str, np.ndarray], Stats]:
    """Percent of pixels per level (0-255) for R, G, B and the Y brightness,
    and the statistics of Y. ``image_rgb`` is ``uint8`` RGB, or RGBA in which
    the transparent (masked) pixels do not count."""
    if image_rgb.ndim == 3 and image_rgb.shape[2] == 4:
        image_rgb = image_rgb[image_rgb[..., 3] > 0]
    red, green, blue = image_rgb[..., 0], image_rgb[..., 1], image_rgb[..., 2]
    total = float(red.size) or 1.0
    histograms = {
        name: np.bincount(channel.reshape(-1), minlength=256)[:256] * (100.0 / total)
        for name, channel in (("red", red), ("green", green), ("blue", blue))
    }
    weights = photobiology.PHOTOPIC_WEIGHTS.astype(np.float32)
    brightness = red * weights[0] + green * weights[1] + blue * weights[2]
    counts, _ = np.histogram(brightness, bins=256, range=(0.0, 256.0))
    histograms["brightness"] = counts * (100.0 / total)
    return histograms, photobiology.compute_stats(brightness)


@falsecolor.one_at_a_time
def histogram_figure(histograms: Dict[str, np.ndarray], size_px=(520, 300), dpi: float = 100.0,
                     settings: Optional[PlotSettings] = None):
    """Matplotlib figure with the R, G, B and Y histograms of a photograph."""
    import matplotlib

    # size on screen in 100-dpi pixels: decides how much text fits
    wide = max(64.0, size_px[0] * 100.0 / dpi)
    high = max(48.0, size_px[1] * 100.0 / dpi)
    settings = settings or PlotSettings()
    scale = falsecolor.text_scale(wide)
    number_size = settings.label_size * scale
    title_size = min(settings.title_size, settings.label_size + 1.0) * scale
    line = number_size * 1.35 * 100.0 / 72.0
    titled = high >= 240 and wide >= 420
    columns = 4 if wide >= 32.0 * number_size else 2
    below_axis = line + 8.0 + (title_size * 1.9 if titled else 0.0)      # numbers and axis title
    bottom = min(0.55, (below_axis + (1 if columns == 4 else 2) * line + 8.0) / high)
    with matplotlib.rc_context(falsecolor.number_style(settings)):
        figure = falsecolor._new_figure(size_px, dpi, settings.background)
        axes = figure.add_subplot(1, 1, 1)
        levels = np.arange(256)
        for name, color in CHANNEL_COLORS.items():
            axes.fill_between(levels, histograms[name], step="mid", color=color, alpha=0.30, linewidth=0,
                              label=name.capitalize())
        axes.step(levels, histograms["brightness"], where="mid", color=settings.text_color, linewidth=1.0,
                  label="Brightness")
        axes.set_xlim(0, 255)
        axes.set_xticks([0, 64, 128, 192, 255])
        # Clipped pixels pile up at 0 and 255. Those two spikes may run off the
        # top (which shows the clipping); they must not flatten everything else.
        inner = max(float(np.max(histograms[name][1:255])) for name in histograms)
        overall = max(float(np.max(histograms[name])) for name in histograms)
        axes.set_ylim(0.0, 1.15 * (inner if inner > 0 else max(overall, 1e-9)))
        axes.set_yticks([])
        falsecolor._quiet_axes(axes, settings, scale)
        axes.grid(False)
        if settings.hist_y_title:
            axes.set_ylabel("Number of pixels", color=settings.text_color, fontsize=title_size, labelpad=4.0,
                            **falsecolor.title_style(settings))
        if titled:
            axes.set_xlabel("Pixel level", color=settings.text_color, fontsize=title_size, labelpad=2.0,
                            **falsecolor.title_style(settings))
        axes.legend(loc="upper center", bbox_to_anchor=(0.5, -below_axis / (high * (0.96 - bottom))), ncol=columns,
                    frameon=False, fontsize=number_size, labelcolor=settings.text_color,
                    handlelength=1.0, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.0)
        beside = (title_size * 1.35 * 100.0 / 72.0 + 8.0) / wide if settings.hist_y_title else 0.0
        figure.subplots_adjust(left=0.05 + beside, right=0.95, top=0.96, bottom=bottom)
        figure.canvas.draw()
    return figure
