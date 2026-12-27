"""The icons of the ribbon, drawn in code.

Every icon is a short drawing on a 32 x 32 grid, made with Pillow at a high
resolution and reduced to the sizes Qt asks for. No picture files are needed,
and all icons share one set of colors and line widths.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

INK = "#3A434E"
TEAL = "#0F6B7A"
SOFT = "#CFE6EA"
WHITE = "#FFFFFF"
SUN = "#F2A93B"
RED = "#C8372D"
GREEN = "#2E8B57"
BLUE = "#2F6FC1"
SCALE = 16          # pixels per grid unit while drawing

INFERNO = ("#1B0C41", "#781C6D", "#CF4446", "#F98E09", "#FCFFA4")
AQUA = ("#0B2C66", "#1F7FB8", "#5CC0C0", "#C9E9B4", "#FFFFD9")
REDBLUE = ("#B2182B", "#F4A582", "#F7F7F7", "#92C5DE", "#2166AC")
WARMCOLD = ("#D7301F", "#FDAE61", "#FFFFBF", "#ABD9E9", "#4575B4")


# what a dark window shows instead of the ink, paper and gray of the light one
ON_DARK = {INK: "#D3DAE2", WHITE: "#2D343C", TEAL: "#45AEBF", SOFT: "#2F525A", "#8D96A0": "#8D96A0",
           "#EDF0F3": "#3C444E", "#DDE2E7": "#333A43", "#A97B1E": "#C79A3A"}


class _Swap:
    """Passes drawing on to Pillow with the colors of the theme."""

    def __init__(self, target, colors) -> None:
        self._target, self._colors = target, colors

    def __getattr__(self, name):
        method = getattr(self._target, name)

        def drawn(*args, **kwargs):
            for part in ("fill", "outline"):
                if part in kwargs:
                    kwargs[part] = self._colors.get(kwargs[part], kwargs[part])
            return method(*args, **kwargs)

        return drawn


class _Pen:
    def __init__(self, dark: bool = False) -> None:
        self.image = Image.new("RGBA", (32 * SCALE, 32 * SCALE), (128, 128, 128, 0))
        self.draw = _Swap(ImageDraw.Draw(self.image), ON_DARK if dark else {})

    def _p(self, points) -> list:
        return [(x * SCALE, y * SCALE) for x, y in points]

    def line(self, *points, color=INK, width=1.8):
        spots = self._p(points)
        self.draw.line(spots, fill=color, width=int(width * SCALE), joint="curve")
        r = width * SCALE / 2.0
        for x, y in (spots[0], spots[-1]):
            self.draw.ellipse((x - r, y - r, x + r, y + r), fill=color)

    def shape(self, *points, fill=None, color=INK, width=1.8):
        if fill:
            self.draw.polygon(self._p(points), fill=fill)
        if color:
            self.line(*points, points[0], color=color, width=width)

    def rect(self, x0, y0, x1, y1, fill=None, color=INK, width=1.8, radius=1.5):
        self.draw.rounded_rectangle([v * SCALE for v in (x0, y0, x1, y1)], radius=radius * SCALE, fill=fill,
                                    outline=color, width=int(width * SCALE) if color else 0)

    def oval(self, x0, y0, x1, y1, fill=None, color=INK, width=1.8):
        self.draw.ellipse([v * SCALE for v in (x0, y0, x1, y1)], fill=fill, outline=color,
                          width=int(width * SCALE) if color else 0)

    def dot(self, x, y, r=2.0, color=TEAL):
        self.oval(x - r, y - r, x + r, y + r, fill=color, color=None)

    def arc(self, x0, y0, x1, y1, start, end, color=INK, width=1.8):
        self.draw.arc([v * SCALE for v in (x0, y0, x1, y1)], start, end, fill=color, width=int(width * SCALE))

    def arrow(self, x0, y0, x1, y1, color=TEAL, width=2.2, head=4.0):
        self.line((x0, y0), (x1, y1), color=color, width=width)
        turn = math.atan2(y1 - y0, x1 - x0)
        self.line(*[(x1 - head * math.cos(turn + side), y1 - head * math.sin(turn + side)) if side else (x1, y1)
                    for side in (0.7, 0.0, -0.7)], color=color, width=width)

    def sun(self, x, y, r=3.2, color=SUN, rays=True):
        self.dot(x, y, r, color)
        if rays:
            for k in range(8):
                a = k * math.pi / 4
                self.line((x + (r + 1.6) * math.cos(a), y + (r + 1.6) * math.sin(a)),
                          (x + (r + 3.6) * math.cos(a), y + (r + 3.6) * math.sin(a)), color=color, width=1.5)

    def picture(self, x0, y0, x1, y1, fill=WHITE):
        self.rect(x0, y0, x1, y1, fill=fill)
        w, h = x1 - x0, y1 - y0
        self.dot(x0 + 0.28 * w, y0 + 0.32 * h, 0.09 * w + 0.3, SUN)
        self.draw.polygon(self._p([(x0 + 1.4, y1 - 1.6), (x0 + 0.40 * w, y0 + 0.50 * h), (x0 + 0.58 * w, y0 + 0.70 * h),
                                   (x0 + 0.72 * w, y0 + 0.55 * h), (x1 - 1.4, y1 - 1.6)]), fill=TEAL)

    def bar(self, x0, y0, x1, y1, colors, upright=False, outline=True):
        steps = len(colors)
        for k, color in enumerate(colors):
            if upright:
                box = (x0, y0 + (y1 - y0) * k / steps, x1, y0 + (y1 - y0) * (k + 1) / steps)
            else:
                box = (x0 + (x1 - x0) * k / steps, y0, x0 + (x1 - x0) * (k + 1) / steps, y1)
            self.draw.rectangle([v * SCALE for v in box], fill=color)
        if outline:
            self.rect(x0, y0, x1, y1, radius=0.6, width=1.5)

    def folder(self, fill="#F6D58A"):
        self.shape((4, 25), (4, 8), (12, 8), (14.5, 11), (27, 11), (27, 25), fill=fill, color="#A97B1E")

    def disk(self, x=17, y=17, size=12):
        self.rect(x, y, x + size, y + size, fill=TEAL, color=WHITE, width=1.0)
        self.draw.rectangle([v * SCALE for v in (x + 0.28 * size, y + 1.2, x + 0.72 * size, y + 0.38 * size)], fill=WHITE)
        self.draw.rectangle([v * SCALE for v in (x + 0.22 * size, y + 0.56 * size, x + 0.78 * size, y + size - 1.4)],
                            fill=WHITE)


def _map(p, colors):
    """A small false-color map: rings of the palette inside a frame."""
    p.rect(3.5, 5, 28.5, 27, fill=colors[0], radius=2.0)
    for k, color in enumerate(colors[1:], start=1):
        shrink = k * 2.35
        p.oval(4.5 + shrink * 1.15, 5.6 + shrink, 27.5 - shrink * 1.15, 26.4 - shrink, fill=color, color=None)
    p.rect(3.5, 5, 28.5, 27, radius=2.0)


def _mask(p, kind):
    dark = "#8D96A0"
    p.rect(3.5, 5.5, 28.5, 26.5, fill=dark, color=INK, radius=1.5)
    if kind == "rectangle":
        p.rect(8.5, 10, 23.5, 22, fill=WHITE, color=TEAL, width=2.0, radius=0.4)
    elif kind == "ellipse":
        p.oval(7, 10, 25, 22, fill=WHITE, color=TEAL, width=2.0)
    elif kind == "polygon":
        p.shape((9, 21.5), (12, 9.5), (22, 11.5), (24, 20), (16, 23), fill=WHITE, color=TEAL, width=2.0)
    else:
        p.oval(8, 8, 24, 24, fill=WHITE, color=TEAL, width=2.0)
        if kind == "circle2":
            p.line((8.8, 16), (23.2, 16), color=TEAL, width=1.2)
            spots = ((8.8, 16), (23.2, 16))
        else:
            spots = ((16, 8.8), (9.8, 20), (22.2, 20))
        for x, y in spots:
            p.dot(x, y, 2.3, SUN)


def _sliders(p):
    for y, x in ((8, 20), (16, 11), (24, 23)):
        p.line((4, y), (28, y), width=2.0)
        p.oval(x - 3, y - 3, x + 3, y + 3, fill=WHITE, color=TEAL, width=2.2)


def _bars(p, color=TEAL):
    for x, top in ((6, 18), (10.6, 11), (15.2, 6.5), (19.8, 13), (24.4, 20)):
        p.draw.rectangle([v * SCALE for v in (x - 1.8, top, x + 1.8, 26)], fill=color)
    p.line((3, 26.5), (29, 26.5))


def _screen(p):
    p.rect(3.5, 5, 28.5, 27, fill=WHITE)


DRAWINGS = {}


def _icon(name):
    def keep(function):
        DRAWINGS[name] = function
        return function
    return keep


@_icon("open_folder")
def _i(p):
    p.folder()
    p.shape((4, 25), (8.5, 14.5), (30, 14.5), (26, 25), fill="#FBE7B2", color="#A97B1E")


@_icon("open_photos")
def _i(p):
    p.rect(10, 4, 29, 18, fill="#DDE2E7")
    p.rect(6.5, 8, 25.5, 22, fill="#EDF0F3")
    p.picture(3, 12, 22, 27)


@_icon("open_hdr")
def _i(p):
    p.picture(3, 9, 24, 27)
    p.sun(24, 8, 3.0)


@_icon("results")
def _i(p):
    p.folder()
    p.arrow(11, 22.5, 20, 14)


@_icon("start_over")
def _i(p):
    p.line((25.5, 4), (16.5, 15.5), width=2.4)
    p.shape((12, 12.5), (20.5, 19), (15.5, 28), (3.5, 25.5), fill="#F6D58A", color="#A97B1E")
    p.line((9, 26), (12.5, 20), color="#A97B1E", width=1.2)
    p.line((13, 27), (16, 22), color="#A97B1E", width=1.2)
    p.dot(25, 23, 1.5)
    p.dot(28, 18.5, 1.1)
    p.dot(22, 27, 1.1)


@_icon("close")
def _i(p):
    p.shape((5, 4), (18, 4), (18, 28), (5, 28), fill=WHITE)
    p.arrow(13, 16, 28, 16, color=RED)


@_icon("make_hdr")
def _i(p):
    for k, color in enumerate(("#3A434E", "#8D96A0", "#E4E8EC")):
        p.rect(3, 4 + 8.4 * k, 13, 10.6 + 8.4 * k, fill=color, radius=1.0, width=1.4)
    p.arrow(14.8, 16, 19, 16, head=3.0)
    p.sun(25, 16, 2.8)


@_icon("align")
def _i(p):
    p.rect(4, 4, 21, 21, color="#8D96A0")
    p.rect(11, 11, 28, 28, fill=None, color=TEAL, width=2.0)
    p.line((16, 13), (16, 19), width=1.6)
    p.line((13, 16), (19, 16), width=1.6)


@_icon("recompute")
def _i(p):
    p.line((5, 4), (5, 27), (28, 27))
    p.line((6, 25), (12, 23.5), (16, 19), (19, 11), (27, 6), color=TEAL, width=2.4)


@_icon("calibrate")
def _i(p):
    _sliders(p)


@_icon("tonemap")
def _i(p):
    p.oval(5, 5, 27, 27, fill=WHITE)
    p.draw.pieslice([v * SCALE for v in (5, 5, 27, 27)], 90, 270, fill=INK)
    p.sun(20.5, 16, 2.2, rays=False)


@_icon("resize")
def _i(p):
    p.rect(4, 4, 28, 28, color="#8D96A0")
    p.rect(4, 15, 17, 28, fill=SOFT, color=TEAL)
    p.arrow(17, 15, 25, 7, color=INK, width=2.0)


for _kind in ("rectangle", "ellipse", "circle2", "circle3", "polygon"):
    DRAWINGS["tool_" + _kind] = (lambda p, kind=_kind: _mask(p, kind))


@_icon("clear_shape")
def _i(p):
    p.rect(3.5, 5.5, 28.5, 26.5, fill="#EDF0F3", color="#8D96A0")
    p.line((11, 11), (21, 21), color=RED, width=2.8)
    p.line((21, 11), (11, 21), color=RED, width=2.8)


@_icon("save_shape")
def _i(p):
    p.oval(3, 3, 24, 24, fill=WHITE, color=TEAL, width=2.0)
    p.disk()


@_icon("mask")
def _i(p):
    p.rect(3.5, 5.5, 28.5, 26.5, fill=INK)
    p.oval(7, 7, 25, 25, fill=WHITE, color=None)
    p.dot(12.5, 13, 2.2, SUN)
    p.draw.polygon(p._p([(8.6, 20.5), (14, 15), (17, 18), (20, 15), (23.4, 20.5), (19, 24.4), (13, 24.4)]), fill=TEAL)


for _key, _colors in (("photopic", INFERNO), ("melanopic", AQUA), ("mp_ratio", REDBLUE), ("cct", WARMCOLD),
                      ("red", ("#5B0F0B", "#A3211A", "#D9483B", "#F2A093", "#FDE3DE")),
                      ("green", ("#0C3B1F", "#1E6E3B", "#46A567", "#A5D9B4", "#E8F6EC")),
                      ("blue", ("#0B2550", "#1F4F9C", "#4A85CF", "#A6C8EE", "#E8F1FB"))):
    DRAWINGS["map_" + _key] = (lambda p, colors=_colors: _map(p, colors))


@_icon("save_maps")
def _i(p):
    for k in range(2):
        p.rect(9 - 5 * k, 3 + 5 * k, 28 - 5 * k, 17 + 5 * k, fill=(INFERNO[2], AQUA[1])[k])
    p.disk(18, 18, 11)


@_icon("range_fit")
def _i(p):
    p.bar(3, 19, 29, 26, INFERNO)
    p.arrow(15, 9.5, 4, 9.5, head=3.4)
    p.arrow(17, 9.5, 28, 9.5, head=3.4)
    p.line((3, 4), (3, 15), width=1.6)
    p.line((29, 4), (29, 15), width=1.6)


@_icon("range_fixed")
def _i(p):
    p.bar(3, 19, 29, 26, INFERNO)
    p.rect(10.5, 8.5, 21.5, 16, fill=TEAL, color=None, radius=1.2)
    p.arc(12.4, 2.6, 19.6, 13, 180, 360, color=TEAL, width=2.0)


@_icon("log_scale")
def _i(p):
    p.line((4, 16), (28, 16), width=2.0)
    for x in (4, 13.5, 19, 23, 25.8, 28):
        p.line((x, 9 if x in (4, 28) else 12), (x, 23 if x in (4, 28) else 20), color=TEAL, width=1.7)


@_icon("save_map")
def _i(p):
    p.rect(3, 4, 25, 22, fill=INFERNO[1])
    p.oval(7, 7, 21, 19, fill=INFERNO[3], color=None)
    p.disk()


@_icon("save_bar")
def _i(p):
    p.bar(3, 7, 28, 14, INFERNO)
    p.disk()


@_icon("save_histogram")
def _i(p):
    _bars(p, "#8D96A0")
    p.disk()


@_icon("save_statistics")
def _i(p):
    p.rect(3, 4, 25, 23, fill=WHITE)
    for y in (10, 16.5):
        p.line((3, y), (25, y), width=1.3)
    p.line((11, 4), (11, 23), width=1.3)
    p.disk()


@_icon("show_list")
def _i(p):
    _screen(p)
    p.draw.rectangle([v * SCALE for v in (4.6, 6.2, 12.5, 25.8)], fill=SOFT)
    p.line((12.8, 5.5), (12.8, 26.5), width=1.5)
    for y in (10.5, 15.5, 20.5):
        p.line((6.5, y), (10.3, y), color=TEAL, width=1.6)


@_icon("show_side")
def _i(p):
    _screen(p)
    p.draw.rectangle([v * SCALE for v in (19.5, 6.2, 27.4, 25.8)], fill=SOFT)
    p.line((19.2, 5.5), (19.2, 26.5), width=1.5)
    for x, top in ((21.6, 18), (23.6, 13), (25.6, 20)):
        p.line((x, top), (x, 23.5), color=TEAL, width=1.3)


@_icon("show_log")
def _i(p):
    _screen(p)
    p.draw.rectangle([v * SCALE for v in (4.6, 18.5, 27.4, 25.8)], fill=SOFT)
    p.line((4, 18.2), (28, 18.2), width=1.5)
    p.line((7, 22.2), (20, 22.2), color=TEAL, width=1.6)


@_icon("show_tips")
def _i(p):
    p.oval(8, 3, 24, 19, fill="#FCE9B8", color="#A97B1E")
    p.line((13, 21.5), (19, 21.5))
    p.line((13.5, 25), (18.5, 25))
    p.line((16, 18), (16, 11), color="#A97B1E", width=1.4)


@_icon("zoom_fit")
def _i(p):
    for x, y, dx, dy in ((4, 4, 1, 1), (28, 4, -1, 1), (4, 28, 1, -1), (28, 28, -1, -1)):
        p.line((x + 7 * dx, y), (x, y), (x, y + 7 * dy), color=TEAL, width=2.2)
    p.rect(9, 10.5, 23, 21.5, fill=SOFT, width=1.5)


@_icon("zoom_full")
def _i(p):
    p.oval(3.5, 3.5, 22, 22, fill=WHITE, width=2.2)
    p.line((20, 20), (28, 28), width=3.2)
    p.line((9, 9.5), (10.5, 8.5), (10.5, 17), color=TEAL, width=1.7)
    p.line((14.5, 9.5), (16, 8.5), (16, 17), color=TEAL, width=1.7)
    p.dot(13.2, 11, 0.9)
    p.dot(13.2, 15.2, 0.9)


@_icon("ribbon_large")
def _i(p):
    _screen(p)
    p.draw.rectangle([v * SCALE for v in (4.6, 6.2, 27.4, 15.5)], fill=SOFT)
    for x in (8.5, 16, 23.5):
        p.rect(x - 2.3, 8, x + 2.3, 12.8, fill=TEAL, color=None, radius=0.8)
    p.line((4, 15.8), (28, 15.8), width=1.5)


@_icon("ribbon_small")
def _i(p):
    _screen(p)
    p.draw.rectangle([v * SCALE for v in (4.6, 6.2, 27.4, 11)], fill=SOFT)
    for x in (7.5, 12, 16.5, 21):
        p.dot(x, 8.8, 1.3)
    p.line((4, 11.4), (28, 11.4), width=1.5)


@_icon("ribbon_tabs")
def _i(p):
    _screen(p)
    p.line((4, 9), (28, 9), width=1.5)
    p.line((7, 7), (12, 7), color=TEAL, width=1.6)


@_icon("guide")
def _i(p):
    p.oval(4, 4, 28, 28, fill=TEAL, color=None)
    p.arc(11.5, 8.5, 20.5, 17.5, 180, 420, color=WHITE, width=2.4)
    p.line((18.2, 16.4), (16, 18.6), (16, 20), color=WHITE, width=2.2)
    p.dot(16, 24, 1.6, WHITE)


@_icon("settings_folder")
def _i(p):
    p.folder()
    p.oval(10.5, 13, 20.5, 23, fill=WHITE, color=TEAL, width=2.6)


@_icon("log_file")
def _i(p):
    p.shape((6, 3.5), (20, 3.5), (26, 9.5), (26, 28.5), (6, 28.5), fill=WHITE)
    for y in (13, 18, 23):
        p.line((10.5, y), (21.5, y), color=TEAL, width=1.7)


@_icon("shortcut")
def _i(p):
    p.rect(3.5, 5, 28.5, 23, fill=SOFT)
    p.line((11, 28), (21, 28), width=2.0)
    p.arrow(11, 18.5, 20, 10)


@_icon("about")
def _i(p):
    p.oval(4, 4, 28, 28, fill=WHITE, color=TEAL, width=2.2)
    p.dot(16, 10.5, 1.7)
    p.line((16, 15), (16, 22.5), color=TEAL, width=2.6)


@_icon("open_project")
def _i(p):
    p.shape((6, 3.5), (20, 3.5), (26, 9.5), (26, 28.5), (6, 28.5), fill=WHITE)
    p.bar(10, 19.5, 22, 23.5, INFERNO, outline=False)
    p.arrow(16, 7, 16, 15.5, head=3.6)


@_icon("save_project")
def _i(p):
    p.shape((4, 3), (17, 3), (22.5, 8.5), (22.5, 26), (4, 26), fill=WHITE)
    p.bar(7.5, 11.5, 18.5, 15, INFERNO, outline=False)
    p.disk()


@_icon("edit_shape")
def _i(p):
    p.oval(6, 6, 26, 26, fill=SOFT, color=TEAL, width=2.0)
    for x, y in ((6, 6), (26, 6), (6, 26), (26, 26)):
        p.rect(x - 2.4, y - 2.4, x + 2.4, y + 2.4, fill=WHITE, width=1.5, radius=0.4)
    p.line((11.5, 16), (20.5, 16), width=1.6)
    p.line((16, 11.5), (16, 20.5), width=1.6)


def _area(p, kind):
    p.rect(3.5, 5, 28.5, 27, fill=AQUA[1], radius=2.0)
    if kind == "rectangle":
        p.rect(8, 10, 24, 22, color="#FFD23F", width=2.4, radius=0.4)
    elif kind == "polygon":
        p.shape((8.5, 21.5), (12, 9.5), (23, 11.5), (24, 21), color="#FFD23F", width=2.4)
    else:
        p.oval(8.5, 8.5, 23.5, 23.5, color="#FFD23F", width=2.4)


for _kind in ("rectangle", "circle2", "polygon"):
    DRAWINGS["area_" + _kind] = (lambda p, kind=_kind: _area(p, kind))


@_icon("clear_areas")
def _i(p):
    p.rect(3.5, 5, 28.5, 27, fill=AQUA[1], radius=2.0)
    p.line((11, 11), (21, 21), color="#FFFFFE", width=3.0)
    p.line((21, 11), (11, 21), color="#FFFFFE", width=3.0)


@_icon("meter")
def _i(p):
    p.rect(8, 11, 24, 29, fill=WHITE, radius=2.0)
    p.rect(11, 18, 21, 23, fill=SOFT, width=1.3, radius=0.5)
    p.draw.pieslice([v * SCALE for v in (10, 3.5, 22, 15.5)], 180, 360, fill=SUN)
    p.line((8, 11), (24, 11), width=1.8)
    p.dot(13, 26, 1.0)
    p.dot(19, 26, 1.0)


@_icon("eye")
def _i(p):
    upper = [(3 + 26 * t, 16 - 9.4 * math.sin(math.pi * t)) for t in np.linspace(0, 1, 40)]
    lower = [(29 - 26 * t, 16 + 9.4 * math.sin(math.pi * t)) for t in np.linspace(0, 1, 40)]
    p.draw.polygon(p._p(upper + lower), fill=WHITE)
    p.line(*upper)
    p.line(*lower)
    p.dot(16, 16, 5.6, TEAL)
    p.dot(16, 16, 2.4, "#0B2C66")


@_icon("compare")
def _i(p):
    p.rect(3, 7, 15, 25, fill=AQUA[1], radius=1.2)
    p.rect(17, 7, 29, 25, fill=AQUA[3], radius=1.2)
    p.oval(6, 11, 12, 21, fill=AQUA[2], color=None)
    p.oval(20, 11, 26, 21, fill=REDBLUE[1], color=None)


@_icon("report")
def _i(p):
    p.shape((6, 3), (26, 3), (26, 29), (6, 29), fill=WHITE)
    p.draw.rectangle([v * SCALE for v in (9.5, 7, 15.2, 13)], fill=INFERNO[2])
    p.draw.rectangle([v * SCALE for v in (16.8, 7, 22.5, 13)], fill=AQUA[1])
    for y in (17, 21, 25):
        p.line((10, y), (22, y), color=TEAL if y == 17 else "#8D96A0", width=1.4)


@_icon("plot_settings")
def _i(p):
    p.bar(3.5, 21.5, 28.5, 27, INFERNO)
    for y, x in ((6, 20), (13.5, 11)):
        p.line((4, y), (28, y), width=2.0)
        p.oval(x - 3, y - 3, x + 3, y + 3, fill=WHITE, color=TEAL, width=2.2)


@_icon("save_view")
def _i(p):
    for x, y, dx, dy in ((3, 4, 1, 1), (26, 4, -1, 1), (3, 23, 1, -1)):
        p.line((x + 6 * dx, y), (x, y), (x, y + 6 * dy), color=TEAL, width=2.0)
    p.rect(7, 8, 22, 19, fill=INFERNO[2], width=1.4)
    p.disk()


@_icon("theme_light")
def _i(p):
    p.rect(3.5, 5, 28.5, 27, fill="#FFFFFE", color="#5F6670")
    p.sun(16, 16, 3.4)


@_icon("theme_dark")
def _i(p):
    p.rect(3.5, 5, 28.5, 27, fill="#22272E", color="#5F6670")
    p.oval(10.5, 9.5, 23.5, 22.5, fill="#F2D479", color=None)
    p.oval(14.6, 7.8, 26, 19.6, fill="#22272E", color=None)


@_icon("close_tab")
def _i(p):
    p.line((9, 9), (23, 23), width=2.6)
    p.line((23, 9), (9, 23), width=2.6)


@_icon("app")
def _i(p):
    """The mark of the application: an eye whose iris is a false-color map."""
    p.rect(1, 1, 31, 31, fill="#0D2F3A", color=None, radius=6.5)
    upper = [(4 + 24 * t, 16 - 9.6 * math.sin(math.pi * t)) for t in np.linspace(0, 1, 40)]
    lower = [(28 - 24 * t, 16 + 9.6 * math.sin(math.pi * t)) for t in np.linspace(0, 1, 40)]
    p.draw.polygon(p._p(upper + lower), fill=WHITE)
    for radius, color in ((7.6, "#0B2C66"), (6.3, "#1F9FB8"), (4.9, "#8FD694"), (3.4, "#F9C74F"), (1.9, "#F3722C")):
        p.dot(16, 16, radius, color)


_MASTERS = {}


def draw(name: str, size: int = 32, dark: bool = False) -> np.ndarray:
    """An icon as ``uint8`` RGBA array of ``size`` x ``size`` pixels."""
    dark = dark and name != "app"
    master = _MASTERS.get((name, dark))
    if master is None:
        pen = _Pen(dark)
        DRAWINGS[name](pen)
        master = _MASTERS[(name, dark)] = pen.image
    return np.asarray(master.resize((int(size), int(size)), Image.LANCZOS))


def icon(name: str):
    """The same as QIcon in the colors of the theme, with the sizes the ribbon and the tabs use."""
    from . import style
    from .qt import QtGui
    from .widgets import to_qimage

    result = QtGui.QIcon()
    for size in (16, 24, 32, 48, 64):
        result.addPixmap(QtGui.QPixmap.fromImage(to_qimage(draw(name, size, style.is_dark()))))
    return result


def save_ico(path) -> None:
    """The mark of the application as a Windows icon file (for the shortcut)."""
    Image.fromarray(draw("app", 256)).save(str(path), format="ICO",
                                           sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (256, 256)])
