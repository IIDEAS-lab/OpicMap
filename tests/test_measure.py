"""Tests for shapes, measuring, comparing, reports, projects and instructions."""
import itertools
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import locate  # noqa: E402  (makes the program importable)

from opicmap.core import (compare, eye, falsecolor, guide, imio, jobs, meter, photobiology, plotsettings, preview,  # noqa: E402
                          project, report, workspace)
from opicmap.core.photobiology import Calibration  # noqa: E402
from opicmap.core.shapes import Shape, area_stats  # noqa: E402
import synthetic  # noqa: E402

RECTANGLE = Shape.make("rectangle", (10, 20, 40, 60))
CIRCLE = Shape.make("circle", (50, 40, 20))
POLYGON = Shape.make("polygon", ((10, 10), (60, 15), (30, 70)))
SETTINGS = {key: plotsettings.default_settings(key) for key in photobiology.QUANTITIES}


@pytest.fixture(autouse=True)
def own_settings_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("OPICMAP_SETTINGS_DIR", str(tmp_path / "settings"))


def write_hdr(path, factor=1.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    imio.write_image(path, (synthetic.scene() * factor).astype(np.float32))
    return path


# --------------------------------------------------------------------------
# shapes
# --------------------------------------------------------------------------
@pytest.mark.parametrize("shape", [RECTANGLE, Shape.make("ellipse", (10, 20, 40, 60)), CIRCLE, POLYGON])
def test_shapes_move_scale_and_keep_their_form(shape):
    moved = shape.moved(5, -3)
    assert moved.kind == shape.kind
    assert np.allclose(np.subtract(moved.bounds(), shape.bounds()), (5, -3, 5, -3))
    assert moved.moved(-5, 3).bounds() == pytest.approx(shape.bounds())
    assert shape.scaled(2, 2).bounds() == pytest.approx([2 * v for v in shape.bounds()])
    assert Shape.from_dict(json.loads(json.dumps(shape.to_dict()))) == shape
    mask = shape.mask((100, 120))
    assert mask.shape == (100, 120) and mask.any() and not mask.all()
    x, y = shape.center()
    assert mask[int(y), int(x)] == 255 and shape.contains(x, y) and not shape.contains(1000, 1000)


def test_a_moved_shape_stays_on_the_image():
    far = CIRCLE.moved(1000, -1000, size=(120, 100))
    assert far.center() == (120, 0)


def test_handles_change_the_size():
    assert RECTANGLE.with_handle(4, 80, 90).data == (10, 20, 80, 90)          # lower right corner
    assert RECTANGLE.with_handle(7, 25, 0).data == (25, 20, 40, 60)           # left side: only x
    assert RECTANGLE.with_handle(0, 500, 500).data[0] < 40                    # never turned inside out
    assert CIRCLE.with_handle(1, 80, 40).data == (50, 40, 30)
    assert POLYGON.with_handle(2, 5, 5).data[2] == (5, 5)
    for shape in (RECTANGLE, CIRCLE, POLYGON):
        for index, (x, y) in enumerate(shape.handles()):
            assert shape.with_handle(index, x, y).bounds() == pytest.approx(shape.bounds())


def test_statistics_of_an_area():
    values = np.zeros((100, 120), np.float32)
    values[20:60, 10:40] = 7.0
    values[0, 0] = np.nan
    stats = area_stats(values, Shape.make("rectangle", (12, 22, 38, 58)))
    assert (stats.minimum, stats.mean, stats.maximum) == (7.0, 7.0, 7.0)


def test_numbers_of_one_area_and_of_the_whole_image():
    values = np.full((100, 120), 100.0, np.float32)
    values[20:60, 10:40] = 7.0
    values[80:] = np.nan
    settings = SETTINGS["photopic"].copy()
    settings.range_mode, settings.vmin, settings.vmax = "min-max", 1.0, 1000.0
    whole = falsecolor.render_values(values, "photopic", settings)
    part = falsecolor.of_area(whole, Shape.make("rectangle", (12, 22, 38, 58)), "area 2")
    assert whole.area == "" and part.area == "area 2" and part.rgb is whole.rgb
    assert (part.stats.minimum, part.stats.maximum) == (7.0, 7.0) and whole.stats.maximum == 100.0
    assert part.hist_counts.sum() == pytest.approx(100.0) and (part.hist_counts > 0).sum() == 1
    assert (part.vmin, part.vmax) == (whole.vmin, whole.vmax) and np.array_equal(part.hist_edges, whole.hist_edges)
    assert not np.array_equal(falsecolor.histogram_image(part), falsecolor.histogram_image(whole))
    empty = falsecolor.of_area(whole, Shape.make("rectangle", (10, 85, 30, 95)), "area 3")   # only masked pixels
    assert empty.stats.count == 0 and falsecolor.histogram_image(empty).shape == (420, 640, 4)


# --------------------------------------------------------------------------
# light meter
# --------------------------------------------------------------------------
def test_light_meter_factor_makes_the_maps_agree():
    readings = [meter.Reading("Area 1", 50.0, 100.0), meter.Reading("Area 2", 200.0, 400.0)]
    assert meter.factor(readings) == pytest.approx(2.0)
    assert meter.differences(readings, 2.0) == pytest.approx([0.0, 0.0])
    before = Calibration(x=19.5, luminance=0.02)
    after = meter.calibrated(before, 2.0)
    image = synthetic.scene().astype(np.float32)
    ratio = (photobiology.compute_quantity(image, "photopic", after)
             / photobiology.compute_quantity(image, "photopic", before))
    assert np.nanmedian(ratio) == pytest.approx(2.0, rel=1e-4)


@pytest.mark.parametrize("readings", [[], [meter.Reading("A", float("nan"), 5.0)], [meter.Reading("A", 5.0, 0.0)]])
def test_light_meter_refuses_unusable_readings(readings):
    with pytest.raises(meter.MeterError):
        meter.factor(readings)


# --------------------------------------------------------------------------
# light at the eye
# --------------------------------------------------------------------------
@pytest.mark.parametrize("projection, degrees", list(itertools.product(eye.PROJECTIONS, (180.0, 120.0))))
def test_light_at_the_eye_of_an_even_surface(projection, degrees):
    """A uniform field of luminance L gives pi * L * sin(half angle)^2 lux, whatever the lens."""
    settings = eye.EyeSettings(300.0, 300.0, 298.0, projection, degrees)
    total = float(eye.projected_solid_angles((600, 600), settings).sum())
    assert total == pytest.approx(math.pi * math.sin(math.radians(degrees) / 2) ** 2, rel=0.005)


def test_light_at_the_eye_follows_the_calibration_and_the_coverage():
    image = np.ones((400, 400, 3), np.float32)
    whole = eye.light_at_eye(image, Calibration(), eye.EyeSettings(200, 200, 199))
    twice = eye.light_at_eye(image, Calibration(luminance=2.0), eye.EyeSettings(200, 200, 199))
    assert whole.coverage == pytest.approx(1.0, abs=0.01)
    assert twice.illuminance == pytest.approx(2.0 * whole.illuminance, rel=1e-4)
    assert whole.edi == pytest.approx(whole.eml * 0.9058)
    cut = eye.light_at_eye(image[:200], Calibration(), eye.EyeSettings(200, 200, 199))
    assert cut.coverage == pytest.approx(0.5, abs=0.01)
    assert cut.illuminance == pytest.approx(0.5 * whole.illuminance, rel=0.02)


@pytest.mark.parametrize("x, y, radius", [(400, 300, 280), (420, 290, 380)])
def test_the_fisheye_circle_is_found(x, y, radius):
    rows, columns = np.mgrid[0:600, 0:800]
    image = np.full((600, 800, 3), 5.0, np.float32)
    image[np.hypot(columns - x, rows - y) > radius] = 0.05
    assert eye.find_circle(image) == pytest.approx((x, y, radius), abs=2.0)


def test_an_ordinary_image_has_no_fisheye_circle():
    assert eye.find_circle(np.full((600, 800, 3), 5.0, np.float32)) is None
    settings, found = eye.default_settings(np.full((600, 800, 3), 5.0, np.float32))
    assert not found and (settings.center_x, settings.center_y) == (400, 300)


def test_advice_only_with_a_calibration():
    result = eye.EyeResult(eye.EyeSettings(1, 1, 10), 500.0, 400.0, 1.0)
    assert "250 lx" in eye.advice(result) and "relative" in eye.advice(result, calibrated=False)


# --------------------------------------------------------------------------
# comparing
# --------------------------------------------------------------------------
def test_two_images_share_one_scale():
    first = synthetic.scene().astype(np.float32)
    ratio = compare.compare(first, 3.0 * first, "photopic", Calibration(), SETTINGS["photopic"], compare.RATIO)
    assert (ratio.first.vmin, ratio.first.vmax) == (ratio.second.vmin, ratio.second.vmax)
    assert ratio.change.stats.median == pytest.approx(3.0, rel=1e-3) and not ratio.resized
    assert ratio.change.vmin * ratio.change.vmax == pytest.approx(1.0)           # white means no change
    difference = compare.compare(first, 3.0 * first, "photopic", Calibration(), SETTINGS["photopic"])
    assert difference.change.vmin == pytest.approx(-difference.change.vmax)
    assert difference.change.stats.mean == pytest.approx(2.0 * difference.first.stats.mean, rel=1e-3)


def test_images_of_different_size_and_with_masks_can_be_compared(tmp_path):
    first = synthetic.scene().astype(np.float32)
    second = np.repeat(np.repeat(first, 2, axis=0), 2, axis=1)
    second[:40] = 9_999_999.0                                                    # masked rows
    result = compare.compare(first, second, "melanopic", Calibration(), SETTINGS["melanopic"], compare.RATIO)
    assert result.resized and result.second.values.shape == result.first.values.shape
    assert np.isnan(result.change.values[:18]).all()
    assert result.change.stats.median == pytest.approx(1.0, abs=0.02)
    saved = compare.save_comparison(result, tmp_path / "both.png", ("one", "two"))
    assert saved.stat().st_size > 10000


# --------------------------------------------------------------------------
# save all maps, report
# --------------------------------------------------------------------------
def test_save_all_maps_writes_every_map_and_one_table(tmp_path):
    files = [write_hdr(tmp_path / name / "hdrDebevec.hdr", factor) for name, factor in (("a", 1.0), ("b", 2.0), ("c", 3.0))]
    ws = workspace.open_hdr_files(files)
    ws.items[2].checked = False
    summary = jobs.save_all_maps(ws, Calibration(), SETTINGS, {str(files[0].resolve()): [RECTANGLE]})
    assert (summary.done, summary.failed) == (2, 0)
    for name, quantity in itertools.product("ab", photobiology.QUANTITIES.values()):
        assert (tmp_path / name / "FCM_hdr" / f"hdrDebevec_{quantity.legacy_name}.jpg").is_file()
    assert not (tmp_path / "c" / "FCM_hdr").exists()
    lines = (tmp_path / "FCM_hdr" / jobs.ALL_STATISTICS).read_text(encoding="utf-8-sig").splitlines()
    assert len(lines) == 1 + 7 * 2 + 7                                           # both images, and the area of one
    assert sum(",area 1," in line for line in lines) == 7


def test_save_all_maps_of_a_main_folder(tmp_path):
    for name in ("one", "two"):
        synthetic.write_bracket(tmp_path / name)
    ws = workspace.open_folder(tmp_path)
    with pytest.raises(jobs.JobError):
        jobs.save_all_maps(ws, Calibration(), SETTINGS)
    jobs.make_hdr(ws)
    summary = jobs.save_all_maps(ws, Calibration(), SETTINGS)
    assert summary.done == 2 and summary.output_folder == (tmp_path / "HDRIs" / "FCM_hdr").resolve()
    assert (tmp_path / "HDRIs" / "FCM_hdr" / "two" / "hdrDebevec_Photopic.jpg").is_file()


def test_report_has_a_page_per_image(tmp_path):
    files = [write_hdr(tmp_path / name / "hdrDebevec.hdr") for name in ("a", "b")]
    ws = workspace.open_hdr_files(files)
    path = str(files[0].resolve())
    many = [Shape.make("rectangle", (5 * i, 5, 5 * i + 4, 20)) for i in range(10)]   # a long table: one more page
    circle = eye.EyeSettings(64, 48, 40)
    for areas, pages in (({}, 2), ({path: many}, 3)):
        summary = jobs.make_report(ws, tmp_path / "r.pdf", Calibration(), SETTINGS, report.ReportOptions(note="Seat 1"),
                                   areas, {path: circle})
        data = summary.outputs[0].read_bytes()
        assert data.startswith(b"%PDF-") and len(re.findall(rb"/Type /Page\b", data)) == pages
    summary = jobs.make_report(ws, tmp_path / "one.pdf", Calibration(), SETTINGS, report.ReportOptions(paper="A4"),
                               only=files[1])
    assert summary.done == 1


# --------------------------------------------------------------------------
# projects, dropped files
# --------------------------------------------------------------------------
def test_project_comes_back_as_it_was(tmp_path):
    home = tmp_path / "work"
    files = [write_hdr(home / name / "hdrDebevec.hdr") for name in ("a", "b")]
    ws = workspace.open_hdr_files(files)
    ws.items[1].checked = False
    plots = {key: entry.copy() for key, entry in SETTINGS.items()}
    plots["cct"].title = "Color temperature"
    for entry in plots.values():
        entry.title_font = "Verdana"
    path = str(files[0].resolve())
    saved = project.save(project.Project(
        ws, 1, ["photopic", "cct"], "cct", {path: [CIRCLE, POLYGON]}, {path: eye.EyeSettings(64, 48, 40)}, "",
        Calibration(luminance=0.02), plots), home / "my project")
    assert saved.name == "my project.opicmap"
    shutil.move(str(home), str(tmp_path / "moved"))                              # the whole folder goes somewhere else
    back = project.load(tmp_path / "moved" / saved.name)
    moved = str((tmp_path / "moved" / "a" / "hdrDebevec.hdr").resolve())
    assert [item.checked for item in back.ws.items] == [True, False] and back.selected == 1
    assert str(back.ws.items[0].path) == moved and not back.missing
    assert back.areas == {moved: [CIRCLE, POLYGON]} and back.eyes[moved].radius == 40
    assert back.maps == ["photopic", "cct"] and back.shown == "cct"
    assert back.calibration == Calibration(luminance=0.02) and back.plots == plots
    shutil.rmtree(tmp_path / "moved" / "b")
    assert [file.parent.name for file in project.load(tmp_path / "moved" / saved.name).missing] == ["b"]


def test_a_file_that_is_no_project_is_refused(tmp_path):
    for text in ("not json", "[]", '{"format": "something"}', '{"format": "opicmap-project", "version": 99}',
                 '{"format": "opicmap-project", "kind": "x"}'):
        (tmp_path / "x.opicmap").write_text(text, encoding="utf-8")
        with pytest.raises(project.ProjectError):
            project.load(tmp_path / "x.opicmap")
    with pytest.raises(project.ProjectError):
        project.load(tmp_path / "missing.opicmap")


def test_dropped_files_and_folders(tmp_path):
    photos = synthetic.write_bracket(tmp_path / "main" / "one") or []
    photos = sorted((tmp_path / "main" / "one").glob("*.jpg"))
    synthetic.write_bracket(tmp_path / "main" / "two")
    image = write_hdr(tmp_path / "hdr" / "x.hdr")
    (tmp_path / "empty").mkdir()
    (tmp_path / "text.txt").write_text("x")
    for dropped, wanted in (([tmp_path / "main"], "folder"), ([tmp_path / "main" / "one"], "photos"), (photos, "photos"),
                            ([tmp_path / "main" / "one", tmp_path / "main" / "two"], "series"), ([image], "hdr"),
                            ([tmp_path / "hdr"], "hdr"), ([tmp_path / "empty"], ""), ([tmp_path / "text.txt"], ""),
                            ([photos[0], image], "")):
        assert workspace.what_was_dropped(dropped)[0] == wanted, dropped
    assert len(workspace.open_series([tmp_path / "main" / "two", tmp_path / "main" / "one"]).items) == 2


# --------------------------------------------------------------------------
# plot settings
# --------------------------------------------------------------------------
def test_the_look_is_the_same_for_all_maps():
    changed = plotsettings.load_settings("photopic")
    changed.title_font, changed.major_length, changed.hist_bins = "Verdana", 9.0, 33
    changed.title, changed.palette = "Only here", "viridis"
    plotsettings.save_settings("photopic", changed)
    for key in photobiology.QUANTITIES:
        settings = plotsettings.load_settings(key)
        assert (settings.title_font, settings.major_length, settings.hist_bins) == ("Verdana", 9.0, 33)
        assert (settings.title == "Only here") == (key == "photopic")


def test_settings_of_older_versions_keep_range_and_palette_but_not_their_own_look():
    old = {"palette": "nipy_spectral", "title": "Mine", "title_font": "Arial", "major_length": 8.0,
           "hist_fill": "single colour"}
    plotsettings.settings_file("melanopic").parent.mkdir(parents=True, exist_ok=True)
    plotsettings.settings_file("melanopic").write_text(json.dumps(old), encoding="utf-8")
    settings, other = plotsettings.load_settings("melanopic"), plotsettings.load_settings("cct")
    assert (settings.palette, settings.title) == ("nipy_spectral", "Mine")
    assert all(getattr(settings, name) == getattr(other, name) for name in plotsettings.SHARED_FIELDS)


def test_every_setting_has_a_page():
    pages = {**plotsettings.PAGES_FOR_ALL, **plotsettings.PAGES_FOR_MAP}
    assert not set(plotsettings.SHARED_FIELDS) & set(plotsettings.MAP_FIELDS)
    for item in plotsettings.fields(plotsettings.PlotSettings):
        assert item.metadata["group"] in pages, item.name
        assert "colour" not in item.metadata["label"].lower()


def test_fonts_are_the_ones_this_computer_has():
    assert plotsettings.FONTS == sorted(set(plotsettings.FONTS)) and len(plotsettings.FONTS) <= 35
    offered = falsecolor.available_fonts()
    assert set(offered) <= set(plotsettings.FONTS) and "DejaVu Sans" in offered      # comes with Matplotlib
    narrow, wide = (falsecolor._text_width(text, 10.0, plotsettings.PlotSettings()) for text in ("111", "10,000"))
    assert 10.0 < narrow < wide < 80.0
    for font in ("DejaVu Serif", "Verdana"):                                         # Verdana may be missing here
        look = SETTINGS["photopic"].copy()
        look.title_font = font
        result = falsecolor.render(synthetic.scene().astype(np.float32), "photopic", Calibration(), look)
        bar = falsecolor.colorbar_image(result, (500, int(falsecolor.colorbar_thickness(result))))[:, :, :3]
        assert (np.concatenate([bar[0], bar[-1], bar[:, 0], bar[:, -1]]) == 255).all()


def test_dark_screen_changes_only_the_standard_colors():
    settings = plotsettings.PlotSettings(text_color="#FF0000")
    dark = settings.for_screen(True)
    assert dark.background != settings.background and dark.text_color == "#FF0000"
    assert settings.for_screen(False) == settings and settings.background == "#ffffff"


def test_plots_follow_the_font_size_and_the_titles():
    image = synthetic.scene().astype(np.float32)
    result = falsecolor.render(image, "photopic", Calibration(), SETTINGS["photopic"])
    large = SETTINGS["photopic"].copy()
    large.label_size = 16.0
    other = falsecolor.with_settings(result, large)
    assert not np.array_equal(falsecolor.histogram_image(result), falsecolor.histogram_image(other))
    histograms, _stats = preview.channel_histograms(np.full((40, 40, 3), 90, np.uint8))
    pictures = [falsecolor.figure_to_rgba(preview.histogram_figure(histograms, (320, 200), 100.0, look))
                for look in (SETTINGS["photopic"], large)]
    assert not np.array_equal(*pictures)


# --------------------------------------------------------------------------
# instructions
# --------------------------------------------------------------------------
def every_state():
    kinds = ("", workspace.LDR, workspace.FOLDERS, workspace.HDR)
    pages = ("", "File", "HDRI", "Mask", "Maps", "Analysis", "Plot Settings", "Export", "View", "Help")
    for kind, page, tab, made, items in itertools.product(kinds, pages, ("photo", "hdr", "map", "compare"), (0, 2), (0, 3)):
        for extra in ({}, {"shape": True}, {"mask_saved": True}, {"shape": True, "mask_saved": True}, {"areas": 2}, {"areas": 2, "selected_area": 1},
                      {"tool_hint": "Drag."}, {"busy": "Make HDR"}, {"calibrated": True}, {"usable": 3},
                      *({"finished": name} for name in ("mask", "resize", "tonemap", "maps", "report"))):
            yield guide.State(kind=kind, page=page, tab=tab, made=made, items=items, ticked=items, **extra)


def test_there_is_an_instruction_with_a_way_on_for_every_state():
    source = (locate.APP / "opicmap" / "gui" / "main_window.py").read_text(encoding="utf-8")
    known = {"tool_" + name for name in ("rectangle", "ellipse", "circle2", "circle3", "polygon")}
    known |= {"area_" + name for name in ("rectangle", "circle2", "polygon")} | {"map_" + key for key in SETTINGS}
    for state in every_state():
        step = guide.advise(state)
        assert step.title and step.text and step.choices, state
        for label, command in step.choices:
            assert label and (command in known or f'"{command}"' in source), (command, state)


def test_the_instructions_follow_the_work():
    def first(**state):
        return guide.advise(guide.State(**state)).choices[0][1]

    assert len(guide.advise(guide.State()).choices) == 4                         # all ways to begin
    assert first(kind=workspace.LDR, items=9, ticked=9, usable=9) == "make_hdr"
    assert first(kind=workspace.LDR, items=9, ticked=9, usable=9, shape=True) == "save_shape"
    assert first(kind=workspace.LDR, items=9, ticked=9, usable=9, shape=True, mask_saved=True) == "mask"
    assert first(kind=workspace.LDR, items=9, ticked=9, usable=9, finished="mask") == "open_made"
    assert first(kind=workspace.LDR, items=9, ticked=9, usable=9, made=1) == "import_made"
    assert first(kind=workspace.HDR, items=1, ticked=1) == "calibrate"
    assert first(kind=workspace.HDR, items=1, ticked=1, calibrated=True) == "map_melanopic"
    assert first(kind=workspace.HDR, items=1, ticked=1, tab="map", page="Plot Settings") == "plot_settings"
    for tab in ("hdr", "map"):
        assert first(kind=workspace.HDR, items=1, ticked=1, tab=tab, page="Export") == "report"
    assert first(kind=workspace.LDR, items=9, ticked=9, usable=9, page="Export") == "make_hdr"      # nothing to export yet
    assert first(kind=workspace.HDR, items=1, ticked=1, tab="map", finished="maps") == "results"
    shown = guide.advise(guide.State(kind=workspace.HDR, items=1, ticked=1, tab="map", areas=2, selected_area=2))
    assert "Area 2" in shown.title and "whole_image" in [command for _label, command in shown.choices]
