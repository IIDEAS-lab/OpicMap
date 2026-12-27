"""Tests of the processing core.

Run from the folder above this one with:   python -m pytest

Most tests build their own small images, so they run anywhere. The last
group compares against the user's sample data and is skipped when that
folder is not found (set OPICMAP_SAMPLE_DATA to point at ``datatest_examples``).
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import locate  # noqa: E402  (makes the program importable)

import cv2  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from opicmap.core import (  # noqa: E402
    alignment, exif, falsecolor, hdr, imio, jobs, masking, paths, photobiology, plotsettings, preview, resize, workspace,
)
from opicmap.core.photobiology import Calibration  # noqa: E402
from synthetic import EXPOSURES, scene, write_bracket  # noqa: E402


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _settings_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("OPICMAP_SETTINGS_DIR", str(tmp_path / "settings"))


def reference_chain(image_bgr: np.ndarray, c: Calibration) -> dict:
    """The formulas of the old LibFunctionsPhotobiology, step by step."""
    g = image_bgr.astype(np.float64).copy()
    g[g >= 999999] = np.nan
    gain = c.luminance * c.illuminance
    b, gr, r = g[:, :, 0] * c.b * gain, g[:, :, 1] * c.g * gain, g[:, :, 2] * c.r * gain
    X = (0.412453 * r + 0.357580 * gr + 0.180423 * b) * c.x
    Y = (0.212671 * r + 0.715160 * gr + 0.072169 * b) * c.y
    Z = (0.019334 * r + 0.119193 * gr + 0.950227 * b) * c.z
    rn = 3.240479 * X - 1.53715 * Y - 0.498535 * Z
    gn = -0.969256 * X + 1.875991 * Y + 0.041556 * Z
    bn = 0.055648 * X - 0.204043 * Y + 1.057311 * Z
    out = {"red": rn, "green": gn, "blue": bn}
    out["photopic"] = 0.212671 * rn + 0.715160 * gn + 0.072169 * bn
    out["melanopic"] = 0.0013 * rn + 0.3812 * gn + 0.6175 * bn
    with np.errstate(divide="ignore", invalid="ignore"):
        out["mp_ratio"] = out["melanopic"] / out["photopic"]
        total = X + Y + Z
        n = (X / total - 0.3320) / (0.1858 - Y / total)
        cct = 449 * n ** 3 + 3525 * n ** 2 + 6823.3 * n + 5518.87
        cct[cct > 50000] = 50000
        cct[cct < 1000] = 1000
    out["cct"] = cct
    return out


# --------------------------------------------------------------------------
# paths, reading and writing
# --------------------------------------------------------------------------
def test_natural_sort_and_file_types(tmp_path):
    names = ["Image_10.jpg", "Image_2.JPG", "image_1.jpg", "b.EXR", "a.hdr", "notes.txt"]
    for name in names:
        (tmp_path / name).write_bytes(b"x")
    assert [p.name for p in paths.list_files(tmp_path, paths.LDR_EXTENSIONS)] == ["image_1.jpg", "Image_2.JPG", "Image_10.jpg"]
    assert [p.name for p in paths.list_files(tmp_path, paths.HDR_EXTENSIONS)] == ["a.hdr", "b.EXR"]


@pytest.mark.parametrize("orientation", range(1, 9))
def test_exif_orientation_is_applied(tmp_path, orientation):
    rng = np.random.default_rng(1)
    blocks = rng.integers(0, 255, size=(6, 9, 3), dtype=np.uint8)
    rgb = np.kron(blocks, np.ones((16, 16, 1), dtype=np.uint8))  # smooth blocks survive JPEG well
    meta = Image.Exif()
    meta[0x0112] = orientation
    path = tmp_path / f"o{orientation}.jpg"
    Image.fromarray(rgb).save(str(path), quality=95, exif=meta.tobytes())

    ours = imio.read_ldr(path)
    with Image.open(str(path)) as image:
        expected = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))[..., ::-1]
    assert ours.shape == expected.shape
    assert np.mean(np.abs(ours.astype(int) - expected.astype(int))) < 3.0
    info = exif.read_exposure_info(path)
    assert (info.height, info.width) == ours.shape[:2]


@pytest.mark.parametrize("extension", [".jpg", ".png"])
def test_exposure_data_survives_saving(tmp_path, extension):
    source = exif.ExposureInfo(path=tmp_path / "a.jpg", exposure_time=1 / 125, f_number=5.6, iso=400,
                               color_space="sRGB", make="Canon", model="EOS")
    target = tmp_path / f"copy{extension}"
    imio.write_ldr(target, np.full((20, 30, 3), 128, np.uint8), exif.build_exif_bytes(source))
    info = exif.read_exposure_info(target)
    assert info.usable
    assert info.exposure_time == pytest.approx(1 / 125, rel=1e-3)
    assert info.f_number == pytest.approx(5.6, rel=1e-3)
    assert info.iso == 400
    assert (info.width, info.height) == (30, 20)


def test_paths_with_spaces_and_other_alphabets(tmp_path):
    folder = tmp_path / "a folder with spaces" / "پوشه تست"
    photo = folder / "عکس 1.jpg"
    imio.write_ldr(photo, np.full((10, 12, 3), 90, np.uint8))
    assert imio.read_ldr(photo).shape == (10, 12, 3)
    image = np.random.default_rng(0).random((10, 12, 3)).astype(np.float32)
    hdr_path = imio.write_image(folder / "تصویر hdr.hdr", image)
    back = imio.read_hdr(hdr_path)
    assert back.shape == image.shape and back.dtype == np.float32
    assert np.allclose(back, image, rtol=0.02, atol=0.01)  # .hdr stores 8 bits per channel plus a shared exponent
    png = imio.write_image(folder / "خروجی.png", np.full((4, 4, 3), 7, np.uint8))
    assert png.is_file() and len(list(folder.iterdir())) == 3


def test_unreadable_file_is_reported_not_raised(tmp_path):
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"this is not an image")
    info = exif.read_exposure_info(bad)
    assert info.error and not info.usable
    with pytest.raises(imio.ImageError):
        imio.read_ldr(bad)


def test_equivalent_exposure_times():
    def info(t, n, iso):
        return exif.ExposureInfo(path=Path("x"), exposure_time=t, f_number=n, iso=iso)

    plain = exif.equivalent_exposure_times([info(0.1, 8, 100), info(0.01, 8, 100)])
    assert np.allclose(plain, [0.1, 0.01])
    aperture = exif.equivalent_exposure_times([info(0.1, 4, 100), info(0.1, 8, 100), info(0.1, 16, 100)])
    assert np.allclose(aperture, [0.4, 0.1, 0.025])
    iso = exif.equivalent_exposure_times([info(0.1, 8, 100), info(0.1, 8, 400), info(0.1, 8, 1600)])
    assert np.allclose(iso, [0.025, 0.1, 0.4])


# --------------------------------------------------------------------------
# HDR merge, tone mapping
# --------------------------------------------------------------------------
def test_merge_is_proportional_to_scene_radiance(tmp_path):
    files = write_bracket(tmp_path / "set")
    infos = [exif.read_exposure_info(f) for f in files]
    images = [imio.read_ldr(f) for f in files]
    # inverse response of the simulated camera: exposure = (z / 255) ** 2.2
    levels = np.maximum(np.arange(256) / 255.0, 1e-4) ** 2.2
    response = np.repeat(levels[:, None, None], 3, axis=2).astype(np.float32)
    merged, _ = hdr.merge_hdr(images, exif.equivalent_exposure_times(infos), response, align=False)
    merged = merged[..., ::-1].astype(np.float64)  # to RGB
    truth = scene()
    well_exposed = (truth > 0.05) & (truth < 10.0)
    log_ratio = np.log(merged[well_exposed] / truth[well_exposed])
    slope = np.polyfit(np.log(truth[well_exposed]), np.log(merged[well_exposed]), 1)[0]
    assert np.std(log_ratio) < 0.05 and abs(slope - 1.0) < 0.03


def test_make_hdr_from_photograph_list(tmp_path):
    files = write_bracket(tmp_path / "set")
    ws = workspace.open_ldr_files(files)
    assert ws.kind == workspace.LDR and all(item.checked for item in ws.items)
    summary = jobs.make_hdr(ws, align=False)
    target = tmp_path / "set" / "set_HDRI.hdr"
    assert summary.done == 1 and target.is_file()
    assert (tmp_path / "set" / "CRF.txt").is_file()
    assert all(item.marks[workspace.RESULT] for item in ws.items)

    # the response curve is estimated here, so only check that brighter stays brighter
    merged = imio.read_hdr(target)[..., ::-1].astype(np.float64)
    truth = scene()
    well_exposed = (truth > 0.05) & (truth < 10.0)
    assert np.corrcoef(np.log(truth[well_exposed]), np.log(merged[well_exposed]))[0, 1] > 0.97

    # second run reuses the stored response curve
    stamp = (tmp_path / "set" / "CRF.txt").stat().st_mtime_ns
    jobs.make_hdr(ws)
    assert (tmp_path / "set" / "CRF.txt").stat().st_mtime_ns == stamp


def test_merge_refuses_bad_input():
    a = np.zeros((8, 8, 3), np.uint8)
    with pytest.raises(hdr.HdrError):
        hdr.merge_hdr([a], [0.1])
    with pytest.raises(hdr.HdrError):
        hdr.merge_hdr([a, a], [0.1, 0.1])
    with pytest.raises(hdr.HdrError):
        hdr.merge_hdr([a, np.zeros((8, 9, 3), np.uint8)], [0.1, 0.2])


def test_masked_photographs_keep_exposure_and_can_be_merged(tmp_path):
    """The old program lost the exposure time of masked images when the path had a space."""
    folder = tmp_path / "my project" / "set 1"
    files = write_bracket(folder)
    mask = masking.mask_from_circle((96, 128), 64, 48, 40)
    mask_file = imio.write_image(folder.parent / "mask.png", mask)

    ws = workspace.open_ldr_files(files)
    options = jobs.MaskOptions(mask_path=mask_file, crop=True, background="white", extension=".jpg")
    summary = jobs.mask_images(ws, options)
    assert summary.done == len(files) and summary.failed == 0
    out_dir = folder / "Masked_Cropped_Images"
    masked = paths.list_files(out_dir, paths.LDR_EXTENSIONS)
    assert [p.name for p in masked] == [f"maskedCropped_Image_{i}.jpg" for i in range(1, len(files) + 1)]
    # the table model still has its exposure data (the old table lost its columns here)
    assert all(item.info.usable for item in ws.items)

    again = workspace.open_ldr_files(masked)
    assert all(item.info.usable for item in again.items)
    assert [item.info.exposure_time for item in again.items] == pytest.approx(EXPOSURES, rel=1e-3)
    assert jobs.make_hdr(again).done == 1
    assert (out_dir / "Masked_Cropped_Images_HDRI.hdr").is_file()


def test_tonemap_operators(tmp_path):
    image = (scene()[..., ::-1]).astype(np.float32)
    results = {}
    for name in hdr.TONEMAP_ALGORITHMS:
        out = hdr.tonemap(image, hdr.TonemapSettings(algorithm=name))
        assert out.shape == image.shape and out.dtype == np.uint8
        results[name] = out
    assert not np.array_equal(results["Mantiuk"], results["Drago"])  # the old code ran Drago for Mantiuk

    masked = masking.apply_mask_hdr(image, masking.mask_from_circle(image.shape, 64, 48, 30) > 0)
    out = hdr.tonemap(masked)
    assert (out[0, 0] == 255).all() and out[48, 64].max() < 255
    settings = hdr.TonemapSettings.from_dict({"algorithm": "Drago", "params": {"Drago": {"bias": "0.7", "x": 1}}})
    assert settings.algorithm == "Drago" and settings.current()["bias"] == 0.7


# --------------------------------------------------------------------------
# masking and resizing
# --------------------------------------------------------------------------
def test_mask_shapes_and_crop():
    shape = (100, 200)
    rectangle = masking.mask_from_rectangle(shape, 20, 10, 59, 39) > 0
    assert rectangle.sum() == 40 * 30
    assert masking.bounding_box(rectangle) == (10, 40, 20, 60)
    circle = masking.mask_from_circle(shape, 100, 50, 30) > 0
    assert abs(circle.sum() - np.pi * 30 ** 2) < 0.03 * np.pi * 30 ** 2
    ellipse = masking.mask_from_ellipse(shape, 50, 20, 150, 80) > 0
    assert abs(ellipse.sum() - np.pi * 50 * 30) < 0.03 * np.pi * 50 * 30
    polygon = masking.mask_from_polygon(shape, [(10, 10), (60, 10), (10, 60)]) > 0
    assert abs(polygon.sum() - 1250) < 80

    image = np.full((100, 200, 3), 50, np.uint8)
    cropped = masking.apply_mask_ldr(image, rectangle, "white", crop=True)
    assert cropped.shape == (30, 40, 3) and (cropped == 50).all()
    transparent = masking.apply_mask_ldr(image, circle, "transparent")
    assert transparent.shape == (100, 200, 4) and transparent[0, 0, 3] == 0 and transparent[50, 100, 3] == 255
    with pytest.raises(masking.MaskError):
        masking.fit_mask(rectangle, (100, 100))
    assert masking.fit_mask(rectangle, (50, 100)).shape == (50, 100)


def test_circle_through_three_points():
    cx, cy, r = masking.circle_from_three_points((15.5, 20.5), (10.5, 25.5), (5.5, 20.5))
    assert (cx, cy, r) == pytest.approx((10.5, 20.5, 5.0))
    assert masking.circle_from_two_points((0, 0), (6, 8)) == pytest.approx((3.0, 4.0, 5.0))
    with pytest.raises(masking.MaskError):
        masking.circle_from_three_points((0, 0), (1, 1), (2, 2))


def test_resizing_a_masked_hdr_does_not_invent_bright_pixels():
    image = np.full((240, 320, 3), 5.0, np.float32)
    mask = masking.mask_from_circle(image.shape, 160, 120, 100) > 0
    masked = masking.apply_mask_hdr(image, mask)

    naive = cv2.resize(masked, (118, 89), interpolation=cv2.INTER_AREA)
    leaked = (naive > 5.01) & (naive < masking.MASK_THRESHOLD)
    assert leaked.any()  # this is what the old program produced

    result = resize.resize_hdr(masked, (118, 89))
    valid = masking.hdr_valid_mask(result)
    assert 0.38 < valid.mean() < 0.44  # the circle covers 41 % of the frame
    assert np.allclose(result[valid], 5.0, atol=1e-3)
    assert (result[~valid] >= masking.MASK_THRESHOLD).all()


def test_resize_options():
    assert resize.target_size(400, 200, resize.ResizeOptions(percent=12.5)) == (50, 25)
    assert resize.target_size(400, 200, resize.ResizeOptions(width=100)) == (100, 50)
    assert resize.target_size(400, 200, resize.ResizeOptions(height=50)) == (100, 50)
    assert resize.target_size(400, 200, resize.ResizeOptions(width=30, height=70)) == (30, 70)
    assert resize.target_size(400, 200, resize.ResizeOptions(percent=50, width=30)) == (200, 100)
    assert resize.parse_number(" 12,5 % ") == 12.5 and resize.parse_number("") is None
    with pytest.raises(resize.ResizeError):
        resize.parse_number("abc")
    with pytest.raises(resize.ResizeError):
        resize.ResizeOptions().validate()


# --------------------------------------------------------------------------
# photobiology and false color
# --------------------------------------------------------------------------
@pytest.mark.parametrize("calibration", [
    Calibration(),
    Calibration(x=19.5, y=19.0, z=18.0),
    Calibration(r=1.1, g=0.9, b=1.2, x=2.0, y=3.0, z=4.0, illuminance=1.5, luminance=0.7),
])
def test_quantities_match_the_old_formulas(calibration):
    rng = np.random.default_rng(3)
    image = (10.0 ** rng.uniform(-3, 3, size=(40, 50, 3))).astype(np.float32)
    image[0:5, 0:5] = masking.MASK_SENTINEL   # masked
    image[10:12, 10:12] = 0.0                 # black
    reference = reference_chain(image, calibration)
    for key in photobiology.QUANTITIES:
        ours = photobiology.compute_quantity(image, key, calibration)
        expected = reference[key]
        assert ours.shape == expected.shape and ours.dtype == np.float32
        assert np.array_equal(np.isfinite(ours), np.isfinite(expected)), key
        both = np.isfinite(expected)
        assert np.allclose(ours[both], expected[both], rtol=2e-4, atol=1e-6), key
    assert np.isnan(photobiology.compute_quantity(image, "photopic", calibration)[0, 0])


def test_calibration_files(tmp_path):
    legacy = tmp_path / "CalibrationCoeffFile.txt"
    legacy.write_text("CalibrationCoeff_R, 1.0\nCalibrationCoeff_X, 19.5\nCalibrationCoeff_Y, 19.0\n"
                      "CalibrationCoeff_Z, 18.0\nCalibrationCoeff_Lum, 1.0\n", encoding="utf-8")
    calibration = Calibration.from_legacy_file(legacy)
    assert (calibration.x, calibration.y, calibration.z, calibration.g) == (19.5, 19.0, 18.0, 1.0)
    calibration.save(tmp_path / "c.json")
    assert Calibration.load(tmp_path / "c.json") == calibration
    assert Calibration.load(tmp_path / "missing.json").is_identity()
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    assert Calibration.load(tmp_path / "bad.json").is_identity()


def test_statistics():
    values = np.array([[1.0, 2.0, 3.0, np.nan], [4.0, 5.0, np.inf, 6.0]], np.float32)
    stats = photobiology.compute_stats(values)
    assert stats.count == 6
    assert (stats.minimum, stats.median, stats.maximum) == (1.0, 3.5, 6.0)
    assert stats.mean == pytest.approx(3.5)
    assert photobiology.compute_stats(np.full((2, 2), np.nan)).count == 0


def test_plot_settings_roundtrip_and_defaults():
    for key in photobiology.QUANTITIES:
        settings = plotsettings.default_settings(key)
        assert settings.scale == photobiology.QUANTITIES[key].scale
        again = plotsettings.PlotSettings.from_dict(settings.to_dict())
        assert again == settings
    cct = plotsettings.default_settings("cct")
    cct.title = "changed"
    plotsettings.save_settings("cct", cct)
    assert plotsettings.load_settings("cct").title == "changed"
    assert plotsettings.load_settings("photopic").ticks == [10.0, 100.0, 1000.0, 3000.0]
    # nonsense in a file is ignored, not fatal
    odd = plotsettings.PlotSettings.from_dict({"scale": "banana", "levels": "x", "title_size": "12"})
    assert odd.scale == "log" and odd.levels == 10 and odd.title_size == 12.0


def test_false_color_rendering(tmp_path):
    image = (scene(120, 160)[..., ::-1] * 100).astype(np.float32)
    image = masking.apply_mask_hdr(image, masking.mask_from_circle(image.shape, 80, 60, 55) > 0)
    calibration = Calibration()
    for key in photobiology.QUANTITIES:
        settings = plotsettings.default_settings(key)
        result = falsecolor.render(image, key, calibration, settings, path=tmp_path / "x.hdr")
        assert result.rgb.shape == image.shape and result.rgb.dtype == np.uint8
        assert result.vmax > result.vmin
        assert tuple(result.rgb[0, 0]) == (255, 255, 255)          # masked corner
        assert result.stats.count == int(np.isfinite(result.values).sum()) > 0
        assert result.hist_counts.sum() <= 100.0 + 1e-6
        bar = falsecolor.colorbar_image(result, (600, 120))
        histogram = falsecolor.histogram_image(result, (400, 300))
        assert bar.shape == (120, 600, 4) and histogram.shape == (300, 400, 4)
        if settings.discrete:
            colors = np.unique(result.rgb.reshape(-1, 3), axis=0)
            assert len(colors) <= settings.levels + 1
    saved = falsecolor.save_map(result, tmp_path / "map.jpg", with_colorbar=True)
    with Image.open(str(saved)) as picture:
        assert picture.size[0] == 160 and picture.size[1] > 120
    falsecolor.save_figure(falsecolor.colorbar_figure(result), tmp_path / "bar.svg", dpi=100)
    assert (tmp_path / "bar.svg").stat().st_size > 1000
    table = falsecolor.save_statistics(tmp_path / "s.csv", [falsecolor.stats_row(result, "folder")])
    assert table.read_text(encoding="utf-8-sig").splitlines()[0].startswith("Folder,Image,Quantity,Area,Min")


def test_a_map_that_is_mostly_one_color_says_so(tmp_path):
    values = np.linspace(1.0, 100.0, 1000, dtype=np.float32).reshape(20, 50)
    fits = plotsettings.PlotSettings(scale="linear", range_mode="min-max", vmin=0.0, vmax=200.0)
    result = falsecolor.render_values(values, "photopic", fits)
    assert result.clipped == (0.0, 0.0) and result.range_note() == ""
    narrow = plotsettings.PlotSettings(scale="linear", range_mode="min-max", vmin=0.0, vmax=20.0)
    result = falsecolor.render_values(values, "photopic", narrow, calibration=Calibration(y=19.0))
    assert result.clipped[1] == pytest.approx(80.8, abs=0.5)
    assert "81 % of the pixels are above the color range (0 to 20)" in result.range_note()
    # statistics keep small numbers and say which calibration they were made with
    row = falsecolor.stats_row(falsecolor.render_values(values * 1e-6, "photopic", fits, calibration=Calibration(y=19.0)))
    assert len(row) == len(falsecolor.STAT_COLUMNS)
    assert row[falsecolor.STAT_COLUMNS.index("Min")] == pytest.approx(1e-6, rel=1e-5)
    assert "Y 19" in row[-1]
    assert falsecolor.stats_row(result)[-1] != "none" and falsecolor.stats_row(
        falsecolor.render_values(values, "photopic", fits))[-1] == "none"


def test_preview_reports_the_size_of_the_file(tmp_path):
    big = np.full((40, 2000, 3), 5.0, np.float32)     # wider than the 1600 px shown on screen
    imio.write_image(tmp_path / "wide.hdr", big)
    rgb, is_hdr, full_size = jobs.load_preview(tmp_path / "wide.hdr")
    assert is_hdr and full_size == (40, 2000) and rgb.shape[1] == 1600 and rgb.dtype == np.uint8
    photo = write_bracket(tmp_path / "set")[0]
    rgb, is_hdr, full_size = jobs.load_preview(photo)
    assert not is_hdr and full_size == rgb.shape[:2]


def test_unusable_color_range_falls_back_to_automatic():
    values = np.linspace(1, 100, 1000, dtype=np.float32).reshape(20, 50)
    settings = plotsettings.PlotSettings(scale="log", range_mode="min-max", vmin=0.0, vmax=50.0)
    vmin, vmax, ticks = falsecolor.resolve_range(values.reshape(-1), settings)
    assert vmin > 0 and vmax > vmin and ticks is None
    settings = plotsettings.PlotSettings(scale="linear", range_mode="ticks", ticks=[5.0])
    vmin, vmax, ticks = falsecolor.resolve_range(values.reshape(-1), settings)
    assert vmax > vmin and ticks is None


def test_photograph_histograms():
    rgb = np.zeros((10, 10, 3), np.uint8)
    rgb[..., 0] = 200
    histograms, stats = preview.channel_histograms(rgb)
    assert histograms["red"][200] == pytest.approx(100.0) and histograms["green"][0] == pytest.approx(100.0)
    assert stats.mean == pytest.approx(200 * 0.212671, rel=1e-4)
    figure = preview.histogram_figure(histograms, (300, 200))
    assert falsecolor.figure_to_rgba(figure).shape == (200, 300, 4)


# --------------------------------------------------------------------------
# whole workflow on folders
# --------------------------------------------------------------------------
class Recorder(jobs.Reporter):
    def __init__(self):
        super().__init__()
        self.results, self.messages = [], []

    def result(self, value):
        self.results.append(value)

    def log(self, message, level="info"):
        self.messages.append((level, message))


def test_folder_workflow(tmp_path):
    main = tmp_path / "main folder"
    write_bracket(main / "set_2")
    write_bracket(main / "set_10", radiance=scene() * 2.0)
    (main / "empty").mkdir()
    (main / "set_10" / "notes.txt").write_text("not an image", encoding="utf-8")
    (main / "set_10" / "broken.jpg").write_bytes(b"garbage")

    ws = workspace.open_folder(main)
    assert [item.name for item in ws.items] == ["empty", "set_2", "set_10"]
    summary = jobs.make_hdr(ws, Recorder())
    assert (summary.done, summary.skipped, summary.failed) == (2, 1, 0)
    assert (main / "HDRIs" / "set_2" / "set_2_HDRI.hdr").is_file()
    assert (main / "HDRIs" / "set_10" / "set_10_HDRI.hdr").is_file()
    assert (main / "CRF.txt").is_file()
    assert ws.items[0].marks[workspace.RESULT] is False and ws.items[1].marks[workspace.RESULT] is True

    hdrs = workspace.open_folder(main / "HDRIs")
    assert jobs.tonemap_images(hdrs, hdr.TonemapSettings(algorithm="Mantiuk")).done == 2
    assert (main / "HDRIs" / "set_2" / "set_2_HDRI_Mantiuk.png").is_file()

    mask_file = imio.write_image(main / "mask.png", masking.mask_from_circle((96, 128), 64, 48, 40))
    summary = jobs.mask_images(hdrs, jobs.MaskOptions(mask_path=mask_file, target="hdr", crop=True))
    masked_root = main / "HDRIs" / "MaskedHDR_Cropped_Dirs"
    assert summary.done == 2 and (masked_root / "Masked_Cropped_HDRIs_set_2" / "maskedCropped_set_2_HDRI.hdr").is_file()

    masked = workspace.open_folder(masked_root)
    summary = jobs.resize_images(masked, resize.ResizeOptions(percent=50, extension=".hdr"))
    resized = masked_root / "ResizedHdrImages_Dirs" / "ResizedHdr_Masked_Cropped_HDRIs_set_2" / "resized_maskedCropped_set_2_HDRI.hdr"
    assert summary.done == 2 and resized.is_file()
    small = imio.read_hdr(resized)
    valid = masking.hdr_valid_mask(small)
    assert small.shape[:2] == (40, 40) and 0.6 < valid.mean() < 0.9
    assert small[valid].max() < 1e4  # nothing leaked from the masked area

    recorder = Recorder()
    summary = jobs.false_color(masked, "photopic", Calibration(), plotsettings.default_settings("photopic"), recorder)
    fcm = masked_root / "FCM_hdr"
    assert summary.done == 2 and len(recorder.results) == 2
    assert (fcm / "Masked_Cropped_HDRIs_set_10" / "maskedCropped_set_10_HDRI_Photopic.png").is_file()
    lines = (fcm / "statistics_Photopic.csv").read_text(encoding="utf-8-sig").splitlines()
    assert len(lines) == 3 and "Masked_Cropped_HDRIs_set_2" in lines[1]

    # photographs in folders: mask (keeps EXIF) and resize
    photos = workspace.open_folder(main)
    summary = jobs.mask_images(photos, jobs.MaskOptions(mask_path=mask_file, target="ldr", background="transparent"))
    assert summary.done >= 2
    out = paths.list_files(main / "Masked_Dirs" / "Masked_set_2", paths.LDR_EXTENSIONS)
    assert len(out) == len(EXPOSURES) and out[0].suffix == ".png"
    assert exif.read_exposure_info(out[0]).usable
    summary = jobs.resize_images(photos, resize.ResizeOptions(width=64, extension=".jpg"))
    out = paths.list_files(main / "ResizedImages_Dirs" / "Resized_set_2", paths.LDR_EXTENSIONS)
    assert len(out) == len(EXPOSURES) and exif.read_exposure_info(out[0]).width == 64


def test_jobs_explain_wrong_input_and_survive_bad_files(tmp_path):
    files = write_bracket(tmp_path / "set")
    photos = workspace.open_ldr_files(files)
    with pytest.raises(jobs.JobError):
        jobs.tonemap_images(photos, hdr.TonemapSettings())
    with pytest.raises(jobs.JobError):
        jobs.false_color(photos, "cct", Calibration(), plotsettings.default_settings("cct"))
    with pytest.raises(jobs.JobError):
        jobs.mask_images(photos, jobs.MaskOptions(mask_path=tmp_path / "missing.png"))

    good = imio.write_image(tmp_path / "good.hdr", (scene()[..., ::-1]).astype(np.float32))
    bad = tmp_path / "bad.hdr"
    bad.write_bytes(b"not an hdr file")
    ws = workspace.open_hdr_files([bad, good])
    with pytest.raises(jobs.JobError):
        jobs.make_hdr(ws)
    recorder = Recorder()
    summary = jobs.false_color(ws, "mp_ratio", Calibration(), plotsettings.default_settings("mp_ratio"), recorder)
    assert (summary.done, summary.failed) == (1, 1)       # the bad file does not stop the good one
    assert len(recorder.results) == 1 and any(level == "error" for level, _ in recorder.messages)
    for item in ws.items:
        item.checked = False
    with pytest.raises(jobs.JobError):
        jobs.resize_images(ws, resize.ResizeOptions(percent=50))


def test_commands_continue_after_make_hdr_without_opening_another_folder(tmp_path):
    main = tmp_path / "main"
    write_bracket(main / "a")
    write_bracket(main / "b")
    ws = workspace.open_folder(main)
    assert workspace.item_hdr_files(ws, ws.items[0]) == []
    assert len(workspace.item_photographs(ws, ws.items[0])) == len(EXPOSURES)
    assert jobs.make_hdr(ws, align=False).done == 2
    assert workspace.item_hdr_files(ws, ws.items[0]) == [main / "HDRIs" / "a" / "a_HDRI.hdr"]
    assert workspace.hdr_output_root(ws, ws.items[0]) == main / "HDRIs"
    # every later command finds the HDR images that were just made and stores
    # its results where the old folder layout expects them
    summary = jobs.false_color(ws, "photopic", Calibration(), plotsettings.default_settings("photopic"))
    assert summary.done == 2 and summary.output_folder == main / "HDRIs" / "FCM_hdr"
    assert (main / "HDRIs" / "FCM_hdr" / "a" / "a_HDRI_Photopic.jpg").is_file()
    assert (main / "HDRIs" / "FCM_hdr" / "statistics_Photopic.csv").is_file()
    assert jobs.tonemap_images(ws, hdr.TonemapSettings()).done == 2
    assert (main / "HDRIs" / "a" / "a_HDRI_Reinhard.png").is_file()
    mask_file = imio.write_image(tmp_path / "mask.png", masking.mask_from_circle((96, 128), 64, 48, 40))
    assert jobs.mask_images(ws, jobs.MaskOptions(mask_path=mask_file, target="hdr", crop=True)).done == 2
    assert (main / "HDRIs" / "MaskedHDR_Cropped_Dirs" / "Masked_Cropped_HDRIs_a"
            / "maskedCropped_a_HDRI.hdr").is_file()
    assert jobs.resize_images(ws, resize.ResizeOptions(percent=50, extension=".hdr")).done == 2
    assert (main / "HDRIs" / "ResizedHdrImages_Dirs" / "ResizedHdr_a" / "resized_a_HDRI.hdr").is_file()
    assert all(item.marks[workspace.RESULT] for item in ws.items)
    assert list(ws.result_columns) == [workspace.RESULT]


def test_photograph_list_continues_with_its_merged_hdr(tmp_path):
    files = write_bracket(tmp_path / "set")
    ws = workspace.open_ldr_files(files)
    with pytest.raises(jobs.JobError):
        jobs.false_color(ws, "cct", Calibration(), plotsettings.default_settings("cct"))
    assert jobs.make_hdr(ws, align=False).done == 1
    merged = tmp_path / "set" / "set_HDRI.hdr"
    assert workspace.item_hdr_files(ws) == [merged] == workspace.item_hdr_files(ws, ws.items[0])
    seen = []

    class Collect(jobs.Reporter):
        def result(self, value):
            seen.append(value)

    summary = jobs.false_color(ws, "cct", Calibration(), plotsettings.default_settings("cct"), Collect(), save=True)
    assert summary.done == 1 and seen[0].path == merged
    assert (tmp_path / "set" / "FCM_hdr" / "set_HDRI_CCT.jpg").is_file()
    assert jobs.tonemap_images(ws, hdr.TonemapSettings(algorithm="Drago")).done == 1
    assert (tmp_path / "set" / "set_HDRI_Drago.png").is_file()


def test_hdr_list_saves_maps_only_when_asked(tmp_path):
    file = imio.write_image(tmp_path / "a.hdr", (scene()[..., ::-1] * 50).astype(np.float32))
    ws = workspace.open_hdr_files([file])
    settings = plotsettings.default_settings("melanopic")
    assert jobs.false_color(ws, "melanopic", Calibration(), settings).done == 1
    assert not (tmp_path / "FCM_hdr").exists()
    assert jobs.false_color(ws, "melanopic", Calibration(), settings, save=True).done == 1
    assert (tmp_path / "FCM_hdr" / "a_Melanopic.jpg").is_file()
    assert (tmp_path / "FCM_hdr" / "statistics_Melanopic.csv").is_file()


def test_recalculating_the_response_keeps_the_previous_curve(tmp_path):
    main = tmp_path / "main"
    write_bracket(main / "a")
    ws = workspace.open_folder(main)
    jobs.make_hdr(ws, align=False)
    first = (main / "CRF.txt").read_bytes()
    jobs.make_hdr(ws, align=False)                           # uses CRF.txt: nothing is replaced
    assert not list(main.glob("CRF_before_*.txt"))
    jobs.make_hdr(ws, recompute_response=True, align=False)  # replaces CRF.txt: the old one is kept
    kept = list(main.glob("CRF_before_*.txt"))
    assert len(kept) == 1 and kept[0].read_bytes() == first


def test_hdr_cache_reads_a_file_once_and_notices_changes(tmp_path):
    file = imio.write_image(tmp_path / "a.hdr", np.full((8, 8, 3), 2.0, np.float32))
    cache = jobs.HdrCache()
    first = cache.read(file)
    assert cache.read(file) is first
    result = jobs.render_file(file, "photopic", Calibration(), plotsettings.default_settings("photopic"), cache)
    assert result.stats.count == 64
    before = file.stat()
    imio.write_image(file, np.full((8, 9, 3), 3.0, np.float32))
    os.utime(file, ns=(before.st_atime_ns, before.st_mtime_ns + 10 ** 9))    # a fast computer writes both in one instant
    assert cache.read(file).shape == (8, 9, 3)
    rgb, is_hdr, full_size = jobs.load_preview(file, cache)
    assert is_hdr and full_size == (8, 9)


def test_round_tick_values():
    assert falsecolor.nice_ticks(10, 3000, "log", ends=True) == [10, 30, 100, 300, 1000, 3000]
    assert falsecolor.nice_ticks(171.0, 88000.0, "log") == [300, 1000, 3000, 10000, 30000]
    assert falsecolor.nice_ticks(1000, 10000, "log") == [1000, 2000, 5000, 10000]
    assert falsecolor.nice_ticks(0.02, 180000.0, "log") == [0.1, 1, 10, 100, 1000, 10000, 100000]
    assert len(falsecolor.nice_ticks(1e-9, 1e9, "log")) <= 8
    assert falsecolor.nice_ticks(3000, 10000, "linear", target=8) == [3000 + 1000 * i for i in range(8)]
    assert falsecolor.nice_ticks(137.2, 8412.7, "log") == [200, 500, 1000, 2000, 5000]
    assert falsecolor.nice_ticks(0, 255) == [0, 50, 100, 150, 200, 250]
    narrow = falsecolor.nice_ticks(5401.0, 5402.0, "log")     # less than a decade: linear steps
    assert 3 <= len(narrow) <= 8 and narrow[0] >= 5401 and narrow[-1] <= 5402
    assert falsecolor.nice_ticks(1, 1) == [1, 1]
    # the default photopic map fits its range to the image and labels it with round values
    values = np.geomspace(137.2, 8412.7, 2000, dtype=np.float32).reshape(40, 50)
    result = falsecolor.render_values(values, "photopic", plotsettings.default_settings("photopic"))
    assert result.ticks is None and result.range_note() == ""
    assert result.tick_values() == [200, 500, 1000, 2000, 5000]
    assert falsecolor.colorbar_image(result, (600, 110)).shape == (110, 600, 4)


def test_cancel_stops_a_job(tmp_path):
    main = tmp_path / "main"
    for name in ("a", "b", "c"):
        write_bracket(main / name)

    class CancelAfterFirst(jobs.Reporter):
        def item(self, index):
            self.cancel()

    summary = jobs.make_hdr(workspace.open_folder(main), CancelAfterFirst())
    assert summary.cancelled and summary.done == 1


# --------------------------------------------------------------------------
# the user's sample data (skipped when it is not available)
# --------------------------------------------------------------------------
def _sample_dir():
    candidates = [os.environ.get("OPICMAP_SAMPLE_DATA"), locate.SAMPLE_DATA]
    for candidate in candidates:
        if candidate and (Path(candidate) / "Captures" / "20210115_14h32m_24").is_dir():
            return Path(candidate)
    return None


SAMPLES = _sample_dir()
needs_samples = pytest.mark.skipif(SAMPLES is None, reason="sample data folder not found")


@needs_samples
def test_sample_bracket_reproduces_the_old_hdr():
    captures = SAMPLES / "Captures"
    infos = workspace.usable_photographs(captures / "20210115_14h32m_24")
    assert len(infos) == 9 and infos[0].path.name == "Image_9.jpg"
    images = [imio.read_ldr(info.path, info.orientation) for info in infos]
    merged, _ = hdr.merge_hdr(images, exif.equivalent_exposure_times(infos), hdr.load_response(captures / "CRF.txt"))
    old_file = captures / "HDRIs" / "20210115_14h32m_24" / "hdrDebevec.hdr"
    if not old_file.is_file():
        pytest.skip("old HDR result not present")
    old = imio.read_hdr(old_file)
    both = (old > 1e-4) & (merged > 1e-4)
    ratio = merged[both] / old[both]
    assert abs(np.median(ratio) - 1.0) < 0.02
    assert np.mean(np.abs(ratio - 1.0)) < 0.03


@needs_samples
def test_sample_camera_orientation_matches_opencv():
    photo = SAMPLES / "MaskCircle" / "IMG_6005.JPG"
    if not photo.is_file():
        pytest.skip("photo not present")
    assert np.array_equal(imio.read_ldr(photo), cv2.imread(str(photo)))


# --------------------------------------------------------------------------
# color bar, histogram and box plot
# --------------------------------------------------------------------------
def _ratio_result(**changes):
    values = np.random.default_rng(1).normal(1.0, 0.1, (60, 80)).astype(np.float32)
    settings = plotsettings.default_settings("mp_ratio")
    for name, value in changes.items():
        setattr(settings, name, value)
    return falsecolor.render_values(values, "mp_ratio", settings)


def test_lines_between_steps_never_cover_a_smooth_color_bar():
    """With 256 colors the lines used to paint the whole bar black."""
    result = _ratio_result(discrete=False, draw_edges=True, edge_color="#000000", range_mode="auto")
    thick = int(falsecolor.colorbar_thickness(result))
    bar = falsecolor.colorbar_image(result, (400, thick))[:, :, :3].astype(int)
    colorful = (bar.max(axis=2) - bar.min(axis=2)) > 60
    assert colorful.sum() > 1500


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
@pytest.mark.parametrize("label_size", [6.0, 13.0, 24.0])
def test_color_bar_is_complete_at_its_own_thickness(orientation, label_size):
    result = _ratio_result(orientation=orientation, label_size=label_size, title_size=label_size + 2)
    thick = int(np.ceil(falsecolor.colorbar_thickness(result)))
    size = (700, thick) if orientation == "horizontal" else (thick, 700)
    picture = falsecolor.colorbar_image(result, size)[:, :, :3]
    border = np.concatenate([picture[0], picture[-1], picture[:, 0], picture[:, -1]])
    assert (border == 255).all()          # nothing touches the edge, so nothing is cut off


def test_saved_map_has_its_color_bar_even_with_old_settings():
    old = {"map_with_colorbar": False, "palette": "viridis"}      # an old settings file
    settings = plotsettings.PlotSettings.from_dict(old, base=plotsettings.default_settings("mp_ratio"))
    assert settings.palette == "viridis" and settings.colorbar_in_saved_map


def test_histogram_and_box_plot_settings():
    plain = falsecolor.histogram_image(_ratio_result(), (320, 220))
    for changes in ({"show_boxplot": False}, {"show_histogram": False}, {"hist_y": "number of pixels"},
                    {"hist_y_log": True}, {"hist_fill": "single color"}, {"hist_range": "data"},
                    {"show_mean": False}, {"show_median_label": False}, {"box_fill": "#FF0000"}, {"box_size": 30.0},
                    {"box_whiskers": "minimum to maximum"}, {"background": "#FFFFE0"},
                    {"hist_y_title": False},
                    {"show_histogram": False, "show_boxplot": False}):
        picture = falsecolor.histogram_image(_ratio_result(**changes), (320, 220))
        assert picture.shape == plain.shape and not np.array_equal(picture, plain), changes
    assert _ratio_result(box_whiskers="minimum to maximum").whiskers == pytest.approx(
        (_ratio_result().stats.minimum, _ratio_result().stats.maximum))
    low, high = _ratio_result(box_whiskers="5 to 95 %").whiskers
    assert low == pytest.approx(1.0 - 0.1645, abs=0.02) and high == pytest.approx(1.0 + 0.1645, abs=0.02)


def test_result_folders_are_not_listed_as_series(tmp_path):
    for name in ("series_1", "series_2", "HDRIs", "FCM_hdr", "Masked_Dirs"):
        (tmp_path / name).mkdir()
    assert [item.name for item in workspace.open_folder(tmp_path).items] == ["series_1", "series_2"]


def test_hdr_images_are_named_after_their_folder(tmp_path):
    files = write_bracket(tmp_path / "2.14")                 # a dot in the name is not a file extension
    ws = workspace.open_ldr_files(files)
    assert jobs.make_hdr(ws, align=False).outputs == [tmp_path / "2.14" / "2.14_HDRI.hdr"]
    assert workspace.Item(tmp_path / "2.14" / "2.14_HDRI.hdr").title == "2.14_HDRI.hdr"
    summary = jobs.save_all_maps(ws, Calibration(), {key: plotsettings.default_settings(key)
                                                     for key in photobiology.QUANTITIES})
    assert summary.done == 1 and (tmp_path / "2.14" / "FCM_hdr" / "2.14_HDRI_Photopic.jpg").is_file()
    # masked copies are stored beside an HDR image and are not mistaken for it
    shutil.copy(tmp_path / "2.14" / "2.14_HDRI.hdr", tmp_path / "2.14" / "maskedCropped_2.14_HDRI.hdr")
    shutil.copytree(tmp_path / "2.14", tmp_path / "Office")  # still found when the folder gets another name
    moved = workspace.open_ldr_files(paths.list_files(tmp_path / "Office", paths.LDR_EXTENSIONS))
    assert workspace.item_hdr_files(moved) == [tmp_path / "Office" / "2.14_HDRI.hdr"]


def test_hdr_images_with_the_earlier_file_name_still_work(tmp_path):
    def write(file):
        return imio.write_image(file, (scene()[..., ::-1] * 50).astype(np.float32))

    items = workspace.open_hdr_files(["/data/a/hdrDebevec.hdr", "/data/b/other.hdr"]).items
    assert [item.title for item in items] == ["a / hdrDebevec.hdr", "other.hdr"]
    main = tmp_path / "main"
    files = write_bracket(main / "a")
    made = main / "HDRIs" / "a"
    earlier = write(made / "hdrDebevec.hdr")
    before = earlier.read_bytes()
    ws = workspace.open_folder(main)
    assert workspace.item_hdr_files(ws, ws.items[0]) == [earlier]
    # made again: the new file counts, the earlier one is kept as it was, and no scene is treated twice
    recorder = Recorder()
    assert jobs.make_hdr(ws, recorder, align=False).done == 1
    assert workspace.item_hdr_files(ws, ws.items[0]) == [made / "a_HDRI.hdr"]
    assert earlier.read_bytes() == before
    assert any("hdrDebevec.hdr" in text for _level, text in recorder.messages)
    jobs.false_color(ws, "photopic", Calibration(), plotsettings.default_settings("photopic"))
    assert [f.name for f in (main / "HDRIs" / "FCM_hdr" / "a").iterdir()] == ["a_HDRI_Photopic.jpg"]
    masked = tmp_path / "Masked_Cropped_HDRIs_a"
    for name in ("maskedCropped_hdrDebevec.hdr", "maskedCropped_a_HDRI.hdr", "other.hdr"):
        write(masked / name)
    assert [file.name for file in workspace.hdr_files(masked)] == ["maskedCropped_a_HDRI.hdr", "other.hdr"]
    # images of other scenes in the same folder do not hide it
    write(tmp_path / "mixed" / "hdrDebevec.hdr")
    write(tmp_path / "mixed" / "b_HDRI.hdr")
    assert len(workspace.hdr_files(tmp_path / "mixed")) == 2
    # the same for a list of photographs
    earlier = write(main / "a" / "hdrDebevec.hdr")
    photographs = workspace.open_ldr_files(files)
    assert workspace.item_hdr_files(photographs) == [earlier]
    assert jobs.make_hdr(photographs, align=False).done == 1
    assert workspace.item_hdr_files(photographs) == [main / "a" / "a_HDRI.hdr"]


# --------------------------------------------------------------------------
# masked photographs: transparent parts hold no data
# --------------------------------------------------------------------------
def _disk(height: int, width: int, radius: float) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width]
    return (x - width / 2.0) ** 2 + (y - height / 2.0) ** 2 < radius ** 2


def _masked_bracket(folder, kept: np.ndarray, hidden: int = 255):
    """A bracket of transparent PNG files. ``hidden`` is the level stored under the transparent parts."""
    files = write_bracket(folder, extension=".png")
    for file in files:
        info = exif.read_exposure_info(file)
        image = np.dstack([imio.read_ldr(file), np.where(kept, 255, 0).astype(np.uint8)])
        image[~kept, :3] = hidden
        imio.write_ldr(file, image, exif.build_exif_bytes(info))
    return files


def test_transparency_is_read_from_every_kind_of_png(tmp_path):
    kept = _disk(20, 30, 8)
    alpha = np.where(kept, 255, 0).astype(np.uint8)
    color = np.full((20, 30, 3), (10, 120, 200), np.uint8)
    Image.fromarray(np.dstack([color, alpha])).save(tmp_path / "rgba.png")
    Image.fromarray(np.dstack([color[..., 1], alpha])).save(tmp_path / "gray.png")
    palette = Image.fromarray(np.where(kept, 1, 0).astype(np.uint8), mode="P")
    palette.putpalette([255, 255, 255, 10, 120, 200] + [0] * 762)
    palette.save(tmp_path / "palette.png", transparency=0)
    cv2.imwrite(str(tmp_path / "deep.png"), np.dstack([color[..., ::-1], alpha]).astype(np.uint16) * 257)
    for name in ("rgba.png", "gray.png", "palette.png", "deep.png"):
        image, found = imio.read_photograph(tmp_path / name)
        assert image.shape == (20, 30, 3) and image.dtype == np.uint8 and np.array_equal(found, kept), name
        assert image[10, 15].tolist() == ([120] * 3 if name == "gray.png" else [200, 120, 10]), name
    Image.fromarray(np.dstack([color, np.full((20, 30), 255, np.uint8)])).save(tmp_path / "opaque.png")
    Image.fromarray(color).save(tmp_path / "plain.jpg")
    assert imio.read_photograph(tmp_path / "opaque.png")[1] is None
    assert imio.read_photograph(tmp_path / "plain.jpg")[1] is None


def test_transparent_parts_are_left_out_of_hdr_maps_and_statistics(tmp_path):
    kept = _disk(96, 128, 40)
    results = []
    for hidden in (255, 0):                                  # what is stored under the transparent parts must not matter
        folder = tmp_path / f"masked_{hidden}"
        ws = workspace.open_ldr_files(_masked_bracket(folder, kept, hidden))
        merged = imio.read_hdr(jobs.make_hdr(ws).outputs[0])
        assert np.array_equal(masking.hdr_valid_mask(merged), kept)
        results.append(merged)
    assert np.array_equal(results[0], results[1])

    values = photobiology.compute_quantity(results[0], "melanopic")
    assert np.array_equal(np.isfinite(values), kept)
    assert photobiology.compute_stats(values).count == kept.sum()

    whole = [imio.read_ldr(f) for f in write_bracket(tmp_path / "whole", extension=".png")]
    response = hdr.load_response(tmp_path / "masked_255" / "CRF.txt")
    expected, _ = hdr.merge_hdr(whole, EXPOSURES, response)
    assert np.allclose(results[0][kept], expected[kept], rtol=0.02, atol=0.02 * float(expected.max()))   # .hdr rounding


def test_one_masked_photograph_masks_the_hdr_image():
    images = [np.full((60, 60, 3), level, np.uint8) for level in (40, 90, 160)]
    kept = _disk(60, 60, 25)
    merged, _ = hdr.merge_hdr(images, [0.1, 0.4, 1.6], np.ones((256, 1, 3), np.float32), kept=[None, kept, None])
    assert np.array_equal(masking.hdr_valid_mask(merged), kept)
    with pytest.raises(hdr.HdrError, match="masked"):
        hdr.merge_hdr(images, [0.1, 0.4, 1.6], kept=[None, np.zeros((60, 60), bool), None])


def test_histogram_of_a_photograph_leaves_out_transparent_parts():
    kept = _disk(40, 50, 15)
    image = np.dstack([np.full((40, 50, 3), 100, np.uint8), np.where(kept, 255, 0).astype(np.uint8)])
    image[~kept, :3] = 255
    histograms, stats = preview.channel_histograms(image)
    assert stats.count == kept.sum() and stats.maximum == pytest.approx(100.0, abs=0.01)
    assert histograms["red"][100] == pytest.approx(100.0) and histograms["red"][255] == 0
    image[..., 3] = 0                                        # nothing left: no numbers, but no error either
    assert preview.channel_histograms(image)[1].count == 0


def test_resize_and_a_second_mask_keep_the_transparent_parts(tmp_path):
    kept = _disk(96, 128, 40)
    ws = workspace.open_ldr_files(_masked_bracket(tmp_path / "set", kept))
    resized = jobs.resize_images(ws, resize.ResizeOptions(percent=50, extension=".jpg")).outputs
    assert all(file.suffix == ".png" for file in resized)    # a .jpg cannot store transparency
    image, small = imio.read_photograph(sorted(resized)[2])
    assert image.shape == (48, 64, 3) and abs(small.mean() - kept.mean()) < 0.02
    level = imio.read_ldr(ws.items[2].path)[kept].max()
    assert image[small].max() <= level + 1                   # no white edge from the hidden pixels

    left = np.zeros((96, 128), np.uint8)
    left[:, :64] = 255
    cv2.imwrite(str(tmp_path / "left.png"), left)
    options = jobs.MaskOptions(mask_path=tmp_path / "left.png")
    assert (options.background, options.extension) == ("transparent", ".png")
    masked = jobs.mask_images(ws, options).outputs
    assert np.array_equal(imio.read_photograph(masked[0])[1], kept & (left > 0))


def test_tone_mapped_picture_of_a_masked_image_is_transparent(tmp_path):
    kept = _disk(96, 128, 40)
    ws = workspace.open_ldr_files(_masked_bracket(tmp_path / "set", kept))
    jobs.make_hdr(ws)
    picture = jobs.tonemap_images(ws, hdr.TonemapSettings()).outputs[0]
    assert np.array_equal(imio.read_photograph(picture)[1], kept)
    shown, is_hdr, _size = jobs.load_preview(tmp_path / "set" / "set_HDRI.hdr")
    assert is_hdr and np.array_equal(shown[..., 3] > 0, kept)


MOVING_TIMES = (0.05, 0.1, 0.2, 0.4, 0.8)


def _textured_exposures(shifts, radius: float):
    """Photographs of one textured scene by a fisheye lens on a camera that moved between the exposures."""
    blocks = np.random.default_rng(3).random((30, 40)).astype(np.float32)
    texture = cv2.GaussianBlur(cv2.resize(blocks, (400, 300), interpolation=cv2.INTER_NEAREST), (0, 0), 0.8)
    texture = (texture - texture.min()) / (texture.max() - texture.min())
    texture = (0.02 + texture)[..., None] * np.float32([0.8, 1.0, 0.9])
    texture[~_disk(300, 400, radius)] = 0.0                  # black around the circle of the lens
    images = []
    for seconds, (dx, dy) in zip(MOVING_TIMES, shifts):
        moved = cv2.warpAffine(texture, np.float32([[1, 0, dx], [0, 1, dy]]), (400, 300))
        images.append((np.clip(moved * seconds, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8))
    return images


@pytest.mark.parametrize("radius", [90.0, 1000.0])           # a small circle on a black frame; a full frame
def test_alignment_is_not_misled_by_a_black_frame(radius):
    still = _textured_exposures([(0, 0)] * 5, radius)
    assert alignment.find_shifts(still, MOVING_TIMES) == [(0, 0)] * 5
    moves = [(3, -2), (0, 0), (0, 0), (-4, 5), (1, 0)]
    moved = _textured_exposures(moves, radius)
    assert alignment.find_shifts(moved, MOVING_TIMES) == [(-dx, -dy) for dx, dy in moves]
    order = [3, 0, 4, 2, 1]                                  # the files need not be sorted; the middle exposure stays
    assert alignment.find_shifts([moved[i] for i in order], [MOVING_TIMES[i] for i in order]) == [
        (-moves[i][0], -moves[i][1]) for i in order]


def test_alignment_with_masked_photographs():
    moves = [(3, -2), (0, 0), (0, 0), (-4, 5), (1, 0)]
    images = _textured_exposures(moves, 1000.0)
    kept = _disk(300, 400, 80.0)
    for image in images:
        image[~kept] = 255                                   # a mask that stays while the scene moves
    aligned, masks = alignment.align(images, MOVING_TIMES, [kept] * 5)
    still = _textured_exposures([(0, 0)] * 5, 1000.0)
    valid = np.logical_and.reduce(masks)
    assert 0.8 * kept.sum() < valid.sum() < kept.sum()       # the masks moved with their photographs
    for image, wanted in zip(aligned, still):
        assert np.abs(image[valid].astype(int) - wanted[valid].astype(int)).max() <= 1


def test_nothing_is_shifted_when_nothing_can_be_compared():
    flat = [np.full((80, 100, 3), level, np.uint8) for level in (0, 3, 120, 255)]
    assert alignment.find_shifts(flat, (0.1, 0.2, 0.4, 0.8)) == [(0, 0)] * 4
    assert alignment.find_shifts([image * 0 for image in flat], (0.1, 0.2, 0.4, 0.8)) == [(0, 0)] * 4


def test_photographs_of_the_users_test_scene(tmp_path):
    """The masked photographs in the folder "test scene", when it is there."""
    source = locate.TEST_SCENE
    infos = workspace.usable_photographs(source) if source.is_dir() else []
    if len(infos) < 2:
        pytest.skip("no photographs in the folder 'test scene'")
    folder = tmp_path / source.name
    folder.mkdir()
    for info in infos:
        (folder / info.path.name).write_bytes(info.path.read_bytes())
    pairs = [imio.read_photograph(info.path, info.orientation) for info in infos]
    kept = np.logical_and.reduce([np.ones(image.shape[:2], bool) if mask is None else mask for image, mask in pairs])
    merged = imio.read_hdr(jobs.make_hdr(workspace.open_ldr_files(paths.list_files(folder, paths.LDR_EXTENSIONS))).outputs[0])
    valid = masking.hdr_valid_mask(merged)
    assert not (valid & ~kept).any() and valid.sum() >= 0.9 * kept.sum()
    for key in ("photopic", "melanopic"):
        assert photobiology.compute_stats(photobiology.compute_quantity(merged, key)).count == valid.sum()


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_saved_maps_keep_masked_parts_transparent(tmp_path, orientation):
    kept = _disk(96, 128, 40)
    image = np.full((96, 128, 3), 0.5, np.float32) * np.linspace(1, 9, 128, dtype=np.float32)[None, :, None]
    settings = plotsettings.PlotSettings.from_dict({"masked_color": "#787878", "orientation": orientation})   # an old file
    result = falsecolor.render(np.where(kept[..., None], image, np.float32(masking.MASK_SENTINEL)), "photopic",
                               Calibration(), settings, path="/data/room.hdr")
    assert result.masked and result.file_name() == "room_Photopic.png"
    for with_bar in (True, False):
        picture = Image.open(falsecolor.save_map(result, tmp_path / "map.png", with_bar))
        assert picture.mode == "RGBA"
        alpha = np.asarray(picture)[..., 3]
        assert np.array_equal(alpha[:96, :128] > 0, kept)
        assert (alpha[96:] == 255).all() and (alpha[:, 128:] == 255).all()          # the color bar is not transparent
    photo = np.asarray(Image.open(falsecolor.save_map(result, tmp_path / "map.jpg")).convert("RGB"))
    assert photo[:8, :8].min() > 245                          # a .jpg cannot be transparent: white, not gray

    whole = falsecolor.render(image, "photopic", Calibration(), settings, path="/data/room.hdr")
    assert not whole.masked and whole.file_name() == "room_Photopic.jpg"
    assert Image.open(falsecolor.save_map(whole, tmp_path / "whole.png")).mode == "RGB"


def test_save_all_maps_and_report_of_a_masked_image(tmp_path):
    from opicmap.core import report

    kept = _disk(96, 128, 40)
    ws = workspace.open_ldr_files(_masked_bracket(tmp_path / "set", kept))
    merged = jobs.make_hdr(ws).outputs[0]
    looks = {key: plotsettings.default_settings(key) for key in photobiology.QUANTITIES}
    maps = [file for file in jobs.save_all_maps(ws, Calibration(), looks).outputs if file.suffix != ".csv"]
    assert len(maps) == 7 and all(file.suffix == ".png" for file in maps)
    assert all(np.array_equal(imio.read_photograph(file)[1][:96, :128], kept) for file in maps)

    page = report.make_page(merged, imio.read_hdr(merged), Calibration(), looks, report.ReportOptions())
    assert (page.picture[~kept] == 255).all()                 # as white as the paper
    assert all((result.rgb_on("#FFFFFF")[~kept] == 255).all() for result in page.results)
    figure = report._figures(page, report.ReportOptions())[0].figure
    shown = [axes.images[0].get_array() for axes in figure.axes if axes.images]
    pictures = [array for array in shown if abs(array.shape[1] / array.shape[0] - 128 / 96) < 0.02]
    assert len(pictures) == 5 and all((array[:4, :4] == 255).all() for array in pictures)
