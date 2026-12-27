# Development

## Layout of the code

```
run_app.py            starts the program
opicmap/core/           all image processing; never imports Qt; can be used from a script
    imio, exif        reading and writing images and exposure data
    hdr, alignment    merge, camera response, tone mapping; shifting the photographs onto each other
    masking, resize   masks and resizing, aware of masked pixels
    photobiology      the quantities and the calibration
    falsecolor        map, color bar, histogram, statistics
    plotsettings      one description of every plot option (it also builds the dialog)
    shapes, meter     areas and mask shapes; calibration with a light meter
    eye               light at the eye from a fisheye image
    compare, report   two images side by side; the PDF report
    project           saving and opening the state of the work
    guide             the instructions: what can be done in which situation
    workspace, jobs   what is open, and the commands that run over it
opicmap/gui/          the window: ribbon, icons, canvases, dialogs, background threads
```

Adding a command means one function in `opicmap/core`, one test, and one line in the ribbon.

## Tests

```
python -m pip install -r requirements.txt pytest openpyxl
python -m pytest tests          113 automatic checks, about half a minute
python tests/selftest.py        uses every command once in the real window
```

The checks cover merge, alignment, exposure data, masks, resizing, the photobiology formulas,
color bar, histogram, box plot, shapes, light at the eye, comparing, reports, projects, the
instructions, the folder workflow, bad files and cancelling. Two need a sample series and are
skipped without it. One runs the self-test against a stand-in for Qt (`tests/fakeqt`), so it
works without a screen.

The self-test builds small photographs in a temporary folder. It writes `selftest_report.txt`
and pictures of the window in `selftest_screens`. Photographs in a folder `test scene` are used
too: the test checks that their masked (transparent) parts are left out.

## OpicMap.exe

`.github/workflows/build.yml` runs all checks on Windows after every change and builds
`OpicMap.exe`. A tag publishes it:

```
git tag v1.0
git push origin v1.0
```

To build it on your own Windows computer:

```
python -m pip install -r requirements.txt openpyxl pyinstaller
pyinstaller --noconfirm packaging/OpicMap.spec
```

The result is `dist/OpicMap.exe`. `OpicMap.exe --check` writes every kind of file once and ends
with an error when a library is missing in it.
