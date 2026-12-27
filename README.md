# OpicMap: Visual and Non-Visual Light Analysis

Version 1.0

OpicMap makes HDR images from bracketed photographs and draws false-color maps of
photopic and melanopic quantities, their ratio, color temperature and the color
channels. It also measures areas and the light at the eye, compares two images and
makes PDF reports.

## Start

**With OpicMap.exe (Windows, no Python needed)**

1. Download `OpicMap.exe` from the [latest release](../../releases/latest).
2. Double-click it. The first start takes a few seconds.
3. Windows may say that the publisher is unknown, because the program is not signed. Choose
   *More info* and *Run anyway*.

Help, *Desktop shortcut* puts the icon on the desktop. Your settings are kept in
`%LOCALAPPDATA%\OpicMap`, or in a folder `settings` next to the .exe when you make one.

**With the source code**

You need Python 3 (made and tested with 3.13), for example Anaconda.

1. Download the code (*Code*, *Download ZIP*) and unpack it.
2. On Windows, double-click `Install OpicMap.bat` once. It installs only the libraries that
   are missing and puts the OpicMap icon on the desktop. From then on, double-click that icon,
   or `OpicMap.bat`.
3. Or type `python -m pip install -r requirements.txt` and then `python run_app.py`.

The `.bat` files use the Python on the Windows search path, else Anaconda or
Miniconda in its usual folder. To choose the Python yourself, open the Anaconda
Prompt in this folder and type `python run_app.py --shortcut`.

## How the window works

- **Start page.** Four ways to begin: photographs, a main folder, HDR images, or a
  saved project. You can also drop files or folders anywhere on the window.
- **Ribbon.** All commands are icons in the tabs File, HDRI, Mask, Maps,
  Analysis, Plot Settings, Export, View and Help. *Ribbon size* at the top right switches
  between large icons, small icons and only the tab names.
- **Instruction line.** Under the ribbon: what can be done now, with buttons for it.
  It follows the open tab, the image, the shape you draw and the command that has
  just finished.
- **Canvases.** One tab for the photograph, one for the HDR image, and a new tab
  for every map you open, named after the map. The small x closes a map.
- **Image list.** Shown while you choose images, hidden beside a map. *Images*
  (or F2) shows or hides it. The box next to it picks the image to look at.
- **Side panel** (F3): color range, statistics, measured areas, histogram and box
  plot. Drag its left edge to make it wider or narrower.
- **Theme** (View): light or dark window. Saved files keep the colors of the plot
  settings in both themes.
- **Start over** (File) empties the window. It deletes no file.

The steps: import photographs, make the HDR image, **import the HDR image for the
analysis** (the app asks after Make HDR and does it for you), click a map in the
Maps tab, and save the results in the Export tab. Help, *Quick guide* (F1) has the same on
one page.

### Maps

- Clicking a map only shows it. The *Export* tab saves it.
- The color bar is part of the canvas. It gets its room first, so it is complete
  at every window size, and it is always part of a saved map.
- **Plot Settings** tab: *Fit range* spans the colors over the image on screen, *Fixed
  range* uses one scale for every image. *All settings* opens a window with two
  groups. *All plots* (text and background, color bar, ticks and numbers, histogram, box
  plot, saving) is one look for every map. *One map* (title and range, colors of the map)
  belongs to the map you choose there. The preview at the right follows every change. The font list shows up to 29 fonts for
  charts and publications: those of them that your computer has.

### Masks

Choose a shape in the Mask tab and draw it. Then drag inside it to move it, or drag a
white square to change its size; the arrow keys move it by one pixel, with Shift by ten.
*Save mask* stores it, and the shape stays so that you can adjust it again. *Apply mask*
cuts the ticked images. Choosing another shape removes the one on the image.

**Masked parts are left out everywhere:** the HDR image, the maps and their color range,
statistics, histograms, measured areas, light at the eye, comparisons and reports. On
screen they look like the space around the image; the line above the image says how much
of it has data. In saved maps they are transparent, in the report they are white. In photographs, *transparent* means masked (*Apply mask* saves such PNG
files; those of other programs work too). When you choose black or white for the removed
parts instead, they count as real dark or bright pixels.

### Analysis

- **Areas:** draw a rectangle, circle or polygon on a map. The statistics, the histogram
  and the box plot then show this area. Click another area, or its row in the table, to
  see that one; click beside the areas (or the row *Whole image*) to see the whole image
  again. *Clear* removes all areas. The colors and the axis stay those of the map, so
  areas can be compared. All maps of the image share the areas. *Save histogram* saves
  the one on screen; *Save statistics*, *Save all maps* and the report include all areas.
- **Light at the eye:** illuminance, equivalent melanopic lux, melanopic EDI and DER
  from a fisheye HDR image taken at the position of the eye. The yellow circle has to
  follow the edge of the fisheye view; the app proposes one when it finds the edge.
  Choose the projection from the data sheet of the lens. Parts of the view outside the
  image count as dark, and overexposed or masked spots make the result too low.
- **With a light meter:** type what a spot meter showed for the measured areas, or
  what a lux meter showed at the lens. The app multiplies the luminance coefficient by
  one factor so that the maps agree. It corrects the level, not the color.
- **Two images:** the same map of two HDR images on one color scale, with the
  difference (B - A) or the ratio (B / A) and a table.

Melanopic EDI = 0.9058 x equivalent melanopic lux. The recommended values in the app
(at least 250 lx during the day, at most 10 lx in the three hours before bed) are the
consensus of Brown et al. (PLOS Biology, 2022).

### Export

- **PDF report:** one page per image with the picture, the maps you choose, statistics
  and calibration. It needs no analysis; measured areas and light at the eye are added
  when there are any. A long table of areas gets a page of its own.
- **Save this map** saves the one on screen. **Save all maps** saves all seven maps of
  every ticked image and one table with all statistics, whatever is open on screen.
- **From the map on screen:** the color bar, the histogram with the box plot, the
  statistics, and *View*: the canvas as it is on screen, with a white background instead
  of the gray one.

### Projects

*Save project* writes one small `.opicmap` file with the images that are open, the
ticks, maps, areas, fisheye circles, calibration and plot settings. It holds the places
of the images, not the images. If you move a folder together with its project file, the
project still opens. Opening a project puts its calibration and plot settings in use.

## Where results go

| Command | Result |
|---|---|
| Make HDR | An HDR image named after the folder. Folder of series: `HDRIs/<series>/<series>_HDRI.hdr`. Photograph list: `<folder>_HDRI.hdr` next to the photographs. The camera response is kept in `CRF.txt` |
| Tone map | `<name>_<Algorithm>.png` next to each HDR image; masked parts are transparent |
| Mask | Masked (and cropped) copies in the `Masked_...` folders |
| Resize | Resized copies in the `Resized...` folders; photographs with transparent parts are saved as .png |
| Save all maps | `FCM_hdr/<series>/<name>_<Quantity>.jpg` for all seven maps (`.png` with transparent parts when the image is masked), and one table `FCM_hdr/statistics_all_maps.csv` |
| Save this map, view, report, comparison, project | Where you choose |

Results made from the HDR images of a folder of series go under its `HDRIs`
folder. For a list of single HDR images, results
are stored next to each file.

A saved map has its color bar attached (the group *Saving* of the plot settings
can switch this off). Every statistics table records the calibration it was made with.

*New camera response* replaces `CRF.txt`. The file that is replaced
is first copied to `CRF_before_<date>_<time>.txt`. Other results are replaced when you
run the same command again.

## Good to know

- **Align photographs** (HDRI tab) corrects camera movements of up to 63 pixels. It ignores
  masked parts and the black frame around a fisheye view, and moves a photograph only when
  it then fits better.
- **Calibration** (Analysis tab): without it the maps show relative values. The values in
  use are always shown at the bottom right of the window; click them to change them.
- HDR images that were made before 27 December 2026 from transparent PNG files, or from
  uncropped fisheye photographs with *Align photographs* on, should be made again with *New
  camera response* on.
- Your photographs are never changed. All commands write new files.

## Settings

All settings are small text files in the settings folder (Help tab opens it).

| File | What it holds |
|---|---|
| `calibration.json` | The calibration coefficients |
| `app.json` | Theme, window size, tone mapping and other choices |
| `plot_style.json` | The look that all plots share |
| `plot_<quantity>.json` | Title, range and colors of one map |
| `opicmap.log` | What the app did, and the details of every error |

Delete a file to go back to the standard values.

## If something does not work

- **The app does not start:** with the source code, double-click `Install OpicMap.bat` again. It
  says which library is missing.
- **A command fails:** the row of the image says why. The details are in `opicmap.log` in the
  settings folder (Help tab).
- **Still a problem:** open an [issue](../../issues) and add the last lines
  of `opicmap.log`. Remove folder names that you do not want to show.

## For developers

The code is in `opicmap`: `core` does all image processing without the window, `gui` is the
window. [DEVELOPMENT.md](DEVELOPMENT.md) describes the layout, the tests and how the .exe is
built. Suggestions and pull requests are welcome.

## License

Copyright (C) 2026 the OpicMap authors

OpicMap is free software: you can redistribute it and/or modify it under the terms of the GNU
General Public License, version 3, as published by the Free Software Foundation. It comes
without any warranty. See [LICENSE](LICENSE).

It is built on open-source libraries: Qt (PyQt5), NumPy, OpenCV, Pillow and Matplotlib.
