"""OpicMap.

HDR imaging and photobiological false-color maps from bracketed photographs.

The package has two halves:

* ``opicmap.core`` - all image processing. It never imports Qt, so it can be
  tested and scripted without the interface.
* ``opicmap.gui``  - the desktop interface. It only collects options, runs the
  core functions in a background thread and shows the results.
"""
import os

# OpenCV only reads and writes .exr files when this is set before cv2 is
# imported for the first time.
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

__version__ = "1.0"
APP_TITLE = "OpicMap"
APP_SUBTITLE = "Visual and Non-Visual Light Analysis"
