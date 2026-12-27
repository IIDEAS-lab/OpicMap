"""Finds the program, so that the checks run from their own folder. Import this before anything of OpicMap."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent                  # the folder "tests"
HOME = HERE.parent                                      # the repository, or a folder beside the program
PLACES = [Path(os.environ["OPICMAP_APP"])] if os.environ.get("OPICMAP_APP") else [HOME, HOME.parent / "OpicMap"]
APP = next((place for place in PLACES if (place / "run_app.py").is_file()), None)
TEST_SCENE = HOME / "test scene"                        # photographs to test with; the folder need not exist
SAMPLE_DATA = HOME.parent / "datatest_examples"

if APP is None:
    raise SystemExit("OpicMap was not found in " + " or ".join(map(str, PLACES)) + ". Set OPICMAP_APP to its folder.")
for folder in (str(HERE), str(APP)):
    if folder not in sys.path:
        sys.path.insert(0, folder)
