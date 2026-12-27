# Builds dist/OpicMap.exe:   pyinstaller --noconfirm packaging/OpicMap.spec     (from the main folder, on Windows)
import sys
from pathlib import Path

HOME = Path(SPECPATH).parent
sys.path.insert(0, str(HOME))

from opicmap.gui.icons import save_ico

ICON = HOME / "packaging" / "opicmap.ico"
save_ico(ICON)

analysis = Analysis(
    [str(HOME / "run_app.py")],
    pathex=[str(HOME)],
    datas=[(str(HOME / "LICENSE"), ".")],
    # loaded by name while the app runs, so PyInstaller cannot see them in the code
    hiddenimports=[
        "PyQt5.QtCore", "PyQt5.QtGui", "PyQt5.QtWidgets", "PyQt5.sip", "openpyxl",
        "matplotlib.backends.backend_agg", "matplotlib.backends.backend_pdf", "matplotlib.backends.backend_svg",
    ],
    excludes=["tkinter", "PySide6", "PyQt6", "IPython", "pytest", "scipy", "pandas"],
)

exe = EXE(
    PYZ(analysis.pure),
    analysis.scripts,
    analysis.binaries,
    analysis.datas,
    name="OpicMap",
    icon=str(ICON),
    console=False,          # no command window
    upx=False,              # packed programs are more often taken for viruses
)
