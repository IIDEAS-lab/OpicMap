"""Start OpicMap:   python run_app.py

    python run_app.py --detached          start the window and let go of the command window
    python run_app.py --shortcut          put the OpicMap icon on the desktop
    python run_app.py --check             open the window, make every kind of file once in a temporary
                                          folder, and close (used after building OpicMap.exe)
    python run_app.py --install-missing   install the required packages that this Python does not
                                          have yet (nothing that is already installed is changed)
"""
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# module to import, name of the package to install
REQUIRED = (("numpy", "numpy"), ("cv2", "opencv-python"), ("PIL", "Pillow"), ("matplotlib", "matplotlib"))
INTERFACE = ("PyQt5", "PySide6")  # one of the two is enough


def find_conda_libraries() -> None:
    """Started from an icon, Anaconda is not activated: tell Windows where its libraries are."""
    if os.name != "nt":
        return
    home = Path(sys.executable).resolve().parent
    if not (home / "conda-meta").is_dir():
        return
    folders = [str(folder) for folder in (home, home / "Library" / "mingw-w64" / "bin", home / "Library" / "usr" / "bin",
                                          home / "Library" / "bin", home / "Scripts") if folder.is_dir()]
    known = os.environ.get("PATH", "").lower().split(os.pathsep)
    new = [folder for folder in folders if folder.lower() not in known]
    os.environ["PATH"] = os.pathsep.join(new + [os.environ.get("PATH", "")])


def tell(*lines) -> None:
    """Show a message: in the command window, or in a message box when there is none."""
    text = "\n".join(lines)
    if sys.stdout is not None:
        print(text)
    elif os.name == "nt":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, text, "OpicMap", 0x30)


def missing_packages() -> list:
    if getattr(sys, "frozen", False):        # OpicMap.exe has everything inside
        return []
    missing = [package for module, package in REQUIRED if find_spec(module) is None]
    if not any(find_spec(module) is not None for module in INTERFACE):
        missing.append("PyQt5")
    return missing


def start() -> int:
    missing = missing_packages()
    if "--install-missing" in sys.argv:
        if not missing:
            print("All required packages are already installed in", sys.executable)
            return 0
        print("Installing into", sys.executable, ":", ", ".join(missing))
        return subprocess.call([sys.executable, "-m", "pip", "install", *missing])
    if missing:
        tell("OpicMap cannot start. This Python has no " + ", ".join(missing) + ".",
             "Python in use: " + sys.executable,
             'Double-click "Install OpicMap.bat", or type:', "python -m pip install " + " ".join(missing))
        return 1
    if "--check" in sys.argv:                # after building the .exe: is everything inside?
        from opicmap.gui.app import check

        return check()
    if "--shortcut" in sys.argv:
        from opicmap.gui import shortcut

        problem = shortcut.create()
        print(problem or "The OpicMap icon is on the desktop. Use it to start the app without a command window.")
        return 1 if problem else 0
    if "--detached" in sys.argv:
        windowless = Path(sys.executable).with_name("pythonw.exe")
        if os.name == "nt" and windowless.is_file():
            subprocess.Popen([str(windowless), str(Path(__file__).resolve())], close_fds=True,
                             creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
            return 0
    try:
        from opicmap.gui.app import main

        return main()
    except ImportError as problem:  # for example a library that is installed but cannot be loaded
        tell(f"A required package could not be loaded: {problem}", "Python in use: " + sys.executable)
        return 1
    except Exception as problem:  # without a command window nobody would see it
        if sys.stdout is not None:
            raise
        tell(f"OpicMap stopped with an error: {type(problem).__name__}: {problem}",
             "The details are in opicmap.log in the settings folder.")
        return 1


if __name__ == "__main__":
    find_conda_libraries()
    sys.exit(start())
