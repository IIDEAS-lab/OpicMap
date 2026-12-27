"""A desktop shortcut that opens the app without a command window.

The shortcut starts OpicMap.exe or, with the source code, ``pythonw.exe`` (the
Python that has no console) with ``run_app.py``. Windows itself makes the shortcut (through PowerShell).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from .. import APP_SUBTITLE, APP_TITLE
from ..core import paths

# Paths travel in environment variables, so spaces, quotes and accents need no escaping.
_SCRIPT = """
$ErrorActionPreference = 'Stop'
$shell = New-Object -ComObject WScript.Shell
$folders = @($shell.SpecialFolders.Item('Desktop'))
if ($env:OPICMAP_START) { $folders += $env:OPICMAP_HOME }
foreach ($folder in $folders) {
    $link = $shell.CreateShortcut((Join-Path $folder ($env:OPICMAP_NAME + '.lnk')))
    $link.TargetPath = $env:OPICMAP_PROGRAM
    if ($env:OPICMAP_START) { $link.Arguments = '"' + $env:OPICMAP_START + '"' }
    $link.WorkingDirectory = $env:OPICMAP_HOME
    $link.IconLocation = $env:OPICMAP_ICON
    $link.Description = $env:OPICMAP_TEXT
    $link.Save()
}
"""


def windowless_python() -> Path:
    """``pythonw.exe`` of the Python that is running now."""
    return Path(sys.executable).with_name("pythonw.exe")


def create() -> str:
    """Put the shortcut on the desktop (and next to ``run_app.py``). Returns "" or what went wrong."""
    if os.name != "nt":
        return "A desktop shortcut can only be made on Windows."
    program = Path(sys.executable) if paths.is_exe() else windowless_python()
    if not program.is_file():
        return f"This Python has no pythonw.exe: {program.parent}"
    from .icons import save_ico

    home = paths.app_root()
    icon_file = paths.settings_dir() / "opicmap.ico"
    try:
        save_ico(icon_file)
        values = dict(os.environ, OPICMAP_HOME=str(home), OPICMAP_NAME=APP_TITLE, OPICMAP_PROGRAM=str(program),
                      OPICMAP_START="" if paths.is_exe() else str(home / "run_app.py"), OPICMAP_ICON=str(icon_file),
                      OPICMAP_TEXT=f"{APP_TITLE}: {APP_SUBTITLE}")
        done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", _SCRIPT], env=values,
                              capture_output=True, text=True, errors="replace", timeout=60,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError) as problem:
        return f"The shortcut could not be made: {problem}"
    if done.returncode != 0:
        return "Windows did not make the shortcut: " + (done.stderr or "").strip()[:300]
    return ""
