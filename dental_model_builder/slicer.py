"""Open exported models in the CHITUBOX slicer. Printing is never started automatically."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

NAMES = ("CHITUBOX Pro", "CHITUBOX")


def find_chitubox(roots=None):
    """Return the CHITUBOX executable (Pro first), or None when it is not installed."""
    roots = roots or [os.environ.get("ProgramFiles", r"C:\Program Files"),
                      os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                      str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs")]
    for name in NAMES:
        for root in roots:
            exe = Path(root) / name / f"{name}.exe"
            if exe.is_file():
                return exe
    return None


def open_in_chitubox(paths, executable=None):
    """Start CHITUBOX with the given model files. Returns the executable used; raises OSError if none."""
    paths = [str(p) for p in paths if p]
    exe = Path(executable) if executable else find_chitubox()
    if exe is None or not Path(exe).is_file():
        raise OSError("CHITUBOX was not found. Install it or export to a folder instead.")
    if not paths:
        raise OSError("There are no exported models to open.")
    subprocess.Popen([str(exe), *paths], cwd=str(Path(paths[0]).parent), close_fds=True)
    return exe
