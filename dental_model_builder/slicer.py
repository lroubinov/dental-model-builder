"""Open exported models in a slicer. Printing is never started automatically."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

# Display name -> (folder keyword, executable keyword). Matched loosely so version suffixes do not matter.
KNOWN = (
    ("CHITUBOX Pro", "chitubox pro", "chitubox pro"),
    ("CHITUBOX", "chitubox", "chitubox"),
    ("Lychee Slicer", "lychee", "lychee"),
    ("PrusaSlicer", "prusa", "prusa-slicer"),
    ("Formware", "formware", "formware"),
    ("PreForm", "preform", "preform"),
)
SKIP = ("uninstall", "unins", "licens", "openssl", "cadex", "consolerender", "crash", "update")


def default_roots():
    return [os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
            str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs")]


def _find_exe(folder: Path, keyword: str):
    try:
        candidates = sorted(folder.glob("*.exe")) + sorted(folder.glob("*/*.exe"))
    except OSError:
        return None
    for exe in candidates:
        name = exe.stem.lower()
        if keyword in name and not any(word in name for word in SKIP):
            return exe
    return None


def installed_slicers(roots=None):
    """Return [(display name, exe path)] for the known slicers found on this computer."""
    found = {}
    for root in roots or default_roots():
        try:
            folders = [p for p in Path(root).iterdir() if p.is_dir()]
        except OSError:
            continue
        for folder in folders:
            lowered = folder.name.lower()
            for label, folder_key, exe_key in KNOWN:
                if label in found or folder_key not in lowered:
                    continue
                if label == "CHITUBOX" and "pro" in lowered:
                    continue
                exe = _find_exe(folder, exe_key)
                if exe is not None:
                    found[label] = exe
                    break
    return [(label, found[label]) for label, _, _ in KNOWN if label in found]


def open_in_slicer(paths, executable=None):
    """Start the chosen slicer (or the first installed one) with the model files; returns the executable."""
    paths = [str(p) for p in paths if p]
    if executable:
        exe = Path(executable)
    else:
        found = installed_slicers()
        exe = found[0][1] if found else None
    if exe is None or not Path(exe).is_file():
        raise OSError("No slicer was found. Choose one in Export settings, or export to a folder only.")
    if not paths:
        raise OSError("There are no exported models to open.")
    subprocess.Popen([str(exe), *paths], cwd=str(Path(paths[0]).parent), close_fds=True)
    return exe
