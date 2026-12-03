"""Provision the tested Windows recognition runtime independently of the GUI."""
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.request import urlopen

from .catalog import data_root
from .pipeline import ModelBuildError


WEIGHTS = "https://github.com/DCBIA-OrthoLab/Fly-by-CNN/releases/download/3.0/07-21-22_val-loss0.169.pth"
WEIGHTS_SHA256 = "9fa232d2eca9bf7bf6b6e7b03d48828d14f9369448e5ea7bfeb574474daabdbe"
WHEEL = ("https://imagemindanalytics.github.io/pytorch3d-wheels/simple/pytorch3d/"
         "pytorch3d-0.7.9%2Bpt2110cu126-cp313-cp313-win_amd64.whl"
         "#sha256=c949ddb706bc980e6f5306ca8db38627721656f0cd49f72d018a21ce487c215d")


def runtime_root():
    if override := os.environ.get("DENTALMODELSEG_HOME"):
        return Path(override).resolve()
    project = Path(__file__).resolve().parents[1] / ".runtime-cache"
    if (project / "DentalModelSeg" / "dentalmodelseg-official.pt").is_file():
        return project
    return data_root() / "recognition"


@contextmanager
def installation_lock(root):
    import msvcrt

    root.mkdir(parents=True, exist_ok=True)
    with (root / "setup.lock").open("a+b") as stream:
        stream.seek(0)
        while True:
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except PermissionError:
                time.sleep(1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def ensure_runtime(root, progress):
    env_path = root / "DentalModelSeg"
    python = env_path / "Scripts" / "python.exe"
    model = env_path / "dentalmodelseg-official.pt"
    if python.is_file() and model.is_file():
        return
    if os.name != "nt" or sys.version_info[:2] != (3, 13) or sys.maxsize <= 2**32:
        raise ModelBuildError("Automatic tooth recognition setup requires 64-bit Python 3.13 on Windows.")
    progress("Preparing first-time tooth recognition installation", 36)
    with installation_lock(root):
        if python.is_file() and model.is_file():
            return
        log = root / "setup.log"
        with log.open("w", encoding="utf-8") as output:
            def run(command):
                subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=True,
                               creationflags=subprocess.CREATE_NO_WINDOW)

            partial = model.with_suffix(".download")
            try:
                run([sys.executable, "-m", "venv", str(env_path)])
                pip = [str(python), "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir"]
                progress("Downloading PyTorch for tooth recognition (first installation)", 37)
                run([*pip, "--index-url", "https://download.pytorch.org/whl/cu126",
                     "torch==2.11.0+cu126", "torchvision==0.26.0+cu126"])
                progress("Installing ShapeAXI and PyTorch3D for Windows", 38)
                run([*pip, WHEEL, "shapeaxi==2.0.3", "monai==1.5.2", "setuptools==78.1.0"])
                # Loading torch first registers its Windows DLLs before PyTorch3D loads.
                run([str(python), "-c", "import torch; from pytorch3d import _C; from shapeaxi import dental_model_seg"])
                progress("Downloading and checking DentalModelSeg weights", 39)
                with urlopen(WEIGHTS, timeout=90) as response, partial.open("wb") as target:
                    shutil.copyfileobj(response, target)
                if sha256(partial.read_bytes()).hexdigest() != WEIGHTS_SHA256:
                    raise ValueError("The downloaded recognition weights failed their checksum.")
                partial.replace(model)
            except (OSError, subprocess.CalledProcessError, ValueError) as error:
                raise ModelBuildError(f"Tooth recognition installation failed: {error}. Details: {log}") from error
            finally:
                partial.unlink(missing_ok=True)
