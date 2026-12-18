"""Find out whether tooth recognition can run on this computer's graphics card.

The check runs the recognition runtime's own Python with a tiny PyTorch3D
rasterization on CUDA, so it proves the whole chain (driver, PyTorch build and
the PyTorch3D kernels) works on the card that is actually installed. A card the
installed PyTorch build does not support (for example a newer generation than
the CUDA 12.6 wheels know, or an older one without a local PyTorch3D build) is
reported as unusable, and recognition then runs on the CPU.
"""

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess

_MARKER = "DENTAL_GPU "

# Runs inside the recognition runtime. Prints one JSON line after the marker.
PROBE = r"""
import json
result = {"cuda": False}
try:
    import torch
    result["torch"] = torch.__version__
    result["cuda_build"] = torch.version.cuda
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        result.update(cuda=True, name=props.name, capability="%d.%d" % (props.major, props.minor),
                      memory_gb=round(props.total_memory / 2**30, 1), arch_list=torch.cuda.get_arch_list())
        from pytorch3d.renderer import FoVPerspectiveCameras, MeshRasterizer, RasterizationSettings
        from pytorch3d.structures import Meshes
        verts = torch.tensor([[[-1.0, -1.0, 3.0], [1.0, -1.0, 3.0], [0.0, 1.0, 3.0]]], device="cuda:0")
        faces = torch.tensor([[[0, 1, 2]]], device="cuda:0")
        rasterizer = MeshRasterizer(cameras=FoVPerspectiveCameras(device="cuda:0"),
                                    raster_settings=RasterizationSettings(image_size=16))
        fragments = rasterizer(Meshes(verts=verts, faces=faces))
        torch.cuda.synchronize()
        result["ok"] = bool((fragments.pix_to_face >= 0).any().item())
except Exception as error:
    result["error"] = "%s: %s" % (type(error).__name__, error)
print("DENTAL_GPU " + json.dumps(result), flush=True)
"""


@dataclass(frozen=True)
class GpuStatus:
    """What the startup check found. `usable` decides GPU or CPU in automatic mode."""

    usable: bool
    state: str  # "ready", "unverified", "unsupported", "none"
    name: str = ""
    memory_gb: float = 0.0
    capability: str = ""
    detail: str = ""

    def summary(self) -> str:
        """One line for the Settings panel (translated by the interface)."""
        card = self.name + (f" ({self.memory_gb:g} GB)" if self.memory_gb else "")
        if self.state == "ready":
            return f"Graphics card in use: {card}"
        if self.state == "unverified":
            return f"Graphics card found: {card}. It will be checked at the first tooth recognition."
        if self.state == "unsupported":
            return f"The graphics card {card} cannot run tooth recognition. Recognition runs on the CPU (slower)."
        return "No suitable graphics card (NVIDIA) was found. Recognition runs on the CPU (slower)."

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text):
        try:
            return cls(**json.loads(text))
        except (TypeError, ValueError):
            return None


def gpu_pythonpath(root: Path) -> str | None:
    """The local PyTorch3D build for older cards, when one exists, as used by recognition."""
    source = root / "pytorch3d-pascal-src" / "pytorch3d-0.7.9"
    return str(source) if any((source / "pytorch3d").glob("_C*.pyd")) else None


def _query_driver(fields):
    """Read the requested fields for the first NVIDIA card."""
    tool = shutil.which("nvidia-smi")
    if tool is None and os.name == "nt":
        candidate = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        tool = str(candidate) if candidate.is_file() else None
    if tool is None:
        return None
    try:
        done = subprocess.run(
            [tool, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    return next((row.strip() for row in done.stdout.splitlines() if row.strip()), None)


def driver_cuda_capability():
    """Compute capability of the first NVIDIA card, reported by its driver."""
    line = _query_driver("compute_cap")
    major, dot, minor = (line or "").partition(".")
    if dot and major.isdecimal() and minor.isdecimal():
        return int(major), int(minor)
    return None


def _driver_gpu():
    """Name and memory of the first NVIDIA card from the driver tool, or None."""
    line = _query_driver("name,memory.total")
    if line is None:
        return None
    name, _, memory = line.partition(",")
    try:
        memory_gb = round(float(memory) / 1024, 1)
    except ValueError:
        memory_gb = 0.0
    return name.strip(), memory_gb


def parse_probe(output: str, driver=None) -> GpuStatus:
    line = next((row for row in reversed(output.splitlines()) if row.startswith(_MARKER)), None)
    if line is None:
        detail = "\n".join(output.strip().splitlines()[-3:]) or "The check did not report a result."
        name, memory = driver or ("", 0.0)
        return GpuStatus(False, "unsupported" if driver else "none", name, memory, detail=detail)
    try:
        result = json.loads(line[len(_MARKER):])
    except ValueError as error:
        return GpuStatus(False, "none", detail=str(error))
    if not result.get("cuda"):
        if driver:
            return GpuStatus(False, "unsupported", driver[0], driver[1],
                             detail=result.get("error") or "CUDA is not available to PyTorch.")
        return GpuStatus(False, "none", detail=result.get("error", ""))
    status = dict(name=result.get("name", ""), memory_gb=float(result.get("memory_gb") or 0.0),
                  capability=result.get("capability", ""))
    if result.get("ok"):
        return GpuStatus(True, "ready", **status)
    return GpuStatus(False, "unsupported", detail=result.get("error", "The test drawing produced no result."), **status)


def detect_gpu(root: Path | None = None, timeout: float = 180) -> GpuStatus:
    """Check the graphics card. Slow (imports PyTorch); call it off the GUI thread."""
    if root is None:
        from .recognition_setup import runtime_root
        root = runtime_root()
    driver = _driver_gpu()
    python = root / "DentalModelSeg" / "Scripts" / "python.exe"
    if not python.is_file():
        # Recognition is not installed yet: trust the driver for now. A failure
        # at the first recognition still falls back to the CPU.
        if driver:
            return GpuStatus(True, "unverified", driver[0], driver[1])
        return GpuStatus(False, "none")
    env = dict(os.environ, MLFLOW_DISABLE_AGENT_HINT="1")
    env.pop("PYTHONPATH", None)
    if extra := gpu_pythonpath(root):
        env["PYTHONPATH"] = extra
    try:
        done = subprocess.run([str(python), "-c", PROBE], env=env, capture_output=True, text=True,
                              errors="replace", timeout=timeout,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        name, memory = driver or ("", 0.0)
        return GpuStatus(False, "unsupported" if driver else "none", name, memory,
                         detail="The graphics card check did not finish in time.")
    except OSError as error:
        return GpuStatus(False, "none", detail=str(error))
    return parse_probe((done.stdout or "") + "\n" + (done.stderr or ""), driver)


# A GPU failure during recognition switches the rest of this session to the CPU,
# so retries and later scans in a batch do not fail on the GPU again.
_session_failure = None


def mark_gpu_failed(reason: str) -> None:
    global _session_failure
    _session_failure = reason or "GPU recognition failed."


def gpu_failure() -> str | None:
    return _session_failure


def reset_gpu_failure() -> None:
    global _session_failure
    _session_failure = None
