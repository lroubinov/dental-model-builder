"""Local reference scans for geometry regression testing."""

from dataclasses import asdict
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np
import trimesh

from .catalog import data_root, validate_final_mesh, validate_final_stl
from .pipeline import DentalModelPipeline, ModelSettings
from experiments.designed_base_preview import surface


def save_case(label, scan, reference, settings, root=None):
    validate_final_mesh(reference, settings.model_type)
    if settings.engrave_name and not reference.metadata.get("engraved_name"):
        raise ValueError("החריטה המבוקשת חסרה במודל הייחוס.")
    folder = Path(root) if root else data_root() / "regression-cases"
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / f"{uuid4().hex}.npz"
    with NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, label=label, settings=json.dumps(asdict(settings)),
                                vertices=scan.vertices, faces=scan.faces,
                                reference=np.frombuffer(reference.export(file_type="stl"), dtype=np.uint8))
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def compare(reference, current):
    distances = []
    for source, target in ((reference, current), (current, reference)):
        vertices = np.asarray(source.vertices)
        points = vertices[np.linspace(0, len(vertices)-1, min(8192, len(vertices)), dtype=int)]
        _, nearest = surface(target).find_closest_cell(points, return_closest_point=True)
        distances.append(float(np.linalg.norm(points - nearest, axis=1).max()))
    return max(distances), abs(current.volume / reference.volume - 1)


def main():
    from io import BytesIO
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance() or QGuiApplication([])
    cases = sorted((data_root() / "regression-cases").glob("*.npz"))
    if not cases:
        print("No reference cases. Save an accepted model from the File menu.")
        return 1
    failed = 0
    for case in cases:
        label = case.stem
        try:
            with np.load(case, allow_pickle=False) as saved:
                label = str(saved["label"])
                settings = ModelSettings(**json.loads(str(saved["settings"])))
                scan = trimesh.Trimesh(saved["vertices"], saved["faces"], process=False)
                reference = validate_final_stl(BytesIO(saved["reference"].tobytes()), settings.model_type)
            result = DentalModelPipeline().run(scan, settings)
            current = validate_final_stl(BytesIO(result.final_mesh.export(file_type="stl")), settings.model_type)
            if settings.engrave_name and not result.final_mesh.metadata.get("engraved_name"):
                raise ValueError("Missing engraving")
            distance, volume_change = compare(reference, current)
            passed = distance <= 0.35 and volume_change <= 0.02
            print(f"{label}: {'PASS' if passed else 'REVIEW'}  {distance:.3f} mm  {volume_change:.2%} volume change")
            failed += not passed
        except Exception as error:
            print(f"{label}: FAILED  {error}")
            failed += 1
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
