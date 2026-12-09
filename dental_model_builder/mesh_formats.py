"""OBJ and PLY import and export. The application works on STL geometry internally.

Import converts the geometry to a binary STL in a local cache folder, named like the original file, so the
rest of the application sees an ordinary STL. Only geometry is carried over. OBJ companion files (MTL,
textures) and PLY attributes (colours, normals, custom properties) are ignored, which matches STL.
Export writes the already validated STL bytes as OBJ or PLY, without any companion file.
"""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import trimesh

from .catalog import data_root

IMPORT_SUFFIXES = (".stl", ".obj", ".ply")
IMPORT_FILTER = "Meshes (*.stl *.obj *.ply);;STL (*.stl);;OBJ (*.obj);;PLY (*.ply)"
EXPORT_FILTER = "STL meshes (*.stl);;OBJ meshes (*.obj);;PLY meshes (*.ply)"
IGNORED_NOTE = "Colors, textures and other attributes are not imported. Only the geometry is used."


class MeshFormatError(ValueError):
    pass


def is_importable(path) -> bool:
    return Path(path).suffix.lower() in IMPORT_SUFFIXES


def _cache_folder() -> Path:
    return data_root() / "converted-imports"


def ensure_stl(path) -> Path:
    """Return an STL path for the file. STL files are returned unchanged."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".stl":
        return source
    if suffix not in IMPORT_SUFFIXES:
        raise MeshFormatError("Choose an STL, OBJ or PLY file.")
    if not source.is_file():
        raise MeshFormatError(f"File not found: {source}")
    stat = source.stat()
    key = sha256(f"{source.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8")).hexdigest()[:16]
    target = _cache_folder() / key / f"{source.stem}.stl"
    if target.is_file():
        return target
    try:
        loaded = trimesh.load(source, file_type=suffix[1:], force="mesh", process=False, skip_materials=True)
    except Exception as error:  # trimesh raises many parser-specific errors
        raise MeshFormatError(f"The {suffix[1:].upper()} file could not be read: {error}") from error
    if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate(list(loaded.geometry.values()))
    faces = np.asarray(getattr(loaded, "faces", ()))
    if faces.ndim != 2 or len(faces) < 4:
        raise MeshFormatError(f"The {suffix[1:].upper()} file has no triangle mesh. Point clouds are not supported.")
    vertices = np.asarray(loaded.vertices, dtype=np.float64)
    if not np.isfinite(vertices).all():
        raise MeshFormatError("The mesh contains invalid coordinates.")
    target.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(vertices, faces, process=False).export(target, file_type="stl")
    return target


def convert_stl_bytes(data: bytes, suffix: str) -> bytes:
    """Convert validated binary STL bytes to OBJ or PLY. The mesh is not cleaned or repaired."""
    suffix = suffix.lower().lstrip(".")
    if suffix == "stl":
        return data
    if suffix not in {"obj", "ply"}:
        raise MeshFormatError("Choose STL, OBJ or PLY.")
    mesh = trimesh.load_mesh(BytesIO(data), file_type="stl", process=False)
    if suffix == "obj":
        # include_texture=False prevents a companion MTL file reference.
        exported = mesh.export(file_type="obj", include_texture=False, include_color=False)
        return exported.encode("utf-8") if isinstance(exported, str) else exported
    return mesh.export(file_type="ply", encoding="binary")
