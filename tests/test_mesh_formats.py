from io import BytesIO

import numpy as np
import pytest
import trimesh

from dental_model_builder import mesh_formats


@pytest.fixture(autouse=True)
def local_data(tmp_path, monkeypatch):
    monkeypatch.setenv("DENTAL_MODEL_DATA", str(tmp_path / "data"))


def _sphere():
    return trimesh.creation.icosphere(subdivisions=2, radius=10)


@pytest.mark.parametrize("suffix", ["obj", "ply"])
def test_import_converts_geometry_to_a_named_stl(tmp_path, suffix):
    mesh = _sphere()
    source = tmp_path / f"scan_LowerJaw.{suffix}"
    mesh.export(source)
    converted = mesh_formats.ensure_stl(source)
    assert converted.name == "scan_LowerJaw.stl"
    loaded = trimesh.load_mesh(converted, process=False)
    assert len(loaded.faces) == len(mesh.faces)
    assert np.allclose(np.sort(loaded.bounds, axis=0), np.sort(mesh.bounds, axis=0), atol=1e-4)
    assert mesh_formats.ensure_stl(source) == converted  # cached


def test_obj_companion_files_and_ply_colors_are_ignored(tmp_path):
    mesh = _sphere()
    mesh.visual.vertex_colors = np.tile([200, 40, 40, 255], (len(mesh.vertices), 1))
    ply = tmp_path / "colored.ply"
    mesh.export(ply)
    obj = tmp_path / "textured.obj"
    obj.write_text("mtllib missing.mtl\n" + trimesh.exchange.obj.export_obj(_sphere()), encoding="utf-8")
    assert len(trimesh.load_mesh(mesh_formats.ensure_stl(ply)).faces) == len(mesh.faces)
    assert len(trimesh.load_mesh(mesh_formats.ensure_stl(obj)).faces) == len(_sphere().faces)


def test_stl_is_returned_unchanged_and_unknown_formats_are_rejected(tmp_path):
    stl = tmp_path / "a.stl"
    _sphere().export(stl)
    assert mesh_formats.ensure_stl(stl) == stl
    other = tmp_path / "a.3mf"
    other.write_bytes(b"x")
    with pytest.raises(mesh_formats.MeshFormatError):
        mesh_formats.ensure_stl(other)


def test_point_cloud_ply_is_rejected(tmp_path):
    cloud = trimesh.PointCloud(np.random.default_rng(1).random((50, 3)))
    path = tmp_path / "cloud.ply"
    cloud.export(path)
    with pytest.raises(mesh_formats.MeshFormatError):
        mesh_formats.ensure_stl(path)


@pytest.mark.parametrize("suffix", ["obj", "ply", "stl"])
def test_export_conversion_keeps_the_geometry(suffix):
    mesh = _sphere()
    data = mesh.export(file_type="stl")
    converted = mesh_formats.convert_stl_bytes(data, suffix)
    assert b"mtllib" not in converted
    back = trimesh.load_mesh(BytesIO(converted), file_type=suffix, process=False)
    assert len(back.faces) == len(mesh.faces)
    assert np.allclose(back.bounds, mesh.bounds, atol=1e-4)
