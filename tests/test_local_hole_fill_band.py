import base64
import zlib

import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree

from dental_model_builder.local_hole_fill import rebuild_band_opening
from dental_model_builder.pipeline import _boundary_edges
from dental_model_builder.printable_edit import find_printable_holes


def _sphere_with_opening(radius=3.0):
    sphere = trimesh.creation.icosphere(subdivisions=5, radius=15.0)
    pole = np.array([0.0, 0.0, 15.0])
    keep = np.linalg.norm(sphere.triangles_center - pole, axis=1) > radius
    mesh = trimesh.Trimesh(sphere.vertices, sphere.faces[keep], process=False)
    mesh.remove_unreferenced_vertices()
    loops, _ = find_printable_holes(mesh, edges=_boundary_edges(mesh))
    assert len(loops) == 1
    return mesh, loops[0]


def _crown_cells(points):
    cells = np.unique(np.floor(points / 0.25).astype("<i4"), axis=0)
    return base64.b64encode(zlib.compress(cells.tobytes())).decode()


def test_band_rebuild_closes_an_opening_and_changes_only_the_band():
    mesh, ring = _sphere_with_opening()
    diagnostics = {}
    result = rebuild_band_opening(mesh, [ring], diagnostics=diagnostics, widths=(2.0,))
    assert result is not None, diagnostics
    assert result.is_volume and result.body_count == 1
    rim = mesh.vertices[ring]
    moved = cKDTree(result.vertices).query(mesh.vertices)[0] > 1e-5
    assert moved.any()
    assert cKDTree(rim).query(mesh.vertices[moved])[0].max() <= 2.0 + 1e-3
    assert diagnostics["band_width"] == 2.0
    assert diagnostics["band_new_crossings"] == 0


def test_band_rebuild_refuses_to_touch_a_tooth_next_to_the_opening():
    mesh, ring = _sphere_with_opening()
    near = mesh.vertices[cKDTree(mesh.vertices[ring]).query(mesh.vertices)[0] < 3.5]
    mesh.metadata["color_crown_cells"] = _crown_cells(near)
    diagnostics = {}
    assert rebuild_band_opening(mesh, [ring], diagnostics=diagnostics, widths=(2.0,)) is None
    assert "tooth" in diagnostics["remesh_failure"]


def test_band_rebuild_keeps_distant_teeth_exactly_in_place():
    mesh, ring = _sphere_with_opening()
    far = mesh.vertices[mesh.vertices[:, 2] < 5.0]
    mesh.metadata["color_crown_cells"] = _crown_cells(far)
    result = rebuild_band_opening(mesh, [ring], widths=(2.0,))
    assert result is not None
    assert cKDTree(result.vertices).query(far)[0].max() < 1e-5
