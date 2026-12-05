import io

import numpy as np
import pytest
import trimesh

from dental_model_builder.dynamic_sculpt import DynamicStroke
from dental_model_builder.pipeline import _boundary_edges


@pytest.mark.parametrize("scan", [True, False])
def test_temporary_smooth_moves_hole_rim_without_changing_faces(scan):
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=5)
    mesh.update_faces(mesh.triangles_center[:, 2] < 4.96)
    mesh.remove_unreferenced_vertices()
    rim = np.unique(_boundary_edges(mesh))
    tip = rim[0]
    mesh.vertices[tip, 2] += .35
    stroke = DynamicStroke(mesh, scan=scan)
    assert stroke.dab(mesh.vertices[tip], np.array([0., 0., -1.]), 1.5, .7, .3,
                      False, refine="none", simplify=False, temporary_smooth=True)
    result = stroke.mesh
    assert result.vertices[tip, 2] < mesh.vertices[tip, 2] - .02
    np.testing.assert_array_equal(result.faces, mesh.faces)
    floor = mesh.vertices[:, 2] <= mesh.bounds[0, 2] + 1e-5
    np.testing.assert_array_equal(result.vertices[floor], mesh.vertices[floor])


def test_native_temporary_smooth_reuses_mesh_and_commits_vertices():
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=5)
    stroke = DynamicStroke(mesh, scan=False)
    point = np.array([0., 0., 5.])
    options = dict(refine="none", simplify=False, temporary_smooth=True)
    assert stroke.dab(point, -point/5, 1.5, .7, .3, False, **options)
    native = stroke.relax_mesh
    assert native is not None
    assert stroke.dab(point, -point/5, 1.5, .7, .3, False, **options)
    assert stroke.relax_mesh is native
    committed = stroke.mesh
    np.testing.assert_array_equal(mesh.faces, committed.faces)
    outside = mesh.vertices[:, 2] < 3.
    np.testing.assert_array_equal(mesh.vertices[outside], committed.vertices[outside])
    assert committed.bounds[1, 2] < mesh.bounds[1, 2]


def test_temporary_smooth_levels_a_pin_without_changing_connectivity():
    x, y = np.meshgrid(np.linspace(-3, 3, 61), np.linspace(-3, 3, 61))
    height = np.maximum(0., 1. - np.hypot(x, y) / .5)
    vertices = np.column_stack((x.ravel(), y.ravel(), height.ravel()))
    corner = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    width = x.shape[1]
    faces = np.vstack((np.c_[corner, corner+1, corner+width],
                       np.c_[corner+1, corner+width+1, corner+width]))
    stroke = DynamicStroke(trimesh.Trimesh(vertices, faces, process=False), scan=True)
    peak = 1.
    for _ in range(4):
        assert stroke.dab(np.array([0., 0., peak]), np.array([0., 0., -1.]),
                          1.6, .7, .3, False, refine="none", simplify=False, temporary_smooth=True)
        peak = stroke.tile.vertices[:, 2].max()
    result = stroke.mesh
    assert result.vertices[:, 2].max() < .02
    np.testing.assert_array_equal(result.faces, faces)
    outside = np.hypot(vertices[:, 0], vertices[:, 1]) > 1.8
    np.testing.assert_array_equal(result.vertices[outside], vertices[outside])


@pytest.mark.parametrize("draw,detail", [(False, 0.6), (True, 0.2)])
def test_dyntopo_preserves_other_side_and_stl_closure(draw, detail):
    original = trimesh.creation.icosphere(subdivisions=4, radius=5)
    stroke = DynamicStroke(original, scan=False)
    for point, view in (([0., 0., 5.], [0., 0., -1.]),
                        ([5., 0., 0.], [-1., 0., 0.])):
        assert stroke.dab(np.array(point), np.array(view), 1.8, 0.65, detail, draw)
    result = stroke.mesh
    assert stroke.revision == 2
    assert (len(result.faces) > len(original.faces)) if draw else (len(result.faces) < len(original.faces))
    original_floor = original.vertices[original.vertices[:, 2] < -2.]
    result_floor = result.vertices[result.vertices[:, 2] < -2.]
    np.testing.assert_array_equal(original_floor, result_floor)
    saved = trimesh.load_mesh(io.BytesIO(result.export(file_type="stl")), file_type="stl")
    assert saved.is_volume and saved.body_count == 1


def test_remeshed_stroke_revisits_blocks_without_rebuilding_global_mesh(monkeypatch):
    original = trimesh.creation.icosphere(subdivisions=6, radius=7)
    stroke = DynamicStroke(original, scan=False)
    def forbidden(_):
        raise AssertionError("A tile rollover assembled the entire mesh")
    with monkeypatch.context() as local:
        local.setattr(DynamicStroke, "mesh", property(forbidden))
        for angle in (0., 0.35, 0.7, 0.35, 0.):
            normal = np.array([np.sin(angle), 0., np.cos(angle)])
            assert stroke.dab(normal * 7, -normal, 1.5, .6, .4, False)
    assert len(stroke.blocks) > 1 and stroke.revision >= 5
    result = stroke.mesh
    assert result.is_volume and result.body_count == 1
    assert len(result.faces) < len(original.faces)
