import numpy as np
import trimesh
from types import SimpleNamespace
from unittest.mock import Mock

from dental_model_builder.brush import brush_patch, triangle_neighbors, visible_face_ids


def test_visible_lasso_rejects_the_inner_surface_even_when_close_to_the_front():
    vertices = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0],
                         [-1, -1, -0.001], [1, -1, -0.001], [0, 1, -0.001]])
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    camera = np.array([0., 0., 10.])
    direction = np.array([0., 0., -1.])
    for parallel in (False, True):
        selected = visible_face_ids(vertices, faces, np.ones(2, dtype=bool), np.arange(2),
                                    camera, direction, parallel=parallel)
        assert selected.tolist() == [0]


def test_brush_can_mark_floor_and_adjoining_wall_for_delete_only():
    from dental_model_builder.gui import MainWindow
    from dental_model_builder.printable_edit import delete_printable_faces

    mesh = trimesh.creation.box()
    floor = mesh.vertices[mesh.faces, 2] == mesh.bounds[0, 2]
    picked = [np.flatnonzero(floor.all(axis=1))[0], np.flatnonzero(floor.sum(axis=1) == 2)[0]]
    window = SimpleNamespace(
        pending_face_mask=np.zeros(len(mesh.faces), dtype=bool),
        active_face_mask=np.ones(len(mesh.faces), dtype=bool),
        printable_editable_faces=~floor.any(axis=1), scan_edit_state={},
        _draw_selection_preview=Mock(), cleanup_status=Mock(), _has_open_printable_draft=lambda: False,
    )
    MainWindow._mark_faces(window, picked, "Brush")
    assert window.pending_face_mask.sum() == 2 and window.pending_face_mask[picked].all()
    draft = delete_printable_faces(mesh, np.flatnonzero(window.pending_face_mask))
    assert np.array_equal(draft.triangles, mesh.triangles[~window.pending_face_mask])


def test_brush_does_not_expand_by_triangle_radius_or_touch_another_surface():
    vertices = np.array([
        [-1, -1, 0], [1, -1, 0], [0, 1, 0], [3, 2, 0], [8, -1, 0],
        [-1, -1, -0.1], [1, -1, -0.1], [0, 1, -0.1],
    ])
    mesh = trimesh.Trimesh(vertices, [[0, 1, 2], [2, 1, 3], [1, 4, 3], [5, 6, 7]], process=False)
    center = np.array([0, 0, 0])
    neighbors = triangle_neighbors(mesh)
    assert brush_patch(center, np.array([0, 0, -1]), 1.0, mesh.triangles_center,
                       mesh.triangles, np.arange(len(mesh.faces)), neighbors, 0.6).tolist() == [0]
