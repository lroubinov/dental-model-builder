import numpy as np
import trimesh

from dental_model_builder.brush import brush_patch, triangle_neighbors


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
