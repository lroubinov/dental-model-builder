import numpy as np
import trimesh

from dental_model_builder.brackets import suggest_brackets
from dental_model_builder.brush import triangle_neighbors


def test_bracket_suggestions_compare_a_connected_tip_with_similar_geometry():
    x, z = np.meshgrid(np.arange(-12., 12.01, 0.14), np.arange(0., 10.01, 0.14))
    # Two matching protrusions, a shallow lump, and an inner wall.
    y = np.full_like(x, 7.)
    for position, height in ((-6., 1.2), (0., 1.16), (6., 0.21)):
        distance = np.maximum(np.abs(x - position) / 1.1, np.abs(z - 5.) / 1.)
        y += height * np.clip((1 - distance) / 0.34, 0, 1)
    grid = np.arange(x.size).reshape(x.shape)
    a, b = grid[:-1, :-1].ravel(), grid[:-1, 1:].ravel()
    c, d = grid[1:, :-1].ravel(), grid[1:, 1:].ravel()
    faces = np.vstack((np.column_stack((a, c, b)), np.column_stack((b, c, d))))
    front = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    rear = front.copy()
    rear[:, 1] = 4. - (front[:, 1] - 7.)
    other_side = front.copy()
    other_side[:, 1] = 0.
    other_inner = front.copy()
    other_inner[:, 1] = 1.
    count = len(front)
    mesh = trimesh.Trimesh(np.vstack((front, rear, other_side, other_inner)),
                           np.vstack((faces, faces[:, ::-1] + count,
                                      faces[:, ::-1] + 2 * count, faces + 3 * count)),
                           process=False)
    centers = mesh.triangles_center
    selection = np.flatnonzero((np.abs(centers[:, 0] + 6.) < 0.8) & (centers[:, 1] > 7.6))
    groups = suggest_brackets(mesh.vertices, mesh.faces, triangle_neighbors(mesh),
                              np.ones(len(mesh.faces), dtype=bool), selection)
    assert len(groups) == 2
    assert set(selection).issubset(groups[0])
    assert len(groups[0]) > len(selection)
    assert np.all(np.abs(centers[groups[1], 0]) < 1.4)
    assert np.all(centers[groups[1], 1] >= 7. - 1e-8)
    assert np.any(np.isclose(centers[groups[1], 1], 7.))
