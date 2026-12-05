import numpy as np
import pytest
import trimesh
from meshlib import mrmeshnumpy as mn

from experiments.sculpt_session import SculptSession


@pytest.mark.parametrize("tool", ["simplify", "smooth", "draw"])
def test_native_session_keeps_disconnected_wall_inside_brush(tool):
    surface = trimesh.creation.icosphere(subdivisions=4, radius=4)
    other = surface.copy()
    other.apply_translation([0, 0, 8.1])
    source = trimesh.util.concatenate([surface, other])
    session = SculptSession(source)
    point = np.array([0., 0., 4.])
    region = session.footprint(point, 1.)
    assert region.count() and all(int(face) < len(surface.faces) for face in region)
    positions = mn.getNumpyVerts(session.mesh)
    if tool == "simplify":
        assert session.simplify(region, .4, .7) > 0
    elif tool == "smooth":
        session.smooth(region, .7)
    else:
        session.draw(region, point, np.array([0., 0., 1.]), 1., .7)
    current = mn.getNumpyVerts(session.mesh)
    if tool != "simplify":
        assert np.any(current != positions)
    np.testing.assert_array_equal(current[len(surface.vertices):], positions[len(surface.vertices):])
    vertices, faces = session.preview_patch(region)
    assert len(faces) == region.count() and faces.max() < len(vertices)
