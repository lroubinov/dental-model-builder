from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from dental_model_builder.manifold_mesh import as_manifold


def test_manifold_conversion_accepts_read_only_contiguous_buffers():
    box = trimesh.creation.box([2, 3, 4])
    vertices = np.array(box.vertices, dtype=np.float64, order="C")
    faces = np.array(box.faces, dtype=np.uint64, order="C")
    vertices.flags.writeable = False
    faces.flags.writeable = False

    result = as_manifold(SimpleNamespace(vertices=vertices, faces=faces))

    assert result.volume() == pytest.approx(24)
    assert not vertices.flags.writeable
    assert not faces.flags.writeable


def test_manifold_conversion_accepts_the_librarys_own_mesh_output():
    raw = as_manifold(trimesh.creation.box([2, 3, 4])).to_mesh64()
    rebuilt = trimesh.Trimesh(raw.vert_properties[:, :3], raw.tri_verts, process=False)

    assert as_manifold(rebuilt).volume() == pytest.approx(24)
