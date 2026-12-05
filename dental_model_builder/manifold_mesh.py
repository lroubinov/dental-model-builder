"""Convert triangle meshes to the array layout required by Manifold3D."""

from manifold3d import Manifold, Mesh64
import numpy as np


def mesh64_from_mesh(mesh):
    # A contiguous view returned by to_mesh64() can still be read-only.
    return Mesh64(
        vert_properties=np.require(mesh.vertices, dtype=np.float64, requirements=("C", "A", "W")),
        tri_verts=np.require(mesh.faces, dtype=np.uint64, requirements=("C", "A", "W")),
    )


def as_manifold(mesh):
    solid = Manifold(mesh64_from_mesh(mesh))
    if solid.is_empty():
        raise ValueError(f"Could not construct a volume: {solid.status()}")
    return solid
