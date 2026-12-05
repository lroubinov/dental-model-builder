import numpy as np
import pytest
import trimesh
from manifold3d import Manifold

from dental_model_builder.manifold_mesh import as_manifold
from dental_model_builder.tooth_library import attach_crown, remove_crown
from experiments.approved_base_hollow import verify_exported_opening


def test_remove_crown_does_not_restore_faces_outside_its_local_window():
    base = trimesh.creation.box([20, 18, 6])
    crown = trimesh.creation.icosphere(subdivisions=2, radius=2).apply_translation([0, 0, 4.3])
    attached = attach_crown(base, crown)
    notch = Manifold.cube([0.5, 0.5, 1.8]).translate([2.45, -0.25, 2.2])
    raw = (as_manifold(attached) - notch).to_mesh64()
    edited = trimesh.Trimesh(raw.vert_properties[:, :3], raw.tri_verts, process=False, metadata=attached.metadata)
    recovered = remove_crown(edited, 0)
    assert recovered.is_volume and recovered.body_count == 1
    assert recovered.volume == pytest.approx(base.volume - 0.5 * 0.5 * 0.8, abs=2e-5)
    assert not recovered.metadata["attached_crowns"]


def test_remove_crown_keeps_the_hollow_opening():
    base = trimesh.creation.annulus(r_min=3, r_max=6, height=4, sections=64)
    base.metadata["model_type"] = "Hollow"
    crown = trimesh.creation.icosphere(subdivisions=2, radius=1.55).apply_translation([4.5, 0, 2.8])
    recovered = remove_crown(attach_crown(base, crown), 0)
    assert recovered.is_volume and recovered.body_count == 1
    assert recovered.volume == pytest.approx(base.volume, abs=1e-4)
    np.testing.assert_allclose(recovered.bounds, base.bounds, atol=1e-6)
    verify_exported_opening(recovered)
