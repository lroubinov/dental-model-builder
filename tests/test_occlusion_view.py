import numpy as np
import trimesh

from dental_model_builder.occlusion_view import load_scan_for_comparison


def test_occlusion_preview_preserves_the_original_relative_stl_coordinates(tmp_path):
    upper = trimesh.creation.box([12, 10, 4])
    lower = upper.copy().apply_translation([2, -4, -9])
    centers = []
    for jaw, mesh in (("UpperJaw", upper), ("LowerJaw", lower)):
        path = tmp_path / f"{jaw}.stl"
        mesh.export(path)
        original = path.read_bytes()
        loaded = load_scan_for_comparison(path)
        assert loaded.is_volume
        np.testing.assert_array_equal(loaded.bounds, mesh.bounds)
        assert path.read_bytes() == original
        centers.append(loaded.bounds.mean(axis=0))
    np.testing.assert_array_equal(centers[1] - centers[0], [2, -4, -9])
