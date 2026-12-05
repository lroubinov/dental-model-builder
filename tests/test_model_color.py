import numpy as np
import trimesh

from dental_model_builder.model_color import crown_mask, dental_rgb, inherit_patch_enamel, pack_crowns


def test_enamel_gingiva_and_generated_base_have_distinct_local_shades(monkeypatch):
    monkeypatch.setattr("dental_model_builder.model_color.material_tiles",
                        lambda: [np.zeros((64, 64)), np.zeros((64, 64))])
    points = np.array([
        [0, 0, 1.4], [0, 0, 4.8], [0, 0, 1.2], [2, 0, 1.2], [0, 0, 0.0],
    ])
    teeth = np.array([True, True, False, False, False])
    guide = np.array([[0, 0, 0.8], [1, 0, 0.8], [2, 0, 0.8]])
    colors = dental_rgb(points, teeth, {"engraving_wall": guide}).astype(int)
    neck, tip, gum_near, gum_far, base = colors
    assert tip.min() > neck.min() and np.ptp(tip) < np.ptp(neck)
    assert gum_far[0] > gum_near[0]
    assert gum_far[0] - gum_far[1] > base[0] - base[1]
    np.testing.assert_array_equal(points[:, 2], [1.4, 4.8, 1.2, 1.2, 0.0])


def test_bracket_fill_inherits_enamel_across_rim_but_leaves_existing_gingiva():
    ring = np.array([[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
    vertices = np.vstack((ring, [0.45, 0, 0.7]))
    scan = trimesh.Trimesh(vertices, [[0, 1, 4]], process=False)
    scan.metadata["color_crown_cells"] = pack_crowns(ring)
    filled = trimesh.Trimesh(np.vstack((vertices, [0, 0, 1])), [[0, 1, 5]], process=False)
    filled.metadata.update(scan.metadata)
    inherit_patch_enamel(scan, filled, [np.arange(len(ring))])
    np.testing.assert_array_equal(crown_mask(filled.vertices, filled.metadata), [1, 1, 1, 1, 0, 1])
