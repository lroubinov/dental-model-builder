from io import BytesIO

import numpy as np
import pytest
from shapely.geometry import Polygon
import trimesh

from dental_model_builder.catalog import validate_final_stl
from dental_model_builder.manifold_mesh import as_manifold
from dental_model_builder.print_support import (
    add_print_support, bar_lettering_plan, rear_bar, standing_placement, support_lettering,
)


def test_rear_bar_and_standing_foot_export_as_one_closed_model():
    arch = Polygon([(-15, -2), (-8, -2), (-8, 19), (8, 19), (8, -2), (15, -2), (15, 28), (-15, 28)])
    base = trimesh.creation.extrude_polygon(arch, 10, engine="earcut")
    anchors = [(-9, 0, 3.5), (9, 0, 3.5)]
    options = dict(depth=3, height=4, offset=0.3, overlap=2)

    braced = add_print_support(base, anchors, **options)
    assert braced.volume > base.volume
    np.testing.assert_allclose(braced.bounds[0, 2], 0, atol=1e-5)

    upright = add_print_support(base, anchors, **options, tilt=12, foot_depth=10)
    saved = validate_final_stl(BytesIO(upright.export(file_type="stl")))
    assert saved.bounds[0, 2] == pytest.approx(0)
    assert saved.extents[2] > 26
    on_bed = np.isclose(saved.vertices[saved.faces, 2], 0).all(axis=1)
    assert saved.area_faces[on_bed].sum() > 100
    np.testing.assert_allclose(base.extents, [30, 30, 10])

    with pytest.raises(ValueError, match="overlap"):
        add_print_support(base, [(-9, 0, 3.5), (9, -9, 3.5)], **options)


def test_bar_offsets_extended_overlap_and_lettering_autofit():
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance() or QGuiApplication([])
    assert app is not None
    arch = Polygon([(-15, -2), (-8, -2), (-8, 19), (8, 19), (8, -2), (15, -2), (15, 28), (-15, 28)])
    base = trimesh.creation.extrude_polygon(arch, 10, engine="earcut")
    anchors = [(-9, 0, 3.5), (9, 0, 3.5)]
    options = dict(depth=3, height=4, offset=0.3, overlap=10, lateral=1.5)
    bar, frame = rear_bar(base, anchors, **options)
    assert bar.extents[0] == pytest.approx(38)
    assert abs(frame[0, 3]) == pytest.approx(1.5)
    _, height, depth = bar_lettering_plan(bar, frame, "A long sample name", "Arial", 10, 8)
    assert 1.05 <= height <= 3.3 and 0 < depth <= 2.5
    with pytest.raises(ValueError, match="Auto-fit"):
        bar_lettering_plan(bar, frame, "A long sample name", "Arial", 10, 8, autofit=False)
    engraved = add_print_support(base, anchors, **options, text="A long sample name", letter_height=10, letter_depth=8)
    plain = add_print_support(base, anchors, **options)
    assert engraved.is_volume and engraved.volume < plain.volume


def test_uneven_ends_are_level_on_the_bed_and_visible_foot_engraving_is_cut():
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance() or QGuiApplication([])
    assert app is not None
    arch = Polygon([(-15, -2), (-8, -2), (-8, 19), (8, 19), (8, -2), (15, -2), (15, 28), (-15, 28)])
    base = trimesh.creation.extrude_polygon(arch, 12, engine="earcut")
    raw = as_manifold(base).to_mesh64()
    base = trimesh.Trimesh(raw.vert_properties[:, :3], raw.tri_verts, process=False)
    anchors = [(-10, -0.3, 4.8), (10, -0.3, 6.8)]
    options = dict(depth=4, height=4, offset=0.7, overlap=2, level_ends=True)
    bar, frame = rear_bar(base, anchors, **options)
    transform, foot = standing_placement(base, bar, frame, 20, 11)
    ends = trimesh.transform_points(anchors, transform)
    assert ends[0, 2] == pytest.approx(ends[1, 2])
    _, preview, _, _ = support_lettering(bar, frame, "Test", "Arial", 1.7, 0.32, foot=foot)
    assert preview.area > 0.5
    plain = add_print_support(base, anchors, **options, tilt=20, foot_depth=11)
    engraved = add_print_support(base, anchors, **options, tilt=20, foot_depth=11,
                                 text="Test", letter_height=1.7, letter_depth=0.32)
    assert engraved.is_volume and engraved.body_count == 1
    assert engraved.volume < plain.volume
    assert engraved.bounds[0, 2] == pytest.approx(0., abs=1e-6)


def test_overhang_area_counts_only_steeply_downward_faces():
    from dental_model_builder.print_support import overhang_area

    box = trimesh.creation.box((10, 10, 10))
    box.apply_translation((0, 0, 5))
    assert overhang_area(box, np.eye(4)) == pytest.approx(0)
    lifted = np.eye(4)
    lifted[2, 3] = 20
    assert overhang_area(box, lifted) == pytest.approx(100)
