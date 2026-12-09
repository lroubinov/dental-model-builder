import numpy as np
import trimesh
from shapely import get_parts
import pytest

from dental_model_builder.engraving import engrave_name, preview_engraving, text_outline
from experiments.approved_base_hollow import build_hollow, verify_exported_opening


@pytest.mark.parametrize("small_join", [False, True])
def test_touching_edges_are_repaired_at_serialized_stl_precision(tmp_path, small_join):
    from manifold3d import Manifold
    from dental_model_builder.engraving import _separate_touching_edges
    from dental_model_builder.catalog import validate_final_stl

    solid = Manifold.cube([24, 6, 1]).translate([-1, -1, -1])
    solid = solid + Manifold.cube([1, 1, 3]).translate([22, 0, 0])
    positions = (0,) if small_join else (0, 6, 12, 18)
    for x in positions:
        block = Manifold.cube([2, 2, 0.15 if small_join else 2]).translate([x, 0, 0])
        solid = solid + block + block.translate([2, 2, 0])
    raw = solid.to_mesh64()
    mesh = trimesh.Trimesh(raw.vert_properties[:, :3].astype(np.float32), raw.tri_verts)
    counts = np.bincount(mesh.edges_unique_inverse)
    assert mesh.body_count == 1 and mesh.is_winding_consistent
    assert (counts > 2).sum() == len(positions) and not (counts == 1).any()
    result = _separate_touching_edges(solid, mesh)
    path = tmp_path / "repaired.stl"
    result.export(path)
    saved = validate_final_stl(path)
    np.testing.assert_array_equal(saved.bounds, mesh.bounds)
    if small_join:
        assert saved.volume > solid.volume()
    assert 0 < abs(solid.volume() - saved.volume) < 0.00001


def test_automatic_engraving_retries_only_volume_failures(monkeypatch):
    from dental_model_builder import engraving

    gaps = []
    def nearby(mesh, text, *, gum_gap_mm, **options):
        gaps.append(gum_gap_mm)
        if len(gaps) == 1:
            raise engraving.EngravingVolumeError("open edge")
        assert options["depth"] == 0.85 and options["wall_side"] == "both"
        return mesh

    mesh = object()
    monkeypatch.setattr(engraving, "_engrave_at_gap", nearby)
    assert engrave_name(mesh, "Test", gum_gap_mm=-3.2, depth=0.85) is mesh
    assert gaps == pytest.approx([-3.2, -3.1])
    gaps.clear()
    assert engrave_name(mesh, "Test", depth=0.85, autofit=False) is mesh
    assert len(gaps) == 2


def test_create_worker_engraves_even_if_trimmed_scan_has_no_orientation_landmarks(monkeypatch, tmp_path):
    from PySide6.QtGui import QGuiApplication
    from dental_model_builder.gui import BuildWorker
    from dental_model_builder.pipeline import DentalModelPipeline, ModelSettings
    from experiments import crown_cut_line_preview

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QGuiApplication.instance() or QGuiApplication([])
    base = trimesh.creation.box([50, 36, 7])
    base.apply_translation([0, 0, 3.5])
    def missing_landmarks(mesh):
        raise ValueError("No crown landmarks")
    monkeypatch.setattr(crown_cut_line_preview, "face_front", missing_landmarks)
    monkeypatch.setattr(DentalModelPipeline, "automatic_trim", lambda self, mesh, settings: (mesh, 6.7))
    monkeypatch.setattr(DentalModelPipeline, "add_full_base", lambda *_: base.copy())
    worker = BuildWorker(base, ModelSettings(source_is_oriented=True, smart_cleanup=False,
                                             engrave_name=True, engraving_text="רוני כהן"))
    results, errors = [], []
    worker.complete.connect(results.append)
    worker.failed.connect(errors.append)
    worker.run()
    assert not errors and len(results) == 1
    result = results[0]
    assert result.review_required and result.final_mesh.metadata["engraved_name"]
    path = tmp_path / "printable.stl"
    DentalModelPipeline.export(result.final_mesh, path)
    saved = trimesh.load_mesh(path)
    assert saved.is_volume and saved.body_count == 1 and saved.volume < base.volume - 0.05


def test_hebrew_letters_are_recessed_on_both_rear_walls(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance() or QGuiApplication([])
    letters = sorted(get_parts(text_outline("אב")), key=lambda polygon: polygon.centroid.x)
    assert len(letters) == 2
    assert np.isclose(letters[0].area, text_outline("ב").area)
    assert np.isclose(letters[1].area, text_outline("א").area)

    outer = trimesh.creation.box([50, 36, 7])
    outer.apply_translation([0, 0, 3.5])
    hollow = build_hollow(outer, thickness=1.5)
    output = engrave_name(hollow, "רוני כהן", cut_height=6.7, hollow=True)
    assert output.is_volume and output.body_count == 1
    assert hollow.volume > output.volume
    verify_exported_opening(output)
    # Engraved points are recessed from both exterior faces and lie on the
    # rear half of the base, below the original cut line.
    faces = output.vertices
    for side in (-1, 1):
        assert np.any((side * faces[:, 0] > 24.65) & (side * faces[:, 0] < 24.75)
                      & (faces[:, 1] > 0) & (faces[:, 2] > 4) & (faces[:, 2] < 6.7))
    deeper = engrave_name(hollow, "רוני כהן", cut_height=6.7, hollow=True,
                          text_height=1.55, depth=0.45, font="Tahoma")
    verify_exported_opening(deeper)
    for side in (-1, 1):
        vertices = deeper.vertices
        assert np.any((side * vertices[:, 0] > 24.50) & (side * vertices[:, 0] < 24.60)
                      & (vertices[:, 1] > 0) & (vertices[:, 2] > 4) & (vertices[:, 2] < 6.7))
    # The endpoint of the depth check is inside the opposite wall at this depth.
    with pytest.raises(ValueError, match="continuous wall"):
        engrave_name(hollow, "Rona", cut_height=3.0, hollow=True, text_height=1.5,
                     depth=49.0, wall_side="right", autofit=False)
    assert app is not None


def test_preview_shows_both_walls_at_the_requested_letter_height(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance() or QGuiApplication([])
    model = trimesh.creation.box([50, 36, 7])
    model.apply_translation([0, 0, 3.5])
    vertices = model.vertices.copy()
    for height in (1.30, 2.10):
        lettering, displayed_height = preview_engraving(model, "רוני כהן", cut_height=6.7, text_height=height)
        assert displayed_height == height
        for side in (-1, 1):
            wall_letters = lettering.vertices[side * lettering.vertices[:, 0] > 25]
            assert np.isclose(np.ptp(wall_letters[:, 2]), height)
    assert np.array_equal(model.vertices, vertices)
    assert app is not None


def test_engraving_moves_forward_and_up_and_can_fit_a_long_name(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance() or QGuiApplication([])
    model = trimesh.creation.box([50, 36, 7])
    model.apply_translation([0, 0, 3.5])
    rear, _ = preview_engraving(model, "רונה כהן", cut_height=6.7, text_height=1.5,
                                forward_mm=0, gum_gap_mm=0.5)
    front, _ = preview_engraving(model, "רונה כהן", cut_height=6.7, text_height=1.5,
                                 forward_mm=9, gum_gap_mm=0.15)
    assert front.vertices[:, 1].mean() < rear.vertices[:, 1].mean() - 3
    assert np.isclose(front.bounds[1, 2] - rear.bounds[1, 2], 0.35)
    long_name = "מטופלת עם שם משפחה ארוך מאוד"
    lettering, height = preview_engraving(model, long_name, cut_height=6.7, text_height=3.0, wall_side="left")
    assert 1.05 <= height < 3 and np.all(lettering.vertices[:, 0] < 0)
    engraved = engrave_name(model, long_name, cut_height=6.7, text_height=3.0, wall_side="left")
    assert engraved.is_volume and engraved.volume < model.volume
    assert engraved.metadata["engraved_height_mm"] == height
    assert app is not None


def test_detected_first_molar_moves_engraving_up_and_caps_its_height(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance() or QGuiApplication([])
    model = trimesh.creation.box([50, 36, 7])
    model.apply_translation([0, 0, 3.5])
    model.metadata["engraving_molar_targets"] = [[20, -2, 5.9]]
    settings = {"cut_height": 5.5, "wall_side": "right", "text_height": 1.4, "autofit": False}
    auto, _ = preview_engraving(model, "Rona", **settings)
    rear, _ = preview_engraving(model, "Rona", auto_molar=False, **settings)
    assert abs(auto.vertices[:, 1].mean() + 2) < 2
    assert rear.vertices[:, 1].mean() > 3
    assert np.isclose(auto.bounds[1, 2], 5.9 - 0.15)
    engraved = engrave_name(model, "Rona", **settings)
    assert engraved.is_volume
    assert app is not None


def test_hollow_tries_nearby_molar_site_before_building_backing(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication
    from dental_model_builder import engraving

    app = QGuiApplication.instance() or QGuiApplication([])
    model = trimesh.creation.box([50, 36, 7])
    model.apply_translation([0, 0, 3.5])
    model.metadata["engraving_molar_targets"] = [[20, -2, 5.9]]
    place_lettering = engraving.place_lettering
    attempts = []

    def try_site(material, wall, flat, site, *args, **kwargs):
        attempts.append(wall.at(np.array([site[0]]))[0, 1])
        if len(attempts) == 1:
            return None
        return place_lettering(material, wall, flat, site, *args, **kwargs)

    def unexpected_backing(*args, **kwargs):
        pytest.fail("A nearby placement fits without adding internal support.")

    monkeypatch.setattr(engraving, "place_lettering", try_site)
    monkeypatch.setattr(engraving, "backed_lettering", unexpected_backing)
    _, height = preview_engraving(model, "Rona", cut_height=5.5, hollow=True,
                                  wall_side="right", text_height=1.4)
    assert height == 1.4
    assert len(attempts) == 2 and np.all(np.abs(np.array(attempts) + 2) <= 3.0)
    assert app is not None


def test_automatic_engraving_moves_below_protected_tooth(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance() or QGuiApplication([])
    model = trimesh.creation.box([50, 36, 7])
    model.apply_translation([0, 0, 3.5])
    model.metadata["engraving_molar_targets"] = [[20, -2, 5.9]]
    protected = np.array([[25., -2., 5.8]])
    result = engrave_name(model, "Rona", cut_height=5.5, wall_side="right", text_height=1.4,
                          autofit=False, protected_surface=protected)
    recessed = result.vertices[np.isclose(result.vertices[:, 0], 24.7)]
    assert len(recessed) and recessed[:, 2].max() < 5.8 - 0.25
    assert app is not None


def test_freehand_overhanging_text_is_partially_engraved(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication
    from dental_model_builder.engraving import freehand_preview
    from dental_model_builder.printable_edit import patch_locator

    app = QGuiApplication.instance() or QGuiApplication([])
    model = trimesh.creation.box([12, 40, 8])
    placement = ([6, 0, 2], [1, 0, 0], [0, 0, 1])
    _, contact = freehand_preview(patch_locator(model), "A", "Arial", 12, 0.85, placement)
    assert contact.any() and not contact.all()
    result = engrave_name(model, "A", text_height=12, depth=0.85, manual_placement=placement, freehand=True)
    assert result.is_volume and result.volume < model.volume and result.metadata["engraved_height_mm"] == 12
    assert app is not None


def test_relief_uses_common_floor_and_respects_saved_tooth_map(monkeypatch):
    from PySide6.QtGui import QGuiApplication
    from dental_model_builder.engraving import freehand_cutter, engraving_geometry, raised_wall_offsets, BaseWall
    from shapely.geometry import box

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QGuiApplication.instance() or QGuiApplication([])
    model = trimesh.creation.box([8, 12, 6])
    for _ in range(5):
        model = model.subdivide()
    vertices = model.vertices.copy()
    outer = vertices[:, 0] == 4.
    vertices[outer, 0] += 0.8 * np.exp(-(vertices[outer, 2] / 0.45)**2)
    model.vertices = vertices
    placement = ([4.8, 0, 0], [1, 0, 0], [0, 0, 1])
    tool = freehand_cutter(model, "TEST", "Arial", 3., 0.3, placement)
    center = tool.vertices[np.abs(tool.vertices[:, 2]) < 0.2]
    assert center[:, 0].min() < 4.0 and center[:, 0].max() > 4.8

    wall = BaseWall(np.array([[4., -6, 1], [4., 6, 1], [-4., 6, 1], [-4., -6, 1]]))
    band = np.linspace(2, 10, 33)
    def material(z):
        return box(-4, -6, 4 + 0.8 * np.exp(-(z / 0.45)**2), 6)
    surface, floor = raised_wall_offsets(material, wall, (6, -1.5, band), [6.], np.array([1.5]), 3., 0.3)
    assert surface[0] > 0.75 and floor[0] < 0.3
    model.metadata["engraving_tooth_columns"] = [[8, 0, 0.]]
    assert "engraving_tooth_columns" in engraving_geometry(model)
    with pytest.raises(ValueError, match="recognized tooth"):
        engrave_name(model, "TEST", text_height=3., depth=0.3, manual_placement=placement, freehand=True)
    assert app is not None


def test_freehand_wraps_around_cylinder_beyond_tangent_cut_depth(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication
    from dental_model_builder.engraving import freehand_preview
    from dental_model_builder.printable_edit import patch_locator

    app = QGuiApplication.instance() or QGuiApplication([])
    model = trimesh.creation.cylinder(radius=18, height=14, sections=160)
    place = ([18, 0, 0], [1, 0, 0], [0, 0, 1])
    preview, contact = freehand_preview(patch_locator(model), "TEST", "Arial", 4, 0.30, place)
    assert contact.all() and preview.vertices[:, 0].min() < 18 - 0.30
    result = engrave_name(model, "TEST", text_height=4, depth=0.30, manual_placement=place, freehand=True)
    distal = result.vertices[np.abs(result.vertices[:, 1]) > 4]
    assert np.linalg.norm(distal[:, :2], axis=1).min() < 17.8
    assert result.is_volume and app is not None


def test_apply_uses_the_displayed_cutters_without_relocating(monkeypatch):
    from PySide6.QtGui import QGuiApplication
    from dental_model_builder import engraving
    from dental_model_builder.gui import MainWindow

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QGuiApplication.instance() or QGuiApplication([])
    mesh = trimesh.creation.box([40, 35, 12])
    options = dict(text="Test", text_height=2.5, depth=0.85, font="Arial", autofit=False,
                   wall_side="both", manual_placement=None, auto_molar=True, cut_height=4.,
                   rear_rotation=None, forward_mm=6., gum_gap_mm=0.15)
    plan, overlay = MainWindow._prepare_engraving_preview(mesh, options)
    automatic = engraving.engrave_name(mesh, **options)
    monkeypatch.setattr(engraving, "_position_engraving", lambda *a, **kw: pytest.fail("unexpected relocation"))
    applied = engraving.engrave_name(mesh, prepared_plan=plan, **options)
    assert overlay.area > 0 and np.allclose(np.abs(overlay.vertices[:, 0]), 20.)
    assert np.array_equal(applied.faces, automatic.faces) and np.array_equal(applied.vertices, automatic.vertices)
    assert app is not None


def test_manual_engraving_on_an_arbitrarily_oriented_stl(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance() or QGuiApplication([])
    mesh = trimesh.creation.box([12, 30, 8])
    rotation = trimesh.transformations.rotation_matrix(0.8, [0, 1, 0])
    mesh.apply_transform(rotation)
    direction = rotation[:3, :3]
    placement = (direction @ [6, 0, 0], direction @ [1, 0, 0], direction @ [0, 0, 1])
    lettering, height = preview_engraving(mesh, "Rona", text_height=1.8, manual_placement=placement)
    assert height == 1.8 and np.allclose(lettering.vertices @ placement[1], 6.08)
    result = engrave_name(mesh, "Rona", text_height=1.8, manual_placement=placement)
    assert result.is_volume and result.volume < mesh.volume

    thin = trimesh.creation.box([0.35, 30, 8])
    with pytest.raises(ValueError, match="thicker surface"):
        engrave_name(thin, "Rona", text_height=1.8, autofit=False,
                     manual_placement=([0.175, 0, 0], [1, 0, 0], [0, 0, 1]))
    with pytest.raises(ValueError, match="misses the wall"):
        preview_engraving(trimesh.creation.box([12, 30, 8]), "Rona", text_height=1.8, autofit=False,
                          manual_placement=([6, 14.9, 0], [1, 0, 0], [0, 0, 1]))
    assert app is not None


def test_manual_preview_and_engraving_use_the_same_autofit_height(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance() or QGuiApplication([])
    model = trimesh.creation.box([12, 30, 2.2])
    options = {"text_height": 3.0, "manual_placement": ([6, 0, 0], [1, 0, 0], [0, 0, 1])}
    preview, height = preview_engraving(model, "Rona", **options)
    assert 1.05 <= height < 2.2
    assert np.isclose(preview.extents[2], height)
    result = engrave_name(model, "Rona", **options)
    assert result.metadata["engraved_height_mm"] == height
    recessed = result.vertices[np.isclose(result.vertices[:, 0], 5.7)]
    assert np.isclose(np.ptp(recessed[:, 2]), height)
    assert app is not None


@pytest.mark.parametrize(("manual", "wall", "depth"), [(False, 0.75, 0.90), (True, 0.75, 0.90),
                                                       (True, 0.45, 0.85)])
def test_thin_hollow_engraving_adds_backing_under_the_groove(monkeypatch, manual, wall, depth):
    from PySide6.QtGui import QGuiApplication
    from shapely.geometry import box, Polygon

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QGuiApplication.instance() or QGuiApplication([])
    outline = Polygon(box(-6, -15, 6, 15).exterior.coords,
                      [box(-6 + wall, -15 + wall, 6 - wall, 15 - wall).exterior.coords])
    mesh = trimesh.creation.extrude_polygon(outline, 7, engine="earcut")
    options = {"cut_height": 5.0, "wall_side": "right", "text_height": 1.4, "depth": depth,
               "hollow": True, "autofit": False}
    if manual:
        options["manual_placement"] = ([6., 0., 3.5], [1., 0., 0.], [0., 0., 1.])
    preview, height = preview_engraving(mesh, "Rona", **options)
    assert height == 1.4 and len(preview.faces)
    result = engrave_name(mesh, "Rona", **options)
    assert result.metadata["engraving_has_backing"]
    assert np.any(np.isclose(result.vertices[:, 0], 6.0 - depth))
    assert np.any(np.isclose(result.vertices[:, 0], 6.0 - depth - 0.65))
    assert result.is_volume and np.allclose(result.bounds, mesh.bounds)
    verify_exported_opening(result)
    assert app is not None


def test_negative_offset_follows_a_receding_surface_above_the_gum_line(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication
    from dental_model_builder.pipeline import ModelSettings

    app = QGuiApplication.instance() or QGuiApplication([])
    model = trimesh.creation.box([50, 36, 8])
    model.apply_translation([0, 0, 4])
    upper = model.vertices[:, 2] > 7
    model.vertices[upper, 0] *= 0.94
    cut = 3.5
    opts = {"cut_height": cut, "text_height": 1.6, "gum_gap_mm": -0.65, "wall_side": "right"}
    ModelSettings(engrave_name=True, engraving_gum_gap_mm=-0.65).validate()
    preview, height = preview_engraving(model, "Rona", **opts)
    assert height == 1.6 and np.isclose(preview.bounds[1, 2], cut + 0.65)
    x, _, z = preview.vertices.T
    assert np.allclose(x, 25 - (1.5 / 8) * z + 0.08, atol=0.02)
    result = engrave_name(model, "Rona", **opts)
    assert result.is_volume and result.volume < model.volume and app is not None


def test_negative_engraving_offset_is_limited_by_the_model_geometry(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication
    from dental_model_builder.pipeline import ModelSettings

    app = QGuiApplication.instance() or QGuiApplication([])
    model = trimesh.creation.box([50, 36, 18])
    model.apply_translation([0, 0, 9])
    opts = {"cut_height": 3.5, "text_height": 1.6, "wall_side": "right"}
    ModelSettings(engrave_name=True, engraving_gum_gap_mm=-1e20).validate()
    preview, _ = preview_engraving(model, "Rona", gum_gap_mm=-6, **opts)
    assert np.isclose(preview.bounds[1, 2], 9.5)
    assert engrave_name(model, "Rona", gum_gap_mm=-6, **opts).volume < model.volume
    with pytest.raises(ValueError, match="above the model"):
        preview_engraving(model, "Rona", gum_gap_mm=-1e20, **opts)
    assert app is not None


@pytest.mark.parametrize("gum_gap", [0.15, -0.65])
def test_engraving_past_the_former_depth_cap(monkeypatch, gum_gap):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication
    from dental_model_builder.pipeline import ModelSettings

    app = QGuiApplication.instance() or QGuiApplication([])
    model = trimesh.creation.box([50, 36, 8])
    model.apply_translation([0, 0, 4])
    depth = 5.0
    ModelSettings(engrave_name=True, engraving_depth_mm=depth).validate()
    opts = {"cut_height": 4.0, "text_height": 1.6, "gum_gap_mm": gum_gap, "wall_side": "right"}
    output = engrave_name(model, "Rona", depth=depth, **opts)
    assert output.is_volume and output.volume < model.volume
    assert np.any(np.isclose(output.vertices[:, 0], 25 - depth))
    with pytest.raises(ValueError, match="exceeds the dimensions"):
        preview_engraving(model, "Rona", depth=1e200, **opts)
    assert app is not None


def test_hollow_engraving_reports_wall_and_accepts_thick_wall(monkeypatch):
    from PySide6.QtGui import QGuiApplication
    from dental_model_builder.engraving import freehand_cutter

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QGuiApplication.instance() or QGuiApplication([])

    def shell(wall):
        outer = trimesh.creation.box([30, 30, 30])
        inner = trimesh.creation.box([30 - 2 * wall] * 3)
        inner.invert()
        model = trimesh.util.concatenate([outer, inner]).subdivide().subdivide().subdivide()
        model.metadata["model_type"] = "Hollow"
        return model

    placement = ([15, 0, 0], [1, 0, 0], [0, 0, 1])
    assert freehand_cutter(shell(3.0), "A", "Arial", 3., 0.3, placement, hollow=True) is not None
    try:
        freehand_cutter(shell(0.4), "A", "Arial", 3., 0.3, placement, hollow=True)
    except ValueError as error:
        assert "wall under the text is" in str(error)
    else:
        raise AssertionError("a 0.4 mm wall must be refused")
    assert app is not None


def _hollow_box(wall):
    """A box with a cavity that is open from below, like a Hollow model."""
    from manifold3d import Manifold

    outer = Manifold.cube([30, 30, 30], center=True)
    inner = Manifold.cube([30 - 2 * wall, 30 - 2 * wall, 40], center=True).translate([0, 0, 15 - wall - 20])
    mesh = (outer - inner).to_mesh64()
    model = trimesh.Trimesh(mesh.vert_properties[:, :3], mesh.tri_verts).subdivide().subdivide().subdivide()
    model.metadata["model_type"] = "Hollow"
    return model


def test_thin_hollow_wall_is_thickened_locally_behind_the_letters(monkeypatch):
    from PySide6.QtGui import QGuiApplication

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QGuiApplication.instance() or QGuiApplication([])
    model = _hollow_box(0.4)
    placement = ([15, 0, 0], [1, 0, 0], [0, 0, 1])
    result = engrave_name(model, "A", text_height=3., depth=0.3, manual_placement=placement, freehand=True, hollow=True)
    assert result.is_volume and result.body_count == 1
    assert result.metadata["engraving_has_backing"] and result.metadata["engraved_name"]
    assert np.allclose(result.bounds, model.bounds, atol=1e-4)
    assert app is not None


def test_raised_letters_stand_above_the_surface(monkeypatch):
    from PySide6.QtGui import QGuiApplication

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QGuiApplication.instance() or QGuiApplication([])
    model = trimesh.creation.box([30, 30, 30]).subdivide().subdivide().subdivide()
    placement = ([15, 0, 0], [1, 0, 0], [0, 0, 1])
    result = engrave_name(model, "A", text_height=6., depth=0.4, manual_placement=placement, freehand=True, raised=True)
    assert result.is_volume and result.body_count == 1 and result.volume > model.volume
    assert result.metadata["engraved_raised"] is True
    assert 0.3 < result.bounds[1][0] - model.bounds[1][0] <= 0.5
    assert app is not None


def test_raised_letters_without_a_picked_spot_use_the_automatic_wall_position(monkeypatch):
    from PySide6.QtGui import QGuiApplication

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QGuiApplication.instance() or QGuiApplication([])
    model = trimesh.creation.box([60, 40, 30]).subdivide().subdivide().subdivide()
    model.metadata["engraving_cut_height"] = 5.0
    result = engrave_name(model, "AB", text_height=4., depth=0.4, cut_height=5.0, raised=True, wall_side="left")
    assert result.is_volume and result.volume > model.volume
    assert result.metadata["engraved_raised"] is True
    assert app is not None
