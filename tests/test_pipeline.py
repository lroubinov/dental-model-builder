from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import mapbox_earcut
import pytest
import trimesh
from shapely.geometry import Point, Polygon

from dental_model_builder.pipeline import DentalModelPipeline, MeshReport, ModelBuildError, ModelSettings, _boundary_edges


def test_surface_trim_removes_detached_scrap_but_keeps_protected_regions():
    from experiments.dentalmodelseg_surface_margin import DisconnectedTrimError, trim_surface

    main = trimesh.creation.box([10, 10, 5])
    island = trimesh.creation.box([0.5, 0.5, 0.5]).apply_translation([12, 0, 0])
    scan = trimesh.util.concatenate((main, island))
    score = np.zeros(len(scan.vertices))
    score[0] = 1
    projection = (main.vertices[[0]], 1)
    checked, *_ = trim_surface(scan, None, score, np.zeros_like(score), 1, crown_projection=projection)
    assert checked.body_count == 1 and checked.metadata["trim_removed_islands"] == 1
    score[-1] = 1
    with pytest.raises(DisconnectedTrimError, match="protected tooth"):
        trim_surface(scan, None, score, np.zeros_like(score), 1, crown_projection=projection)


def test_concave_horseshoe_base_does_not_bridge_the_center():
    outline = np.asarray(
        [[0, 0], [8, 0], [8, 8], [6, 8], [6, 3], [2, 3], [2, 8], [0, 8]],
        dtype=np.float64,
    )
    vertices = np.column_stack([outline, np.zeros(len(outline))])
    faces = np.asarray(
        mapbox_earcut.triangulate_float64(
            np.ascontiguousarray(outline), np.asarray([len(outline)], dtype=np.uint32)
        ),
        dtype=np.int64,
    ).reshape(-1, 3)
    open_top = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    result = DentalModelPipeline().add_horseshoe_base(open_top, trim_height=0.0, base_height=3.0)
    bottom = result.faces[
        np.all(np.isclose(result.vertices[result.faces][:, :, 2], -3.0), axis=1)
    ]

    assert result.is_watertight
    assert not any(
        Polygon(result.vertices[face][:, :2]).covers(Point(4.0, 6.0)) for face in bottom
    )


def test_full_base_bridges_the_arch_center():
    outline = np.asarray(
        [[0, 0], [8, 0], [8, 8], [6, 8], [6, 3], [2, 3], [2, 8], [0, 8]],
        dtype=np.float64,
    )
    vertices = np.column_stack([outline, np.zeros(len(outline))])
    faces = np.asarray(
        mapbox_earcut.triangulate_float64(
            np.ascontiguousarray(outline), np.asarray([len(outline)], dtype=np.uint32)
        ),
        dtype=np.int64,
    ).reshape(-1, 3)
    open_top = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    result = DentalModelPipeline().add_full_base(
        open_top, trim_height=0.0, base_height=3.0
    )
    bottom = result.faces[
        np.all(np.isclose(result.vertices[result.faces][:, :, 2], -3.0), axis=1)
    ]

    assert result.is_watertight
    assert any(
        Polygon(result.vertices[face][:, :2]).covers(Point(4.0, 6.0))
        for face in bottom
    )


def test_wall_outline_bridges_small_flutes_without_filling_the_arch():
    from experiments.build_trimmed_scan_base import smooth_wall_outline

    border = Polygon([(0, 0), (10, 0), (10, 3), (9.6, 3.3), (10, 3.6),
                      (10, 9), (7, 9), (7, 3), (3, 3), (3, 9), (0, 9)])
    wall = smooth_wall_outline(border)
    assert wall.covers(border)
    assert wall.covers(Point(9.9, 3.3))
    assert not wall.covers(Point(5, 5))
    assert border.buffer(0.68).covers(wall)


def test_gingival_collar_eases_below_the_seam_without_moving_either_outline():
    from experiments.build_trimmed_scan_base import round_gingival_join

    vertices = np.array([[0., 0., 0.], [0., 4., 0.], [3., 0., 0.], [3., 4., 0.]])
    points, faces = round_gingival_join(vertices, np.array([[0, 2, 1], [1, 2, 3]]), [0, 1], [2, 3])
    np.testing.assert_array_equal(points[:4], vertices)
    assert len(faces) > 2
    assert points[4:, 2].min() < -0.20
    assert points[4:, 2].max() < 0.


def test_tall_tooth_based_wall_is_editable_without_reaching_hollow_rim():
    from dental_model_builder.brush import brush_patch, triangle_neighbors
    from dental_model_builder.printable_edit import edit_printable
    from experiments.approved_base_hollow import build_hollow, verify_exported_opening
    from experiments.build_trimmed_scan_base import build_solid

    scan = trimesh.creation.cylinder(radius=10, height=2, sections=24)
    scan.update_faces(~np.isclose(scan.vertices[scan.faces, 2], -1).all(axis=1))
    scan.remove_unreferenced_vertices()
    solid = build_solid(scan, base_height=8.0, shorten_front=False)
    assert solid.is_volume and solid.body_count == 1
    np.testing.assert_allclose(solid.vertices[:len(scan.vertices)], scan.vertices)
    walls = solid.triangles[(np.abs(solid.face_normals[:, 2]) < 0.01) & (solid.triangles_center[:, 2] < -2.4)]
    assert np.max(np.ptp(walls[:, :, 2], axis=1)) <= 1.2
    assert np.max(np.linalg.norm(np.ptp(walls[:, :, :2], axis=1), axis=1)) <= 1.8 + 1e-6

    hollow = build_hollow(solid, thickness=2.0)
    verify_exported_opening(hollow)
    bottom = hollow.bounds[0, 2]
    centers = hollow.triangles_center
    point = np.array([solid.bounds[1, 0], 0, bottom + 3.5])
    candidates = np.flatnonzero(np.linalg.norm(centers - point, axis=1) < 3)
    selected = brush_patch(point, np.array([-1.0, 0, 0]), 1.3, centers[candidates], hollow.triangles[candidates],
                           candidates, triangle_neighbors(hollow), 0.8)
    assert len(selected) > 1
    assert hollow.triangles[selected, :, 2].min() > bottom + 0.5
    edited = edit_printable(hollow, selected, hollow=True)
    assert edited.is_volume and edited.body_count == 1
    verify_exported_opening(edited)


def test_mesh_report_counts_faces_sharing_only_a_vertex_as_separate():
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 1]],
        faces=[[0, 1, 2], [0, 3, 4]],
        process=False,
    )
    assert MeshReport.from_mesh(mesh).components == 2


def dental_like_open_scan() -> trimesh.Trimesh:
    """A deterministic open, arched height field that resembles a coarse dental scan."""
    nx, ny = 50, 40
    x = np.linspace(-28.0, 28.0, nx)
    y = np.linspace(-20.0, 20.0, ny)
    xx, yy = np.meshgrid(x, y)
    arch = np.exp(-((np.sqrt((xx / 1.15) ** 2 + (yy + 2.0) ** 2) - 16.0) / 4.0) ** 2)
    bumps = np.zeros_like(xx)
    for angle in np.linspace(0.15, np.pi - 0.15, 10):
        cx, cy = 19.0 * np.cos(angle), 16.0 * np.sin(angle) - 5.0
        bumps += 4.0 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 10.0)
    zz = 2.0 + 5.0 * arch + bumps + 0.012 * xx
    zz[[0, -1], :] = 0.0
    zz[:, [0, -1]] = 0.0
    vertices = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    faces = []
    for row in range(ny - 1):
        for col in range(nx - 1):
            a = row * nx + col
            b = a + 1
            c = a + nx
            d = c + 1
            faces.extend([[a, b, d], [a, d, c]])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    transform = trimesh.transformations.rotation_matrix(np.radians(27), [0.3, 0.8, 0.2])
    mesh.apply_transform(transform)
    return mesh


def test_pipeline_produces_closed_model():
    result = DentalModelPipeline().run(
        dental_like_open_scan(),
        ModelSettings(base_height_mm=3.0, trim_percentile=5.0),
    )
    assert list(result.stages) == ["Loaded scan", "Cleaned", "Oriented", "Trimmed", "Printable model"]
    assert result.report is not None
    assert result.report.watertight
    assert result.report.components == 1
    assert len(_boundary_edges(result.final_mesh)) == 0


def test_local_reference_case_rebuild(tmp_path, monkeypatch):
    from dental_model_builder.regression import save_case, main
    monkeypatch.setenv("DENTAL_MODEL_DATA", str(tmp_path))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    scan = dental_like_open_scan()
    settings = ModelSettings(base_height_mm=3, trim_percentile=5)
    result = DentalModelPipeline().run(scan, settings)
    save_case("synthetic arch", scan, result.final_mesh, settings)
    assert main() == 0


def test_horseshoe_is_an_available_printable_model_type():
    result = DentalModelPipeline().run(
        dental_like_open_scan(),
        ModelSettings(model_type="Horseshoe", base_height_mm=3.0, trim_percentile=5.0),
    )
    assert result.report is not None
    assert result.report.watertight
    assert result.report.boundary_edges == 0


def test_hollow_is_watertight_and_uses_less_material_than_full_base():
    pipeline = DentalModelPipeline()
    scan = dental_like_open_scan()
    full = pipeline.run(
        scan,
        ModelSettings(model_type="Full Base", base_height_mm=4.0, trim_percentile=5.0),
    )
    hollow = pipeline.run(
        scan,
        ModelSettings(
            model_type="Hollow",
            base_height_mm=4.0,
            wall_thickness_mm=1.5,
            trim_percentile=5.0,
        ),
    )

    assert hollow.report is not None
    assert hollow.report.watertight
    assert hollow.report.components == 1
    assert abs(float(hollow.final_mesh.volume)) < abs(float(full.final_mesh.volume))


def test_export_round_trip(tmp_path):
    pipeline = DentalModelPipeline()
    result = pipeline.run(dental_like_open_scan(), ModelSettings(trim_percentile=5.0))
    destination = tmp_path / "printable.stl"
    pipeline.export(result.final_mesh, destination)
    loaded = trimesh.load_mesh(destination)
    assert destination.exists()
    assert loaded.is_watertight


def test_cleanup_drops_tiny_component():
    scan = dental_like_open_scan()
    speck = trimesh.creation.icosphere(subdivisions=1, radius=0.1)
    combined = trimesh.util.concatenate([scan, speck])
    cleaned = DentalModelPipeline().clean(combined, ModelSettings())
    assert len(cleaned.split(only_watertight=False)) == 1


def test_user_rotation_still_produces_level_fixed_height_model():
    result = DentalModelPipeline().run(
        dental_like_open_scan(),
        ModelSettings(
            trim_percentile=5.0,
            rotation_x_deg=5.0,
            rotation_y_deg=-4.0,
            model_height_mm=20.0,
        ),
    )
    assert result.report is not None
    assert result.report.watertight
    assert result.report.components == 1
    assert np.isclose(float(np.ptp(result.final_mesh.vertices[:, 2])), 20.0)


def test_scan_hole_above_cut_is_capped_instead_of_rejecting_model():
    scan = dental_like_open_scan()
    centers = np.asarray(scan.triangles_center)
    target = centers[np.argmax(centers[:, 2])]
    distances = np.linalg.norm(centers - target, axis=1)
    scan.update_faces(distances > np.partition(distances, 35)[35])
    scan.remove_unreferenced_vertices()

    result = DentalModelPipeline().run(
        scan,
        ModelSettings(trim_percentile=5.0, model_height_mm=20.0),
    )
    assert result.report is not None
    assert result.report.watertight
    assert result.report.boundary_edges == 0


def test_larger_scan_opening_requires_a_clear_near_planar_rim():
    from experiments.build_trimmed_scan_base import fill_scan_hole

    vertices = np.array([[0, 0, 0], [1.1, 0, 0], [1.1, 1.1, 0], [0, 1.1, 0],
                         [0.2, 0.2, 0], [0.6, 0.2, 0], [0.2, 0.6, 0], [-0.5, 0, 0]])
    scan = trimesh.Trimesh(vertices=vertices, faces=[[0, 3, 7]], process=False)
    ring = np.arange(4)
    review = []
    assert fill_scan_hole(scan, ring, review_openings=review).shape == (2, 3)
    assert np.allclose(review, [(4.4, 1.21)])
    assert np.array_equal(scan.vertices, vertices)

    warped = scan.copy()
    warped.vertices[2, 2] = 0.4
    with pytest.raises(ValueError, match="near-planar rim"):
        fill_scan_hole(warped, ring)

    blocked = trimesh.Trimesh(vertices=vertices, faces=[[0, 3, 7], [4, 5, 6]], process=False)
    with pytest.raises(ValueError, match="near-planar rim"):
        fill_scan_hole(blocked, ring)


def test_exported_hollow_needs_one_nested_bottom_opening():
    from experiments.approved_base_hollow import HollowOpeningError, verify_exported_opening

    ring = trimesh.creation.annulus(r_min=3, r_max=5, height=3)
    verify_exported_opening(ring)
    with pytest.raises(HollowOpeningError, match="one continuous opening"):
        verify_exported_opening(trimesh.creation.cylinder(radius=5, height=3))


def test_local_scan_opening_repair_respects_protected_surface():
    from scipy.spatial import cKDTree
    from experiments.build_trimmed_scan_base import fill_scan_hole

    vertices = np.array([
        [0, 0, 0], [1.4, 0, 0], [1.4, 1.4, 0.2], [0, 1.4, 0], [-1, 1.4, 0],
    ])
    scan = trimesh.Trimesh(vertices, [[0, 3, 4]], process=False)
    rim = np.arange(4)
    review = []
    patch = fill_scan_hole(scan, rim, review_openings=review, protected_index=cKDTree([[4, 4, 4]]))
    assert patch.shape == (2, 3) and len(review) == 1
    assert np.array_equal(scan.vertices, vertices)
    with pytest.raises(ValueError, match="Unexpected scan opening"):
        fill_scan_hole(scan, rim, protected_index=cKDTree([vertices[0]]))


def test_cut_projection_does_not_move_protected_rim_vertices():
    from experiments.build_trimmed_scan_base import repair_cut_projection

    rim = np.array([
        [-4, -2], [-2, -2], [-1, -2], [-0.5, -2], [0, -1.8],
        [0.35, -2.15], [0.1, -2.15], [0.55, -1.85], [1, -2],
        [1.4, -2], [2, -2], [4, -2], [4, 2], [0, 2], [-4, 2],
    ])
    assert not Polygon(rim).is_valid
    unlocked, _ = repair_cut_projection(rim.copy())
    assert not np.allclose(unlocked[4], rim[4])

    locked = np.arange(len(rim)) == 4
    corrected, polygon = repair_cut_projection(rim.copy(), locked)
    assert polygon.is_valid and np.array_equal(corrected[locked], rim[locked])


@pytest.mark.parametrize(("use_gpu", "expected_triangles"), [(False, 45_000), (True, 90_000)])
def test_automatic_cut_reports_failed_attempts_and_reuses_recognition(monkeypatch, use_gpu, expected_triangles):
    from dental_model_builder import tooth_based

    runs = []
    trim_caches = []
    recognition = object()

    def recognize(scan, gpu, progress, *, face_limit):
        assert gpu == use_gpu
        assert face_limit == expected_triangles
        runs.append(recognition)
        return recognition

    def fail_trim(scan, settings, progress, *, recognition, trim_cache, **kwargs):
        assert recognition is runs[0]
        trim_caches.append(trim_cache)
        if settings.gingival_margin_auto:
            raise ValueError("The projected cut folds.")
        raise ValueError("The base does not cover the retained scan.")

    monkeypatch.setattr(tooth_based, "saved_prediction", recognize)
    def check_coverage(scan, result, gpu, progress, *, face_limit):
        assert gpu == use_gpu
        assert face_limit == expected_triangles
        return result, None, []

    monkeypatch.setattr(tooth_based, "check_crown_coverage", check_coverage)
    monkeypatch.setattr(tooth_based, "trim_by_teeth", fail_trim)

    with pytest.raises(ModelBuildError) as failure:
        DentalModelPipeline().run(
            dental_like_open_scan(),
            ModelSettings(gingival_margin_auto=True, tooth_gpu=use_gpu, tooth_gpu_face_limit=90_000),
        )

    assert runs == [recognition]
    assert len(trim_caches) == 4 and all(cache is trim_caches[0] for cache in trim_caches)
    assert "Auto — The projected cut folds." in str(failure.value)
    assert "6 mm — The base does not cover the retained scan." in str(failure.value)


@pytest.mark.parametrize(("face_limit", "scan_faces", "expected"), [
    (45_000, 180_000, [67_500, 45_000]),
    (90_000, 180_000, [120_000, 90_000]),
    (120_000, 180_000, [120_000]),
    (90_000, 20_000, [90_000]),
])
def test_gpu_recognition_retries_use_the_selected_triangle_budget(monkeypatch, face_limit, scan_faces, expected):
    from dental_model_builder import tooth_based

    prediction = tooth_based.surface(trimesh.creation.box())
    prediction.point_data["DentalModelSegLabel"] = np.ones(prediction.n_points)
    scan = Mock(vertices=prediction.points, faces=range(scan_faces))
    attempts = []

    def recognize(scan, use_gpu, progress, *, face_limit):
        attempts.append(face_limit)
        raise ModelBuildError("Test prediction failure")

    monkeypatch.setattr(tooth_based, "face_front", lambda scan: np.eye(4))
    monkeypatch.setattr(tooth_based, "partial_rotation", lambda scan: (np.eye(4),))
    monkeypatch.setattr(tooth_based, "suspected_crown_mask", lambda points, *_: np.arange(len(points)) == 0)
    monkeypatch.setattr(tooth_based, "saved_prediction", recognize)
    recognition = prediction, np.ones(prediction.n_points)
    tooth_based.check_crown_coverage(scan, recognition, True, lambda *_: None, face_limit=face_limit)
    assert attempts == expected


def test_manual_deletion_reuses_cached_labels_only_outside_recognized_teeth(monkeypatch):
    from dental_model_builder import tooth_based

    original = trimesh.creation.icosphere(subdivisions=1)
    score = np.zeros(len(original.vertices))
    score[original.faces[0, :2]] = 1.0
    prediction = object()

    def cached(scan, settings, progress, *, cache_only):
        assert scan is original and cache_only
        return (prediction, score), None, []

    monkeypatch.setattr(tooth_based, "recognize_tooth_scan", cached)
    unchanged, _, _ = tooth_based.reuse_recognition_after_face_deletion(
        original, original.copy(), np.ones(len(original.faces), dtype=bool), ModelSettings(), lambda *_: None,
    )
    assert unchanged[0] is prediction and unchanged[1] is score
    for face_id in (0, 1 + np.flatnonzero((score[original.faces[1:]] == 0).all(axis=1))[0]):
        mask = np.arange(len(original.faces)) != face_id
        edited = trimesh.Trimesh(original.vertices, original.faces[mask], process=False)
        edited.remove_unreferenced_vertices()
        if face_id == 0:
            with pytest.raises(ModelBuildError, match="removed part of the recognized tooth"):
                tooth_based.reuse_recognition_after_face_deletion(original, edited, mask, ModelSettings(), lambda *_: None)
        else:
            (used, transferred), _, _ = tooth_based.reuse_recognition_after_face_deletion(
                original, edited, mask, ModelSettings(), lambda *_: None,
            )
            assert used is prediction
            assert np.array_equal(transferred, score[np.unique(original.faces[mask])])


def test_recognition_recovers_from_unreadable_legacy_result(monkeypatch, tmp_path):
    from pathlib import Path
    from dental_model_builder import recognition_setup, tooth_based

    runtime = tmp_path / "DentalModelSeg"
    (runtime / "Scripts").mkdir(parents=True)
    (runtime / "Scripts" / "python.exe").touch()
    (runtime / "dentalmodelseg-official.pt").touch()
    monkeypatch.setenv("DENTALMODELSEG_HOME", str(tmp_path))
    monkeypatch.setattr(recognition_setup, "ensure_runtime", lambda *_: None)
    # Do not let the graphics-card probe of this computer change the runtime folder or call the mocked run().
    monkeypatch.setattr(recognition_setup, "cuda128_required", lambda: False)
    scan = trimesh.creation.box()
    prediction = tooth_based.surface(scan)
    prediction.point_data["DentalModelSegLabel"] = np.array([2, 33] * 4)

    def recognize(command, **kwargs):
        prediction.save(Path(command[command.index("--out") + 1]) / "scan_pred.vtk")
        return Mock(returncode=0)

    worker = Mock(side_effect=recognize)
    monkeypatch.setattr(tooth_based.subprocess, "run", worker)
    def read(cache_only=False):
        return tooth_based.saved_prediction(scan, False, lambda *_: None, cache_only=cache_only)[1]

    expected = read()
    shared, = (tmp_path / "tooth-predictions").glob("*.shared.vtk")
    legacy = shared.with_suffix("").with_suffix(".vtk")
    shared.rename(legacy)
    np.testing.assert_array_equal(read(True), expected)
    legacy.write_bytes(b"")
    with pytest.raises(ModelBuildError, match="Turn off Reuse"):
        read(True)
    np.testing.assert_array_equal(read(), expected)
    np.testing.assert_array_equal(read(True), expected)
    assert worker.call_count == 2


def test_cache_only_recognition_stops_on_cache_miss(monkeypatch, tmp_path):
    from dental_model_builder import tooth_based

    runtime = tmp_path / "DentalModelSeg"
    runtime.mkdir()
    (runtime / "dentalmodelseg-official.pt").write_bytes(b"test model")
    monkeypatch.setenv("DENTALMODELSEG_HOME", str(tmp_path))
    with pytest.raises(ModelBuildError, match="No saved tooth recognition"):
        tooth_based.saved_prediction(trimesh.creation.box(), True, lambda *_: None, cache_only=True)
    assert not (tmp_path / "tooth-predictions").exists()


@pytest.mark.parametrize("auto_margin", (False, True))
@pytest.mark.parametrize("interrupted", (False, True))
@pytest.mark.parametrize("approval", ("off", "verified", "uncertain", "batch", "batch_exception"))
def test_projected_seam_retries_a_local_trim_with_same_recognition(monkeypatch, auto_margin, interrupted, approval):
    from dental_model_builder import tooth_based
    from dental_model_builder import pipeline
    from experiments.build_trimmed_scan_base import CutBoundaryError, ProjectedSeamError

    scan = dental_like_open_scan()
    closed = trimesh.creation.box()
    recognition = object()
    center = np.array([[9., 3., 2.], [-9., 3., 2.]]) if interrupted else np.array([9., 3., 2.])
    error_type = CutBoundaryError if interrupted else ProjectedSeamError
    attempts = []

    def trim(source, settings, progress, *, local_seam_center, **kwargs):
        assert kwargs["recognition"] is recognition
        attempts.append((settings.gingival_margin_mm, local_seam_center))
        kwargs["trim_cache"].supported_crowns = 4 if approval == "batch_exception" else 12
        kwargs["trim_cache"].hard_review = approval in {"uncertain", "batch"}
        return scan, scan.copy(), np.array([[0., 0., 0.]]), []

    def build(trimmed, protected, settings, progress):
        if attempts[-1][1] is None:
            raise error_type("The cut boundary needs repair.", center)
        return closed, []

    monkeypatch.setattr(tooth_based, "trim_by_teeth", trim)
    monkeypatch.setattr(tooth_based, "finish_tooth_model", build)
    monkeypatch.setattr(pipeline, "_verified_cut_clearance", lambda *_: True)
    result = DentalModelPipeline().run(
        scan, ModelSettings(gingival_margin_mm=5.5, gingival_margin_auto=auto_margin, smart_cleanup=False,
                            auto_approve_verified_cut=approval in {"verified", "uncertain"},
                            batch_review_exceptions_only=approval.startswith("batch")),
        tooth_recognition=(recognition, None, []),
    )
    assert attempts[-1][0] == 5.5 and np.array_equal(attempts[-1][1], center)
    assert result.review_required == (approval not in {"verified", "batch"})
    assert result.auto_approved == (approval in {"verified", "batch"})
    if approval == "batch_exception":
        assert any("too few reliable tooth surfaces" in warning for warning in result.warnings)
    assert any("shortened locally" in warning for warning in result.warnings)


@pytest.mark.parametrize("preferred_fails", [False, True])
@pytest.mark.parametrize("internal_fallback", [False, True])
def test_local_edit_tries_last_successful_margin_before_auto(monkeypatch, preferred_fails, internal_fallback):
    from dataclasses import replace
    from dental_model_builder import tooth_based

    scan = dental_like_open_scan()
    closed = trimesh.creation.box()
    recognition = object()
    attempts = []
    reused_fields = []
    field = np.ones(len(scan.vertices))
    reject = {None, 5.0}

    def trim(source, settings, progress, *, trim_cache, **kwargs):
        margin = None if settings.gingival_margin_auto else settings.gingival_margin_mm
        attempts.append(margin)
        reused_fields.append(trim_cache.distance)
        trim_cache.distance = field
        trim_cache.distance_margin = 6.0
        region = scan.copy()
        if internal_fallback and len(attempts) == 1 and margin is None and reject:
            region.metadata["tooth_trim_fixed_fallback_mm"] = 4.5
        return scan, region, np.zeros((0, 3)), []

    def build(trimmed, protected, settings, progress):
        if attempts[-1] in reject and "tooth_trim_fixed_fallback_mm" not in trimmed.metadata:
            raise ValueError("No continuous Hollow opening")
        return closed.copy(), []

    monkeypatch.setattr(tooth_based, "trim_by_teeth", trim)
    monkeypatch.setattr(tooth_based, "finish_tooth_model", build)
    pipeline = DentalModelPipeline(process_preview=lambda *_: None)
    settings = ModelSettings(model_type="Hollow", gingival_margin_auto=True, smart_cleanup=False)
    original = pipeline.run(scan, settings, tooth_recognition=(recognition, None, []))
    assert attempts == ([None] if internal_fallback else [None, 5.0, 4.5])
    attempts.clear()
    reused_fields.clear()
    reject = {4.5} if preferred_fails else set()
    monkeypatch.setattr(pipeline, "prepare_scan", lambda *_: pytest.fail("Prepared scan should be reused"))
    edited = pipeline.run(scan, replace(settings, local_margin_edits=((0., 0., 0., 0.5),)),
                          tooth_recognition=original.margin_edit_recognition, previous_cut=original)
    assert attempts == ([4.5, None] if preferred_fails else [4.5])
    assert reused_fields[0] is field
    assert edited.margin_edit_settings.gingival_margin_auto
    assert edited.margin_edit_attempt.automatic_margin == preferred_fails


def test_older_tooth_recognition_settings_default_to_manual_approval(monkeypatch):
    from types import SimpleNamespace
    from dental_model_builder import tooth_based

    legacy = SimpleNamespace(tooth_gpu=False, tooth_face_limit=45000, gingival_margin_auto=False)
    recognition = object()
    monkeypatch.setattr(tooth_based, "saved_prediction", lambda *args, **kwargs: recognition)
    assert tooth_based.recognize_tooth_scan(object(), legacy, lambda *_: None) == (recognition, None, [])


@pytest.mark.parametrize("labels", (range(2, 16), range(18, 32)))
def test_batch_records_possible_extra_surface_after_recognizing_14_standard_teeth(monkeypatch, labels):
    from types import SimpleNamespace
    from dental_model_builder import tooth_based

    scan = trimesh.creation.box()
    labels = np.repeat(list(labels), 50)
    prediction = SimpleNamespace(
        points=np.repeat(scan.vertices[:1], len(labels), axis=0),
        faces=np.array([3, 0, 1, 2]),
        point_data={"DentalModelSegLabel": labels},
    )
    recognition = prediction, np.zeros(len(scan.vertices))
    monkeypatch.setattr(tooth_based, "face_front", lambda _: np.eye(4))
    monkeypatch.setattr(tooth_based, "partial_rotation", lambda _: (np.eye(4), None))
    monkeypatch.setattr(tooth_based, "suspected_crown_mask", lambda *_: np.ones(len(labels), dtype=bool))
    monkeypatch.setattr(tooth_based, "saved_prediction", lambda *_args, **_kw: pytest.fail("Unexpected retry"))
    actual, missing, notes = tooth_based.check_crown_coverage(
        scan, recognition, True, lambda *_: None, batch_review_exceptions_only=True,
    )
    assert actual is recognition and missing is None
    assert "extra crown-like region" in notes[0]


def test_cut_clearance_rejects_rim_near_a_tooth_or_flagged_tissue():
    from dental_model_builder.pipeline import _verified_cut_clearance

    surface = trimesh.Trimesh([[-4, -4, 0], [4, -4, 0], [4, 4, 0], [-4, 4, 0]],
                              [[0, 1, 2], [0, 2, 3]], process=False)
    center = np.array([[0., 0., 0.]])
    near_cut = np.array([[3.8, 0., 0.]])
    assert _verified_cut_clearance(surface, center, center)
    assert not _verified_cut_clearance(surface, near_cut, None)
    assert not _verified_cut_clearance(surface, center, near_cut)


@pytest.mark.parametrize("complete", [True, False])
def test_failed_extra_crown_protection_falls_back_to_the_standard_teeth(monkeypatch, complete):
    from dental_model_builder import tooth_based

    scan = dental_like_open_scan()
    seen = []

    def recognize(mesh, settings, progress):
        seen.append(settings.batch_review_exceptions_only)
        missing = None if settings.batch_review_exceptions_only and complete else np.array([True])
        return ("teeth", np.ones(3)), missing, ["extra crown"]

    def trim(mesh, settings, progress, *, missing_crowns, **kwargs):
        if missing_crowns is not None:
            raise ValueError("The protected area cannot be cut.")
        return mesh, mesh.copy(), np.empty((0, 3)), []

    monkeypatch.setattr(tooth_based, "recognize_tooth_scan", recognize)
    monkeypatch.setattr(tooth_based, "trim_by_teeth", trim)
    monkeypatch.setattr(tooth_based, "finish_tooth_model", lambda *args, **kwargs: (trimesh.creation.box(), []))
    settings = ModelSettings(gingival_margin_auto=True)
    if complete:
        result = DentalModelPipeline().run(scan, settings)
        assert result.review_required and not result.auto_approved
        assert any("cannot be cut" in line for line in result.diagnostics)
    else:
        with pytest.raises(ModelBuildError, match="cannot be cut"):
            DentalModelPipeline().run(scan, settings)
    assert seen == [False, True]
