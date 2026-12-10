import numpy as np
import pytest
from scipy.spatial import cKDTree
import trimesh

from dental_model_builder.pipeline import ModelBuildError
from dental_model_builder import printable_edit
from dental_model_builder.printable_edit import edit_hollow, make_local_patch
from experiments.approved_base_hollow import verify_exported_opening


def bumped_hollow():
    mesh = trimesh.creation.annulus(r_min=3, r_max=5, height=3, sections=32)
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    face_index = np.flatnonzero((vertices[faces, 2] == mesh.bounds[1, 2]).all(axis=1))[0]
    triangle = faces[face_index]
    peak = vertices[triangle].mean(axis=0) + [0, 0, 0.18]
    fan = np.column_stack((triangle, np.roll(triangle, -1), np.full(3, len(vertices))))
    edited = trimesh.Trimesh(np.vstack((vertices, peak)), np.vstack((np.delete(faces, face_index, axis=0), fan)),
                             process=False)
    return edited, np.arange(len(edited.faces) - 3, len(edited.faces)), peak


def test_marked_hollow_cut_is_capped_without_closing_its_base():
    hollow, marked, peak = bumped_hollow()
    result = edit_hollow(hollow, marked)
    assert result.is_volume and result.body_count == 1
    assert cKDTree(result.vertices).query(peak)[0] > 0.1
    assert np.max(cKDTree(result.vertices).query(hollow.vertices[:-1])[0]) < 1e-5
    verify_exported_opening(result)


def test_loaded_scan_delete_and_fill_keeps_the_original_openings():
    mesh, selected, peak = bumped_hollow()
    top_and_wall = mesh.triangles_center[:, 2] > mesh.bounds[0, 2] + 1e-6
    scan = trimesh.Trimesh(mesh.vertices, mesh.faces[top_and_wall], process=False)
    selected = np.searchsorted(np.flatnonzero(top_and_wall), selected)
    old_boundary = scan.vertices[printable_edit._boundary_edges(scan)].reshape(-1, 3)
    result = printable_edit.delete_and_fill_scan(scan, selected)
    assert result.body_count == 1 and not result.is_watertight
    assert cKDTree(result.vertices).query(peak)[0] > 0.1
    remaining = result.vertices[printable_edit._boundary_edges(result)].reshape(-1, 3)
    assert len(remaining) == len(old_boundary)
    assert cKDTree(remaining).query(old_boundary)[0].max() < 1e-5


def test_delete_only_preserves_other_faces_and_fills_one_opening_at_a_time():
    mesh, marked, _ = bumped_hollow()
    mesh.metadata["model_type"] = "Hollow"
    assert printable_edit.find_printable_holes(mesh) == ([], 0)
    top = (mesh.vertices[mesh.faces, 2] == mesh.bounds[1, 2] - 0.18).all(axis=1)
    other = np.flatnonzero(top & (mesh.triangles_center[:, 0] < -4))[0]
    selected = np.r_[marked, other]
    draft = printable_edit.delete_printable_faces(mesh, selected)
    retained = ~np.isin(np.arange(len(mesh.faces)), selected)
    assert np.array_equal(draft.triangles, mesh.triangles[retained])
    assert draft.metadata["printable_open_draft"]
    verify_exported_opening(draft)

    loops, unresolved = printable_edit.find_printable_holes(draft)
    assert sorted(map(len, loops)) == [3, 3] and unresolved == 0
    partial = printable_edit.fill_printable_hole(draft, loops[0], hollow=True)
    assert partial.metadata["printable_open_draft"]
    loops, unresolved = printable_edit.find_printable_holes(partial)
    assert len(loops) == 1 and unresolved == 0
    result = printable_edit.fill_printable_hole(partial, loops[0], hollow=True)
    assert not result.metadata.get("printable_open_draft")
    assert result.is_volume and result.body_count == 1
    verify_exported_opening(result)


def test_find_and_fill_repairs_two_openings_touching_at_one_vertex():
    from io import BytesIO
    from dental_model_builder.pipeline import MeshReport

    mesh = trimesh.creation.annulus(r_min=3, r_max=5, height=3, sections=24).subdivide()
    mesh.metadata["model_type"] = "Hollow"
    top_faces = np.flatnonzero((mesh.vertices[mesh.faces, 2] == mesh.bounds[1, 2]).all(axis=1))
    first = top_faces[0]
    second = top_faces[np.isin(mesh.faces[top_faces], mesh.faces[first]).sum(axis=1) == 1][0]
    draft = printable_edit.delete_printable_faces(mesh, [first, second])
    report = MeshReport.from_mesh(draft)
    assert not report.watertight and report.boundary_edges == 6
    assert printable_edit.find_printable_holes(draft) == ([], 6)
    (group,) = printable_edit.find_touching_holes(draft)
    assert sorted(map(len, group)) == [3, 3]
    result = printable_edit.fill_printable_holes(draft, group, hollow=True)

    exported = trimesh.load_mesh(BytesIO(result.export(file_type="stl")), file_type="stl")
    assert exported.is_volume and exported.body_count == 1
    assert not result.metadata.get("printable_open_draft")
    assert np.isclose(exported.volume, mesh.volume)
    assert not draft.is_watertight
    verify_exported_opening(exported)


def test_find_and_fill_discards_a_tiny_sheet_touching_the_selected_hole():
    mesh = trimesh.creation.annulus(r_min=3, r_max=5, height=3, sections=24).subdivide()
    top = (mesh.vertices[mesh.faces, 2] == mesh.bounds[1, 2]).all(axis=1)
    face_id = np.flatnonzero(top)[0]
    vertex = mesh.faces[face_id, 0]
    point = mesh.vertices[vertex]
    start = len(mesh.vertices)
    draft = trimesh.Trimesh(np.vstack((mesh.vertices, point + [[0, 0, 0.10], [0.10, 0, 0.10]])),
                           np.vstack((np.delete(mesh.faces, face_id, axis=0), [vertex, start, start + 1])),
                           process=False, metadata={"model_type": "Hollow", "printable_open_draft": True})
    groups = printable_edit.find_touching_holes(draft)
    assert len(groups) == 1 and len(groups[0]) == 2
    result = printable_edit.fill_selected_openings(draft, groups, hollow=True)
    assert result.metadata["hole_fill_scrap_faces"] == 1
    assert result.is_volume and result.body_count == 1
    assert np.isclose(result.volume, mesh.volume)
    verify_exported_opening(result)


def test_touching_openings_can_be_joined_when_individual_closure_fails(monkeypatch):
    mesh = trimesh.creation.annulus(r_min=3, r_max=5, height=3, sections=24).subdivide()
    mesh.metadata["model_type"] = "Hollow"
    top = np.flatnonzero((mesh.vertices[mesh.faces, 2] == mesh.bounds[1, 2]).all(axis=1))
    first = top[0]
    second = top[np.isin(mesh.faces[top], mesh.faces[first]).sum(axis=1) == 1][0]
    draft = printable_edit.delete_printable_faces(mesh, [first, second])
    (group,) = printable_edit.find_touching_holes(draft)
    real_close = printable_edit.close_cut_rim
    attempts = []

    def close(mesh, ring):
        attempts.append(len(ring))
        if len(mesh.vertices) == len(draft.vertices):
            raise printable_edit.CutClosureError("Individual patch crosses the model.")
        return real_close(mesh, ring)

    monkeypatch.setattr(printable_edit, "close_cut_rim", close)
    result = printable_edit.fill_printable_holes(draft, group, hollow=True)
    assert attempts[0] == 3 and len(attempts) == 2 and attempts[-1] > 3
    assert result.is_volume and result.body_count == 1
    assert not result.metadata.get("printable_open_draft")
    assert np.max(cKDTree(result.vertices).query(draft.vertices)[0]) < 1e-5
    verify_exported_opening(result)


def test_editable_mesh_splits_long_hollow_wall_edges_without_changing_shape():
    model = trimesh.creation.annulus(r_min=3, r_max=5, height=14, sections=28)
    refined = printable_edit.refine_printable_for_editing(model)
    assert refined.is_volume and refined.body_count == 1
    assert np.array_equal(refined.vertices[:len(model.vertices)], model.vertices)
    assert np.allclose(refined.bounds, model.bounds)
    assert np.isclose(refined.volume, model.volume)
    assert np.isclose(refined.area, model.area)
    assert refined.edges_unique_length.max() <= 2.5
    assert printable_edit.refine_printable_for_editing(refined) is refined
    verify_exported_opening(refined)


def test_flat_fill_fits_a_planar_center_without_moving_a_warped_rim():
    mesh = trimesh.creation.annulus(r_min=3, r_max=6, height=3, sections=48).subdivide().subdivide()
    center = mesh.triangles_center
    selected = np.flatnonzero((center[:, 2] > 1.49) & (np.linalg.norm(center[:, :2] - [4.5, 0], axis=1) < 1.0))
    top = mesh.vertices[:, 2] > 1.49
    mesh.vertices[top, 2] += 0.035 * mesh.vertices[top, 0] * mesh.vertices[top, 1] ** 2
    draft = printable_edit.delete_printable_faces(mesh, selected)
    (ring,), unresolved = printable_edit.find_printable_holes(draft)
    assert not unresolved
    result = printable_edit.fill_printable_holes(draft, (ring,), hollow=True, flat=True)
    distances = cKDTree(draft.vertices).query(result.vertices)[0]
    new_points = result.vertices[distances > 1e-5]
    assert len(new_points) >= 3
    assert np.linalg.svd(new_points - new_points.mean(axis=0), compute_uv=False)[-1] < 1e-5
    assert np.max(cKDTree(result.vertices).query(draft.vertices)[0]) < 1e-5
    assert result.is_volume and result.body_count == 1
    verify_exported_opening(result)


def test_inspector_flat_fill_rejects_an_intersecting_retained_face():
    mesh = trimesh.Trimesh(
        vertices=[[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0],
                  [-0.2, -0.3, 0], [0.4, -0.3, 0], [0.1, 0.5, 0]],
        faces=[[4, 5, 6]], process=False,
    )
    with pytest.raises(printable_edit.CutClosureError, match="Flat fill"):
        printable_edit.flat_fill_cut_rim(mesh, np.arange(4))


def test_cut_discards_a_small_component_separated_by_the_selection():
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=5)
    heights = mesh.triangles_center[:, 2]
    marked = np.flatnonzero((heights > 4.20) & (heights < 4.75))
    result = printable_edit.edit_printable(mesh, marked)
    assert result.metadata["cut_island_faces"] > 0
    assert result.bounds[1, 2] < 4.75
    assert result.is_volume and result.body_count == 1


def test_remove_rebuilds_a_smooth_local_transition_and_preserves_hollow():
    mesh = trimesh.creation.annulus(r_min=3, r_max=5, height=3, sections=48)
    for _ in range(3):
        mesh = mesh.subdivide()
    center = np.array([4.0, 0.0])
    points = np.asarray(mesh.vertices).copy()
    top = points[:, 2] > 1.49
    points[top, 2] += 0.35 * np.exp(-np.sum((points[top, :2] - center) ** 2, axis=1) / 0.075)
    mesh.vertices = points
    centers = mesh.triangles_center
    selected = np.flatnonzero((centers[:, 2] >= 1.5) & (np.linalg.norm(centers[:, :2] - center, axis=1) < 0.58))
    result = printable_edit.edit_printable(mesh, selected, hollow=True)
    assert result.metadata["cut_blend_faces"] > 0
    assert result.is_volume and result.bounds[1, 2] < mesh.bounds[1, 2] - 0.15
    far = np.linalg.norm(points[:, :2] - center, axis=1) > 1.35
    assert np.max(cKDTree(result.vertices).query(points[far])[0]) < 1e-6
    verify_exported_opening(result)


def test_brush_bridges_small_unpainted_gaps_without_touching_the_base():
    mesh = trimesh.creation.box([6, 6, 2]).subdivide().subdivide().subdivide().subdivide()
    centers = mesh.triangles_center
    marked = (centers[:, 2] > 0.99) & (np.linalg.norm(centers[:, :2], axis=1) < 1.75)
    missing = np.flatnonzero(marked)[np.linalg.norm(centers[marked, :2], axis=1).argmin()]
    marked[missing] = False
    floor = np.asarray(mesh.vertices)[:, 2] <= mesh.bounds[0, 2] + 1e-5
    fixed = printable_edit.close_brush_gaps(mesh, marked.copy(), floor)
    assert fixed[missing] and np.count_nonzero(fixed & floor[mesh.faces].any(axis=1)) == 0


def test_hollow_edit_refuses_to_delete_part_of_the_bottom_rim():
    hollow, _, _ = bumped_hollow()
    floor = np.flatnonzero(np.any(hollow.vertices[hollow.faces, 2] == hollow.bounds[0, 2], axis=1))
    with pytest.raises(ModelBuildError, match="opening"):
        edit_hollow(hollow, floor[:1])


def test_hollow_smoothing_moves_only_the_inside_of_the_selection():
    hollow, marked, peak = bumped_hollow()
    result = edit_hollow(hollow, marked, smooth=True)
    distances, nearest = cKDTree(result.vertices).query(hollow.vertices)
    assert np.max(distances[:-1]) < 1e-5
    assert result.vertices[nearest[-1], 2] < peak[2] - 0.03
    assert distances[-1] <= 0.20 + 1e-5
    verify_exported_opening(result)


def test_repeated_regular_smooth_levels_a_one_mm_spike():
    mesh, marked, _ = bumped_hollow()
    mesh.vertices[-1, 2] += 0.82
    brush = printable_edit.LiveSmoothBrush(mesh)
    for _ in range(30):
        if not brush.dab(marked, 0.5, 3.0):
            break
    points = brush.surface.points.copy()
    assert abs(points[-1, 2] - (mesh.vertices[-1, 2] - 1.0)) < 0.02
    np.testing.assert_array_equal(points[:-1], mesh.vertices[:-1])
    saved = printable_edit.edit_printable(mesh, marked, smooth=True, hollow=True,
                                          smoothed_vertices=points, preserve_stroke=True,
                                          checked_live=brush.all_dabs_checked, interactive=True)
    np.testing.assert_array_equal(saved.vertices, points)


def test_live_dab_changes_preview_before_commit_and_preserves_hollow():
    mesh, marked, peak = bumped_hollow()
    brush = printable_edit.LiveSmoothBrush(mesh)
    assert brush.dab(marked, 0.7, 3.0)
    points = brush.surface.points.copy()
    assert np.array_equal(points[:-1], mesh.vertices[:-1])
    assert points[-1, 2] < peak[2] - 0.03
    assert np.array_equal(mesh.vertices[-1], peak)
    result = printable_edit.edit_printable(mesh, marked, smooth=True, hollow=True, smoothed_vertices=points)
    assert np.max(cKDTree(result.vertices).query(points)[0]) < 1e-5
    verify_exported_opening(result)


@pytest.mark.parametrize("mode", ["smooth", "shrink", "flatten"])
@pytest.mark.parametrize("scan", [False, True])
def test_checked_smoothing_worker_commits_exact_displayed_points(mode, scan, monkeypatch):
    from dental_model_builder.gui import PrintableEditWorker, MeshReport

    mesh, marked, _ = bumped_hollow()
    brush = printable_edit.LiveSmoothBrush(mesh, scan_surface=scan)
    center = np.asarray(mesh.vertices)[np.asarray(mesh.faces)[marked]].mean(axis=(0, 1))
    assert brush.dab(marked, 0.8, 3., shrink=mode == "shrink", flatten=mode == "flatten", center=center)
    assert brush.all_dabs_checked
    displayed = brush.surface.points.copy()
    monkeypatch.setattr(printable_edit, "validate_added_volume",
                        lambda *args: pytest.fail("reapplied smoothing limits after release"))
    worker = PrintableEditWorker(mesh, marked, True, smoothed_vertices=displayed,
                                 operation="scan_sculpt" if scan else None,
                                 scan_fixed_vertices=brush.open_rim, checked_live=brush.all_dabs_checked,
                                 original_report=None if scan else MeshReport.from_mesh(mesh))
    results = []
    worker.complete.connect(lambda model, report, preview: results.append(model))
    worker.run()
    assert len(results) == 1
    np.testing.assert_array_equal(results[0].vertices, displayed)


def test_valid_live_shrink_preserves_the_visible_stroke():
    mesh, marked, _ = bumped_hollow()
    brush = printable_edit.LiveSmoothBrush(mesh)
    assert brush.dab(marked, 0.7, 3.0, shrink=True)
    points = brush.surface.points.copy()
    result = printable_edit.edit_printable(
        mesh, marked, smooth=True, hollow=True, shrink_smooth=True,
        smoothed_vertices=points, preserve_stroke=True,
    )
    assert len(result.faces) == len(mesh.faces)
    assert max(cKDTree(result.vertices).query(points)[0]) < 1e-5
    verify_exported_opening(result)


def test_remove_printable_islands_keeps_main_surface_and_its_open_edges():
    main = trimesh.creation.box([5, 5, 5])
    main.update_faces(np.arange(1, len(main.faces)))
    island = trimesh.creation.box([1, 1, 1]).apply_translation([10., 0., 0.])
    draft = trimesh.util.concatenate((main, island))
    draft.metadata["printable_open_draft"] = True
    cleaned = printable_edit.remove_printable_islands(draft)
    assert cleaned.body_count == 1 and cleaned.metadata["removed_islands"] == 1
    assert cleaned.metadata["printable_open_draft"]
    assert len(cleaned.faces) == len(main.faces)
    assert printable_edit.find_printable_holes(cleaned)[0][0].size == 3


def test_material_edits_survive_a_new_cut_on_the_same_scan():
    from dental_model_builder.manifold_mesh import as_manifold

    tooth = trimesh.creation.box([6., 6., 8.])
    bracket = trimesh.creation.box([2., 2., 1.]).apply_translation([0, 0, 4.25])
    original = trimesh.boolean.union((tooth, bracket), engine="manifold")
    trimmed_tooth = trimesh.creation.box([6., 6., 7.]).apply_translation([0, 0, 0.5])
    rebuilt = trimesh.boolean.union((trimmed_tooth, bracket), engine="manifold")
    result = printable_edit.carry_printable_edits(original, tooth, rebuilt)
    assert result.is_volume and result.body_count == 1
    assert result.volume == pytest.approx(trimmed_tooth.volume)
    np.testing.assert_allclose(result.bounds, trimmed_tooth.bounds)
    assert (as_manifold(result) ^ as_manifold(bracket)).volume() == pytest.approx(1., abs=1e-5)


def test_loaded_scan_allows_bracket_replacement_smooth_and_add_with_open_rim():
    mesh = trimesh.creation.box([6, 6, 2])
    for _ in range(4):
        mesh = mesh.subdivide()
    mesh.update_faces(mesh.triangles_center[:, 2] > -0.999)
    mesh.remove_unreferenced_vertices()
    points = mesh.vertices.copy()
    top = points[:, 2] == 1.
    points[top, 2] += 0.65 * np.exp(-np.linalg.norm(points[top, :2], axis=1)**2 / 0.32)
    mesh.vertices = points
    rim = printable_edit._boundary_edges(mesh)
    centers = mesh.triangles_center
    selected = np.flatnonzero((centers[:, 2] >= 1.) & (np.linalg.norm(centers[:, :2], axis=1) < 1.25))
    repaired = printable_edit.edit_scan_surface(mesh, selected)
    assert repaired.bounds[1, 2] < mesh.bounds[1, 2] - 0.4
    for add in (False, True):
        brush = printable_edit.LiveSmoothBrush(mesh, scan_surface=True)
        assert brush.dab(selected, 0.8, 1.4, add=add, center=np.array([0., 0., 1.5]))
        edited = printable_edit.edit_scan_surface(mesh, brush.affected_faces, smoothed_vertices=brush.surface.points)
        np.testing.assert_allclose(edited.vertices, brush.surface.points)
        np.testing.assert_array_equal(printable_edit._boundary_edges(edited), rim)
        np.testing.assert_array_equal(edited.vertices[np.unique(rim)], mesh.vertices[np.unique(rim)])


def test_volume_brush_moves_shared_wall_vertices_and_keeps_the_flat_bottom():
    mesh = printable_edit.refine_printable_for_editing(trimesh.creation.box([8, 8, 8]), max_edge_mm=1.2)
    face = np.argmin(np.linalg.norm(mesh.triangles_center - [4., 0., -3.5], axis=1))
    center = mesh.triangles_center[face]
    brush = printable_edit.LiveSmoothBrush(mesh)
    assert brush.dab(np.array([face]), 0.8, 0.8, add=True, center=center)
    assert len(brush.affected_faces) > 1
    at_floor = mesh.vertices[:, 2] == mesh.bounds[0, 2]
    assert np.array_equal(brush.surface.points[at_floor], mesh.vertices[at_floor])
    edited = printable_edit.edit_printable(mesh, brush.affected_faces, smooth=True,
                                          smoothed_vertices=brush.surface.points.copy(),
                                          add_volume=True, shrink_smooth=True)
    assert edited.is_volume and edited.body_count == 1
    assert edited.volume > mesh.volume


def test_add_commit_does_not_reduce_the_whole_stroke_when_one_vertex_collides(monkeypatch):
    mesh = trimesh.creation.icosphere(subdivisions=1)
    points = mesh.vertices.copy()
    points[[0, 10], 0] += 0.2
    candidate = trimesh.Trimesh(points, mesh.faces, process=False)

    def validate(trial, _marked, *, reduce, report_contacts):
        assert not reduce and report_contacts
        if trial.vertices[0, 0] - mesh.vertices[0, 0] > 0.15:
            raise printable_edit.SmoothCollisionError("local collision", (0, 1, 2))
        return trial, 0

    monkeypatch.setattr(printable_edit, "finish_shrink_smooth", validate)
    result, reduced = printable_edit.validate_added_volume(mesh, candidate, np.ones(len(mesh.faces), dtype=bool))
    assert reduced == 1
    assert result.vertices[0, 0] - mesh.vertices[0, 0] == pytest.approx(0.11)
    assert np.array_equal(points[1:], result.vertices[1:])


def test_draw_on_a_rough_scan_commits_the_visible_stroke():
    size = 45
    x, y = np.meshgrid(np.linspace(-4, 4, size), np.linspace(-4, 4, size))
    z = 0.10 * np.cos(19 * x) * np.cos(17 * y) + 0.05 * np.cos(31 * x + 15 * y)
    vertices = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    ids = np.arange(size**2).reshape(size, size)
    a, b = ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel()
    c, d = ids[1:, :-1].ravel(), ids[1:, 1:].ravel()
    faces = np.vstack((np.column_stack((a, b, d)), np.column_stack((a, d, c))))
    scan = trimesh.Trimesh(vertices, faces, process=False)
    selected = np.flatnonzero(np.linalg.norm(scan.triangles_center[:, :2], axis=1) < 2.2)
    brush = printable_edit.LiveSmoothBrush(scan, scan_surface=True)
    for _ in range(10):
        brush.dab(selected, 0.8, 2., add=True, center=brush.surface.points[size**2 // 2].copy())
    preview = np.asarray(brush.surface.points).copy()
    displacement = preview - vertices
    assert displacement[:, 2].max() > 1.0
    assert np.linalg.norm(displacement[:, :2], axis=1).max() < 0.03
    result = printable_edit.edit_scan_surface(scan, selected, smoothed_vertices=preview)
    np.testing.assert_array_equal(result.vertices, preview)
    np.testing.assert_array_equal(printable_edit._boundary_edges(result), printable_edit._boundary_edges(scan))


def test_draw_builds_on_convex_crowns_and_scales_with_radius():
    axis = np.array([0., 0., 1.])
    grid = np.linspace(-1., 1., 31)
    x, y = np.meshgrid(grid, grid)
    xy = np.column_stack((x.ravel(), y.ravel()))
    xy = xy[np.linalg.norm(xy, axis=1) <= 1.]
    center = np.argmin(np.linalg.norm(xy, axis=1))
    for radius in (1., 3., 5.):
        for curvature in (0., -0.1):
            footprint = xy * radius
            z = curvature * np.sum(footprint**2, axis=1)
            offsets = printable_edit.LiveSmoothBrush._draw_offsets(
                np.column_stack((footprint, z)), axis, radius, 0.7)
            np.testing.assert_allclose(offsets[center], 0.06 * radius * 0.7 * axis)


def test_draw_fills_broad_depression_without_raising_a_ring():
    x, y = np.meshgrid(np.linspace(-3, 3, 61), np.linspace(-3, 3, 61))
    radial = np.hypot(x, y).ravel()
    vertices = np.column_stack((x.ravel(), y.ravel(), -0.65 * np.exp(-(radial / 0.65)**4)))
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    n = x.shape[1]
    faces = np.vstack((np.c_[i, i+1, i+n], np.c_[i+1, i+n+1, i+n]))
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    brush = printable_edit.LiveSmoothBrush(mesh, scan_surface=True)
    selected = np.flatnonzero(np.linalg.norm(mesh.triangles_center[:, :2], axis=1) < 2.)
    centre = np.argmin(radial)
    for _ in range(6):
        assert brush.dab(selected, 0.8, 2., add=True, center=brush.surface.points[centre].copy())
    heights = brush.surface.points[:, 2]
    assert heights[centre] >= np.median(heights[np.abs(radial - 0.9) < 0.06])
    np.testing.assert_array_equal(brush.surface.points[radial > 2.2], vertices[radial > 2.2])


def test_live_add_stops_before_a_neighbor_and_commits_the_visible_volume():
    from shapely.geometry import Polygon

    shape = Polygon([(-3, -3), (3, -3), (3, 3), (0.15, 3), (0.15, -2), (-0.15, -2),
                     (-0.15, 3), (-3, 3)])
    mesh = printable_edit.refine_printable_for_editing(
        trimesh.creation.extrude_polygon(shape, 3, engine="earcut"), max_edge_mm=0.45,
    )
    centers = mesh.triangles_center
    center = np.array([-0.15, 1.4, 1.5])
    selected = np.flatnonzero(np.isclose(centers[:, 0], -0.15) & (np.linalg.norm(centers - center, axis=1) < 0.8))
    wall = np.isclose(mesh.vertices[:, 0], -0.15)
    opposite = np.isclose(mesh.vertices[:, 0], 0.15)
    brush = printable_edit.LiveSmoothBrush(mesh)
    affected = set()
    for _ in range(12):
        if brush.dab(selected, 1., 0.9, add=True, center=center):
            affected.update(brush.affected_faces)
    assert brush.add_clearance_limited
    points = brush.surface.points.copy()
    assert 0.06 < points[wall, 0].max() <= 0.12501
    np.testing.assert_array_equal(points[opposite], mesh.vertices[opposite])
    result = printable_edit.edit_printable(mesh, sorted(affected), smooth=True,
                                          smoothed_vertices=points, add_volume=True)
    assert result.is_volume and result.volume > mesh.volume
    assert cKDTree(result.vertices).query(points)[0].max() < 1e-5


def test_dense_wall_removal_and_flatten_preserve_surrounding_surface():
    mesh = trimesh.creation.box(extents=[6, 6, 6])
    for _ in range(5):
        mesh = mesh.subdivide()
    points = mesh.vertices.copy()
    radius = np.linalg.norm(points[:, 1:], axis=1)
    wall = points[:, 0] == 3
    points[wall, 0] += 0.65 * np.maximum(1 - radius[wall] / 1.0, 0)
    mesh.vertices = points
    centers = mesh.triangles_center
    selected = np.flatnonzero((centers[:, 0] >= 3) & (np.linalg.norm(centers[:, 1:], axis=1) < 1.4))
    brush = printable_edit.LiveSmoothBrush(mesh)
    for _ in range(4):
        brush.dab(selected, 0.8, 1.4, flatten=True, center=np.array([3.65, 0, 0]))
    assert brush.surface.points[:, 0].max() < 3.03
    assert np.array_equal(brush.surface.points[~wall], points[~wall])
    cut = printable_edit.edit_printable(mesh, selected)
    assert cut.metadata["remeshed_cut"]
    assert cut.is_volume and cut.body_count == 1
    assert cut.bounds[1, 0] == pytest.approx(3, abs=1e-4)


def test_shrink_smooth_flattens_a_taller_bump_and_reduces_only_the_brushed_patch():
    mesh = trimesh.creation.annulus(r_min=3, r_max=6, height=3, sections=48)
    for _ in range(3):
        mesh = mesh.subdivide()
    vertices = np.asarray(mesh.vertices).copy()
    top = vertices[:, 2] > 1.49
    distance = np.linalg.norm(vertices[:, :2] - [4.5, 0], axis=1)
    vertices[top, 2] += 1.08 * np.exp(-0.5 * (distance[top] / 0.36)**2)
    mesh.vertices = vertices
    centers = mesh.triangles_center
    marked = (centers[:, 2] >= 1.5) & (np.linalg.norm(centers[:, :2] - [4.5, 0], axis=1) < 1.4)
    selected = np.flatnonzero(marked)
    standard = printable_edit.LiveSmoothBrush(mesh)
    aggressive = printable_edit.LiveSmoothBrush(mesh)
    center = vertices[np.argmax(vertices[:, 2])]
    assert standard.dab(selected, 1, 2.4)
    assert aggressive.dab(selected, 1, 2.4, shrink=True, center=center)
    assert aggressive.surface.points[:, 2].max() < standard.surface.points[:, 2].max() - 0.2

    result = printable_edit.edit_printable(
        mesh, selected, smooth=True, hollow=True, shrink_smooth=True,
        smoothed_vertices=aggressive.surface.points.copy(),
    )
    assert result.is_volume and result.body_count == 1
    assert result.metadata["smoothing_peak_mm"] > 0.4
    assert result.metadata["smooth_removed_faces"] > 0
    assert np.max(cKDTree(result.vertices).query(vertices[np.unique(mesh.faces[~marked])])[0]) < 1e-5
    verify_exported_opening(result)


def test_repeated_shrink_dabs_continue_past_the_old_stroke_limit():
    mesh = trimesh.creation.annulus(r_min=3, r_max=6, height=3, sections=48)
    for _ in range(3):
        mesh = mesh.subdivide()
    points = mesh.vertices.copy()
    top = points[:, 2] > 1.49
    radius = np.linalg.norm(points[:, :2] - [4.5, 0], axis=1)
    points[top, 2] += 1.1 * np.exp(-0.5 * (radius[top] / 0.36)**2)
    mesh.vertices = points
    centers = mesh.triangles_center
    mask = (centers[:, 2] >= 1.5) & (np.linalg.norm(centers[:, :2] - [4.5, 0], axis=1) < 1.4)
    selected = np.flatnonzero(mask)
    brush = printable_edit.LiveSmoothBrush(mesh)
    strength, size = 0.3, 2.4
    center = points[np.argmax(points[:, 2])]
    assert brush.dab(selected, strength, size, shrink=True, center=center)
    first = brush.surface.points[:, 2].max()
    for _ in range(12):
        if not brush.dab(selected, strength, size, shrink=True, center=center):
            break
    assert brush.offset_bound > 0.8 * size * strength
    assert brush.surface.points[:, 2].max() < first - 0.15
    result = printable_edit.edit_printable(
        mesh, selected, smooth=True, hollow=True, shrink_smooth=True,
        smoothed_vertices=brush.surface.points.copy(),
    )
    assert result.is_volume and result.body_count == 1
    verify_exported_opening(result)


def test_shrink_smooth_can_keep_a_safe_part_of_a_stroke(monkeypatch):
    mesh, marked, _ = bumped_hollow()
    points = mesh.vertices.copy()
    points[-1, 2] -= 0.16
    tested = []

    def validate(candidate, _):
        tested.append(candidate.vertices[-1, 2])
        if len(tested) == 1:
            raise printable_edit.SmoothCollisionError("Test crossing")
        return candidate, 0

    monkeypatch.setattr(printable_edit, "finish_shrink_smooth", validate)
    result = printable_edit.edit_printable(
        mesh, marked, smooth=True, hollow=True, shrink_smooth=True, smoothed_vertices=points,
    )
    assert len(tested) == 2 and result.metadata["smoothing_stroke_fraction"] == 0.5
    assert np.isclose(result.metadata["smoothing_peak_mm"], 0.08)
    verify_exported_opening(result)


def test_smoothing_strength_visibly_flattens_a_dense_surface_patch():
    mesh = trimesh.creation.box([6, 6, 2])
    for _ in range(6):
        mesh = mesh.subdivide()
    original = np.asarray(mesh.vertices).copy()
    top = original[:, 2] > 0.999
    original[top, 2] += 0.23 * np.exp(-np.sum(original[top, :2] ** 2, axis=1) / (2 * 0.33**2))
    mesh.vertices = original
    centers = mesh.triangles_center
    marked = (centers[:, 2] >= 1) & (np.linalg.norm(centers[:, :2], axis=1) < 1.4)
    fixed = np.unique(mesh.faces[~marked])
    weak = printable_edit.edit_printable(mesh, np.flatnonzero(marked), smooth=True, smooth_strength=0.2)
    strong = printable_edit.edit_printable(mesh, np.flatnonzero(marked), smooth=True, smooth_strength=0.7)
    assert strong.is_volume
    assert strong.metadata["smoothing_peak_mm"] > 0.1
    assert strong.bounds[1, 2] < weak.bounds[1, 2] < mesh.bounds[1, 2]
    assert np.max(cKDTree(strong.vertices).query(original[fixed])[0]) < 1e-5


def test_smooth_refines_coarse_faces_without_moving_existing_rim_vertices():
    mesh = trimesh.creation.box([6, 6, 4]).subdivide()
    pairs = mesh.face_adjacency
    above_floor = (mesh.vertices[mesh.faces, 2] > mesh.bounds[0, 2] + 1e-5).all(axis=1)
    corners = np.einsum("ij,ij->i", mesh.face_normals[pairs[:, 0]], mesh.face_normals[pairs[:, 1]]) < 0.5
    marked = pairs[above_floor[pairs].all(axis=1) & corners][0]
    result = printable_edit.edit_printable(mesh, marked, smooth=True, smooth_strength=0.7)
    assert result.is_volume and result.metadata["smoothing_peak_mm"] > 0.05
    assert len(result.vertices) > len(mesh.vertices)
    assert np.max(cKDTree(result.vertices).query(mesh.vertices)[0]) < 1e-5


def test_flat_patch_retries_a_nearby_plane_before_rejecting(monkeypatch):
    scan = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [3, 3, 0], [4, 3, 0], [3, 4, 0]],
        faces=[[3, 4, 5]], process=False,
    )
    ring = np.arange(3)
    real_check = printable_edit.opening_projection_is_clear
    attempted = []

    def reject_first(*args):
        attempted.append(args[2])
        return len(attempted) > 1 and real_check(*args)

    monkeypatch.setattr(printable_edit, "opening_projection_is_clear", reject_first)
    assert make_local_patch(scan, ring).shape == (1, 3)
    assert len(attempted) >= 2 and not np.allclose(attempted[0], attempted[1])


def test_flat_patch_explains_when_a_surface_blocks_closure():
    mesh = trimesh.Trimesh(
        vertices=[[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0],
                  [-0.3, -0.3, 0], [0.4, -0.3, 0], [0, 0.4, 0]],
        faces=[[4, 5, 6]], process=False,
    )
    with pytest.raises(ModelBuildError, match="intersects another surface"):
        make_local_patch(mesh, np.arange(4))


def test_patch_can_share_a_projection_with_a_separate_surface(monkeypatch):
    mesh = trimesh.Trimesh(
        vertices=[[-2, -2, 0], [2, -2, 0], [2, 2, 1.6], [-2, 2, 0],
                  [-0.2, -0.16, 0.05], [0.18, -0.13, 0.05], [0, 0.17, 0.05]],
        faces=[[4, 5, 6]], process=False,
    )
    checked = []
    intersects = printable_edit.patch_intersects_retained

    def check(*args):
        checked.append(intersects(*args))
        return checked[-1]

    monkeypatch.setattr(printable_edit, "patch_intersects_retained", check)
    assert make_local_patch(mesh, np.arange(4)).shape == (2, 3)
    assert checked and not checked[-1]


def test_patch_rejects_a_surface_that_crosses_it_in_3d():
    mesh = trimesh.Trimesh(
        vertices=[[-2, -2, 0], [2, -2, 0], [2, 2, 1], [-2, 2, 1],
                  [-0.4, -0.2, 0.3], [0.45, -0.2, 0.7], [0, 0.3, 0.925]],
        faces=[[4, 5, 6]], process=False,
    )
    with pytest.raises(ModelBuildError, match="intersects another surface"):
        make_local_patch(mesh, np.arange(4))


def test_nearly_coplanar_faces_meeting_at_a_corner_are_not_a_crossing():
    shared = np.zeros(3)
    first = np.array([shared, [1, 1, 0], [1, -1, 0]])
    touches = np.array([shared, [1, 2, 0.00001], [1, 3, -0.00001]])
    crosses = np.array([shared, [1, 1, 0.00001], [1, -1, -0.00001]])
    assert not printable_edit.crosses_at_shared_vertex(first, touches, shared)
    assert printable_edit.crosses_at_shared_vertex(first, crosses, shared)


def test_delete_closes_a_warped_cut_around_a_corner():
    mesh = trimesh.creation.box([6, 6, 6]).subdivide().subdivide()
    x, y, z = mesh.triangles_center.T
    corner = ((x > 2.99) & (y > 1.5)) | ((y > 2.99) & (x > 1.5))
    selected = np.flatnonzero(corner & (z > -1.5) & (z < 1.5))
    remaining = mesh.copy()
    remaining.update_faces(~np.isin(np.arange(len(mesh.faces)), selected))
    remaining.remove_unreferenced_vertices()

    result = printable_edit.edit_printable(mesh, selected)

    assert result.is_volume and result.body_count == 1
    assert result.metadata["marked_faces_applied"] == len(selected)
    assert result.volume < mesh.volume
    assert np.max(cKDTree(result.vertices).query(remaining.vertices)[0]) < 1e-5


def test_delete_closes_a_folded_rim_with_no_simple_projection(monkeypatch):
    rim = np.array([
        [0.60864, -0.02878, 3.96701], [0.83699, 0.31832, 1.69609], [0.69038, 0.65853, 3.74061],
        [0.44323, 1.06214, 1.94429], [-0.13044, 1.55822, 4.21289], [-0.59507, 1.57727, 3.39518],
        [-0.22593, 0.20328, 1.58212], [-1.01404, 0.51016, 3.04109], [-1.46579, -0.02535, 1.97185],
        [-0.53453, -0.25868, 4.65705], [-0.55290, -0.48868, 3.64082], [-0.52384, -1.07102, 2.93041],
        [0.10264, -1.39303, 1.85133], [0.15456, -0.33900, 1.76616], [0.51393, -0.51211, 3.43024],
        [1.02742, -0.45487, 1.93552],
    ])
    count = len(rim)
    vertices = np.vstack((rim, np.c_[rim[:, :2], np.zeros(count)], [[0, 0, 0], [0, 0, 5.4]]))
    first = np.arange(count)
    second = np.roll(first, -1)
    top = np.c_[first, second, np.full(count, 2 * count + 1)]
    retained = np.vstack((
        np.c_[first, first + count, second + count],
        np.c_[first, second + count, second],
        np.c_[second + count, first + count, np.full(count, 2 * count)],
    ))
    mesh = trimesh.Trimesh(vertices, np.vstack((top, retained)), process=False)
    assert mesh.is_volume
    spatial = printable_edit.triangulate_spatial_ring
    calls = []

    def record(*args, **kwargs):
        calls.append(1)
        return spatial(*args, **kwargs)

    monkeypatch.setattr(printable_edit, "triangulate_spatial_ring", record)
    result = printable_edit.edit_printable(mesh, np.arange(len(top)))

    assert calls and result.is_volume and result.body_count == 1
    assert result.metadata["marked_faces_applied"] == len(top)
    assert result.volume < mesh.volume
    assert np.max(cKDTree(result.vertices).query(vertices[:-1])[0]) < 1e-5


def test_cut_can_fit_a_recessed_surface_when_rim_diagonals_are_blocked(monkeypatch):
    mesh, marked, peak = bumped_hollow()

    def blocked(*_):
        raise printable_edit.CutClosureError("Test blocked cap")

    monkeypatch.setattr(printable_edit, "make_local_patch", blocked)
    monkeypatch.setattr(printable_edit, "remesh_cut_rim", lambda *_: None)
    result = edit_hollow(mesh, marked)

    assert result.is_volume and result.volume < mesh.volume
    distances, nearest = cKDTree(result.vertices).query(mesh.vertices)
    assert np.max(distances[:-1]) < 1e-5
    assert result.vertices[nearest[-1], 2] < peak[2] - 0.05
    verify_exported_opening(result)


def test_cut_can_remesh_a_fixed_rim_when_direct_cap_is_rejected(monkeypatch):
    mesh, marked, _ = bumped_hollow()

    def blocked(*_):
        raise printable_edit.CutClosureError("Test blocked cap")

    monkeypatch.setattr(printable_edit, "make_local_patch", blocked)
    monkeypatch.setattr(printable_edit, "smooth_replacement", lambda *_: (None, 0))
    result = edit_hollow(mesh, marked)
    assert result.is_volume and result.body_count == 1
    assert result.volume < mesh.volume
    assert len(result.vertices) > len(mesh.vertices)
    assert np.max(cKDTree(result.vertices).query(mesh.vertices[:-1])[0]) < 1e-5
    verify_exported_opening(result)


def test_replacement_can_flatten_a_local_overhang():
    mesh, marked, _ = bumped_hollow()
    rim = mesh.vertices[mesh.faces[marked, 0]]
    mesh.vertices[-1] = rim[0] + 0.35 * (rim[0] - rim[1]) + [0, 0, 0.4]
    before = mesh.face_normals[marked]
    selected = np.isin(np.arange(len(mesh.faces)), marked)
    result = printable_edit.recessed_surface_patch(mesh, selected)
    assert result is not None and result.is_volume
    assert np.any(np.einsum("ij,ij->i", before, result.face_normals[marked]) < 0)
    assert np.array_equal(result.vertices[:-1], mesh.vertices[:-1])
    assert np.isclose(result.vertices[-1, 2], rim[0, 2])
    verify_exported_opening(result)


def test_dense_recessed_closure_keeps_the_rim_and_untouched_faces():
    mesh = trimesh.creation.box([6, 6, 2])
    for _ in range(7):
        mesh = mesh.subdivide()
    points = np.asarray(mesh.vertices).copy()
    top = points[:, 2] > 0.99
    points[top, 2] += 0.45 * np.exp(-np.sum(points[top, :2] ** 2, axis=1) / 0.55)
    mesh.vertices = points
    centers = mesh.triangles_center
    selected = (centers[:, 2] >= 1) & (np.linalg.norm(centers[:, :2], axis=1) < 2)
    assert np.count_nonzero(selected) > 8000
    result = printable_edit.recessed_surface_patch(mesh, selected)
    assert result is not None
    result.remove_unreferenced_vertices()
    assert result.is_volume and result.volume < mesh.volume
    retained = np.unique(mesh.faces[~selected])
    assert np.max(cKDTree(result.vertices).query(mesh.vertices[retained])[0]) < 1e-6


@pytest.mark.parametrize("flat", [False, True])
def test_failed_junction_rebuilds_only_selected_band(monkeypatch, flat):
    mesh = trimesh.creation.annulus(r_min=3, r_max=5, height=3, sections=32).subdivide().subdivide().subdivide()
    top = np.flatnonzero((mesh.vertices[mesh.faces, 2] == mesh.bounds[1, 2]).all(axis=1))
    centers = mesh.triangles_center
    first = top[np.argmin(np.linalg.norm(centers[top, :2] - [4, 0], axis=1))]
    second = top[np.isin(mesh.faces[top], mesh.faces[first]).sum(axis=1) == 1][0]
    remote = top[np.argmin(np.linalg.norm(centers[top, :2] - [-4, 0], axis=1))]
    draft = printable_edit.delete_printable_faces(mesh, [first, second, remote])
    (group,) = printable_edit.find_touching_holes(draft)
    close = printable_edit.finish_hole_group

    def reject_shared_corners(mesh, candidate, rings, expected, junction_ids, **kwargs):
        if len(junction_ids):
            raise printable_edit.CutClosureError("Folded junction.")
        return close(mesh, candidate, rings, expected, junction_ids, **kwargs)

    monkeypatch.setattr(printable_edit, "finish_hole_group", reject_shared_corners)
    result = printable_edit.fill_printable_holes(draft, group, hollow=True, flat=flat)
    assert result.metadata["rim_band_repair"]
    (remote_rim,), unresolved = printable_edit.find_printable_holes(result)
    assert unresolved == 0 and len(remote_rim) == 3
    assert cKDTree(result.vertices[remote_rim]).query(mesh.vertices[mesh.faces[remote]])[0].max() < 1e-5
    closed = printable_edit.fill_printable_hole(result, remote_rim, hollow=True)
    assert closed.is_volume and closed.body_count == 1
    verify_exported_opening(closed)


def test_carving_a_folded_selection_preserves_the_unmarked_wall():
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=3.0)
    marked = mesh.triangles_center[:, 2] > 2.0
    carved = printable_edit.carve_folded_selection(mesh, marked)
    assert carved is not None
    repaired, changed = carved
    assert changed[marked].any() and not changed[~marked].any()
    assert repaired.is_volume and repaired.body_count == 1
    assert repaired.volume < mesh.volume and repaired.euler_number == mesh.euler_number


def test_retainer_spacer_raises_the_marked_patch_and_keeps_its_border():
    from dental_model_builder.printable_edit import retainer_spacer_points

    sphere = trimesh.creation.icosphere(subdivisions=4, radius=10.)
    centers = sphere.triangles_center
    selected = np.flatnonzero(centers[:, 2] > 8.0)
    points = retainer_spacer_points(sphere.vertices, sphere.faces, selected, 0.3)
    moved = np.linalg.norm(points - sphere.vertices, axis=1)
    border = np.unique(sphere.faces[selected])
    outside = np.setdiff1d(np.arange(len(points)), border)
    assert np.all(moved[outside] == 0)
    assert 0.2 < moved.max() <= 0.31
    radial = np.linalg.norm(points, axis=1) - np.linalg.norm(sphere.vertices, axis=1)
    assert radial[border].max() > 0.2 and radial.min() >= -1e-9


def test_trace_retainer_path_follows_a_faint_strap_between_two_clicks():
    from dental_model_builder.printable_edit import trace_retainer_path

    grid = 120
    xs = np.linspace(0, 30, grid)
    ys = np.linspace(0, 12, 60)
    xx, yy = np.meshgrid(xs, ys)
    strap = (np.abs(yy - 6 - 0.2 * np.sin(xx / 4)) < 0.5) * 0.15
    surface = np.column_stack([xx.ravel(), yy.ravel(), strap.ravel()])
    index = np.arange(len(surface)).reshape(60, grid)
    quads = np.column_stack([index[:-1, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, 1:].ravel(), index[1:, :-1].ravel()])
    faces = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    found = trace_retainer_path(surface, faces, [3, 6, 0.1], [27, 6, 0.1])
    assert len(found) > 100
    centers = surface[faces[found]].mean(axis=1)
    assert np.abs(centers[:, 1] - 6).max() < 2.5
    assert centers[:, 0].min() < 5 and centers[:, 0].max() > 25


def test_widen_marked_faces_stops_at_a_valley():
    from dental_model_builder.printable_edit import widen_marked_faces

    xs = np.linspace(0, 20, 100)
    ys = np.linspace(0, 10, 50)
    xx, yy = np.meshgrid(xs, ys)
    groove = -0.6 * np.exp(-((xx - 10) / 0.4) ** 2)  # a narrow valley across the surface at x = 10
    surface = np.column_stack([xx.ravel(), yy.ravel(), groove.ravel()])
    index = np.arange(len(surface)).reshape(50, 100)
    quads = np.column_stack([index[:-1, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, 1:].ravel(), index[1:, :-1].ravel()])
    faces = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    centers = surface[faces].mean(axis=1)
    marked = np.flatnonzero((np.abs(centers[:, 0] - 7) < 0.5) & (np.abs(centers[:, 1] - 5) < 1))
    widened = widen_marked_faces(surface, faces, marked, 5.0)
    grown = surface[faces[widened]].mean(axis=1)
    assert len(widened) > len(marked)
    assert grown[:, 0].max() < 10.0          # never crosses the valley
    assert grown[:, 0].min() < 4.0           # but does grow on its own side


def test_relax_raised_levels_added_ridges_and_keeps_untouched_vertices():
    from dental_model_builder.printable_edit import relax_raised

    plane = trimesh.creation.box(extents=(10, 10, 0.2), subdivisions=1).subdivide_to_size(0.5)
    original = plane.vertices.copy()
    points = original.copy()
    top = np.flatnonzero(points[:, 2] > 0.05)
    centre = top[(np.abs(points[top, 0]) < 1.5) & (np.abs(points[top, 1]) < 1.5)]
    points[centre, 2] += 0.4 * (np.arange(len(centre)) % 2)  # a jagged raised patch
    before = np.ptp(points[centre, 2])
    changed = relax_raised(points, original, plane.faces, iterations=6)
    assert changed > 0
    assert np.ptp(points[centre, 2]) < before
    far = np.linalg.norm(original[:, :2], axis=1) > 4
    np.testing.assert_array_equal(points[far], original[far])
