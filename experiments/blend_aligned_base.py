"""Build a continuous scan-to-base collar for the aligned upper-jaw trial."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree
from shapely import constrained_delaunay_triangles, distance, get_parts, make_valid, points, union_all
from shapely.geometry import Polygon, box
import trimesh

from dental_model_builder.pipeline import _boundary_loops
from experiments.aligned_silhouette_base import mesh_from_volume
from experiments.designed_base_preview import surface
from experiments.level_upper_jaw_example import partial_rotation
from experiments.widened_base_example import as_manifold


def section_polygons(mesh, normal, level):
    cut = mesh.slice_plane(normal * level, normal, cap=False)
    cut.merge_vertices(digits_vertex=7)
    return [
        part for loop in _boundary_loops(cut)
        for part in get_parts(make_valid(Polygon(cut.vertices[loop, :2])))
        if part.geom_type == "Polygon" and part.area > 1e-6
    ]


def contoured_base(outline, core, bottom, normal, datum):
    # Triangulate the roof on a fine grid so the blend varies continuously
    # across the collar and its only vertical edge is the exterior base wall.
    x0, y0, x1, y1 = outline.bounds
    spacing = 0.67
    xs = np.linspace(x0 - 0.05, x1 + 0.05, int(np.ceil((x1 - x0) / spacing)) + 1)
    ys = np.linspace(y0 - 0.05, y1 + 0.05, int(np.ceil((y1 - y0) / spacing)) + 1)
    triangles = [
        tuple(triangle.exterior.coords)[:3]
        for left, right in zip(xs[:-1], xs[1:], strict=True)
        for low, high in zip(ys[:-1], ys[1:], strict=True)
        for region in get_parts(outline.intersection(box(left, low, right, high)))
        if region.geom_type == "Polygon" and region.area > 1e-12
        for triangle in constrained_delaunay_triangles(region).geoms
    ]
    xy, inverse = np.unique(np.round(np.reshape(triangles, (-1, 2)), 9), axis=0, return_inverse=True)
    roof = inverse.reshape(-1, 3)
    count = len(xy)
    samples = points(xy)
    lateral = distance(samples, outline.boundary)
    setback = distance(samples, core)
    fraction = lateral / np.maximum(lateral + setback, 1e-9)
    blend = fraction * fraction * (3.0 - 2.0 * fraction)
    datum_z = (datum - xy @ normal[:2]) / normal[2]
    outer_z = np.maximum(bottom + 0.30, datum_z - 1.50)
    inner_z = np.maximum(outer_z + 0.15, datum_z + 1.55)
    roof_z = outer_z + blend * (inner_z - outer_z)
    edges = roof[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    a, b = unique[counts == 1].T
    verts = np.vstack((np.c_[xy, np.full(count, bottom - 0.08)], np.c_[xy, roof_z]))
    faces = np.vstack((roof, roof + count, np.c_[a, b, a+count], np.c_[b, b+count, a+count]))
    base = trimesh.Trimesh(verts, faces, process=False)
    base.fix_normals()
    if not base.is_volume or base.body_count != 1:
        raise ValueError("The contoured base did not form one closed volume.")
    return base


def main():
    folder = Path("make_solid_trial")
    before = trimesh.load_mesh(folder / "UpperJaw_335_aligned_full_width_base.stl")
    stage = trimesh.load_mesh(folder / "UpperJaw_335_staging.ply")
    rotation, _, _ = partial_rotation(stage)
    # Rebuild from the earlier scan surface. The approved orientation preview
    # already contains the raised Boolean collar that created the visible step.
    aligned = stage.copy()
    aligned.apply_transform(rotation)
    normal = rotation[:3, 2]
    datum = float(stage.bounds[0, 2] + 4)
    bottom = float(before.bounds[0, 2])
    protected = np.asarray(aligned.vertices)[aligned.vertices @ normal >= datum + 1.75]
    outline = max(section_polygons(before, np.array([0, 0, 1]), bottom + 0.12), key=lambda p: p.area)
    outline = Polygon(outline.exterior).simplify(0.015).buffer(0.025)
    core = union_all(section_polygons(aligned, normal, datum + 0.65)).buffer(0.22).buffer(-0.22)
    if outline.geom_type != "Polygon" or core.is_empty:
        raise ValueError("Could not recover the base outline and upper joining contour.")
    base = contoured_base(outline, core, bottom, normal, datum)
    scan = as_manifold(aligned).trim_by_plane(normal, datum - 1.25)
    joined = (scan + as_manifold(base)).trim_by_plane([0, 0, 1], bottom)
    for tolerance in (0.001, 0.003, 0.006):
        model = mesh_from_volume(joined.simplify(tolerance))
        if model.body_count > 1:
            parts = sorted(model.split(only_watertight=False, repair=False),
                           key=lambda part: abs(part.volume), reverse=True)
            if any(
                abs(part.volume) > 0.50 or np.max(part.vertices @ normal) >= datum + 1.75
                for part in parts[1:]
            ):
                raise ValueError("A separate component contains material beyond the base.")
            print(f"Removed {len(parts)-1} tiny disconnected parts below the protected scan.", flush=True)
            model = parts[0]
        binary_vertices = np.asarray(model.vertices, dtype=np.float32)
        exported_models = (model, trimesh.Trimesh(
            binary_vertices, model.faces, process=True, validate=True
        ))
        for exported in exported_models:
            payload = exported.export(file_type="stl")
            checked = trimesh.load_mesh(BytesIO(payload), file_type="stl")
            if checked.is_volume and checked.body_count == 1:
                break
        else:
            counts = np.bincount(checked.edges_unique_inverse)
            print(
                f"STL precision check {tolerance:.3f}: "
                f"open={np.count_nonzero(counts == 1)}, "
                f"nonmanifold={np.count_nonzero(counts > 2)}, bodies={checked.body_count}.",
                flush=True,
            )
            if np.any(counts > 2):
                print("Nonmanifold edge:", checked.vertices[checked.edges_unique[counts > 2]][:2], flush=True)
            continue
        if checked.is_volume:
            break
    else:
        raise ValueError("The blended model did not export as one closed volume.")
    nearest, _ = cKDTree(checked.vertices).query(protected)
    suspects = protected[nearest > 0.002]
    if len(suspects):
        _, closest = surface(checked).find_closest_cell(suspects, return_closest_point=True)
        errors = np.linalg.norm(suspects - closest, axis=1)
        major = errors > 0.002
        if np.any(major):
            _, previous = surface(before).find_closest_cell(suspects[major], return_closest_point=True)
            prior_errors = np.linalg.norm(suspects[major] - previous, axis=1)
            if np.any(errors[major] > prior_errors + 0.002):
                raise ValueError("The blend introduced a change above the intended junction.")
            print(f"Existing reference discrepancy confirmed at {major.sum()} scan point(s).", flush=True)
    floor = max(section_polygons(checked, np.array([0, 0, 1]), bottom + 0.12), key=lambda p: p.area)
    if floor.area < 0.99 * outline.area:
        raise ValueError("The full-width footprint was not preserved.")
    output = folder / "UpperJaw_335_blended_base_rebuilt.stl"
    output.write_bytes(payload)
    print(f"Closed STL, full-width footprint, checked {len(protected)} upper scan vertices.", flush=True)

    front = float(protected[:, 1].min())
    center = np.array([checked.bounds[0, 0], front + 10, bottom + 7.0])
    plot = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1260, 570))
    for col, mesh, title in (
        (0, before, "Before | abrupt base junction"),
        (1, checked, "After | blended collar"),
    ):
        plot.subplot(0, col)
        plot.set_background("#e8edf1")
        plot.add_mesh(surface(mesh), color="#bbb8b0", smooth_shading=True)
        plot.add_text(title, color="#243448", font_size=13)
        plot.camera_position = (center + [-85, -10, 6], center, [0, 0, 1])
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = 15
        plot.reset_camera_clipping_range()
    plot.screenshot(output.with_suffix(".png"))
    plot.close()


if __name__ == "__main__":
    main()
