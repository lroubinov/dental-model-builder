"""Preview a variable-height join between the scan and its base."""

from pathlib import Path
import re

import numpy as np
import pyvista as pv
from scipy.optimize import isotonic_regression
import trimesh
from shapely import (
    box,
    constrained_delaunay_triangles,
    covers,
    distance,
    get_parts,
    intersects_xy,
    linestrings,
    make_valid,
    polygons,
    prepare,
    union_all,
)
from shapely.geometry import Point, Polygon
from shapely.validation import explain_validity


def robust_union(geometries, grid_size):
    """Union with a fixed precision grid, retrying when GEOS reports a topology error."""
    from shapely import make_valid, set_precision
    from shapely.errors import GEOSException

    try:
        return union_all(geometries, grid_size=grid_size)
    except GEOSException:
        pass
    # Snapping individual tiny triangles can create a collapsed ring. Union at
    # full precision first, then snap the combined outline.
    try:
        return set_precision(make_valid(union_all(geometries)), grid_size)
    except GEOSException:
        pass
    geometries = make_valid(set_precision(np.asarray(geometries, dtype=object), grid_size))
    return union_all(geometries, grid_size=grid_size)

from dental_model_builder.pipeline import _boundary_edges, _boundary_loops


class CrossingContour(ValueError):
    def __init__(self, polygon):
        reason = explain_validity(polygon)
        super().__init__(reason)
        match = re.search(r"\[([^]]+)\]", reason)
        self.point = np.array(match.group(1).split(), dtype=float) if match else None


def cut_at(mesh, height, *, close_tiny_loops=False, repair_microfold=False):
    cut = mesh.slice_plane([0, 0, height], [0, 0, 1], cap=False)
    cut.merge_vertices(digits_vertex=7)
    parts = cut.split(only_watertight=False, repair=False)
    main = max(parts, key=lambda part: len(part.faces))
    boundary = _boundary_edges(main)
    loops = _boundary_loops(main, edges=boundary)
    edge_count = len(boundary)
    if not loops or sum(map(len, loops)) != edge_count:
        raise ValueError(f"Incomplete attachment contour ({len(loops)} loops, {edge_count} edges).")
    if repair_microfold:
        return repair_microscopic_fold(main, loops, height)
    if len(loops) > 1 and close_tiny_loops:
        loops.sort(key=lambda ring: Polygon(main.vertices[ring, :2]).area, reverse=True)
        main_polygon = Polygon(main.vertices[loops[0], :2])
        if not main_polygon.is_valid:
            raise CrossingContour(main_polygon)
        patches = []
        for ring in loops[1:]:
            xy = main.vertices[ring, :2]
            polygon = Polygon(xy)
            if (
                not polygon.is_valid
                or polygon.area > 0.50
                or polygon.length > 4.0
                or not main_polygon.contains_properly(polygon)
            ):
                raise ValueError(f"Secondary attachment contour cannot be safely capped (area {polygon.area:.3f} mm2).")
            patches.append(cap(polygon, [ring], [xy]))
        main.faces = np.vstack((main.faces, *patches))
        loops = _boundary_loops(main)
    if len(loops) != 1:
        raise ValueError(f"The scan has {len(loops)} attachment contours.")
    ring = loops[0]
    polygon = Polygon(main.vertices[ring, :2])
    if not polygon.is_valid:
        raise CrossingContour(polygon)
    if polygon.area <= 0:
        raise ValueError("The attachment contour is invalid.")
    return main, ring, polygon


def repair_microscopic_fold(mesh, loops, height):
    """Straighten only short crossed runs, keeping every shared seam edge."""
    loops.sort(key=lambda ring: Polygon(mesh.vertices[ring, :2]).area, reverse=True)
    ring = loops[0]
    before = np.asarray(mesh.vertices[ring, :2]).copy()
    coords = before.copy()
    primary = Polygon(coords)
    valid = make_valid(primary)
    regions = sorted(
        (shape for shape in get_parts(valid) if shape.geom_type == "Polygon"),
        key=lambda shape: shape.area, reverse=True,
    )
    if not regions or sum(shape.area for shape in regions[1:]) > 0.05:
        raise ValueError("The crossed seam contains more than a microscopic fold.")
    for _ in range(8):
        if primary.is_valid:
            break
        crossing = CrossingContour(primary).point
        if crossing is None:
            raise ValueError("Could not locate the microscopic crossing.")
        edges = linestrings(np.stack((coords, np.roll(coords, -1, axis=0)), axis=1))
        nearby = np.flatnonzero(distance(edges, Point(crossing)) < 1e-7)
        if len(nearby) < 2:
            raise ValueError("Could not isolate the crossed edges.")
        gaps = (np.roll(nearby, -1) - nearby) % len(ring)
        longest = np.argmax(gaps)
        start = int(nearby[(longest + 1) % len(nearby)]) - 1
        stop = int(nearby[longest]) + 2
        run = (start + np.arange((stop - start) % len(ring) + 1)) % len(ring)
        old = coords[run]
        lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(old, axis=0), axis=1))]
        if not 0 < lengths[-1] <= 2.0 or np.max(np.linalg.norm(old - crossing, axis=1)) > 0.75:
            raise ValueError(f"Crossed seam run is too long to straighten ({lengths[-1]:.3f} mm).")
        chord = old[-1] - old[0]
        if np.dot(chord, chord) < 1e-10:
            raise ValueError("The crossed run has coincident endpoints.")
        fractions = np.clip((old - old[0]) @ chord / (chord @ chord), 0, 1)
        increasing = isotonic_regression(fractions).x
        increasing = 0.99 * increasing + 0.01 * lengths / lengths[-1]
        coords[run] = old[0] + increasing[:, None] * chord
        primary = Polygon(coords)
    movement = np.linalg.norm(coords - before, axis=1).max()
    if not primary.is_valid or movement > 0.50 or np.max(abs(mesh.vertices[ring, 2] - height)) > 1e-5:
        raise ValueError(f"Local fold repair outside tolerance ({explain_validity(primary)}, {movement:.3f} mm).")
    patches = []
    for secondary in loops[1:]:
        xy = mesh.vertices[secondary, :2]
        hole = Polygon(xy)
        if not hole.is_valid or hole.area > 0.5 or hole.length > 4 or not primary.contains_properly(hole):
            raise ValueError("A secondary loop cannot be closed within tolerance.")
        patches.append(cap(hole, [secondary], [xy]))
    mesh.vertices[ring, :2] = coords
    if patches:
        mesh.faces = np.vstack((mesh.faces, *patches))
    remaining = _boundary_loops(mesh)
    if len(remaining) != 1 or len(remaining[0]) != len(_boundary_edges(mesh)):
        raise ValueError("Repaired seam does not have one complete boundary.")
    print(
        f"Microscopic fold repaired; maximum seam displacement {movement:.3f} mm; capped {len(patches)} secondary loops.",
        flush=True,
    )
    return mesh, ring, primary


def cap(polygon, rings, xy_rings):
    lookup = {
        tuple(point): int(vertex)
        for ids, points in zip(rings, xy_rings, strict=True)
        for vertex, point in zip(ids, points, strict=True)
    }
    triangles = constrained_delaunay_triangles(polygon).geoms
    if not np.isclose(sum(triangle.area for triangle in triangles), polygon.area):
        raise ValueError("Triangulation did not cover the section.")
    return np.array([
        [lookup[point] for point in list(triangle.exterior.coords)[:3]]
        for triangle in triangles
    ], dtype=np.int64)


def wall(first, second):
    first_next = np.roll(first, -1)
    second_next = np.roll(second, -1)
    return np.vstack((
        np.column_stack((first, first_next, second)),
        np.column_stack((first_next, second_next, second)),
    ))


def surface(mesh):
    return pv.PolyData(mesh.vertices, np.c_[np.full(len(mesh.faces), 3), mesh.faces])


def orient_volume_faces(mesh):
    """Make face winding consistent without moving vertices or changing the mesh."""
    if not mesh.is_winding_consistent:
        try:
            oriented = surface(mesh).compute_normals(
                cell_normals=True,
                point_normals=False,
                split_vertices=False,
                consistent_normals=True,
                auto_orient_normals=False,
                non_manifold_traversal=False,
            )
            if oriented.is_all_triangles and np.array_equal(oriented.points, mesh.vertices):
                faces = oriented.faces.reshape(-1, 4)[:, 1:]
                if np.array_equal(np.sort(faces, axis=1), np.sort(mesh.faces, axis=1)):
                    mesh.faces = faces
        except (RuntimeError, ValueError):
            # Keep the original connectivity and let Trimesh handle unusual inputs.
            pass
    # With consistent winding this checks the global orientation and flips it if needed.
    mesh.fix_normals()


def export_validated_volume(mesh, output):
    # Binary STL stores coordinates as float32. Normalize and validate at that
    # precision before export so collapsed microscopic faces are removed.
    serial = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float32),
        faces=np.asarray(mesh.faces),
        process=True,
        validate=True,
    )
    if not serial.is_volume or serial.body_count != 1:
        raise ValueError("Mesh is not one closed volume at STL precision.")
    serial.export(output)
    reloaded = trimesh.load_mesh(output)
    if not reloaded.is_volume or reloaded.body_count != 1:
        raise ValueError("Exported model failed validation.")


def project_onto_base(mesh, *, included_outline=None):
    """Union projected faces with an optional polygon already covering part of the scan."""
    vertices = np.round(np.asarray(mesh.vertices[:, :2]), 2)
    grid_size = 0.01
    interior = None
    covered_tiles = None
    tile_size = 2.0
    if included_outline is not None:
        # Keep triangles close to the rim so precision-grid rounding cannot
        # turn a discarded triangle into part of the exterior silhouette.
        interior = included_outline.buffer(-3 * grid_size)
        if interior.is_empty:
            interior = None
        else:
            prepare(interior)
            if len(mesh.faces) >= 20_000:
                bounds = np.asarray(interior.bounds).reshape(2, 2)
                tile_start, tile_end = np.floor(bounds / tile_size).astype(int)
                width, depth = tile_end - tile_start + 1
                if width * depth <= 20_000:
                    x, y = np.meshgrid(
                        tile_size * np.arange(tile_start[0], tile_end[0] + 1),
                        tile_size * np.arange(tile_start[1], tile_end[1] + 1),
                        indexing="ij",
                    )
                    covered_tiles = covers(interior, box(x, y, x + tile_size, y + tile_size))
    batches = []
    for first in range(0, len(mesh.faces), 20000):
        triangles = vertices[mesh.faces[first:first + 20000]]
        if covered_tiles is not None:
            # A triangle wholly inside a covered rectangle would be discarded
            # by the polygon test below. Avoid allocating that geometry in GEOS.
            low = np.floor(triangles.min(axis=1) / tile_size).astype(int) - tile_start
            high = np.floor(triangles.max(axis=1) / tile_size).astype(int) - tile_start
            same_tile = np.all((low == high) & (low >= 0) & (low < covered_tiles.shape), axis=1)
            eligible = np.flatnonzero(same_tile)
            indices = low[eligible]
            same_tile[eligible] = covered_tiles[indices[:, 0], indices[:, 1]]
            triangles = triangles[~same_tile]
        u = triangles[:, 1] - triangles[:, 0]
        v = triangles[:, 2] - triangles[:, 0]
        area = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        projected = polygons(triangles[area > 1e-8])
        if interior is not None:
            projected = projected[~covers(interior, projected)]
        if len(projected):
            batches.append(robust_union(projected, grid_size))
    silhouette = robust_union(batches, grid_size)
    return silhouette.union(included_outline) if included_outline is not None else silhouette


def main(solid=None, bottom_z=None, prefix="new_adaptive_join_base", *, automatic=False, repair_seam=False):
    folder = Path("make_solid_trial")
    if solid is None:
        scan = trimesh.load_mesh("new_trimmed_diagnostic.stl")
        solid = trimesh.load_mesh(folder / "new_pymeshfix_solid.stl")
        bottom_z = float(scan.bounds[0, 2] - 4)

    candidates = ((4.0, -4.0), (3.75, -3.0), (3.5, -2.0), (4.0, 0.0), (4.5, -4.0), (3.25, -5.0))
    join_height = 7.75
    ramp = 16.0
    if automatic:
        points = np.asarray(solid.vertices)
        crowns = points[points[:, 2] >= np.quantile(points[:, 2], 0.80)]
        x_lo, x_mid_lo, x_mid_hi, x_hi = np.quantile(crowns[:, 0], [0.25, 0.35, 0.65, 0.75])
        middle = crowns[(crowns[:, 0] >= x_mid_lo) & (crowns[:, 0] <= x_mid_hi)]
        ends = crowns[(crowns[:, 0] <= x_lo) | (crowns[:, 0] >= x_hi)]
        if np.median(middle[:, 1]) > np.median(ends[:, 1]):
            solid.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1]))
            crowns[:, :2] *= -1
        front, rear = np.quantile(crowns[:, 1], [0.05, 0.95])
        start = front + (rear - front) * 0.26
        ramp = max(8.0, (rear - front) * 0.42)
        # Keep the generated rear seam close to the existing open-scan trim;
        # test less aggressive front cuts if the higher junction is invalid.
        candidates = tuple(
            (drop, start + shift)
            for drop in (3.75, 3.25, 2.75, 2.25, 1.75, 1.0, 0.5)
            for shift in (0.0, -2.0, 2.0)
        )

    def posterior_drop(xy, rear_drop, start):
        t = np.clip((xy[:, 1] - start) / ramp, 0.0, 1.0)
        return rear_drop * t * t * (3.0 - 2.0 * t)

    def section(drop, start, height, *, repair_microfold=False):
        warped = solid.copy()
        xy = warped.vertices[:, :2]
        warped.vertices[:, 2] += posterior_drop(xy, drop, start)
        return cut_at(warped, height, close_tiny_loops=automatic, repair_microfold=repair_microfold)

    if repair_seam:
        # Keep the selected profile and isolate the microscopic folded edges.
        candidates = candidates[:1]
    # Work in flattened coordinates for clipping and for the generated collar.
    # The inverse transform restores the scan vertices and lowers the rear seam.
    for rear_drop, start in candidates:
        join_z = bottom_z + (3.65 + rear_drop if automatic else join_height)
        try:
            upper, join_ids, join_polygon = section(
                rear_drop, start, join_z, repair_microfold=repair_seam
            )
        except ValueError as error:
            print(f"Skipped rear drop {rear_drop:.2f} mm: {error}", flush=True)
            continue
        break
    else:
        raise ValueError("No complete adaptive attachment contour.")
    xy = upper.vertices[:, :2]
    upper.vertices[:, 2] -= posterior_drop(xy, rear_drop, start)
    print(f"Front attachment {join_z-bottom_z:.2f} mm above base, posterior seam up to {rear_drop:.2f} mm lower.", flush=True)
    join_xy = np.asarray(upper.vertices[join_ids, :2])
    # Looking down at the retained scan captures overhanging front teeth that
    # have already tapered inward at the attachment height.
    silhouette = project_onto_base(upper)
    footprint = silhouette.union(join_polygon).buffer(0.30).buffer(-0.30)
    if footprint.geom_type != "Polygon":
        raise ValueError("The projected scan does not have one continuous footprint.")
    footprint = Polygon(footprint.exterior)
    upper_xy = np.asarray(upper.vertices[:, :2])
    print("Projected retained scan onto the base plane.", flush=True)
    for margin in np.arange(0.15, 2.51, 0.10):
        outer = footprint.buffer(float(margin), quad_segs=16).simplify(0.025)
        if outer.geom_type != "Polygon" or outer.interiors or not outer.contains_properly(join_polygon):
            continue
        opening = outer.buffer(-3.01, quad_segs=32).simplify(0.007)
        if (
            opening.geom_type == "Polygon"
            and not opening.is_empty
            and not opening.interiors
            and outer.covers(silhouette)
            and np.all(intersects_xy(outer, upper_xy))
        ):
            break
    else:
        raise ValueError("Could not make a continuous opening within the expansion limit.")

    outer_xy = np.asarray(outer.exterior.coords[:-1])
    inner_xy = np.asarray(opening.exterior.coords[:-1])
    clearance = outer.boundary.distance(opening.boundary)
    if clearance < 3.0 or not outer.contains_properly(opening):
        raise ValueError(f"The proposed opening has insufficient clearance: {clearance:.4f} mm.")
    vertex_groups = [np.asarray(upper.vertices)]
    next_id = len(upper.vertices)

    def add_ring(xy, height):
        nonlocal next_id
        ids = np.arange(next_id, next_id + len(xy))
        vertex_groups.append(np.column_stack((xy, np.full(len(xy), height))))
        next_id += len(xy)
        return ids

    shoulder_ids = add_ring(outer_xy, join_z - 1.5)
    vertex_groups[-1][:, 2] -= posterior_drop(outer_xy, rear_drop, start)
    bottom_ids = add_ring(outer_xy, bottom_z)
    opening_ids = add_ring(inner_xy, bottom_z)
    recess_roof_ids = add_ring(inner_xy, bottom_z + 0.75)
    face_groups = [
        np.asarray(upper.faces),
        cap(Polygon(outer_xy, [join_xy]), [shoulder_ids, join_ids], [outer_xy, join_xy]),
        wall(shoulder_ids, bottom_ids),
        cap(Polygon(outer_xy, [inner_xy]), [bottom_ids, opening_ids], [outer_xy, inner_xy]),
        wall(opening_ids, recess_roof_ids),
        cap(opening, [recess_roof_ids], [inner_xy]),
    ]
    result = trimesh.Trimesh(np.vstack(vertex_groups), np.vstack(face_groups), process=False)
    result.fix_normals()
    if not result.is_volume or result.body_count != 1 or len(_boundary_edges(result)):
        raise ValueError("Base preview is not a single closed volume.")
    output = folder / f"{prefix}_preview.stl"
    export_validated_volume(result, output)
    print(f"Section margin: {margin:.2f} mm. Base clearance: {clearance:.3f} mm.", flush=True)
    print(f"All {len(upper_xy)} retained scan vertices project inside the base.", flush=True)
    print(f"Attachment width/depth: {np.ptp(join_xy, axis=0)} mm.", flush=True)
    print(f"Base width/depth: {np.ptp(outer_xy, axis=0)} mm.", flush=True)
    print(f"One connected volume, zero open edges. Final plane Z: {bottom_z:.4f} mm.", flush=True)
    original_vertices = np.asarray(solid.vertices)
    posterior = (original_vertices[:, 1] >= start + ramp) & (original_vertices[:, 2] > join_z - rear_drop + 0.01)
    from scipy.spatial import cKDTree
    distances, _ = cKDTree(upper.vertices).query(original_vertices[posterior])
    restored = (original_vertices[posterior, 2] < join_z) & (distances < 1e-6)
    print(f"Restored posterior scan vertices below the former seam: {np.count_nonzero(restored)}.", flush=True)

    scan_view = surface(upper)
    base = result.submesh([np.arange(len(upper.faces), len(result.faces) - len(face_groups[-1]))], append=True)
    base_view = surface(base)
    recess_view = surface(result.submesh(
        [np.arange(len(result.faces) - len(face_groups[-1]), len(result.faces))],
        append=True,
    ))
    plot = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1280, 640))
    focus = result.bounds.mean(axis=0)
    for col, title, direction, up in (
        (0, "Posterior side A | adaptive join", (1.65, 1.3, 0.55), (0, 0, 1)),
        (1, "Posterior side B | adaptive join", (-1.65, 1.3, 0.55), (0, 0, 1)),
    ):
        plot.subplot(0, col)
        plot.set_background("#e4ebef")
        plot.add_mesh(scan_view, color="#d1b791", smooth_shading=True)
        plot.add_mesh(base_view, color="#498fa3", smooth_shading=False)
        plot.add_mesh(recess_view, color="#70cfd2", smooth_shading=False)
        plot.add_text(title, color="#24313b", font_size=12)
        plot.camera_position = (focus + 66 * np.array(direction), focus, up)
        plot.reset_camera()
    plot.screenshot(folder / f"{prefix}_views.png")
    plot.close()
    return output


if __name__ == "__main__":
    main()
