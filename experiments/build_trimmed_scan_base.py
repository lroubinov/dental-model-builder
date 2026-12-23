"""Close small scan holes and join a full-width base to the trimmed upper jaw."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import isotonic_regression
from scipy.spatial import cKDTree
from shapely import buffer, distance, get_parts, intersects_xy, linestrings, make_valid, points, union_all
from shapely.geometry import LineString, Point, Polygon
import trimesh

from dental_model_builder.pipeline import _boundary_edges, _boundary_loops, _refine_wall_height, _sample_wall_outline
from experiments.aligned_silhouette_base import verify_protected_surface
from experiments.designed_base_preview import (
    CrossingContour, cap, export_validated_volume, orient_volume_faces, project_onto_base, surface, wall,
)


class GeometryDiagnosticError(ValueError):
    def __init__(self, message, points):
        super().__init__(message)
        self.diagnostic_points = np.atleast_2d(points).copy()


class ProjectedSeamError(GeometryDiagnosticError):
    """The main cut boundary crosses itself on the base plane."""


class CutBoundaryError(GeometryDiagnosticError):
    """The trimmed surface has a junction or an open chain in its rim."""


class ScanOpeningError(GeometryDiagnosticError):
    """A hole inside the retained scan is too large or too irregular to close."""


def repair_cut_projection(xy, locked=None):
    before = xy.copy()
    polygon = Polygon(xy)
    if polygon.is_valid:
        return xy, polygon
    valid = make_valid(polygon)
    lobes = sorted((part for group in get_parts(valid) for part in get_parts(group)
                    if part.geom_type == "Polygon"), key=lambda part: part.area, reverse=True)
    regions = [part.area for part in lobes]
    fold_area = sum(regions[1:])
    if not regions or fold_area > 0.40:
        crossed = [part.representative_point().coords[0] for part in lobes[1:] if part.area > 0.02]
        crossing = CrossingContour(polygon).point
        raise ProjectedSeamError(
            f"The cut edge overlaps itself when projected onto the base ({fold_area:.2f} mm² total overlap).",
            crossed or [before[0] if crossing is None else crossing],
        )
    for _ in range(12):
        if polygon.is_valid:
            break
        crossing = CrossingContour(polygon).point
        if crossing is None:
            raise ValueError("Could not locate the crossing in the cut edge.")
        edges = linestrings(np.stack((xy, np.roll(xy, -1, axis=0)), axis=1))
        hits = np.flatnonzero(distance(edges, Point(crossing)) < 1e-7)
        if len(hits) < 2:
            raise ProjectedSeamError("Could not isolate a pair of crossed edges.", crossing)
        widest = np.argmax((np.roll(hits, -1) - hits) % len(xy))
        first = int(hits[(widest + 1) % len(hits)]) - 1
        last = int(hits[widest]) + 2
        run = (first + np.arange((last - first) % len(xy) + 1)) % len(xy)
        old = xy[run]
        chord = old[-1] - old[0]
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(old, axis=0), axis=1))]
        if arc[-1] <= 0 or arc[-1] > 5.0 or np.max(np.linalg.norm(old - crossing, axis=1)) > 2.0 or chord @ chord < 1e-10:
            raise ProjectedSeamError(f"The crossed portion is too long to repair ({arc[-1]:.3f} mm).", crossing)
        fit = isotonic_regression(np.clip((old-old[0]) @ chord / (chord @ chord), 0, 1)).x
        updated = old[0] + (0.98 * fit + 0.02 * arc / arc[-1])[:, None] * chord
        if locked is not None and np.any(locked[run]):
            # Blend from protected anchors into their neighbors to avoid new
            # crossings from snapping isolated points back to the scan.
            anchors = np.union1d([0, len(run) - 1], np.flatnonzero(locked[run]))
            offsets = before[run[anchors]] - updated[anchors]
            updated += np.column_stack([
                np.interp(arc, arc[anchors], offsets[:, axis]) for axis in range(2)
            ])
            updated[locked[run]] = before[run[locked[run]]]
        if np.array_equal(updated, old):
            break
        xy[run] = updated
        polygon = Polygon(xy)
    shifts = np.linalg.norm(xy - before, axis=1)
    movement = shifts.max()
    if not polygon.is_valid and locked is not None and locked.any():
        crossing = CrossingContour(polygon).point
        raise ProjectedSeamError("The projected seam still crosses with the protected scan points held in place.",
                                      before[shifts.argmax()] if crossing is None else crossing)
    if not polygon.is_valid or movement > 0.65:
        raise ProjectedSeamError(f"Projected seam cannot be repaired locally ({movement:.3f} mm).",
                                      before[shifts.argmax()])
    print(f"Cut-edge fold repaired, maximum motion {movement:.3f} mm.", flush=True)
    return xy, polygon


def opening_projection_is_clear(scan, center, axes, local_ring, bounds, *, include_edge_on=False):
    # The cap stays within the range of the rim's normal coordinates.
    # Check every existing face whose bounds reach that slab and footprint.
    local = (np.asarray(scan.vertices) - center) @ axes.T
    low = local_ring.min(axis=0) - 1e-8
    high = local_ring.max(axis=0) + 1e-8
    candidates = np.asarray(scan.faces)
    for axis in range(3):
        coords = local[candidates, axis]
        candidates = candidates[(coords.min(axis=1) <= high[axis]) & (coords.max(axis=1) >= low[axis])]
    interior = bounds.buffer(-1e-7) if include_edge_on else None
    for face in candidates:
        projected = Polygon(local[face, :2])
        if interior is not None:
            if projected.convex_hull.intersects(interior):
                return False
        elif projected.area > 1e-10 and projected.intersection(bounds).area > 1e-8:
            return False
    return True


def fill_scan_hole(scan, ring, *, review_openings=None, protected_index=None, near_teeth=False):
    points = scan.vertices[ring]
    span = np.linalg.norm(np.ptp(points, axis=0))
    perimeter = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1).sum()
    center = points.mean(axis=0)
    centered = points - center
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    local_ring = centered @ axes.T
    flat = local_ring[:, :2]
    bounds = Polygon(flat)
    reasons = []
    if span > 2.2:
        reasons.append(f"span {span:.2f} mm exceeds 2.20 mm")
    if perimeter > 5:
        reasons.append("perimeter exceeds 5.00 mm")
    if not bounds.is_valid:
        reasons.append("the projected boundary overlaps itself")
    elif bounds.area > 1.0:
        if reasons:
            reasons.append(f"projected area {bounds.area:.2f} mm² exceeds 1.00 mm²")
        elif (np.ptp(local_ring[:, 2]) <= 0.15
              and opening_projection_is_clear(scan, center, axes, local_ring, bounds)):
            if review_openings is not None:
                review_openings.append((perimeter, bounds.area))
        else:
            reasons.append(f"projected area {bounds.area:.2f} mm² exceeds 1.00 mm² "
                           "and the opening lacks a clear, near-planar rim")
    if reasons:
        if (protected_index is not None and 3 <= len(ring) <= 512
                and span <= 2.8 and perimeter <= 6.5 and bounds.is_valid and bounds.area <= 2.25
                and np.ptp(local_ring[:, 2]) <= 0.5 
                and (near_teeth or protected_index.query(points)[0].min() >= 1.25)):
            # Reuse the local 3D closure used by the Brush. Keep the scan rim
            # fixed and test the resulting triangles against the retained mesh.
            from dental_model_builder.printable_edit import (
                CutClosureError, make_local_patch, patch_intersects_retained, patch_locator,
            )

            try:
                patch = make_local_patch(scan, ring)
            except (CutClosureError, ValueError):
                pass
            else:
                if not patch_intersects_retained(scan.vertices, patch, scan.faces, patch_locator(scan)):
                    if review_openings is not None:
                        review_openings.append((perimeter, bounds.area))
                    return patch
        raise ScanOpeningError(
            f"Unexpected scan opening ({perimeter:.2f} mm perimeter): " + ", ".join(reasons) + ".", points,
        )
    print(f"Filled scan hole at {points.mean(axis=0).round(2)}; area {bounds.area:.3f} mm2.", flush=True)
    return cap(bounds, [ring], [flat])


def scan_boundaries(scan):
    edges = _boundary_edges(scan)
    loops = sorted(_boundary_loops(scan, edges=edges), key=len, reverse=True)
    if not loops or sum(map(len, loops)) != len(edges):
        vertices, degree = np.unique(edges, return_counts=True)
        junctions = vertices[degree != 2]
        if len(junctions):
            points = scan.vertices[junctions]
            raise CutBoundaryError(
                f"The cut boundary is interrupted at {len(junctions)} point(s).", points,
            )
        raise ValueError("The scan boundaries are incomplete.")
    return loops


def join_generated_faces(vertices, original, generated):
    """Subdivide generated diagonals that reuse an existing scan edge."""
    new_edges = trimesh.geometry.faces_to_edges(generated)
    new_edges.sort(axis=1)
    internal, count = np.unique(new_edges, axis=0, return_counts=True)
    candidates = internal[count == 2]
    candidate_vertices = np.zeros(len(vertices), dtype=bool)
    candidate_vertices[candidates] = True
    adjacent = original[candidate_vertices[original].sum(axis=1) >= 2]
    scan_edges = set(map(tuple, np.sort(trimesh.geometry.faces_to_edges(adjacent), axis=1)))
    conflicts = {tuple(edge) for edge in candidates if tuple(edge) in scan_edges}
    if not conflicts:
        return vertices, np.vstack((original, generated))
    extra = [(vertices[a] + vertices[b]) * 0.5 for a, b in sorted(conflicts)]
    midpoints = dict(zip(sorted(conflicts), range(len(vertices), len(vertices) + len(extra)), strict=True))
    faces = []
    for face in generated:
        perimeter = []
        for a, b in zip(face, np.roll(face, -1), strict=True):
            perimeter.append(a)
            midpoint = midpoints.get((min(a, b), max(a, b)))
            if midpoint is not None:
                perimeter.append(midpoint)
        if len(perimeter) == 3:
            faces.append(face)
            continue
        center = len(vertices) + len(extra)
        extra.append(vertices[face].mean(axis=0))
        faces.extend((a, b, center) for a, b in zip(perimeter, np.roll(perimeter, -1), strict=True))
    print(f"Subdivided {len(conflicts)} closure diagonals shared with the scan.", flush=True)
    return np.vstack((vertices, extra)), np.vstack((original, faces))


def clip_rear_fold(scan, loops):
    outline = Polygon(scan.vertices[loops[0], :2])
    lobes = sorted(
        (part for part in get_parts(make_valid(outline)) if part.geom_type == "Polygon"),
        key=lambda part: part.area, reverse=True,
    )
    folds = [part for part in lobes[1:] if part.area > 0.10]
    if not folds or min(fold.bounds[1] for fold in folds) < scan.bounds[1, 1] - 3.0:
        return scan
    knee = min(fold.bounds[1] for fold in folds) - 0.85
    tail = scan.vertices[scan.vertices[:, 1] > knee]
    low = tail[:, 2].min() - 0.2
    poly = surface(scan)
    rear = scan.vertices[:, 1] - knee
    keep = scan.vertices[:, 2] - low - 3.2 * np.maximum(rear, 0)
    keep[rear <= 0] = np.maximum(keep[rear <= 0], 0.025)
    poly.point_data["above_rear_tip"] = keep
    cut = poly.clip_scalar(scalars="above_rear_tip", invert=False, value=0).triangulate()
    result = trimesh.Trimesh(cut.points, cut.faces.reshape(-1, 4)[:, 1:], process=True, validate=True)
    parts = sorted(result.split(only_watertight=False, repair=False), key=lambda part: part.area, reverse=True)
    if not parts or scan.area - parts[0].area > scan.area * 0.012:
        raise ValueError(f"The rear-tip adjustment would remove too much surface ({scan.area-parts[0].area:.2f} mm2).")
    print(f"Removed {scan.area-parts[0].area:.2f} mm2 at folded rear tip; anterior cut unchanged.", flush=True)
    return parts[0]


def shorten_front_outline(footprint, rim):
    """Keep a narrow base lip along the front seam and blend into both sides."""
    border = rim.exterior
    rim_xy = np.asarray(border.coords)
    arclength = np.r_[0, np.cumsum(np.linalg.norm(np.diff(rim_xy, axis=0), axis=1))]
    sample = np.arange(0, arclength[-1], 0.18)
    xy = np.column_stack([np.interp(sample, arclength, axis) for axis in rim_xy.T])
    front, rear = rim.bounds[1::2]
    rel = np.clip((xy[:, 1] - front - 1.4) / (0.33 * (rear - front)), 0, 1)
    radii = 0.75 + 8 * rel**2 * (3 - 2 * rel)
    allowed = rim.union(union_all(buffer(points(xy), radii, quad_segs=12)))
    result = footprint.intersection(allowed).simplify(0.025, preserve_topology=True)
    if result.geom_type != "Polygon" or not result.is_valid or not result.contains_properly(rim):
        raise ValueError("Could not shorten the front while keeping the scan seam inside the base.")
    print(f"Base outline shortened by {result.bounds[1] - footprint.bounds[1]:.2f} mm at the front.", flush=True)
    return result


def smooth_wall_outline(footprint):
    """Bridge narrow grooves before extending the contour down the entire wall."""
    # A rolling circle on the outside replaces small inward notches with arcs.
    # Limit the lateral growth so a deep notch or a tight arch stays recognizable.
    rounded = footprint.buffer(2.0, quad_segs=16).buffer(-2.0, quad_segs=16)
    limited = rounded.intersection(footprint.buffer(0.65))
    candidate = limited.buffer(0.015).simplify(0.01)
    if (candidate.geom_type == "Polygon" and candidate.is_valid and not candidate.interiors
            and candidate.covers(footprint)):
        rounded = candidate
    else:
        rounded = footprint

    # Closing fills grooves but preserves sharp outward crests. Smooth in
    # millimetres around the entire closed contour, including across its seam.
    ring = np.asarray(rounded.exterior.coords)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
    count = max(12, int(np.ceil(arc[-1] / 0.25)))
    step = arc[-1] / count
    positions = step * np.arange(count)
    samples = np.column_stack([np.interp(positions, arc, axis) for axis in ring.T])
    limit = footprint.buffer(0.68)
    required = points(np.asarray(footprint.exterior.coords))
    for width in (1.5, 1.0, 0.65, 0.35):
        xy = gaussian_filter1d(samples, width / step, axis=0, mode="wrap")
        curve = Polygon(xy)
        if not curve.is_valid:
            continue
        offset = float(np.max(distance(required, curve))) + 0.015
        if offset > 0.68:
            continue
        wall = curve.buffer(offset).simplify(0.003)
        if not limit.covers(wall):
            wall = wall.intersection(limit)
        if wall.geom_type == "Polygon" and not wall.interiors and wall.covers(footprint):
            return wall
    return rounded


def build_solid(
    scan, *, base_height=4.0, model_height=None, shorten_front=True, steeper_front=False,
    footprint_padding=0.0, protected_surface=None,
):
    build = prepare_solid_base(scan, base_height=base_height, model_height=model_height,
                               shorten_front=shorten_front, steeper_front=steeper_front,
                               protected_surface=protected_surface)
    return build(footprint_padding)


def prepare_solid_base(
    scan, *, base_height, model_height, shorten_front=True, steeper_front=False, protected_surface=None,
    close_holes_near_teeth=False,
):
    """Prepare the scan and footprint once for both normal and widened bases."""
    scan = scan.copy()
    loops = scan_boundaries(scan)
    clipped_scan = clip_rear_fold(scan, loops)
    if clipped_scan is not scan:
        scan = clipped_scan
        loops = scan_boundaries(scan)
    rim = loops[0]
    review_openings = []
    protected_index = cKDTree(protected_surface) if len(loops) > 1 and protected_surface is not None and len(protected_surface) else None
    hole_faces = [
        fill_scan_hole(scan, hole, review_openings=review_openings, protected_index=protected_index,
                       near_teeth=close_holes_near_teeth)
        for hole in loops[1:]
    ]
    protected_indices = np.ones(len(scan.vertices), dtype=bool)
    protected_indices[rim] = False
    protected = np.asarray(scan.vertices)[protected_indices]
    rim_points = np.asarray(scan.vertices)[rim]
    rim_xy = rim_points[:, :2].copy()
    locked = None
    if protected_surface is not None and len(protected_surface) and not Polygon(rim_xy).is_valid:
        locked = cKDTree(protected_surface).query(rim_points)[0] <= 0.002
    try:
        rim_xy, inner = repair_cut_projection(rim_xy, locked)
    except GeometryDiagnosticError as error:
        nearest = cKDTree(rim_points[:, :2]).query(error.diagnostic_points)[1]
        raise type(error)(str(error), rim_points[nearest]) from error
    scan.vertices[rim, :2] = rim_xy
    silhouette = project_onto_base(scan, included_outline=inner)
    footprint = silhouette.buffer(0.24).buffer(-0.24).buffer(0.15).simplify(0.025)
    if footprint.geom_type != "Polygon" or not footprint.is_valid:
        raise ValueError("The scan projection did not yield one full-width footprint.")
    footprint = Polygon(footprint.exterior)
    if not footprint.contains_properly(inner) or not np.all(intersects_xy(footprint, scan.vertices[:, :2])):
        raise ValueError("The proposed base does not cover the scan silhouette.")

    z_rim = np.asarray(scan.vertices)[rim, 2]
    rim_index = cKDTree(rim_xy)

    def transition(outline):
        xy = np.asarray(outline.exterior.coords[:-1])
        setback, nearest = rim_index.query(xy)
        heights = z_rim[nearest] - np.maximum(1.30, 1.2 * setback)
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1))]
        count = max(12, int(np.ceil(arc[-1] / 0.25)))
        step = arc[-1] / count
        samples = step * np.arange(count)
        sampled = np.interp(samples, arc, np.r_[heights, heights[0]])
        smooth = gaussian_filter1d(sampled, 0.9 / step, mode="wrap")
        smoothed_heights = np.interp(arc[:-1], np.r_[samples, arc[-1]], np.r_[smooth, smooth[0]])
        heights += np.clip(smoothed_heights - heights, -0.75, 0.65)
        return xy, nearest, setback, heights

    outer_xy, nearest, setback, shoulder_z = transition(footprint)
    bottom_z = float(min(z_rim.min() - base_height, shoulder_z.min() - 0.8))
    if shorten_front:
        footprint = shorten_front_outline(footprint, inner)
    footprint = smooth_wall_outline(footprint)
    outer_xy, nearest, setback, shoulder_z = transition(footprint)
    bottom_z = min(bottom_z, shoulder_z.min() - 0.8)
    return partial(
        _build_solid_from_outline, scan, rim, rim_xy, z_rim, hole_faces, protected,
        review_openings, footprint, (outer_xy, nearest, setback, shoulder_z), bottom_z,
        model_height, steeper_front, transition,
    )


def _build_solid_from_outline(
    scan, rim, rim_xy, z_rim, hole_faces, protected, review_openings, footprint,
    wall_outline, bottom_z, model_height, steeper_front, transition, footprint_padding,
):
    outer_xy, nearest, setback, shoulder_z = wall_outline
    if footprint_padding:
        footprint = footprint.buffer(footprint_padding).simplify(0.025)
        outer_xy, nearest, setback, shoulder_z = transition(footprint)
        bottom_z = float(min(bottom_z, shoulder_z.min() - 1.1))
    if steeper_front:
        # Give the same lateral approach more vertical room at the front,
        # keeping the original seam on the scan and the existing base plane.
        front, rear = footprint.bounds[1::2]
        blend = np.clip(1 - (outer_xy[:, 1] - front) / (0.36 * (rear - front)), 0, 1)
        blend = blend**2 * (3 - 2 * blend)
        desired = np.maximum(bottom_z + 0.55, z_rim[nearest] - 2.6 * setback)
        desired = 0.15 * np.roll(desired, 1) + 0.7 * desired + 0.15 * np.roll(desired, -1)
        adjusted = shoulder_z + blend * np.minimum(desired - shoulder_z, 0)
        evaluated = (blend >= 0.75) & (setback >= 0.5)
        if np.any(evaluated):
            angles = [np.median(np.rad2deg(np.arctan2(setback[evaluated],
                       z_rim[nearest[evaluated]] - heights[evaluated]))) for heights in (shoulder_z, adjusted)]
            print(f"Front blend median tilt from vertical: {angles[0]:.1f} to {angles[1]:.1f} degrees.", flush=True)
        shoulder_z = adjusted
    height_adjusted = False
    if model_height is not None:
        requested_bottom = float(scan.bounds[1, 2] - model_height)
        highest_bottom = float(min(z_rim.min(), shoulder_z.min()) - 1.1)
        height_adjusted = requested_bottom > highest_bottom
        bottom_z = min(requested_bottom, highest_bottom)
    outline = _sample_wall_outline(np.c_[outer_xy, shoulder_z, z_rim[nearest]])
    outer_xy, shoulder_z, gingival_z = outline[:, :2], outline[:, 2], outline[:, 3]
    footprint = Polygon(outer_xy)
    shoulder = np.arange(len(scan.vertices), len(scan.vertices) + len(outer_xy))
    floor = shoulder + len(outer_xy)
    annulus = Polygon(outer_xy, [rim_xy])
    vertices = np.vstack((scan.vertices, np.c_[outer_xy, shoulder_z],
                          np.c_[outer_xy, np.full(len(outer_xy), bottom_z)]))
    vertices, wall_faces = _refine_wall_height(vertices, wall(shoulder, floor))
    transition_faces = cap(annulus, [shoulder, rim], [outer_xy, rim_xy])
    vertices, transition_faces = round_gingival_join(vertices, transition_faces, rim, shoulder)
    generated = np.vstack((
        *hole_faces, transition_faces,
        wall_faces, cap(footprint, [floor], [outer_xy]),
    ))
    vertices, faces = join_generated_faces(vertices, scan.faces, generated)
    result = trimesh.Trimesh(vertices, faces, process=False)
    orient_volume_faces(result)
    if not result.is_volume or result.body_count != 1:
        raise ValueError(f"The base did not close the retained scan ({len(_boundary_edges(result))} open edges, "
                         f"{result.body_count} bodies, winding consistent: {result.is_winding_consistent}).")
    verify_protected_surface(protected, result)
    if review_openings:
        result.metadata["scan_openings_for_review"] = review_openings
    if height_adjusted:
        result.metadata["model_height_adjusted"] = True
    result.metadata["engraving_wall"] = np.c_[outer_xy, shoulder_z]
    result.metadata["engraving_gingival_heights"] = gingival_z
    return result


def round_gingival_join(vertices, faces, rim, shoulder):
    """Blend the generated collar down from the scan, with both seams fixed."""
    from dental_model_builder.printable_edit import subdivide_smoothing_patch

    surface = trimesh.Trimesh(vertices, faces, process=False)
    refined, _ = subdivide_smoothing_patch(surface, np.ones(len(faces), dtype=bool))
    coords = np.asarray(refined.vertices).copy()
    start = len(vertices)
    interior = points(coords[start:, :2])
    inner_xy, outer_xy = vertices[rim, :2], vertices[shoulder, :2]
    inner = distance(interior, LineString(np.vstack((inner_xy, inner_xy[0]))))
    outer = distance(interior, LineString(np.vstack((outer_xy, outer_xy[0]))))
    width = inner + outer
    section = inner / np.maximum(width, 1e-8)
    # Give the collar an earlier descent at the gum edge. Moving in Z only
    # preserves the annular triangulation and the prescribed footprint.
    offset = np.minimum(0.60, 0.32 * width) * (6 * section * (1 - section)**2)
    original = coords[start:, 2].copy()
    coords[start:, 2] -= offset
    faces = np.asarray(refined.faces)
    edges = refined.edges_unique
    a, b = np.vstack((edges, edges[:, ::-1])).T
    keep = a >= start
    a, b = a[keep] - start, b[keep]
    weights = 1.0 / np.maximum(np.linalg.norm(coords[a + start, :2] - coords[b, :2], axis=1), 0.08)
    sums = np.bincount(a, weights, minlength=len(interior))
    # Relax the generated interior along the collar. Both boundary curves
    # stay pinned and the collar remains a graph over the original footprint.
    for _ in range(4):
        averages = np.bincount(a, weights * coords[b, 2], minlength=len(interior)) / np.maximum(sums, 1e-8)
        coords[start:, 2] = np.clip(0.7 * coords[start:, 2] + 0.3 * averages, original - 0.85, original)
    return coords, faces


def main():
    folder = Path("make_solid_trial")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--balanced-front", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-cut", type=Path)
    parser.add_argument("--steeper-front", action="store_true")
    parser.add_argument("--shorten-front", action="store_true")
    parser.add_argument("--compare-base", type=Path)
    args = parser.parse_args()
    stem = "UpperJaw_335_balanced_front" if args.balanced_front else "UpperJaw_335_anterior_plus_1"
    scan = trimesh.load_mesh(args.source or folder / f"{stem}_cut.stl")
    if args.balanced_front:
        render_front_comparison(folder, scan)
    if args.compare_cut:
        render_front_comparison(folder, scan, args.compare_cut,
                                args.source.with_name(f"{args.source.stem}_comparison.png"))
    result = build_solid(scan, shorten_front=args.shorten_front, steeper_front=args.steeper_front)
    name = "UpperJaw_335_balanced_front_full_base" if args.balanced_front else "UpperJaw_335_trimmed_plus_1_full_base"
    out = args.output or folder / f"{name}.stl"
    export_validated_volume(result, out)
    checked = trimesh.load_mesh(out)
    print("Verified one closed STL with a full-width base.", flush=True)

    plot = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1400, 630))
    focus = checked.bounds.mean(axis=0)
    for col, (label, direction) in enumerate((
        ("Front | full-width transition", [-83, -50, 13]),
        ("Opposite side | full-width transition", [83, -50, 13]),
    )):
        plot.subplot(0, col)
        plot.set_background("#e8edf1")
        plot.add_mesh(surface(checked), color="#b8b7ae", smooth_shading=True)
        plot.add_text(label, color="#243448", font_size=13)
        plot.camera_position = (focus + direction, focus, [0, 0, 1])
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = 36
        plot.reset_camera_clipping_range()
    plot.screenshot(out.with_suffix(".png"))
    plot.close()
    if args.compare_base:
        render_base_comparison(trimesh.load_mesh(args.compare_base), checked,
                               out.with_name(f"{out.stem}_comparison.png"),
                               "Shorter front outline" if args.shorten_front else "Steeper front transition")


def render_base_comparison(before, after, output, after_title):
    focus = after.bounds.mean(axis=0)
    focus[1] = after.bounds[0, 1] + 11
    focus[2] = after.bounds[0, 2] + 8
    plot = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1200, 580))
    for col, (mesh, title) in enumerate(((before, "Original transition"), (after, after_title))):
        plot.subplot(0, col)
        plot.set_background("#e8edf1")
        plot.add_mesh(surface(mesh), color="#b8b7ae", smooth_shading=True)
        plot.add_text(title, color="#243448", font_size=13)
        plot.camera_position = (focus + [-93, -30, 8], focus, [0, 0, 1])
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = 20
        plot.reset_camera_clipping_range()
    plot.screenshot(output)
    plot.close()


def render_front_comparison(folder, after, reference=None, output=None):
    before = trimesh.load_mesh(reference or folder / "UpperJaw_335_anterior_plus_1_cut.stl")
    focus = np.array([after.bounds.mean(axis=0)[0], after.bounds[0, 1] + 4, -5])
    plot = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1440, 560))
    for col, model, title in (
        (0, before, "Before | frontal scan"),
        (1, after, "After | balanced gingival trim"),
    ):
        plot.subplot(0, col)
        plot.set_background("#e8edf1")
        plot.add_mesh(surface(model), color="#b8b7ae", smooth_shading=True)
        plot.add_text(title, color="#243448", font_size=13)
        plot.camera_position = (focus + [0, -92, 5], focus, [0, 0, 1])
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = 21
        plot.reset_camera_clipping_range()
    plot.screenshot(output or folder / "UpperJaw_335_balanced_front_comparison.png")
    plot.close()


if __name__ == "__main__":
    main()
