"""Hollow preview from the approved adaptive base, preserving the scan surface."""

import argparse
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.ndimage import distance_transform_edt, gaussian_filter, label
from shapely.geometry import Polygon
import trimesh

from dental_model_builder.pipeline import _boundary_edges, _boundary_loops, _refine_wall_height
from experiments.designed_base_preview import cap, cut_at, export_validated_volume, orient_volume_faces, surface, wall


class HollowOpeningError(ValueError):
    """The chosen wall thickness prevented a continuous opening."""

    def __init__(self, message, *, can_widen_base=False):
        super().__init__(message)
        self.can_widen_base = can_widen_base


def cavity_open_parts(cut):
    parts = []
    for part in cut.split(only_watertight=False, repair=False):
        boundary = _boundary_edges(part)
        if len(boundary):
            parts.append((part, boundary))
    return parts


def remove_small_open_pockets(parts, bottom, pitch):
    if len(parts) <= 1:
        return parts
    openings = []
    for part, boundary in parts:
        if np.max(np.abs(part.vertices[boundary, 2] - bottom)) > 1e-5:
            return parts
        loops = _boundary_loops(part, edges=boundary)
        if len(loops) != 1 or len(loops[0]) != len(boundary):
            return parts
        opening = Polygon(part.vertices[loops[0], :2])
        if not opening.is_valid:
            return parts
        openings.append((opening.area, part.bounds[1, 2] - bottom))
    main = max(range(len(parts)), key=lambda index: openings[index][0])
    extras = [opening for index, opening in enumerate(openings) if index != main]
    if sum(area for area, _ in extras) > min(1.0, 0.01 * openings[main][0]):
        return parts
    if any(depth > 4 * pitch for _, depth in extras):
        return parts
    # Suppressing disconnected pixel-scale pockets adds back material.
    print(f"Closed {len(extras)} shallow isolated pockets at the Hollow base.", flush=True)
    return [parts[main]]


def complete_cavity_opening(parts, bottom):
    if len(parts) != 1:
        return None, len(parts)
    inner, boundary = parts[0]
    loops = _boundary_loops(inner, edges=boundary)
    if (
        len(loops) != 1
        or len(loops[0]) != len(boundary)
        or np.max(np.abs(inner.vertices[boundary, 2] - bottom)) > 1e-5
    ):
        return None, len(loops)
    return loops[0], 1


def hollow_base_contours(mesh):
    """Return the outer and inner contours of the lowest annular faces."""
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    on_base = np.abs(vertices[:, 2] - mesh.bounds[0, 2]) <= 1e-5
    ring_faces = faces[on_base[faces].all(axis=1)]
    band = trimesh.Trimesh(vertices=vertices, faces=ring_faces, process=False)
    edges = _boundary_edges(band)
    loops = _boundary_loops(band, edges=edges)
    if len(loops) == 2 and sum(map(len, loops)) == len(edges):
        outer, inner = sorted((Polygon(vertices[loop, :2]) for loop in loops),
                              key=lambda polygon: polygon.area, reverse=True)
        if outer.is_valid and inner.is_valid and outer.contains_properly(inner):
            return outer, inner
    raise HollowOpeningError("The printable STL does not have one continuous opening at the bottom.")


def verify_exported_opening(mesh):
    """Verify that the STL's lowest faces still form one open annulus."""
    hollow_base_contours(mesh)


def build_hollow(source, *, seam_height=1.02, thickness=3.0):
    bottom = float(source.bounds[0, 2])
    seam = bottom + seam_height
    upper, ring, _ = cut_at(source, seam)
    xy = np.asarray(upper.vertices[ring, :2])
    # A small tangential filter rounds the generated bottom edge only.
    rounded = 0.15 * np.roll(xy, 1, axis=0) + 0.7 * xy + 0.15 * np.roll(xy, -1, axis=0)
    displacement = rounded - xy
    rounded = xy + displacement * np.minimum(
        1, 0.12 / np.maximum(np.linalg.norm(displacement, axis=1), 1e-12)
    )[:, None]
    footprint = Polygon(rounded)
    if not footprint.is_valid:
        raise ValueError("The smoothed base outline is invalid.")
    new_ring = np.arange(len(upper.vertices), len(upper.vertices) + len(ring))
    vertices = np.vstack((upper.vertices, np.column_stack((rounded, np.full(len(ring), bottom)))))
    vertices, lower_wall = _refine_wall_height(vertices, wall(ring, new_ring))
    outer_faces = np.vstack((upper.faces, lower_wall))
    solid = trimesh.Trimesh(vertices, np.vstack((outer_faces, cap(footprint, [new_ring], [rounded]))), process=False)
    orient_volume_faces(solid)
    if not solid.is_volume:
        raise ValueError("The smoothed outer base is not closed.")
    print("Smoothed lower base strip and verified closed outer shell.", flush=True)

    pitch = 0.25
    mask = surface(solid).voxelize_binary_mask(spacing=(pitch,) * 3, foreground_value=1, background_value=0)
    spacing = np.asarray(mask.spacing)
    occ = np.asarray(mask.point_data.active_scalars).reshape(mask.dimensions, order="F").astype(bool)
    rows = int(np.ceil(5 / spacing[2]))
    occ = np.pad(occ, ((2, 2), (2, 2), (rows, 2)))
    origin = np.asarray(mask.origin) - spacing * [2, 2, rows]
    z = origin[2] + np.arange(occ.shape[2]) * spacing[2]
    first = int(np.searchsorted(z, bottom + 0.05))
    # Extend the vertical base below the build plane so a three-mm offset
    # does not mistakenly measure from the temporary bottom lid.
    occ[:, :, 2:first] = occ[:, :, first:first + 1]
    clearance = distance_transform_edt(occ, sampling=spacing)
    # Account for sub-voxel error between the sampled and exact outer edge.
    field = gaussian_filter(clearance.astype(np.float32), sigma=0.8) - (thickness + 0.31)
    section = int(np.argmin(np.abs(z - bottom)))
    components, _ = label(field[:, :, section] > 0)
    print("Cavity cells at base:", np.count_nonzero(components), "opening regions:", int(components.max()), flush=True)
    grid = pv.ImageData(dimensions=field.shape, spacing=tuple(spacing), origin=tuple(origin))
    grid.point_data["clearance"] = field.ravel(order="F")
    poly = grid.contour([0.0], scalars="clearance", method="flying_edges").triangulate()
    inner_solid = trimesh.Trimesh(poly.points, poly.faces.reshape(-1, 4)[:, 1:], process=False)
    cut = inner_solid.slice_plane([0, 0, bottom], [0, 0, 1], cap=False)
    cut.merge_vertices(digits_vertex=7)
    cut.remove_unreferenced_vertices()
    open_parts = remove_small_open_pockets(cavity_open_parts(cut), bottom, pitch)
    inner_ring, opening_count = complete_cavity_opening(open_parts, bottom)
    if inner_ring is None:
        # Clip the same field with a second implementation if triangle seams
        # on the cutting plane interrupted the first extraction.
        clipped = poly.clip(normal=(0, 0, 1), origin=(0, 0, bottom), invert=False)
        clipped = clipped.clean(tolerance=1e-7, absolute=True).triangulate()
        if clipped.n_cells:
            alternate = trimesh.Trimesh(clipped.points, clipped.faces.reshape(-1, 4)[:, 1:], process=False)
            retry_parts = remove_small_open_pockets(cavity_open_parts(alternate), bottom, pitch)
            retry_ring, retry_count = complete_cavity_opening(retry_parts, bottom)
            if retry_ring is not None:
                open_parts, inner_ring = retry_parts, retry_ring
            else:
                opening_count = max(opening_count, retry_count)
    if inner_ring is None:
        exact_inset = footprint.buffer(-thickness)
        can_widen = opening_count > 1 and exact_inset.geom_type == "Polygon" and not exact_inset.is_empty
        reason = f"split into {opening_count} openings" if opening_count > 1 else "has no complete opening"
        raise HollowOpeningError(
            f"The {thickness:g} mm Hollow cavity {reason} at the base.",
            can_widen_base=can_widen,
        )
    inner, _ = open_parts[0]
    inner_xy = np.asarray(inner.vertices[inner_ring, :2])
    opening = Polygon(inner_xy)
    band = Polygon(rounded, [inner_xy])
    if not opening.is_valid or not footprint.contains_properly(opening) or not band.is_valid:
        raise ValueError("The cavity is not safely nested in the base.")
    setback = footprint.boundary.distance(opening.boundary)
    print(f"Minimum bottom rim: {setback:.2f} mm.", flush=True)
    if setback < thickness:
        raise ValueError("The bottom rim is too thin.")
    offset = len(vertices)
    all_faces = np.vstack((outer_faces, inner.faces + offset,
                           cap(band, [new_ring, inner_ring + offset], [rounded, inner_xy])))
    final = trimesh.Trimesh(np.vstack((vertices, inner.vertices)), all_faces, process=False)
    orient_volume_faces(final)
    if not final.is_volume or final.body_count != 1 or len(_boundary_edges(final)):
        raise ValueError("Hollow model failed closure validation.")
    print(f"One closed shell; cavity depth above base: {inner.bounds[1,2] - bottom:.2f} mm.", flush=True)
    return final


def main(source_path=None, prefix="new_approved_base_hollow", *, seam_height=1.02, thickness=3.0):
    folder = Path("make_solid_trial")
    source = trimesh.load_mesh(source_path or folder / "new_adaptive_rear_cleanup_preview.stl")
    final = build_hollow(source, seam_height=seam_height, thickness=thickness)
    output = folder / f"{prefix}.stl"
    export_validated_volume(final, output)

    plot = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1280, 640))
    focus = final.bounds.mean(axis=0)
    for col, name, direction, up in (
        (0, "Side view | rounded base edge", (-1.6, 1.15, 0.50), (0, 0, 1)),
        (1, "Underside | open Hollow cavity", (0.1, -0.15, -2), (0, 1, 0)),
    ):
        plot.subplot(0, col)
        plot.set_background("#e4ebef")
        plot.add_mesh(surface(final), color="#d1b791", smooth_shading=True)
        plot.add_text(name, color="#24313b", font_size=13)
        plot.camera_position = (focus + 65 * np.array(direction), focus, up)
        plot.reset_camera()
    plot.screenshot(folder / f"{prefix}_views.png")
    plot.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--prefix", default="new_approved_base_hollow")
    parser.add_argument("--seam-height", type=float, default=1.02)
    parser.add_argument("--thickness", type=float, default=3.0)
    args = parser.parse_args()
    main(args.source, args.prefix, seam_height=args.seam_height, thickness=args.thickness)
