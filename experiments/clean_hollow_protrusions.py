"""Remove thin peripheral protrusions from a closed Hollow trial mesh."""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import pyvista as pv
from shapely import buffer, get_parts, intersects_xy, points, segmentize, union_all
from shapely.geometry import Polygon
import trimesh

from dental_model_builder.pipeline import _boundary_edges, _boundary_loops
from experiments.designed_base_preview import cap, surface, wall


def bottom_section(mesh, offset=0.10):
    level = float(mesh.bounds[0, 2] + offset)
    section = mesh.slice_plane([0, 0, level], [0, 0, 1], cap=False)
    section.merge_vertices(digits_vertex=7)
    section.update_faces(section.nondegenerate_faces())
    section.update_faces(section.unique_faces())
    loops = _boundary_loops(section)
    contours = sorted(
        (Polygon(section.vertices[ring, :2]) for ring in loops),
        key=lambda polygon: polygon.area, reverse=True,
    )
    if (
        len(contours) < 2 or sum(map(len, loops)) != len(_boundary_edges(section))
        or any(p.area > 0.01 for p in contours[2:])
        or not all(p.is_valid for p in contours[:2])
        or not contours[0].contains_properly(contours[1])
    ):
        raise ValueError(f"Invalid floor section at {offset:.2f} mm ({len(contours)} loops).")
    return contours[:2]


def prism(polygon, low, high):
    if polygon.interiors:
        raise ValueError("A cleanup zone has an unexpected interior ring.")
    polygon = segmentize(polygon, 1.0)
    xy = np.asarray(polygon.exterior.coords[:-1])
    lower = np.arange(len(xy))
    upper = lower + len(xy)
    vertices = np.vstack((np.c_[xy, np.full(len(xy), low)], np.c_[xy, np.full(len(xy), high)]))
    base = cap(polygon, [lower], [xy])
    mesh = trimesh.Trimesh(vertices, np.vstack((base, base + len(xy), wall(lower, upper))), process=False)
    mesh.fix_normals()
    if not mesh.is_volume:
        raise ValueError("A cleanup zone could not be closed.")
    return mesh


def subtract_cleanup(source, cutters):
    from manifold3d import Manifold, Mesh64, OpType

    def solid(mesh):
        return Manifold(Mesh64(
            vert_properties=np.ascontiguousarray(mesh.vertices, dtype=np.float64),
            tri_verts=np.ascontiguousarray(mesh.faces, dtype=np.uint64),
        ))

    cut = Manifold.batch_boolean([solid(source), *map(solid, cutters)], OpType.Subtract)
    # Simplify at a tolerance above STL coordinate quantization to prevent
    # microscopic Boolean faces collapsing into open edges during export.
    for tolerance in (0.001, 0.003, 0.006):
        raw = cut.simplify(tolerance).to_mesh64()
        result = trimesh.Trimesh(raw.vert_properties, raw.tri_verts, process=False)
        stl = result.export(file_type="stl")
        reloaded = trimesh.load_mesh(BytesIO(stl), file_type="stl")
        if reloaded.is_volume and reloaded.body_count == 1:
            print(f"Verified STL round-trip at {tolerance:.3f} mm simplification.", flush=True)
            return reloaded, stl
    raise ValueError("The cleaned model could not be serialized as one closed STL.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source = trimesh.load_mesh(args.source)
    if not source.is_volume or source.body_count != 1:
        raise ValueError("The input must be one closed Hollow model.")
    outer, opening = bottom_section(source)
    # The proposed cuts stay outside the cavity and its three-mm protection band.
    # Morphological opening isolates narrow peripheral lobes in the XY section.
    stable = outer.buffer(-2.5).buffer(2.5)
    protected = opening.buffer(3.04, quad_segs=32)
    exposed = outer.difference(stable)
    vertices = np.asarray(source.vertices)
    top = np.quantile(vertices[:, 2], 0.995)
    zones = []
    for candidate in sorted(get_parts(exposed), key=lambda polygon: polygon.area, reverse=True):
        if candidate.area < 3.0 or candidate.area > 65 or opening.distance(candidate) < 3.0:
            continue
        # Pad away from the retained outline to catch the full upright flap.
        padded = candidate.buffer(0.75).difference(outer).union(candidate.buffer(0.035))
        padded = padded.difference(protected).simplify(0.012)
        if padded.geom_type != "Polygon" or not padded.is_valid:
            continue
        affected = intersects_xy(padded, vertices[:, :2])
        if not affected.any():
            continue
        highest = vertices[affected, 2].max()
        print(f"Candidate area {candidate.area:.2f} mm2, top {highest:.2f} mm, crown guard {top-3.5:.2f} mm.",
              flush=True)
        if highest >= top - 3.5:
            # Keep a setback from the high surfaces instead of discarding the
            # low tip of a candidate as well.
            high = vertices[vertices[:, 2] >= top - 3.5, :2]
            near = intersects_xy(padded.buffer(1.0), high)
            sample = np.unique(np.round(high[near] / 0.15).astype(int), axis=0) * 0.15
            crown = union_all(buffer(points(sample), 1.0))
            padded = padded.difference(crown)
        for part in get_parts(padded):
            if part.geom_type != "Polygon" or part.is_empty or part.area < 1.5:
                continue
            if part.interiors or np.any(intersects_xy(part, vertices[vertices[:, 2] >= top - 3.5, :2])):
                continue
            zones.append(part)
    if not zones:
        raise ValueError("No cleanup zones passed the cavity and tooth guards.")
    print(f"Accepted {len(zones)} cleanup zones.", flush=True)
    if args.preview_only:
        return
    cutters = [prism(zone, source.bounds[0, 2] - 1, source.bounds[1, 2] + 1) for zone in zones]
    result, stl = subtract_cleanup(source, cutters)
    sections = []
    for offset in (0.10, 0.20, 0.30):
        try:
            outer_after, opening_after = bottom_section(result, offset)
            _, opening_before = bottom_section(source, offset)
        except ValueError as error:
            print(error, flush=True)
            continue
        rim = outer_after.boundary.distance(opening_after.boundary)
        if rim < 3.0 or opening_after.symmetric_difference(opening_before).area > 0.025:
            raise ValueError(f"Cleanup changed the protected opening or thinned the rim ({rim:.3f} mm).")
        sections.append(rim)
    if len(sections) < 2:
        raise ValueError("Could not verify the opening on two sections close to the base.")
    output = args.output or args.source.with_name("Test_sacn_hollow_auto_cleanup.stl")
    output.write_bytes(stl)
    print(f"Verified closed STL; bottom rim: {min(sections):.3f} mm.", flush=True)

    centers = np.asarray(source.triangles_center)
    before = surface(source)
    colors = np.tile([176, 176, 168], (len(source.faces), 1)).astype(np.uint8)
    selected = np.logical_or.reduce([intersects_xy(zone, centers[:, :2]) for zone in zones])
    colors[selected] = [225, 57, 45]
    before.cell_data["cleanup"] = colors
    plot = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1300, 650))
    center = source.bounds.mean(axis=0)
    for col, title in enumerate(("Before | automatic removal in red", "After | cleaned Hollow")):
        plot.subplot(0, col)
        plot.set_background("#e8edf1")
        if col == 0:
            plot.add_mesh(before, scalars="cleanup", rgb=True, smooth_shading=True)
        else:
            plot.add_mesh(surface(result), color="#b0b0a8", smooth_shading=True)
        plot.add_text(title, color="#273448", font_size=12)
        plot.camera_position = (center + [18, 12, 100], center, [0, 1, 0])
        plot.reset_camera()
    plot.link_views()
    plot.screenshot(output.with_suffix(".png"))
    plot.close()


if __name__ == "__main__":
    main()
