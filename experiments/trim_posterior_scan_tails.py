"""Remove marked posterior flaps in a calibrated top view of a trimmed scan."""

import argparse
from pathlib import Path

import numpy as np
import pyvista as pv
import trimesh

from experiments.aligned_silhouette_base import verify_protected_surface
from experiments.designed_base_preview import surface


# Each trim segment is drawn outside the visible last molar. The third entry
# is a point on the keep side; the last entry bounds where the segment acts.
TRIMS = {
    "Test_sacn_filtered_guides_review": (
        ((40, 144), (165, 126), (103, 183), ((1, 0, 290),)),
        ((49, 143), (45, 217), (103, 183), ((0, 1, 215),)),
        ((555, 204), (699, 197), (618, 258), ((-1, 0, -410),)),
        ((555, 206), (532, 310), (607, 250), ((0, 1, 290), (-1, 0, -410))),
        ((684, 198), (690, 281), (618, 258), ((0, 1, 290),)),
    ),
    "LowerJaw_215_guided_review": (
        ((70, 198), (172, 192), (119, 260), ((1, 0, 290),)),
        ((62, 242), (103, 380), (142, 300), ((0, 1, 430),)),
        ((550, 157), (695, 159), (616, 207), ((-1, 0, -410),)),
        ((665, 157), (683, 223), (616, 207), ((0, 1, 275),)),
    ),
}


def trim_tails(source, trims):
    # The projection matches the square, 74-mm-wide top view used to mark
    # the discard zones. The cut itself works on the original triangles.
    vertices = np.asarray(source.vertices)
    xy = (vertices[:, :2] - source.bounds.mean(axis=0)[:2]) * [700 / 74, -700 / 74] + 350
    clearance = np.full(len(vertices), np.inf)
    for start, end, retained, bounds in trims:
        tangent = np.subtract(end, start)
        normal = np.array([-tangent[1], tangent[0]], dtype=float)
        normal *= np.sign((retained - np.asarray(start)) @ normal) / np.linalg.norm(normal)
        # Remove slightly more of the lower fold while preserving the crownward
        # edge. This also separates vertically stacked traces in the base view.
        half_plane = (xy - start) @ normal + 0.8 * (vertices[:, 2] + 4)
        # Other parts of the arch are outside this trim's scope.
        for dx, dy, limit in bounds:
            half_plane = np.maximum(half_plane, xy @ [dx, dy] - limit)
        clearance = np.minimum(clearance, half_plane)

    poly = surface(source)
    poly.point_data["retained"] = clearance
    cut = poly.clip_scalar(scalars="retained", invert=False, value=0).triangulate()
    mesh = trimesh.Trimesh(cut.points, cut.faces.reshape(-1, 4)[:, 1:], process=True, validate=True)
    parts = mesh.split(only_watertight=False, repair=False)
    result = max(parts, key=lambda part: part.area)
    removed = source.area - result.area
    if removed <= 0 or removed > source.area * 0.25:
        raise ValueError(f"Unexpected area removed by posterior trim ({removed:.2f} mm²).")
    verify_protected_surface(vertices[clearance > 4], result)
    print(f"Posterior trim removed {removed:.2f} mm², including {len(parts)-1} disconnected fragments.", flush=True)
    return result


def show_comparison(source, cleaned, output):
    focus = source.bounds.mean(axis=0)
    plot = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1200, 600))
    for col, (mesh, title) in enumerate(((source, "Before | posterior trim"), (cleaned, "After | posterior trim"))):
        plot.subplot(0, col)
        plot.set_background("#e8edf1")
        plot.add_mesh(surface(mesh), color="#cac7be", smooth_shading=True)
        plot.add_text(title, color="#243448", font_size=13)
        plot.camera_position = (focus + [0, 0, 100], focus, [0, 1, 0])
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = 42
        plot.reset_camera_clipping_range()
    plot.screenshot(output)
    plot.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", choices=TRIMS)
    args = parser.parse_args()
    folder = Path("make_solid_trial")
    source = trimesh.load_mesh(folder / f"{args.trial}_cut.stl")
    cleaned = trim_tails(source, TRIMS[args.trial])
    output = folder / f"{args.trial}_posterior_cleaned.stl"
    cleaned.export(output)
    show_comparison(source, cleaned, output.with_suffix(".png"))


if __name__ == "__main__":
    main()
