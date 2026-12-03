"""Remove the identified distal scan tail on new.stl's adaptive preview."""

from pathlib import Path

import numpy as np
import pyvista as pv
import trimesh
from shapely.geometry import Polygon

from dental_model_builder.pipeline import _boundary_edges, _boundary_loops
from experiments.designed_base_preview import cap, surface


def main():
    folder = Path("make_solid_trial")
    source = trimesh.load_mesh(folder / "new_adaptive_join_base_preview.stl")
    # In the top-view diagnostic, this plane is behind the last rounded crown.
    distal_y = 31.5
    cut = source.slice_plane([0, distal_y, 0], [0, -1, 0], cap=False)
    cut.merge_vertices(digits_vertex=7)
    cut.remove_unreferenced_vertices()
    loops = _boundary_loops(cut)
    if not loops or sum(map(len, loops)) != len(_boundary_edges(cut)):
        raise ValueError("The distal cut has incomplete boundaries.")
    rings = [np.asarray(cut.vertices[loop][:, [0, 2]]) for loop in loops]
    contours = [Polygon(ring) for ring in rings]
    if any(not contour.is_valid or contour.area <= 0 for contour in contours):
        raise ValueError("The distal contour is invalid.")
    for i, first in enumerate(contours):
        if any(first.intersects(second) for second in contours[i + 1:]):
            raise ValueError("The distal cut has overlapping contours.")
    faces = np.vstack([cut.faces] + [
        cap(contour, [loop], [ring])
        for contour, loop, ring in zip(contours, loops, rings, strict=True)
    ])
    cut = trimesh.Trimesh(cut.vertices, faces, process=False)
    cut.fix_normals()
    if not cut.is_volume or cut.body_count != 1 or len(_boundary_edges(cut)):
        raise ValueError("The shortened model must be one closed volume.")
    # Check that the whole mesh before the distal plane stayed in place.
    from scipy.spatial import cKDTree
    original = source.vertices[source.vertices[:, 1] < distal_y - 1e-4]
    distances, _ = cKDTree(cut.vertices).query(original)
    if np.max(distances) > 1e-6:
        raise ValueError("The distal cut changed vertices on the retained side.")
    output = folder / "new_adaptive_rear_cleanup_preview.stl"
    cut.export(output)
    reloaded = trimesh.load_mesh(output)
    if not reloaded.is_volume or reloaded.body_count != 1:
        raise ValueError("Reloaded STL did not pass validation.")
    print(f"Tail setback: {source.bounds[1, 1] - distal_y:.2f} mm. Retained vertices: {len(original)}.", flush=True)

    previous = trimesh.load_mesh(folder / "new_straight_join_base_preview.stl")
    focus = np.array([-18.0, 23.0, -9.0])
    plot = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1280, 620))
    for col, mesh, title in (
        (0, previous, "Before | straight cut"),
        (1, cut, "After | lower rear seam and shorter tip"),
    ):
        plot.subplot(0, col)
        plot.set_background("#e4ebef")
        plot.add_mesh(surface(mesh), color="#d1b791", smooth_shading=True)
        plot.add_text(title, color="#24313b", font_size=13)
        plot.camera_position = (focus + [-40, 25, 18], focus, [0, 0, 1])
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = 16.5
        plot.reset_camera_clipping_range()
    plot.screenshot(folder / "new_adaptive_rear_cleanup_views.png")
    plot.close()


if __name__ == "__main__":
    main()
