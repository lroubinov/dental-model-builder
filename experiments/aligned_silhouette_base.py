"""Replace the lower base of the approved aligned jaw with its XY silhouette."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree
from shapely import intersects_xy
from shapely.geometry import Polygon
import trimesh

from dental_model_builder.pipeline import _boundary_loops
from experiments.designed_base_preview import project_onto_base, surface
from experiments.level_upper_jaw_example import partial_rotation


def mesh_from_volume(solid):
    raw = solid.to_mesh64()
    return trimesh.Trimesh(raw.vert_properties, raw.tri_verts, process=False)


def verify_protected_surface(original, result):
    nearest, _ = cKDTree(result.vertices).query(original)
    unverified = original[nearest > 0.002]
    if len(unverified):
        _, closest = surface(result).find_closest_cell(unverified, return_closest_point=True)
        movement = np.max(np.linalg.norm(unverified - closest, axis=1))
        if movement > 0.002:
            raise ValueError(f"The model changed the protected scan surface by {movement:.3f} mm.")


def main():
    from experiments.widened_base_example import as_manifold, base_volume

    folder = Path("make_solid_trial")
    source = trimesh.load_mesh(folder / "UpperJaw_335_partial_alignment_protected.stl")
    stage = trimesh.load_mesh(folder / "UpperJaw_335_staging.ply")
    rotation, angle, _ = partial_rotation(stage)
    normal = rotation[:3, 2]
    datum = float(stage.bounds[0, 2] + 4)
    bottom = float(source.bounds[0, 2])
    protected = np.asarray(source.vertices)[source.vertices @ normal >= datum - 0.01]
    old_base_limit = datum - 0.28
    top_scan = as_manifold(source).trim_by_plane(normal, old_base_limit)
    retained = mesh_from_volume(top_scan)
    print(f"Removed the old generated base below the protected scan; alignment remains {angle:.2f} degrees.", flush=True)

    silhouette = project_onto_base(retained)
    footprint = silhouette.buffer(0.24).buffer(-0.24).buffer(0.14).simplify(0.02)
    if footprint.geom_type != "Polygon" or not footprint.is_valid:
        raise ValueError("The retained scan does not yield a single base outline.")
    footprint = Polygon(footprint.exterior)
    if not np.all(intersects_xy(footprint, protected[:, :2])):
        raise ValueError("The rebuilt base would still be narrower than the scan.")
    print("Projected base outline covers every protected scan vertex.", flush=True)

    def negative_join_height(xy):
        return (xy @ normal[:2] - old_base_limit) / normal[2]

    base = base_volume(footprint, bottom, 0, negative_join_height)
    result = top_scan + as_manifold(base)
    for tolerance in (0.001, 0.002, 0.003):
        candidate = mesh_from_volume(result.simplify(tolerance))
        payload = candidate.export(file_type="stl")
        exported = trimesh.load_mesh(BytesIO(payload), file_type="stl")
        if exported.is_volume and exported.body_count == 1:
            break
    else:
        raise ValueError("The base and scan did not export as one closed solid.")
    verify_protected_surface(protected, exported)

    # Verify actual exported bottom coverage just above its flat face.
    section = exported.slice_plane([0, 0, bottom + 0.12], [0, 0, 1], cap=False)
    section.merge_vertices(digits_vertex=7)
    loops = _boundary_loops(section)
    if not loops:
        raise ValueError("No contour was found at the bottom of the exported base.")
    floor = max(
        (Polygon(section.vertices[ring, :2]) for ring in loops), key=lambda ring: ring.area
    )
    if not floor.is_valid or not np.all(intersects_xy(floor, protected[:, :2])):
        raise ValueError("The exported base does not cover the protected scan.")
    front_scan = protected[:, 1].min()
    front_base = floor.bounds[1]
    print(f"Verified protected scan surface and bottom coverage. Front base margin: {front_scan-front_base:.2f} mm.", flush=True)
    output = folder / "UpperJaw_335_aligned_full_width_base.stl"
    output.write_bytes(payload)

    plot = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1280, 610))
    center = exported.bounds.mean(axis=0)
    for col, model, title in (
        (0, source, "Before | recessed base"),
        (1, exported, "After | base follows scan silhouette"),
    ):
        plot.subplot(0, col)
        plot.set_background("#e8edf1")
        plot.add_mesh(surface(model), color="#b8b7ae", smooth_shading=True)
        plot.add_text(title, color="#243448", font_size=13)
        plot.camera_position = (center + np.array([85, -20, 8]), center, [0, 0, 1])
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = 35
        plot.reset_camera_clipping_range()
    plot.screenshot(output.with_suffix(".png"))
    plot.close()


if __name__ == "__main__":
    main()
