"""Partially align an upper-jaw trial while protecting the scan surface."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.ndimage import maximum_filter
from scipy.optimize import least_squares
from shapely import get_parts, make_valid
from shapely.geometry import Polygon
import trimesh

from dental_model_builder.pipeline import _boundary_loops, _rotation_between
from experiments.designed_base_preview import surface


def crown_samples(mesh):
    """Take spaced maxima from the upper surface, avoiding vertex-density bias."""
    points = np.asarray(mesh.vertices)
    pitch = 0.45
    origin = points[:, :2].min(axis=0)
    ij = np.floor((points[:, :2] - origin) / pitch).astype(int)
    heights = np.full(tuple(ij.max(axis=0) + 1), -np.inf)
    np.maximum.at(heights, tuple(ij.T), points[:, 2])
    offsets = np.arange(-7, 8)
    neighborhood = offsets[:, None] ** 2 + offsets[None, :] ** 2 <= 7**2
    peaks = np.argwhere(
        (heights == maximum_filter(heights, footprint=neighborhood, mode="constant", cval=-np.inf))
        & (heights > mesh.bounds[0, 2] + 8.0)
    )
    if len(peaks) < 8:
        raise ValueError("Too few distributed crown peaks to estimate a plane.")
    return np.c_[origin + (peaks + 0.5) * pitch, heights[tuple(peaks.T)]]


def partial_rotation(stage):
    peaks = crown_samples(stage)
    design = np.c_[peaks[:, :2], np.ones(len(peaks))]
    fit = least_squares(
        lambda params: design @ params - peaks[:, 2],
        np.linalg.lstsq(design, peaks[:, 2], rcond=None)[0],
        loss="soft_l1",
        f_scale=1.5,
    ).x
    errors = abs(design @ fit - peaks[:, 2])
    core = errors <= 2.5
    if np.count_nonzero(core) < 8 or np.min(np.ptp(peaks[core, :2], axis=0)) < 20:
        raise ValueError("The plane lacks sufficiently spread crown support.")
    # Take the midpoint between the existing orientation and the best-fit
    # reference plane, leaving the natural arch slope partially intact.
    normal = np.array([-0.5 * fit[0], -0.5 * fit[1], 1.0])
    rotation = _rotation_between(normal, np.array([0.0, 0.0, 1.0]))
    angle = np.degrees(np.arccos(np.clip(normal[2] / np.linalg.norm(normal), -1, 1)))
    return rotation, angle, int(np.count_nonzero(core))


def main():
    from experiments.widened_base_example import as_manifold, base_volume

    folder = Path("make_solid_trial")
    stage = trimesh.load_mesh(folder / "UpperJaw_335_staging.ply")
    source = trimesh.load_mesh(folder / "UpperJaw_335_wider_base_example.stl")
    rotation, angle, sample_count = partial_rotation(stage)
    leveled = source.copy()
    leveled.apply_transform(rotation)
    original = np.asarray(source.vertices)
    scan_datum = float(stage.bounds[0, 2] + 4.0)
    protected = original[:, 2] >= scan_datum - 0.01
    protected_z = np.asarray(leveled.vertices)[protected, 2]
    margin = 0.40
    z = float(protected_z.min() - margin)
    print(f"Rotation {angle:.2f} degrees; {sample_count} plane samples.", flush=True)
    print(f"Cut at {z:.3f}; {margin:.2f} mm below all {protected.sum()} protected vertices.", flush=True)

    # An oblique old floor has high and low sides after rotation. Extend just
    # the floor so the flat cut does not have to move upward into the scan.
    old_floor = float(source.bounds[0, 2] + 0.25)
    floor_section = leveled.slice_plane(
        trimesh.transform_points([[0, 0, old_floor]], rotation)[0],
        rotation[:3, 2],
        cap=False,
    )
    floor_section.merge_vertices(digits_vertex=7)
    boundaries = _boundary_loops(floor_section)
    outlines = [
        shape
        for loop in boundaries
        for shape in get_parts(make_valid(Polygon(floor_section.vertices[loop, :2])))
        if shape.geom_type == "Polygon"
    ]
    if not outlines:
        raise ValueError("The old floor has no usable outline for extension.")
    outline = max(outlines, key=lambda polygon: polygon.area)
    outline = Polygon(outline.exterior).buffer(0.025).simplify(0.015)
    n = rotation[:3, 2]

    def negative_floor_height(xy):
        return (xy @ n[:2] - old_floor) / n[2]

    lower = float(min(leveled.bounds[0, 2], z) - 0.25)
    extension = base_volume(outline, lower, 0, negative_floor_height)
    upper = (as_manifold(leveled) + as_manifold(extension)).trim_by_plane([0, 0, 1], z)
    for tolerance in (0.001, 0.003, 0.006):
        result = upper.simplify(tolerance).to_mesh64()
        trial = trimesh.Trimesh(result.vert_properties, result.tri_verts, process=False)
        payload = trial.export(file_type="stl")
        loaded = trimesh.load_mesh(BytesIO(payload), file_type="stl")
        if loaded.is_volume and loaded.body_count == 1:
            break
    else:
        raise ValueError("The aligned cut did not export as one closed solid.")
    if abs(loaded.bounds[0, 2] - z) > 1e-4:
        raise ValueError("The exported base does not reach the selected flat plane.")
    output = folder / "UpperJaw_335_partial_alignment_protected.stl"
    output.write_bytes(payload)
    print(f"STL verified as one closed solid; net volume change {loaded.volume-leveled.volume:+.0f} mm3.", flush=True)

    plot = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1280, 630))
    for col, model, title in (
        (0, source, "Before | original inclination"),
        (1, loaded, "After | partial alignment, protected scan"),
    ):
        plot.subplot(0, col)
        plot.set_background("#e6ebf0")
        plot.add_mesh(surface(model), color="#b8b7ae", smooth_shading=True)
        plot.add_text(title, color="#243448", font_size=13)
        center = model.bounds.mean(axis=0)
        plot.camera_position = (center + np.array([80, -29, 12]), center, [0, 0, 1])
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = 33
        plot.reset_camera_clipping_range()
    plot.screenshot(output.with_suffix(".png"))
    plot.close()


if __name__ == "__main__":
    main()
