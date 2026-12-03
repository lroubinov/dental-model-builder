"""Review a trim below the facial tooth-to-gum boundary from DentalModelSeg."""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.ndimage import gaussian_filter1d, median_filter
import trimesh

from dental_model_builder.pipeline import DentalModelPipeline, ModelSettings
from experiments.aligned_silhouette_base import verify_protected_surface
from experiments.crown_cut_line_preview import add_visible_lines, face_front, polar_positions, trim_scan
from experiments.designed_base_preview import surface
from experiments.level_upper_jaw_example import partial_rotation


def facial_boundary(teeth, boundary, center, angles):
    tooth_angles = polar_positions(teeth[:, :2], center)
    tooth_radius = np.linalg.norm(teeth[:, :2] - center, axis=1)
    boundary_angles = polar_positions(boundary[:, :2], center)
    boundary_radius = np.linalg.norm(boundary[:, :2] - center, axis=1)
    values = np.full((len(angles), 2), np.nan)
    for i, angle in enumerate(angles):
        local_teeth = abs(tooth_angles - angle) <= 0.065
        if np.count_nonzero(local_teeth) < 12:
            continue
        outer = np.quantile(tooth_radius[local_teeth], 0.88)
        top = np.quantile(teeth[local_teeth, 2], 0.88)
        nearby = ((abs(boundary_angles - angle) <= 0.065) & (boundary_radius >= outer - 1.65)
                  & (boundary_radius <= outer + 2.0) & (boundary[:, 2] <= top - 1.0)
                  & (boundary[:, 2] >= top - 11.0))
        if np.count_nonzero(nearby) >= 3:
            values[i] = np.median(np.c_[boundary_radius[nearby], boundary[nearby, 2]], axis=0)

    known = np.flatnonzero(np.isfinite(values[:, 0]))
    if len(known) < 12:
        raise ValueError("Too few predicted points to review a facial boundary.")
    # Connect short gaps in detection. Leave broad unsupported areas visible.
    stretches = np.split(known, np.flatnonzero(np.diff(known) > 5) + 1)
    smoothed = np.full_like(values, np.nan)
    for ids in stretches:
        if len(ids) < 4:
            continue
        section = np.arange(ids[0], ids[-1] + 1)
        for axis in range(2):
            signal = np.interp(section, ids, values[ids, axis])
            smoothed[section, axis] = gaussian_filter1d(median_filter(signal, size=5), 1.6)
    return smoothed


def project_facial_lines(poly, center, angles, expected, margin):
    radius = np.linalg.norm(poly.points[:, :2] - center, axis=1).max() + 2
    result = np.full((2, len(angles), 3), np.nan)
    for i in np.flatnonzero(np.isfinite(expected[:, 0])):
        direction = np.array([np.sin(angles[i]), -np.cos(angles[i])])
        expected_radius, neck = expected[i]
        for line, level in enumerate((neck, neck - margin)):
            hits, _ = poly.ray_trace(np.r_[center + direction * radius, level],
                                    np.r_[center + direction * 7, level])
            if not len(hits):
                continue
            hit_radius = (hits[:, :2] - center) @ direction
            nearest = np.argmin(abs(hit_radius - expected_radius))
            if abs(hit_radius[nearest] - expected_radius) <= 2.7:
                result[line, i] = hits[nearest] + np.r_[0.24 * direction, 0.0]
    for line in result:
        steps = np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1)
        line[1:][steps > 2.5] = np.nan
    return result


def trim_from_projected_line(scan, reference, teeth, labels, center, angles, yellow, output):
    floor = float(scan.bounds[0, 2]) - 1.0
    supported = np.isfinite(yellow[:, 2])
    heights = np.where(supported, yellow[:, 2], floor)
    missing = np.flatnonzero(~supported)
    for gap in np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1):
        if len(gap) and len(gap) <= 6 and gap[0] > 0 and gap[-1] < len(heights) - 1:
            heights[gap] = min(heights[gap[0] - 1], heights[gap[-1] + 1]) - 0.35
    # Ease out where a continuous cut cannot be confirmed. Smoothing may only
    # move the cut downward, retaining more scan material near these gaps.
    heights = np.minimum(heights, gaussian_filter1d(heights, 1.6, mode="constant", cval=floor))
    source = surface(scan)
    _, protected = source.find_closest_cell(teeth, return_closest_point=True)
    sample_angles = polar_positions(protected[:, :2], center)
    domain = np.r_[-np.pi, angles, np.pi]
    heights = np.r_[floor, heights, floor]
    bracket = np.clip(np.searchsorted(domain, sample_angles, side="right"), 1, len(domain) - 1)
    # Both ends of every interpolated interval must clear the projected tooth.
    np.minimum.at(heights, bracket - 1, protected[:, 2] - 0.6)
    np.minimum.at(heights, bracket, protected[:, 2] - 0.6)

    def cut_height(position):
        return np.interp(position, domain, heights)

    ids = np.unique(labels)
    anchors = np.array([np.median(teeth[labels == tooth], axis=0) for tooth in ids])
    result = trim_scan(scan, reference, anchors, center, domain, cut_height)
    payload = result.export(file_type="stl")
    checked = trimesh.load_mesh(BytesIO(payload), file_type="stl")
    if checked.is_empty or checked.body_count != 1 or not checked.is_winding_consistent:
        raise ValueError("The trimmed STL must be one connected scan with consistent winding.")
    for tooth in ids:
        verify_protected_surface(protected[labels == tooth], checked)
    output.write_bytes(payload)
    print(f"Verified {len(protected)} original-surface samples over {len(ids)} predicted teeth. "
          f"Removed {scan.area - checked.area:.1f} mm2. Wrote {output}.", flush=True)
    return checked


def render(poly, lines, output):
    focus = np.asarray(poly.center)
    presets = (
        ("Left", [-82, -48, 19], [0, 0, 1]),
        ("Top", [0, 0, 100], [0, 1, 0]),
        ("Right", [82, -48, 19], [0, 0, 1]),
    )
    view = pv.Plotter(shape=(1, 3), off_screen=True, window_size=(1530, 530))
    for col, (title, camera, up) in enumerate(presets):
        view.subplot(0, col)
        view.set_background("#ecf1f6")
        view.add_mesh(poly, color="#929ba7", smooth_shading=True)
        if lines is not None:
            add_visible_lines(view, lines[0], "#24dbcc", 4)
            add_visible_lines(view, lines[1], "#ffe13b", 4)
        view.add_text(title, color="#253747", font_size=15)
        if lines is not None:
            view.add_text("Turquoise: predicted gumline   Yellow: proposed cut",
                          position="lower_left", color="#253747", font_size=10)
        view.camera_position = (focus + camera, focus, up)
        view.enable_parallel_projection()
        view.camera.parallel_scale = 39
        view.reset_camera_clipping_range()
    view.screenshot(output)
    view.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cut-output", type=Path, help="Export an experimental trim to a separate STL.")
    parser.add_argument("--margin-mm", type=float, default=2.5)
    args = parser.parse_args()
    if not np.isfinite(args.margin_mm) or args.margin_mm <= 0:
        parser.error("The margin must be greater than zero.")
    if args.cut_output and (args.cut_output.suffix.lower() != ".stl" or args.cut_output.resolve() == args.scan.resolve()):
        parser.error("The experimental cut must be a separate STL file.")

    prediction = pv.read(args.prediction).triangulate()
    labels = np.asarray(prediction.point_data["DentalModelSegLabel"]).reshape(-1)
    crown = (labels >= 1) & (labels <= 32)
    gum = labels == 33
    if not crown.any() or not gum.any():
        raise ValueError("The prediction must contain both tooth and gingival labels.")
    reduced = trimesh.Trimesh(prediction.points, prediction.faces.reshape(-1, 4)[:, 1:], process=False)
    edges = reduced.edges_unique
    boundaries = (crown[edges].sum(axis=1) == 1) & (gum[edges].sum(axis=1) == 1)
    pipeline = DentalModelPipeline()
    scan = pipeline.orient(pipeline.clean(pipeline.load(args.scan), ModelSettings()))
    poly = surface(scan)
    subsample = reduced.vertices[::max(1, len(reduced.vertices) // 2000)]
    _, closest = poly.find_closest_cell(subsample, return_closest_point=True)
    mismatch = float(np.quantile(np.linalg.norm(closest - subsample, axis=1), 0.95))
    if mismatch > 0.4:
        raise ValueError(f"Prediction is not aligned to the original scan ({mismatch:.2f} mm).")

    reference = trimesh.load_mesh(args.reference)
    rotation = face_front(reference) @ partial_rotation(reference)[0]
    reference.apply_transform(rotation)
    reduced.apply_transform(rotation)
    scan.apply_transform(rotation)
    center = reference.bounds[0, :2] + np.array([0.5, 0.53]) * reference.extents[:2]
    teeth = np.asarray(reduced.vertices)[crown]
    margin_edge = np.asarray(reduced.vertices)[edges[boundaries]].mean(axis=1)
    visible = np.linalg.norm(teeth[:, :2] - center, axis=1) > 11.0
    span = np.quantile(polar_positions(teeth[visible, :2], center), [0.012, 0.988])
    angles = np.linspace(*span, 165)
    expected = facial_boundary(teeth, margin_edge, center, angles)
    poly = surface(scan)
    lines = project_facial_lines(poly, center, angles, expected, args.margin_mm)
    counts = np.count_nonzero(np.isfinite(lines[:, :, 2]), axis=1)
    print(f"Alignment error at p95: {mismatch:.2f} mm. "
          f"Predicted gumline {counts[0]}/165; proposed cut {counts[1]}/165.", flush=True)
    if args.cut_output:
        result = trim_from_projected_line(scan, reference, teeth, labels[crown], center, angles, lines[1],
                                          args.cut_output)
        render(surface(result), None, args.output)
    else:
        render(poly, lines, args.output)


if __name__ == "__main__":
    main()
