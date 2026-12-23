"""Show a gingival margin measured over connected scan triangles."""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
import trimesh

from dental_model_builder.pipeline import DentalModelPipeline, ModelSettings
from experiments.aligned_silhouette_base import verify_protected_surface
from experiments.crown_cut_line_preview import face_front
from experiments.designed_base_preview import surface
from experiments.level_upper_jaw_example import partial_rotation


def transfer_labels(scan, prediction):
    labels = np.asarray(prediction.point_data["DentalModelSegLabel"]).reshape(-1)
    crown = (labels >= 1) & (labels <= 32)
    if not crown.any() or not np.any(labels == 33):
        raise ValueError("The segmentation must contain teeth and gum labels.")
    faces = prediction.faces.reshape(-1, 4)[:, 1:]
    vertices = np.asarray(scan.vertices)
    cell_ids, closest = prediction.find_closest_cell(vertices, return_closest_point=True)
    mismatches = np.linalg.norm(vertices - closest, axis=1)
    if np.quantile(mismatches, 0.95) > 0.4:
        raise ValueError("The prediction and original scan are not aligned.")
    chosen = faces[cell_ids]
    weights = trimesh.triangles.points_to_barycentric(prediction.points[chosen], closest)
    score = np.einsum("ij,ij->i", weights, crown[chosen])
    # Unmatched regions cannot be used as seeds. They may still be reached
    # legitimately through adjacent triangles during the surface measurement.
    score[mismatches > 0.7] = 0.0
    return np.nan_to_num(np.clip(score, 0.0, 1.0), nan=0.0)


def gingival_distance(scan, score, margin):
    inside = score >= 0.5
    if not inside.any() or inside.all():
        raise ValueError("Could not distinguish a tooth boundary on the original scan.")
    vertices = np.asarray(scan.vertices)
    edges = scan.edges_unique
    a, b = edges.T
    length = np.linalg.norm(vertices[a] - vertices[b], axis=1)
    cross = inside[a] != inside[b]
    first, second = edges[cross].T
    outside = np.where(inside[first], second, first)
    crown = np.where(inside[first], first, second)
    offset = length[cross] * (0.5 - score[outside]) / (score[crown] - score[outside])
    first_distance = np.full(len(vertices), np.inf)
    np.minimum.at(first_distance, outside, offset)
    starts = np.flatnonzero(np.isfinite(first_distance))
    outside_edges = ~inside[a] & ~inside[b]
    seed = len(vertices)
    graph = coo_matrix((np.r_[length[outside_edges], first_distance[starts]],
                        (np.r_[a[outside_edges], np.full(len(starts), seed)],
                         np.r_[b[outside_edges], starts])), shape=(seed + 1, seed + 1)).tocsr()
    distance = dijkstra(graph, directed=False, indices=seed, limit=margin + 3.0)[:-1]
    distance[inside] = 0.0
    distance[~np.isfinite(distance)] = margin + 3.0
    return distance


def retained_regions(scan, distance, margin):
    keep = distance <= margin
    edges = scan.edges_unique
    a, b = edges[keep[edges].all(axis=1)].T
    graph = coo_matrix((np.ones(len(a), dtype=np.uint8), (a, b)), shape=(len(keep), len(keep))).tocsr()
    _, regions = connected_components(graph, directed=False)
    return sorted(np.unique(regions[keep], return_counts=True)[1], reverse=True)


class DisconnectedTrimError(ValueError):
    diagnostic_points = None  # where the largest separated piece is, in scan coordinates


def trim_surface(scan, prediction, score, distance, margin, *, preview_outline=None, crown_projection=None):
    poly = surface(scan)
    poly.point_data["Surface distance"] = distance
    clipped = poly.clip_scalar(scalars="Surface distance", value=margin, invert=True).triangulate()
    mesh = trimesh.Trimesh(clipped.points, clipped.faces.reshape(-1, 4)[:, 1:], process=True, validate=True)
    if mesh.is_empty:
        raise DisconnectedTrimError("The trim removed the whole scan.")
    removed_islands = 0
    if mesh.body_count != 1:
        parts = sorted(mesh.split(only_watertight=False, repair=False), key=lambda item: item.area, reverse=True)
        detached_area = sum(part.area for part in parts[1:])
        if detached_area > min(35.0, 0.07 * parts[0].area):
            error = DisconnectedTrimError(
                f"The trim left {len(parts)} components with {detached_area:.1f} mm² separated from the main scan."
            )
            error.diagnostic_points = np.asarray(parts[1].vertices)[:: max(1, len(parts[1].vertices) // 200)].copy()
            raise error
        mesh, removed_islands = parts[0], len(parts) - 1
    payload = mesh.export(file_type="stl")
    checked = trimesh.load_mesh(BytesIO(payload), file_type="stl")
    if checked.body_count != 1 or not checked.is_winding_consistent:
        raise ValueError("The trimmed STL did not preserve connectivity and winding.")
    if crown_projection is None:
        labels = np.asarray(prediction.point_data["DentalModelSegLabel"]).reshape(-1)
        tooth = (labels >= 1) & (labels <= 32)
        _, original_surface = poly.find_closest_cell(prediction.points[tooth], return_closest_point=True)
        tooth_count = int(np.unique(labels[tooth]).size)
    else:
        original_surface, tooth_count = crown_projection
    try:
        verify_protected_surface(np.asarray(scan.vertices)[score >= 0.5], checked)
        verify_protected_surface(original_surface, checked)
    except ValueError as error:
        if removed_islands:
            raise DisconnectedTrimError("The trim separated a protected tooth region from the main scan.") from error
        raise
    if removed_islands:
        checked.metadata["trim_removed_islands"] = removed_islands
    if preview_outline is not None:
        preview_outline(poly.contour([margin], scalars="Surface distance"))
    return checked, payload, original_surface, tooth_count


def export_trim(scan, prediction, score, distance, margin, output):
    checked, payload, original_surface, tooth_count = trim_surface(scan, prediction, score, distance, margin)
    output.write_bytes(payload)
    print(f"Verified one connected STL and {len(original_surface)} original-surface samples "
          f"across {tooth_count} predicted teeth. "
          f"Removed {scan.area - checked.area:.1f} mm2.", flush=True)
    return checked


def render(scan, score, distance, margin, output):
    poly = surface(scan)
    if score is not None:
        poly.point_data["Surface distance"] = distance
        outline = poly.contour([margin], scalars="Surface distance")
        triangle_score = score[scan.faces].mean(axis=1)
        triangle_distance = distance[scan.faces].mean(axis=1)
        colors = np.tile([126, 134, 144], (len(scan.faces), 1)).astype(np.uint8)
        colors[triangle_distance <= margin] = [38, 174, 160]
        colors[triangle_score >= 0.5] = [244, 228, 187]
        poly.cell_data["Margin preview"] = colors
    focus = scan.bounds.mean(axis=0)
    presets = (
        ("Left", [-82, -48, 19], [0, 0, 1]),
        ("Top", [0, 0, 100], [0, 1, 0]),
        ("Right", [82, -48, 19], [0, 0, 1]),
    )
    view = pv.Plotter(shape=(1, 3), off_screen=True, window_size=(1530, 540))
    for col, (title, camera, up) in enumerate(presets):
        view.subplot(0, col)
        view.set_background("#ecf1f6")
        if score is None:
            view.add_mesh(poly, color="#aebbc6", smooth_shading=True)
        else:
            view.add_mesh(poly, scalars="Margin preview", rgb=True, smooth_shading=True)
            if outline.n_cells:
                view.add_mesh(outline, color="#ffe255", line_width=2.5)
            view.add_text("Ivory: teeth   Teal: kept gingiva   Gray: outside margin",
                          position="lower_left", color="#253747", font_size=9)
        view.add_text(title, color="#253747", font_size=15)
        view.camera_position = (focus + camera, focus, up)
        view.enable_parallel_projection()
        view.camera.parallel_scale = 38
        view.reset_camera_clipping_range()
    view.screenshot(output)
    view.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cut-output", type=Path, help="Export the surface trim as a separate STL.")
    parser.add_argument("--margin-mm", type=float, default=2.0)
    parser.add_argument("--variant", nargs=3, action="append", default=[],
                        metavar=("MARGIN_MM", "PREVIEW_PNG", "CUT_STL"),
                        help="Export another margin using the same saved tooth prediction and scan.")
    args = parser.parse_args()
    variants = [(args.margin_mm, args.output, args.cut_output)]
    for margin_text, image, cut in args.variant:
        try:
            margin = float(margin_text)
        except ValueError:
            parser.error(f"Invalid margin: {margin_text}")
        variants.append((margin, Path(image), Path(cut)))

    used_paths = {path.resolve() for path in (args.scan, args.prediction, args.reference)}
    for margin, image, cut in variants:
        if not np.isfinite(margin) or margin <= 0.0:
            parser.error("The surface margin must be finite and greater than zero.")
        if cut and cut.suffix.lower() != ".stl":
            parser.error("The trimmed scan must be saved to a separate STL file.")
        for path in (image, cut):
            if path is None:
                continue
            resolved = path.resolve()
            if resolved in used_paths:
                parser.error(f"Each input and output must use a separate path: {path}")
            used_paths.add(resolved)

    prediction = pv.read(args.prediction).triangulate()
    pipeline = DentalModelPipeline()
    scan = pipeline.orient(pipeline.clean(pipeline.load(args.scan), ModelSettings()))
    score = transfer_labels(scan, prediction)
    distance = gingival_distance(scan, score, max(margin for margin, _, _ in variants))
    reference = trimesh.load_mesh(args.reference)
    rotation = face_front(reference) @ partial_rotation(reference)[0]
    scan.apply_transform(rotation)
    if any(cut is not None for _, _, cut in variants):
        prediction.transform(rotation, inplace=True)
    for margin, image, cut in variants:
        # Match the interpolation of a standalone run with this margin.
        margin_distance = np.minimum(distance, margin + 3.0)
        regions = retained_regions(scan, margin_distance, margin)
        print(f"{margin:g} mm: retained vertex counts by connected region: "
              f"{regions[:12]} ({len(regions)} regions).", flush=True)
        if cut:
            result = export_trim(scan, prediction, score, margin_distance, margin, cut)
            render(result, None, None, margin, image)
        else:
            render(scan, score, margin_distance, margin, image)


if __name__ == "__main__":
    main()
