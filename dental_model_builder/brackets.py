"""Geometric bracket suggestions from one manually marked example."""

from collections import deque
from heapq import heappop, heappush

import numpy as np
from scipy.spatial import cKDTree

_grid = np.linspace(-0.9, 0.9, 9)
_profile_points = np.column_stack([coordinates.ravel() for coordinates in np.meshgrid(_grid, _grid)])
_profile_points = _profile_points[np.linalg.norm(_profile_points, axis=1) <= 1.05]


def _surface_profile(points, origin, normal, radius):
    """Estimate the tooth surface from a ring outside the expected bracket."""
    horizontal = np.cross([0., 0., 1.], normal)
    horizontal /= np.linalg.norm(horizontal)
    frame = np.column_stack((horizontal, np.cross(normal, horizontal), normal))
    x, y, height = ((points - origin) @ frame).T
    # Keep the outward layer at each projected sample. The inner wall of a
    # Hollow model can sit within the same search neighborhood.
    bins = np.floor(np.column_stack((x, y)) / 0.45).astype(np.int32)
    order = np.lexsort((-height, bins[:, 1], bins[:, 0]))
    first = np.r_[True, np.any(np.diff(bins[order], axis=0), axis=1)]
    keep = order[first]
    x, y, height = x[keep], y[keep], height[keep]
    x, y = x / radius, y / radius
    distance = np.hypot(x, y)
    ring = (distance > 1.15) & (distance < 1.85) & (np.abs(height) < 1.6 * radius)
    sectors = np.floor((np.arctan2(y[ring], x[ring]) + np.pi) * (4 / np.pi)).astype(int) % 8
    if np.count_nonzero(ring) < 16 or len(np.unique(sectors)) < 7:
        return None
    design = np.column_stack((np.ones_like(x), x, y, x*x, x*y, y*y))
    fit, _, rank, _ = np.linalg.lstsq(design[ring], height[ring], rcond=None)
    residual = height - design @ fit
    # A second fit ignores outliers such as an adjacent tooth or a scan flap.
    inliers = ring & (np.abs(residual - np.median(residual[ring])) < 0.35)
    if rank < 6 or np.count_nonzero(inliers) < 0.7 * np.count_nonzero(ring):
        return None
    fit, _, rank, _ = np.linalg.lstsq(design[inliers], height[inliers], rcond=None)
    if rank < 6 or np.linalg.norm(fit[1:3]) > 0.9 * radius:
        return None
    residual = height - design @ fit
    xy = np.column_stack((x, y))
    return frame, fit, distance, residual, xy


def _height_signature(xy, relief, peak):
    distance, ids = cKDTree(xy).query(_profile_points)
    signature = np.clip(relief[ids] / peak, 0, 1.25)
    signature[distance > 0.25] = np.nan
    return signature


def _connected_tip(centers, tree, neighbors, allowed, origin, frame, fit, radius, peak):
    local = np.asarray(tree.query_ball_point(origin, 2.7 * radius), dtype=np.int64)
    x, y, height = ((centers[local] - origin) @ frame).T
    x, y = x / radius, y / radius
    design = np.column_stack((np.ones_like(x), x, y, x*x, x*y, y*y))
    residual = height - design @ fit
    tips = (np.hypot(x, y) < 1.12) & (residual > max(0.14, 0.12 * peak)) & allowed[local]
    local = local[tips]
    if not len(local):
        return np.empty(0, dtype=np.int64)
    candidates = set(local.tolist())
    seed = int(local[np.argmax(residual[tips])])
    candidates.remove(seed)
    connected, queue = [seed], deque([seed])
    while queue:
        for face in neighbors[queue.popleft()]:
            if face in candidates:
                candidates.remove(face)
                connected.append(face)
                queue.append(face)
    return np.asarray(sorted(connected), dtype=np.int64)


def _sharp_edge_fraction(vertices, faces, neighbors, ids):
    adjacent = neighbors[ids]
    within = (adjacent >= 0) & np.isin(adjacent, ids)
    pairs = np.column_stack((np.broadcast_to(ids[:, None], adjacent.shape)[within], adjacent[within]))
    if not len(pairs):
        return 0.0
    triangles = vertices[faces[pairs]]
    normals = np.cross(triangles[:, :, 1] - triangles[:, :, 0], triangles[:, :, 2] - triangles[:, :, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=2)[:, :, None], 1e-12)
    return float(np.mean(np.sum(normals[:, 0] * normals[:, 1], axis=1) < 0.85))


def expand_bracket_margin(groups, centers, neighbors, allowed, margin=0.45):
    """Follow adjacent triangles a short distance onto the surrounding surface."""
    expanded = []
    for group in groups:
        initial = set(map(int, group))
        distances = {}
        queue = []

        def visit(face, distance):
            for neighbor in neighbors[face]:
                if neighbor < 0 or neighbor in initial or not allowed[neighbor]:
                    continue
                step = distance + float(np.linalg.norm(centers[neighbor] - centers[face]))
                if step <= margin and step < distances.get(neighbor, np.inf):
                    distances[neighbor] = step
                    heappush(queue, (step, neighbor))

        for face in initial:
            if any(neighbor >= 0 and neighbor not in initial for neighbor in neighbors[face]):
                visit(face, 0.)
        while queue:
            distance, face = heappop(queue)
            if distance == distances[face]:
                visit(face, distance)
        expanded.append(np.asarray(sorted(initial.union(distances)), dtype=np.int64))
    return expanded


def suggest_brackets(vertices, faces, neighbors, allowed, selected):
    """Return groups of face IDs for review. The first group is the example."""
    if len(selected) < 5:
        raise ValueError("סמן את רוב הברקט האחד, כולל החלק הבולט שלו.")
    centers = vertices[faces].mean(axis=1)
    sample = vertices[faces[selected]]
    normals = np.cross(sample[:, 1] - sample[:, 0], sample[:, 2] - sample[:, 0])
    normal = normals.sum(axis=0)
    length = np.linalg.norm(normal)
    if length < 1e-8 or abs(normal[2]) > 0.68 * length:
        raise ValueError("סמן ברקט אחד על הדופן החיצונית של שן.")
    normal /= length
    origin = np.average(centers[selected], axis=0, weights=np.linalg.norm(normals, axis=1))
    offsets = sample.reshape(-1, 3) - origin
    width = np.linalg.norm(offsets - (offsets @ normal)[:, None] * normal, axis=1)
    radius = max(1.65, float(np.quantile(width, 0.95)))
    if width.max() > 3.2:
        raise ValueError("הסימון רחב מדי. השאר מסומן ברקט אחד בלבד.")

    # Use an even spatial sample for scoring and consult the original faces
    # when tracing the connected surface to mark for review.
    eligible = np.flatnonzero(allowed & (np.abs(centers[:, 2] - origin[2]) < 8 + 3 * radius))
    _, voxels = np.unique(np.floor(centers[eligible] / 0.40).astype(np.int32), axis=0, return_index=True)
    coarse = eligible[voxels]
    samples = centers[coarse]
    coarse_tree = cKDTree(samples)

    def profile(point, axis):
        return _surface_profile(samples[coarse_tree.query_ball_point(point, 2.7 * radius)], point, axis, radius)

    example = profile(origin, normal)
    if example is None:
        # A tight mark may cover only the front of a bracket.
        radius += 0.25
        example = profile(origin, normal)
    if example is None:
        raise ValueError("לא נמצא מספיק משטח שן מסביב לסימון. נסה לסמן ברקט מזווית קדמית.")
    frame, fit, distance, relief, xy = example
    sample_core = relief[distance < 0.75]
    if not len(sample_core) or np.quantile(sample_core, 0.90) < 0.40:
        raise ValueError("הסימון אינו בולט מספיק מעל המשטח שסביבו כדי לשמש דוגמה.")
    peak = float(np.quantile(sample_core, 0.90))
    reference_fraction = np.mean(relief[distance < 0.95] > peak * 0.32)
    reference_signature = _height_signature(xy, relief, peak)

    full_tree = cKDTree(centers)
    reference_faces = _connected_tip(centers, full_tree, neighbors, allowed, origin, frame, fit, radius, peak)
    groups = [np.union1d(selected, reference_faces)]
    sharpness = _sharp_edge_fraction(vertices, faces, neighbors, groups[0])
    triangles = vertices[faces[coarse]]
    axes = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(axes, axis=1)
    axes /= np.maximum(lengths[:, None], 1e-12)
    outward = samples[:, :2] - np.median(vertices[:, :2], axis=0)
    outward /= np.maximum(np.linalg.norm(outward, axis=1)[:, None], 1e-12)
    facing = (outward * axes[:, :2]).sum(axis=1)
    candidates = np.flatnonzero(
        (lengths > 1e-10) & (np.abs(axes[:, 2]) < 0.68) & (facing > 0.22)
        & (np.abs(samples[:, 2] - origin[2]) < 3.5)
        & (np.linalg.norm(samples - origin, axis=1) > 1.8 * radius)
    )
    ranked = []
    for index in candidates:
        point = samples[index]
        candidate = profile(point, axes[index])
        if candidate is None:
            continue
        frame, fit, distance, relief, xy = candidate
        core = relief[distance < 0.75]
        height = np.quantile(core, 0.90)
        ratio = height / peak
        if not 0.63 < ratio < 1.55 or not 0.52 * height < -fit[0] < 1.5 * height:
            continue
        fraction = np.mean(relief[distance < 0.95] > height * 0.32)
        shoulder = relief[(distance > 1.0) & (distance < 1.15)]
        if (not 0.58 * reference_fraction < fraction < 1.6 * reference_fraction
                or not len(shoulder) or np.mean(shoulder > 0.48 * height) > 0.25):
            continue
        signature = _height_signature(xy, relief, height)
        difference = np.abs(signature - reference_signature)
        present = np.isfinite(difference)
        if present.mean() < 0.8 or difference[present].mean() > 0.39:
            continue
        error = (difference[present].mean() + 0.4 * abs(np.log(ratio))
                 + abs(fraction - reference_fraction) + 0.3 * abs(-fit[0] / height - 1))
        ranked.append((error, index, frame, fit, height))

    occupied = [origin]
    for _, index, frame, fit, height in sorted(ranked, key=lambda entry: entry[0]):
        point = samples[index]
        if np.min(np.linalg.norm(np.asarray(occupied) - point, axis=1)) < 1.85 * radius:
            continue
        ids = _connected_tip(centers, full_tree, neighbors, allowed, point, frame, fit, radius, height)
        if (not len(ids) or any(np.intersect1d(ids, group, assume_unique=True).size for group in groups)
                or _sharp_edge_fraction(vertices, faces, neighbors, ids) < 0.40 * sharpness):
            continue
        occupied.append(point)
        groups.append(ids)
    return expand_bracket_margin(groups, centers, neighbors, allowed)
