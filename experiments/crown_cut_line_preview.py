"""Overlay candidate crown landmarks and an uncut trim line on an original scan."""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
import trimesh

from dental_model_builder.pipeline import DentalModelPipeline, ModelSettings, _boundary_loops
from experiments.designed_base_preview import surface
from experiments.aligned_silhouette_base import verify_protected_surface
from experiments.level_upper_jaw_example import crown_samples, partial_rotation


def polar_positions(xy, center):
    rel = xy - center
    return np.arctan2(rel[:, 0], -rel[:, 1])


def landmark_candidates(stage, center):
    peaks = crown_samples(stage)
    theta = polar_positions(peaks[:, :2], center)
    radii = np.linalg.norm(peaks[:, :2] - center, axis=1)
    eligible = (radii >= 12.0) & (np.abs(theta) <= 2.88)
    selected = []
    for index in np.argsort(peaks[:, 2])[::-1]:
        if eligible[index] and all(abs(theta[index] - theta[other]) >= 0.155 for other in selected):
            selected.append(index)
    selected = sorted(selected, key=lambda index: theta[index])
    if len(selected) < 8:
        raise ValueError("Too few distributed crown candidates.")
    return peaks[selected], theta[selected]


def reject_lateral_low_guides(anchors, theta, center):
    """Flag isolated low guides outside the local crown path before smoothing."""
    keep = np.ones(len(anchors), dtype=bool)
    outliers = {}
    for i in range(1, len(anchors) - 1):
        left, current, right = anchors[i - 1:i + 2]
        span = theta[i + 1] - theta[i - 1]
        if span > 0.65:
            continue
        fraction = (theta[i] - theta[i - 1]) / span
        predicted = left + (right - left) * fraction
        chord = right[:2] - left[:2]
        length_squared = chord @ chord
        if length_squared == 0:
            continue
        position = np.clip((current[:2] - left[:2]) @ chord / length_squared, 0, 1)
        lateral = np.linalg.norm(current[:2] - (left[:2] + position * chord))
        radial_excess = (
            np.linalg.norm(current[:2] - center)
            - np.linalg.norm(predicted[:2] - center)
        )
        height_drop = min(left[2], right[2]) - current[2]
        if height_drop >= 3.0 and lateral >= 4.0 and radial_excess >= 3.0:
            keep[i] = False
            outliers[i] = (height_drop, lateral)
    # Adjacent low guides could be a genuine low region; only discard isolated ones.
    rejected = ~keep
    keep |= rejected & (np.roll(rejected, 1) | np.roll(rejected, -1))
    for i in np.flatnonzero(~keep):
        height_drop, lateral = outliers[i]
        print(f"Ignored automatic guide {i+1}: {height_drop:.2f} mm below both neighbors, "
              f"{lateral:.2f} mm from the local arch path.", flush=True)
    if np.count_nonzero(keep) < 8:
        raise ValueError("Too few trusted crown guides remain after filtering.")
    return anchors[keep], theta[keep]


def sections(poly, center, radius, theta, levels):
    direction = np.array([np.sin(theta), -np.cos(theta)])
    result = []
    for level in levels:
        start = np.r_[center + direction * radius, level]
        end = np.r_[center + direction * 7.0, level]
        hit, _ = poly.ray_trace(start, end, first_point=True)
        if len(hit):
            point = np.asarray(hit).reshape(3).copy()
            point[:2] += 0.21 * direction
            result.append(point)
        else:
            result.append(np.full(3, np.nan))
    return np.asarray(result)


def facial_profile(poly, center, radius, angle, crown_z, crown_r, step_mm=0.35):
    """Follow nearby ray intersections down the same facial surface."""
    direction = np.array([np.sin(angle), -np.cos(angle)])
    rows = np.arange(crown_z - 0.4, crown_z - 15.0, -step_mm)
    profile = []
    previous = crown_r + 1.5
    for level in rows:
        hits, _ = poly.ray_trace(np.r_[center + direction * radius, level],
                                np.r_[center + direction * 7.0, level])
        radial = (np.asarray(hits).reshape(-1, 3)[:, :2] - center) @ direction
        nearby = radial[abs(radial - previous) <= (1.05 if profile else 3.5)]
        if not len(nearby):
            if profile:
                break
            continue
        previous = nearby[np.argmin(abs(nearby - previous))]
        profile.append(np.r_[center + (previous + 0.21) * direction, level])
    return np.asarray(profile).reshape(-1, 3)


def continue_over_cusp(poly, center, radius, angle, height, path, step_mm):
    """Find a bounded connected route onto the outer wall before resuming rays."""
    direction = np.array([np.sin(angle), -np.cos(angle)])
    stop = path[-1] - np.r_[0.21 * direction, 0.0]
    section = poly.slice(normal=np.r_[-direction[1], direction[0], 0.0], origin=stop)
    section = section.clean(tolerance=1e-6, absolute=True)
    if section.n_points < 2:
        return None
    xy = np.c_[(section.points[:, :2] - stop[:2]) @ direction, section.points[:, 2] - stop[2]]
    lateral, vertical = xy.T
    wanted = (lateral >= -0.65) & (lateral <= 5.2) & (vertical >= -2.9) & (vertical <= 0.65)
    vertices = np.flatnonzero(wanted)
    if len(vertices) < 2:
        return None
    start = int(vertices[np.argmin(np.linalg.norm(xy[vertices], axis=1))])
    if np.linalg.norm(xy[start]) > 0.42:
        return None

    edges = []
    cells = section.lines
    cursor = 0
    while cursor < len(cells):
        count = cells[cursor]
        ids = cells[cursor + 1:cursor + 1 + count]
        edges.extend(zip(ids[:-1], ids[1:], strict=True))
        cursor += count + 1
    if not edges:
        return None
    edges = np.asarray(edges)
    edges = edges[wanted[edges].all(axis=1)]
    weights = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)
    graph = coo_matrix((weights, (edges[:, 0], edges[:, 1])), shape=(len(xy), len(xy))).tocsr()
    distance, links = dijkstra(graph, directed=False, indices=start, return_predecessors=True, limit=7.0)
    wall = np.flatnonzero(np.isfinite(distance) & (lateral > 0.5) & (vertical < -1.6))
    if not len(wall):
        return None
    trace = [int(wall[np.argmin(distance[wall])])]
    while trace[-1] != start:
        trace.append(int(links[trace[-1]]))
    curve = np.vstack(([0.0, 0.0], xy[trace[::-1]]))

    # Sample the confirmed route at the fine height spacing expected by the
    # cervical detector. The route itself may change direction in height.
    crossed = []
    for row in np.arange(-step_mm, curve[-1, 1], -step_mm):
        segment = np.flatnonzero((curve[:-1, 1] >= row) & (curve[1:, 1] < row))
        if not len(segment):
            return None
        a, b = curve[segment[-1]:segment[-1] + 2]
        x = a[0] + (b[0] - a[0]) * (row - a[1]) / (b[1] - a[1])
        crossed.append((x, row))
    bridge = np.asarray(crossed)
    base_radius = (stop[:2] - center) @ direction
    restart = facial_profile(poly, center, radius, angle, stop[2] + bridge[-1, 1] + 0.4,
                             base_radius + bridge[-1, 0] - 1.5, step_mm)
    if len(restart) < 5 or np.linalg.norm(restart[0, :2] - (path[-1, :2] + bridge[-1, 0] * direction)) > 0.2:
        return None
    joined = np.vstack((path, np.c_[path[-1, :2] + bridge[:-1, 0, None] * direction,
                                   stop[2] + bridge[:-1, 1]], restart))
    return joined[joined[:, 2] >= height - 15.0]


def corroborate_recovered_profiles(angles, paths, proposals, center, levels):
    validated = list(paths)
    for i, candidate in proposals.items():
        sample_height = max(levels[i] + 2.0, candidate[-1, 2])
        if paths[i][-1, 2] - sample_height < 2.5:
            continue
        radial = np.linalg.norm(candidate[:, :2] - center, axis=1)
        radius = np.interp(sample_height, candidate[::-1, 2], radial[::-1])
        agreements = 0
        for j in range(max(0, i - 3), min(len(angles), i + 4)):
            if i == j:
                continue
            neighbor = proposals.get(j, paths[j])
            if len(neighbor) < 2 or not neighbor[-1, 2] <= sample_height <= neighbor[0, 2]:
                continue
            neighbor_radius = np.linalg.norm(neighbor[:, :2] - center, axis=1)
            observed = np.interp(sample_height, neighbor[::-1, 2], neighbor_radius[::-1])
            agreements += abs(observed - radius) <= 1.8
        if agreements >= 2:
            validated[i] = candidate
    return validated


def recover_on_mesh(poly, scan, center, radius, angles, heights, levels, paths, step_mm):
    """Test interrupted profiles against bounded paths on neighboring mesh faces."""
    vertices = np.asarray(scan.vertices)
    edges = scan.edges_unique
    tree = cKDTree(vertices)
    proposals = {}
    for i, (angle, height, path) in enumerate(zip(angles, heights, paths, strict=True)):
        if abs(angle) < 0.9 or not len(path) or path[0, 2] - path[-1, 2] > 4.0:
            continue
        direction = np.array([np.sin(angle), -np.cos(angle)])
        stop = path[-1] - np.r_[0.21 * direction, 0.0]
        seed_distance, seed = tree.query(stop)
        if seed_distance > 0.48:
            continue
        delta = vertices - stop
        radial = delta[:, 0] * direction[0] + delta[:, 1] * direction[1]
        tangent = delta[:, 1] * direction[0] - delta[:, 0] * direction[1]
        vertical = delta[:, 2]
        nearby = ((abs(tangent) <= 3.5) & (radial >= -0.9) & (radial <= 5.2)
                  & (vertical <= 0.7) & (vertical >= -3.0))
        targets = np.flatnonzero(nearby & (abs(tangent) <= 2.6) & (radial >= 0.1) & (vertical <= -2.15))
        if not nearby[seed] or not len(targets):
            continue

        local_edges = edges[nearby[edges].all(axis=1)]
        lengths = np.linalg.norm(vertices[local_edges[:, 0]] - vertices[local_edges[:, 1]], axis=1)
        # Favor staying near the originating section while permitting a short
        # detour around the occlusal surface.
        weights = lengths * (1 + 0.12 * abs(tangent[local_edges]).mean(axis=1))
        graph = coo_matrix((weights, local_edges.T), shape=(len(vertices), len(vertices))).tocsr()
        distance, previous = dijkstra(graph, directed=False, indices=seed, return_predecessors=True, limit=8.0)
        reachable = targets[np.isfinite(distance[targets])]
        if not len(reachable):
            continue
        score = distance[reachable] + 0.5 * abs(tangent[reachable])
        # A short connected route to the wrong-facing flank need not provide a
        # usable continuation. Try a few separated termination sites.
        tried = []
        for end in reachable[np.argsort(score)]:
            if any(np.linalg.norm(vertices[end] - point) < 0.6 for point in tried):
                continue
            tried.append(vertices[end])
            trace = [int(end)]
            while trace[-1] != seed:
                trace.append(int(previous[trace[-1]]))
            curve = np.vstack((stop, vertices[trace[::-1]]))
            rows = np.arange(stop[2] - step_mm, curve[-1, 2], -step_mm)
            crossed = []
            for row in rows:
                j = np.flatnonzero((curve[:-1, 2] >= row) & (curve[1:, 2] < row))[-1]
                a, b = curve[j:j + 2]
                crossed.append(a + (b - a) * ((row - a[2]) / (b[2] - a[2])))
            crossed = np.asarray(crossed)
            start = crossed[-1]
            new_angle = polar_positions(start[None, :2], center)[0]
            new_radius = np.linalg.norm(start[:2] - center)
            restart = facial_profile(poly, center, radius, new_angle, start[2] + 0.4, new_radius - 1.5, step_mm)
            restart_direction = np.array([np.sin(new_angle), -np.cos(new_angle)])
            if (len(restart) and restart[-1, 2] <= levels[i] + 2.0
                    and np.linalg.norm(restart[0] - start - np.r_[0.21 * restart_direction, 0.0]) <= 0.32):
                bridge = crossed[:-1] + np.r_[0.21 * direction, 0.0]
                joined = np.vstack((path, bridge, restart))
                proposals[i] = joined[joined[:, 2] >= height - 15.0]
                break
            if len(tried) >= 5:
                break
    recovered = corroborate_recovered_profiles(angles, paths, proposals, center, levels)
    accepted = sum(recovered[i] is path for i, path in proposals.items())
    print(f"3D mesh: {len(proposals)} possible continuations, {accepted} corroborated.", flush=True)
    return recovered


def bridge_local_rises(arc, levels):
    """Lower short rises bracketed by two troughs on the same scan arch."""
    lows, _ = find_peaks(-levels, prominence=0.23)
    bridged = levels.copy()
    for left in lows:
        spans = arc[lows] - arc[left]
        for right in lows[(spans >= 5.0) & (spans <= 29.0)]:
            if abs(levels[right] - levels[left]) > 2.3:
                continue
            segment = slice(left, right + 1)
            chord = np.interp(arc[segment], arc[[left, right]], levels[[left, right]])
            rise = levels[segment] - chord
            if rise.max() >= 0.65 and rise.min() >= -0.30 and np.mean(rise[1:-1] > 0) >= 0.72:
                bridged[segment] = np.minimum(bridged[segment], chord)
    return bridged


def bridge_facial_rises(points, angles, arc, levels):
    """Check the visible height of each arm, including the depth of its surface."""
    result = levels.copy()
    for side in (-1, 1):
        outward = np.array([side * 82.0, -48.0, 19.0])
        outward /= np.linalg.norm(outward)
        right = np.cross(-outward, [0, 0, 1])
        up = np.cross(outward, right / np.linalg.norm(right))
        visible = np.flatnonzero((side * angles > -0.14) & np.isfinite(points[:, 2]))
        for run in np.split(visible, np.flatnonzero(np.diff(visible) > 1) + 1):
            if len(run) < 5:
                continue
            projected = points[run] @ up
            flattened = bridge_local_rises(arc[run], projected)
            result[run] = np.minimum(result[run], levels[run] - (projected - flattened) / up[2])
    return result


def orange_guide_limits(angles, arc, transition_depth, reliable):
    """Bound displayed traces by nearby comparable tooth-to-gum measurements."""
    # The transition search itself ends at 10.8 mm. In unsupported areas,
    # show only that search range instead of copying a distant tooth's depth.
    limits = np.full(len(angles), 10.8)
    measured = (transition_depth >= 4.0) & (transition_depth <= 10.8)
    # Compare front teeth with front teeth and the posterior regions together.
    posterior = abs(angles) >= 1.12
    sources = np.full(len(angles), "search range", dtype=object)
    for i in range(len(angles)):
        distance = abs(arc - arc[i])
        region = posterior == posterior[i]
        neighbors = measured & reliable & region & (distance <= 18.0)
        spread_floor = 0.65
        source = "supported transitions"
        if np.count_nonzero(neighbors) < 3:
            neighbors = measured & region & (distance <= 23.0)
            if np.count_nonzero(neighbors) < 4:
                continue
            spread_floor = 0.9
            source = "nearby estimates"
        lengths = transition_depth[neighbors]
        midpoint = np.median(lengths)
        sigma = max(1.4826 * np.median(abs(lengths - midpoint)), spread_floor)
        limits[i] = min(midpoint + 2.0 * sigma, 12.0)
        sources[i] = source
    return limits, sources


def fit_cut_from_guide_ends(arc, base, starts, cervical, reliable, limits):
    """Fit cut heights from observed guide endpoints below each crown."""
    depth = starts - cervical
    plausible = np.isfinite(depth) & (depth >= 4.0) & ((depth <= limits) | reliable)
    weights = np.where(plausible, np.where(reliable, 1.0, 0.30), 0.0)
    # A length-limited guide may still be drawn, but provides no measured
    # endpoint. Leave a conservative prior where measured endpoints are sparse.
    display_ends = np.where(plausible, cervical, starts - limits)
    prior = base - 2.6
    observed = weights > 0
    if not np.any(observed):
        return prior, display_ends, weights

    local = abs(arc[:, None] - arc[observed])
    kernel = np.exp(-0.5 * (local / 4.0)**2) * (local <= 9.5) * weights[observed]
    # Keep extra material below observed gingiva. Only the repeated evidence
    # may move the proposal upward compared with the conservative prior.
    targets = cervical[observed] - 2.6 - reliable[observed].astype(float)
    delta = targets - prior[observed]
    delta = np.clip(delta, -3.0, 1.25 * reliable[observed])
    levels = prior + (kernel @ delta) / (0.75 + kernel.sum(axis=1))
    return levels, display_ends, weights


def automatic_trim_profile(poly, scan, center, radius, anchors, theta, previous_trim, *,
                           step_mm=0.35, recover_contour=False, recover_mesh=False,
                           limit_orange=False, fit_guide_ends=False):
    """Estimate cervical transitions on neighboring facial sections."""
    angles = np.linspace(theta[0], theta[-1], 111)
    guide_height = np.interp(angles, theta, anchors[:, 2])
    guide_radius = np.interp(angles, theta, np.linalg.norm(anchors[:, :2] - center, axis=1))
    vertices = np.asarray(scan.vertices)
    azimuth = polar_positions(vertices[:, :2], center)
    radii = np.linalg.norm(vertices[:, :2] - center, axis=1)
    profiles, cervical = [], np.full(len(angles), np.nan)
    proposed = {}
    for i, (angle, height, radial) in enumerate(zip(angles, guide_height, guide_radius, strict=True)):
        eligible = (abs(azimuth - angle) < 0.042) & (abs(radii - radial) < 4.8)
        if np.count_nonzero(eligible) >= 15:
            height = np.clip(np.quantile(vertices[eligible, 2], 0.95), height - 3.0, height + 2.0)
        guide_height[i] = height
        path = facial_profile(poly, center, radius, angle, height, radial, step_mm)
        profiles.append(path)
        if recover_contour and abs(angle) >= 0.90 and len(path) and path[0, 2] - path[-1, 2] <= 4.0:
            extended = continue_over_cusp(poly, center, radius, angle, height, path, step_mm)
            if extended is not None:
                proposed[i] = extended
    if recover_contour:
        profiles = corroborate_recovered_profiles(angles, profiles, proposed, center, previous_trim(angles))
        accepted = [i for i, path in proposed.items() if profiles[i] is path]
        print(f"Connected contour: {len(proposed)} possible continuations, {len(accepted)} corroborated.", flush=True)
    if recover_mesh:
        profiles = recover_on_mesh(poly, scan, center, radius, angles, guide_height, previous_trim(angles), profiles,
                                   step_mm)

    for i, (path, height) in enumerate(zip(profiles, guide_height, strict=True)):
        if len(path) < 2 or path[0, 2] - path[-1, 2] < 7.35 - 1e-6:
            continue
        shape = gaussian_filter1d(np.linalg.norm(path[:, :2] - center, axis=1), 0.56 / step_mm)
        valleys, properties = find_peaks(-shape, prominence=0.27, width=0.70 / step_mm)
        depth = height - path[valleys, 2]
        eligible_valleys = np.flatnonzero((depth >= 4.2) & (depth <= 10.8))
        if len(eligible_valleys):
            strongest = eligible_valleys[np.argmax(properties['prominences'][eligible_valleys])]
            cervical[i] = path[valleys[strongest], 2]

    base = previous_trim(angles)
    reliable = np.zeros(len(angles), dtype=bool)
    for i, level in enumerate(cervical):
        nearby = cervical[max(0, i - 3):i + 4]
        reliable[i] = np.count_nonzero(abs(nearby - level) < 1.45) >= 3
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(guide_radius),
                                    np.diff(angles) * (guide_radius[1:] + guide_radius[:-1]) * 0.5))]
    if limit_orange or fit_guide_ends:
        starts = np.array([path[0, 2] if len(path) else np.nan for path in profiles])
        limits, sources = orange_guide_limits(angles, arc, starts - cervical, reliable)
    if fit_guide_ends:
        level, display_ends, weights = fit_cut_from_guide_ends(arc, base, starts, cervical, reliable, limits)
        print(f"Cut endpoints: {(weights == 1).sum()} supported, {((weights > 0) & (weights < 1)).sum()} tentative, "
              f"{(weights == 0).sum()} excluded from the fit.", flush=True)
        reliable &= weights > 0
    else:
        # Sparse evidence should retain a margin. Blend accepted local shapes
        # with the conservative estimate.
        correction = np.where(reliable, np.maximum(base - (cervical - 2.6), 0), 2.6)
        level = base - gaussian_filter1d(np.clip(correction, 0, 4.5), 2.7)
    bridged = bridge_local_rises(arc, level)
    print(f"Local rises: {(level - bridged > 0.05).sum()} samples lowered, "
          f"up to {(level - bridged).max():.2f} mm.", flush=True)
    # Give supported gingival regions an extra 1 mm of material, tapering
    # the allowance into adjacent sections with weaker evidence.
    allowance = 0.0 if fit_guide_ends else gaussian_filter1d(reliable.astype(float), 2.2)
    level = bridge_local_rises(arc, bridged - allowance)
    facial_line = coherent_yellow_line(poly, center, radius, angles, level, angles, profiles, report=False)
    adjusted = bridge_facial_rises(facial_line, angles, arc, level)
    print(f"Facial profile rises lowered by up to {(level-adjusted).max():.2f} mm.", flush=True)
    level = adjusted
    model = PchipInterpolator(angles, level)

    # Supplement the spaced peaks with a facial trajectory in larger gaps.
    gaps = (theta[1:] - theta[:-1]) * (guide_radius.mean())
    added = [np.linspace(a, b, int(np.ceil(gap / 5.5)) + 1)[1:-1]
             for a, b, gap in zip(theta[:-1], theta[1:], gaps, strict=True)]
    requested = np.sort(np.r_[theta, *added])
    guides, fallback = [], []
    displayed_depths, original_depths, used_sources = [], [], []
    for angle in requested:
        i = int(np.argmin(abs(angles - angle)))
        path = profiles[i]
        bottom = display_ends[i] - 1e-6 if fit_guide_ends else model(angles[i]) - 0.3
        visible = path[path[:, 2] >= bottom]
        if len(visible) >= 2 and visible[0, 2] - visible[-1, 2] >= 2.45 - 1e-6:
            if limit_orange and not fit_guide_ends and not reliable[i]:
                original_depths.append(visible[0, 2] - visible[-1, 2])
                visible = visible[visible[:, 2] >= visible[0, 2] - limits[i]]
                displayed_depths.append(visible[0, 2] - visible[-1, 2])
                used_sources.append(sources[i])
            (guides if reliable[i] else fallback).append(visible)
    if displayed_depths:
        reduction = np.subtract(original_depths, displayed_depths)
        print(f"Orange guide display: {(reduction > 0.05).sum()}/{len(reduction)} shortened; "
              f"maximum depth {max(original_depths):.2f} -> {max(displayed_depths):.2f} mm. "
              f"Limits based on {dict(zip(*np.unique(used_sources, return_counts=True)))}.", flush=True)
    print(f"Automatic facial guides: {len(guides)} supported, {len(fallback)} conservative; "
          f"repeatable transition in {reliable.sum()}/{len(angles)} sections.", flush=True)
    return model, guides, fallback, angles, profiles


def coherent_yellow_line(poly, center, radius, angles, heights, profile_angles, profiles, *, report=True):
    """Keep cut-line intersections on the facial arch instead of jumping to a flap."""
    radial_samples = np.full(len(profile_angles), np.nan)
    profile_heights = np.interp(profile_angles, angles, heights)
    for i, (path, height) in enumerate(zip(profiles, profile_heights, strict=True)):
        if len(path) < 2 or path[0, 2] - path[-1, 2] < 2.45 - 1e-6 or height < path[-1, 2] - 2.0:
            continue
        radial = np.linalg.norm(path[:, :2] - center, axis=1) - 0.21
        radial_samples[i] = np.interp(height, path[::-1, 2], radial[::-1])

    # Fit the U locally from the tracked surface so both sides can keep their
    # own shape. A small, isolated detour cannot pull the reference with it.
    local = np.full_like(radial_samples, np.nan)
    for i in range(len(local)):
        window = radial_samples[max(0, i - 4):i + 5]
        if np.count_nonzero(np.isfinite(window)) >= 3:
            local[i] = np.nanmedian(window)
    known = np.isfinite(local)
    if np.count_nonzero(known) < 8:
        raise ValueError("Too little traced facial surface to check the shape of the cut line.")

    expected = gaussian_filter1d(np.interp(angles, profile_angles[known], local[known]), 1.5)
    supported = np.interp(angles, profile_angles, known.astype(float)) >= 0.5
    points = np.full((len(angles), 3), np.nan)
    relocated = 0
    for i in np.flatnonzero(supported):
        direction = np.array([np.sin(angles[i]), -np.cos(angles[i])])
        height = heights[i]
        hits, _ = poly.ray_trace(np.r_[center + direction * radius, height],
                                np.r_[center + direction * 7.0, height])
        radial = (np.asarray(hits).reshape(-1, 3)[:, :2] - center) @ direction
        if not len(radial):
            continue
        nearest = radial[np.argmin(abs(radial - expected[i]))]
        if abs(nearest - expected[i]) <= 2.5:
            points[i] = np.r_[center + (nearest + 0.21) * direction, height]
            relocated += radial.max() - nearest > 2.5

    # Leave a visible break rather than draw a straight segment across a jump.
    xy_steps = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
    jumps = np.flatnonzero(xy_steps > 2.5)
    residual = abs(np.linalg.norm(points[:, :2] - center, axis=1) - 0.21 - expected)
    points[jumps + (residual[jumps + 1] > residual[jumps])] = np.nan
    unresolved = ~np.isfinite(points[:, 2])
    if report:
        print(f"Arch check: {relocated} ray hits replaced; {unresolved.sum()} samples need review.", flush=True)
    return points


def preview_scan_edge_gaps(scan, center, angles, heights, yellow, anchors, theta):
    """Suggest only connected stretches of the outer scan edge at missing sites."""
    loops = _boundary_loops(scan)
    on_surface = np.flatnonzero(np.isfinite(yellow[:, 2]))
    if not loops or len(on_surface) < 6:
        return []
    vertices = np.asarray(scan.vertices)
    loop = max(loops, key=lambda ids: np.linalg.norm(np.diff(vertices[np.r_[ids, ids[0]]], axis=0), axis=1).sum())
    edge = vertices[np.r_[loop, loop[0]]]
    edge_length = np.linalg.norm(np.diff(edge, axis=0), axis=1)
    arclength = np.r_[0.0, np.cumsum(edge_length)]
    offset = edge[:, :2] - center
    radii = np.linalg.norm(yellow[on_surface, :2] - center, axis=1)
    expected = np.interp(np.arange(len(angles)), on_surface, radii)
    # Project a short local trend past a terminal measurement, instead of
    # assuming the posterior arch has exactly the same width as its neighbor.
    for ids, extent in ((slice(0, 6), slice(0, on_surface[0])),
                        (slice(-6, None), slice(on_surface[-1] + 1, None))):
        slope, _ = np.polyfit(on_surface[ids], radii[ids], 1)
        anchor = on_surface[0] if ids.start == 0 else on_surface[-1]
        points = np.arange(len(angles))[extent]
        expected[extent] = expected[anchor] + np.clip((points - anchor) * slope, -3, 3)

    candidates = {}
    missing = np.flatnonzero(~np.isfinite(yellow[:, 2]))
    for i in missing:
        direction = np.array([np.sin(angles[i]), -np.cos(angles[i])])
        side = offset @ [-direction[1], direction[0]]
        crossing = np.flatnonzero((side[:-1] > 0) != (side[1:] > 0))
        fraction = side[crossing] / (side[crossing] - side[crossing + 1])
        points = edge[crossing] + fraction[:, None] * (edge[crossing + 1] - edge[crossing])
        radial = (points[:, :2] - center) @ direction
        height_delta = points[:, 2] - heights[i]
        crown = np.interp(angles[i], theta, anchors[:, 2])
        valid = ((abs(radial - expected[i]) <= 3.5) & (height_delta >= -2.5) & (height_delta <= 3.6)
                 & (crown - points[:, 2] >= 6.5))
        points[:, :2] += 0.24 * direction
        candidates[i] = (points[valid], (arclength[crossing] + fraction * edge_length[crossing])[valid],
                         (abs(radial - expected[i]) + 0.6 * abs(height_delta))[valid])

    def trace(start, indexes):
        points, accepted = [yellow[start]], []
        last_arc = None
        for i in indexes:
            options, positions, costs = candidates[i]
            distance = np.linalg.norm(options - points[-1], axis=1)
            keep = distance <= (2.55 if last_arc is None else 2.35)
            if last_arc is not None:
                arc_distance = abs(positions - last_arc)
                keep &= np.minimum(arc_distance, arclength[-1] - arc_distance) <= 3.4
            available = np.flatnonzero(keep)
            if not len(available):
                break
            best = available[np.argmin(costs[available] + distance[available])]
            points.append(options[best])
            accepted.append(i)
            last_arc = positions[best]
        return accepted, points

    previews, filled = [], 0
    for group in np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1):
        if not len(group):
            continue
        left, right = group[0] - 1, group[-1] + 1
        forward, path = trace(left, group) if left >= 0 else ([], [])
        if len(forward) == len(group) and right < len(angles) and np.linalg.norm(path[-1] - yellow[right]) <= 2.55:
            previews.append(np.asarray([*path, yellow[right]]))
            filled += len(group)
            continue
        if len(forward) == len(group) and right < len(angles):
            # The last edge sample failed to join the verified line at this end.
            forward, path = forward[:-1], path[:-1]
        backward, reverse_path = trace(right, group[::-1]) if right < len(angles) else ([], [])
        if len(backward) == len(group) and left >= 0 and np.linalg.norm(reverse_path[-1] - yellow[left]) <= 2.55:
            previews.append(np.asarray([*reverse_path, yellow[left]]))
            filled += len(group)
            continue
        available = max(len(group) - len(forward) - (1 if left >= 0 and right < len(angles) else 0), 0)
        backward = backward[:available]
        if forward:
            previews.append(np.asarray(path))
        if backward:
            previews.append(np.asarray(reverse_path[:len(backward) + 1]))
        filled += len(forward) + len(backward)
    print(f"Scan-edge preview: {filled}/{len(missing)} gap samples suggested from the connected boundary.", flush=True)
    return previews


def add_visible_lines(plot, path, color, width):
    cuts = np.flatnonzero(~np.all(np.isfinite(path), axis=1))
    for chunk in np.split(path, cuts):
        vertices = chunk[np.all(np.isfinite(chunk), axis=1)]
        if len(vertices) >= 2:
            plot.add_mesh(pv.lines_from_points(vertices), color=color, line_width=width)


def trim_scan(scan, reference, anchors, center, theta, line_height, *, local_level=None):
    poly = surface(scan)
    vertices = np.asarray(scan.vertices)
    angles = polar_positions(vertices[:, :2], center)
    # Clamp beyond the illustrated posterior ends rather than extrapolating
    # the anterior interpolator across the back of the scan.
    level = line_height(np.clip(angles, theta[0], theta[-1]))
    if local_level is not None:
        level = local_level(vertices[:, :2], level)
    poly.point_data["above_trim"] = vertices[:, 2] - level
    cut = poly.clip_scalar(scalars="above_trim", value=0.0, invert=False).triangulate()
    if not cut.n_cells:
        raise ValueError("The proposed cut removed the whole scan.")
    mesh = trimesh.Trimesh(
        np.asarray(cut.points), cut.faces.reshape(-1, 4)[:, 1:],
        process=True, validate=True,
    )
    parts = sorted(mesh.split(only_watertight=False, repair=False), key=lambda p: p.area, reverse=True)
    if not parts:
        raise ValueError("No connected scan remains after the cut.")
    for part in parts[1:]:
        if part.area <= parts[0].area * 0.025:
            continue
        points = np.asarray(part.vertices)
        angle = np.clip(polar_positions(points[:, :2], center), theta[0], theta[-1])
        rise = float(np.max(points[:, 2] - line_height(angle)))
        print(f"Detached island: area {part.area:.2f} mm2; height above cut {rise:.2f} mm; "
              f"center {part.centroid.round(2)}.", flush=True)
        if rise > 2.8:
            samples = points[::max(1, len(points) // 900)]
            _, closest = surface(reference).find_closest_cell(samples, return_closest_point=True)
            overlap = float(np.mean(np.linalg.norm(samples - closest, axis=1) < 0.6))
            anchor_distance = float(np.min(np.linalg.norm(
                samples[:, None, :2] - anchors[None, :, :2], axis=2
            )))
            print(f"Island reference overlap: {overlap:.1%}; nearest crown guide: {anchor_distance:.2f} mm.", flush=True)
            if overlap > 0.08 or anchor_distance < 5.0:
                raise ValueError("The cut disconnected a substantial part near the protected scan.")
    main = parts[0]
    removed = sum(part.area for part in parts[1:])
    print(f"Trimmed scan: one main component; removed {len(parts)-1} islands ({removed:.2f} mm2).", flush=True)
    return main


def render_views(poly, reference, yellow, strokes, output, *, trimmed=False, uncertain=(), scan_edges=()):
    plot = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1440, 650))
    focus = reference.bounds.mean(axis=0)
    line_height = yellow[np.isfinite(yellow[:, 2]), 2]
    if len(line_height):
        focus[2] = line_height.mean() + 6
    for col, direction in enumerate(([-82, -48, 19], [82, -48, 19])):
        plot.subplot(0, col)
        plot.set_background("#dde4eb")
        plot.add_mesh(poly, color="#777c83", smooth_shading=True)
        if not trimmed:
            for stroke in strokes:
                add_visible_lines(plot, stroke, "#fc474c", 3)
            for stroke in uncertain:
                add_visible_lines(plot, stroke, "#ff982f", 3)
            add_visible_lines(plot, yellow, "#ffe500", 4)
            for segment in scan_edges:
                add_visible_lines(plot, segment, "#51ece2", 5)
        plot.add_text("Left view" if col == 0 else "Right view", color="#1c2834", font_size=14)
        legend = "Red: estimated guides  |  Yellow: proposed cut"
        if uncertain:
            legend = "Red: supported  |  Orange: low confidence  |  Yellow: proposed cut"
        if scan_edges:
            legend = "Orange: guides  |  Yellow: proposed cut  |  Cyan: existing edge"
        plot.add_text("Trimmed scan" if trimmed else legend,
                      position="lower_left", color="#1c2834", font_size=11)
        plot.camera_position = (focus + direction, focus, [0, 0, 1])
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = max(37, float(np.max(reference.extents[:2])) * 0.58)
        plot.reset_camera_clipping_range()
    plot.screenshot(output)
    plot.close()


def face_front(reference):
    peaks = crown_samples(reference)
    x = peaks[:, 0]
    q1, lo, hi, q3 = np.quantile(x, [0.25, 0.35, 0.65, 0.75])
    front = np.median(peaks[(x >= lo) & (x <= hi), 1])
    ends = np.median(peaks[(x <= q1) | (x >= q3), 1])
    return trimesh.transformations.rotation_matrix(np.pi if front > ends else 0, [0, 0, 1])


def marked_left_trim(xy, level):
    """Recover the upper red stroke from the registered frontal comparison."""
    x, y = xy.T
    marked_x = np.array([-31.69, -26.75, -22.53, -18.31, -14.08, -9.86, -5.64, -2.27])
    marked_up = np.array([-5.02, -4.73, -4.73, -4.79, -5.20, -5.62, -5.74, -6.40])
    # World height from the orthographic view used for the user's annotation.
    up = PchipInterpolator(marked_x, marked_up)(np.clip(x, marked_x[0], marked_x[-1]))
    marked_z = -5 + (up - (y + 15.86228) * 5 / np.hypot(92, 5)) * np.hypot(92, 5) / 92
    fade = np.clip(np.minimum(x - marked_x[0], marked_x[-1] - x) / 2.0, 0, 1)
    outer_front = 1 - np.clip((y - 3.0) / 7.0, 0, 1)
    return level + fade * outer_front * np.clip(marked_z - level, 0, 2.6)


def front_view_ray(poly, reference, focus, pixel, view=0):
    camera_offset = np.array([-82.0 if view == 0 else 82.0, -48.0, 19.0])
    outward = camera_offset / np.linalg.norm(camera_offset)
    right = np.cross(-outward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(outward, right)
    scale = 2 * max(37, np.max(reference.extents[:2]) * 0.58) / 650
    point = focus + ((pixel[0] - 360) * right + (325 - pixel[1]) * up) * scale
    hit, _ = poly.ray_trace(point + outward * 125, point - outward * 125, first_point=True)
    return np.array(hit).reshape(3) if len(hit) else None


def register_marked_guides(poly, reference, center, focus, trim_height, marks):
    paths, crowns, targets = [], [], []
    for view, x1, y1, x2, y2 in marks:
        view = int(view)
        path = np.full((28, 3), np.nan)
        for i, pixel in enumerate(np.linspace((x1, y1), (x2, y2), len(path))):
            hit = front_view_ray(poly, reference, focus, pixel, view)
            if hit is not None:
                path[i] = hit
        visible = np.flatnonzero(np.isfinite(path[:, 2]))
        if len(visible) < 22 or visible[0] > 3 or visible[-1] < len(path) - 4:
            raise ValueError("A marked guide could not be followed over the scan surface.")
        crown, base = path[visible[[0, -1]]]
        angle = polar_positions(base[None, :2], center)[0]
        lower_by = float(np.clip(trim_height(angle) - base[2], 0, 4.0))
        targets.append((angle, lower_by))
        crowns.append(crown)
        camera = np.array([-82.0 if view == 0 else 82.0, -48.0, 19.0])
        paths.append(path + 0.25 * camera / np.linalg.norm(camera))
        print(f"Registered marked guide: vertical span {crown[2]-base[2]:.2f} mm; "
              f"local cut lowered by {lower_by:.2f} mm.", flush=True)
    return paths, np.asarray(crowns), np.asarray(targets)


def main(argv=None, *, oriented_scan=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--cut", action="store_true", help="Apply the slightly lower anterior trim and export it.")
    parser.add_argument("--retain-front-mm", type=float, default=0.0, help="Extra anterior scan material to retain.")
    parser.add_argument("--balance-front", action="store_true", help="Balance the two marked sides in the front view.")
    parser.add_argument("--marked-band", action="store_true", help="Reproduce the marked excess band on upper jaw 335.")
    parser.add_argument("--lower-blue-guides", action="store_true", help="Use the three user-marked guides on lower jaw 215.")
    parser.add_argument("--automatic-facial-guides", action="store_true", help="Estimate gingival transitions from the original scan surface.")
    parser.add_argument("--facial-step-mm", type=float, choices=(0.25, 0.35), default=0.35,
                        help="Vertical sampling step for automatic facial traces.")
    parser.add_argument("--recover-facial-contour", action="store_true",
                        help="Experimentally resume an interrupted posterior trace on a connected section.")
    parser.add_argument("--recover-facial-mesh", action="store_true",
                        help="Experimentally resume an interrupted posterior trace across connected scan faces.")
    parser.add_argument("--limit-orange-guides", action="store_true",
                        help="Limit displayed uncertain guides using robust nearby trace depths.")
    parser.add_argument("--fit-trim-from-guide-ends", action="store_true",
                        help="First locate guide endpoints, then fit the proposed cut under supported endpoints.")
    parser.add_argument("--preview-scan-edge-gaps", action="store_true",
                        help="Show connected existing scan edges at gaps in the proposed line.")
    parser.add_argument("--marked-guide", nargs=5, type=float, action="append", default=[],
                        metavar=("VIEW", "X1", "Y1", "X2", "Y2"),
                        help="Match a marked guide in the previous preview, using panel-relative pixels and view 0 or 1.")
    parser.add_argument("--reference", type=Path, help="Intermediate reference from the same original scan.")
    parser.add_argument("--prefix", help="Output basename for a new trial.")
    args = parser.parse_args(argv)
    if args.automatic_facial_guides and (args.lower_blue_guides or args.marked_guide or args.marked_band):
        parser.error("Automatic facial guides cannot be combined with manually marked guides.")
    if args.preview_scan_edge_gaps and (not args.automatic_facial_guides or args.cut):
        parser.error("Scan edge gaps are displayed in the experimental automatic preview only.")
    folder = Path("make_solid_trial")
    reference = trimesh.load_mesh(args.reference or folder / "UpperJaw_335_staging.ply")
    rotation, _, _ = partial_rotation(reference)
    if args.reference:
        rotation = face_front(reference) @ rotation
    reference.apply_transform(rotation)
    center = reference.bounds[0, :2] + np.array([0.5, 0.53]) * reference.extents[:2]
    anchors, theta = landmark_candidates(reference, center)
    # Keep the earlier landmarks for the manually registered lower-jaw view.
    if args.reference and not args.lower_blue_guides:
        anchors, theta = reject_lateral_low_guides(anchors, theta, center)
    # Extra front clearance because this trial estimates crown length from
    # geometry and has not measured individual gingival margins.
    drop = 8.6 + 1.9 * np.exp(-((theta / 0.95) ** 2))
    baseline = median_filter(anchors[:, 2], size=3, mode="nearest") - drop
    prior_line = PchipInterpolator(theta, baseline)

    def anterior_extension(angle):
        distance = np.clip((np.abs(angle) - 0.72) / (1.20 - 0.72), 0, 1)
        extension = 1.2 * (1 - distance**2 * (3 - 2 * distance))
        if args.cut or args.reference:
            front = np.clip((np.abs(angle) - 0.62) / 0.38, 0, 1)
            extension += (0.5 + args.retain_front_mm) * (1 - front**2 * (3 - 2 * front))
        if args.balance_front:
            # From a frontal camera looking along +Y, +X is screen right.
            right = np.maximum(1 - ((angle - 0.56) / 0.37)**2, 0)**2
            left = np.maximum(1 - ((angle + 0.52) / 0.37)**2, 0)**2
            extension += (1.25 if args.marked_band else 0.7) * right - 0.5 * left
        return extension

    marked_targets = np.empty((0, 2))

    def trim_height(angle):
        level = prior_line(angle) - anterior_extension(angle)
        if len(marked_targets):
            locations, amounts = marked_targets.T
            # Let neighboring corrections overlap so the proposed cut does not
            # rise sharply in between two marked teeth.
            offsets = (np.asarray(angle)[..., None] - locations) / 0.28
            level = level - np.max(amounts * np.exp(-(offsets**2)), axis=-1)
        return level

    yellow_at_anchor = baseline - anterior_extension(theta)
    print(f"{len(theta)} tentative crown landmarks. Front lowered by up to {anterior_extension(0):.1f} mm.", flush=True)

    if oriented_scan is None:
        pipeline = DentalModelPipeline()
        raw = pipeline.load(args.source)
        scan = pipeline.orient(pipeline.clean(raw, ModelSettings()))
    else:
        scan = oriented_scan.copy()
    scan.apply_transform(rotation)
    poly = surface(scan)
    manual = []
    marked_pixels = ((537.8, 298.8), (520.6, 307.6), (222.2, 332.4))
    if args.lower_blue_guides:
        # The pixels were registered against the left panel of the previous
        # preview, whose line included the full trial's anterior allowance.
        previous_angles = np.linspace(theta[0], theta[-1], 165)
        prior_focus = np.r_[reference.bounds.mean(axis=0)[:2],
                            np.mean(trim_height(previous_angles)) + 6]
        for pixel in marked_pixels:
            hit = front_view_ray(poly, reference, prior_focus, pixel)
            if hit is None:
                raise ValueError("A user-marked crown guide could not be located on the scan.")
            manual.append(hit)
        manual = np.asarray(manual)
        marked_theta = polar_positions(manual[:, :2], center)
        keep = np.min(abs(theta[:, None] - marked_theta[None, :]), axis=1) > 0.055
        keep &= anchors[:, 2] >= median_filter(anchors[:, 2], size=3, mode="nearest") - 4.0
        anchors = np.vstack((anchors[keep], manual))
        theta = np.r_[theta[keep], marked_theta]
        order = np.argsort(theta)
        anchors, theta = anchors[order], theta[order]
        drop = 8.6 + 1.9 * np.exp(-((theta / 0.95) ** 2))
        baseline = np.minimum(median_filter(anchors[:, 2], size=3, mode="nearest") - drop,
                              anchors[:, 2] - 6.8)
        prior_line = PchipInterpolator(theta, baseline)
        yellow_at_anchor = trim_height(theta)
        print(f"Added {len(manual)} registered crown guides; rebuilt line from {len(theta)} guides.", flush=True)

    marked_paths = []
    if args.marked_guide:
        if args.lower_blue_guides or any(mark[0] not in (0, 1) for mark in args.marked_guide):
            parser.error("Marked guides require view 0 or 1 and cannot be combined with --lower-blue-guides.")
        previous_angles = np.linspace(theta[0], theta[-1], 165)
        prior_focus = np.r_[reference.bounds.mean(axis=0)[:2], np.mean(trim_height(previous_angles)) + 6]
        marked_paths, manual, marked_targets = register_marked_guides(
            poly, reference, center, prior_focus, trim_height, args.marked_guide,
        )
        yellow_at_anchor = trim_height(theta)

    radius = float(np.linalg.norm(scan.vertices[:, :2] - center, axis=1).max() + 2)
    uncertain_paths = []
    if args.automatic_facial_guides:
        trim_height, automatic_paths, uncertain_paths, profile_angles, profiles = automatic_trim_profile(
            poly, scan, center, radius, anchors, theta, trim_height, step_mm=args.facial_step_mm,
            recover_contour=args.recover_facial_contour, recover_mesh=args.recover_facial_mesh,
            limit_orange=args.limit_orange_guides, fit_guide_ends=args.fit_trim_from_guide_ends,
        )
        yellow_at_anchor = trim_height(theta)
    angles = np.linspace(theta[0], theta[-1], 165)
    heights = trim_height(angles)
    edge_preview = []
    if args.automatic_facial_guides:
        yellow = coherent_yellow_line(poly, center, radius, angles, heights, profile_angles, profiles)
        if args.preview_scan_edge_gaps:
            edge_preview = preview_scan_edge_gaps(scan, center, angles, heights, yellow, anchors, theta)
    else:
        yellow = np.asarray([
            sections(poly, center, radius, angle, [level])[0]
            for angle, level in zip(angles, heights, strict=True)
        ])
    strokes = [
        sections(poly, center, radius, angle, np.linspace(p[2] - 0.45, level, 20))
        for angle, p, level in zip(theta, anchors, yellow_at_anchor, strict=True)
        if not len(marked_targets) or np.min(abs(angle - marked_targets[:, 0])) > 0.12
    ]
    if args.automatic_facial_guides:
        strokes = automatic_paths
    strokes.extend(marked_paths)
    if args.lower_blue_guides:
        for pixel in marked_pixels:
            path = []
            for py in np.linspace(pixel[1], pixel[1] + 108, 34):
                hit = front_view_ray(poly, reference, prior_focus, (pixel[0], py))
                if hit is None:
                    if path:
                        break
                    continue
                theta_here = polar_positions(hit[None, :2], center)[0]
                if len(path) > 1 and hit[2] < trim_height(np.clip(theta_here, theta[0], theta[-1])):
                    break
                toward_camera = np.array([-82.0, -48.0, 19.0])
                path.append(hit + 0.25 * toward_camera / np.linalg.norm(toward_camera))
            if len(path) > 1:
                strokes.append(np.asarray(path))
    samples = int(np.all(np.isfinite(yellow), axis=1).sum())
    if samples < 100 and (args.cut or not args.automatic_facial_guides):
        raise ValueError("Too little of the proposed outer trim line intersects the scan.")
    if samples < 100:
        print("Insufficient supported cut-line coverage. Rendering a diagnostic preview for review.", flush=True)
    print(f"Yellow line sampled at {samples}/{len(angles)} sites on the uncut scan.", flush=True)
    if args.prefix and not args.marked_band:
        render_views(poly, reference, yellow, strokes, folder / f"{args.prefix}_red_yellow.png",
                     uncertain=uncertain_paths, scan_edges=edge_preview)
        clearance = float(np.min(anchors[:, 2] - yellow_at_anchor))
        if len(marked_targets):
            manual_angles = polar_positions(manual[:, :2], center)
            clearance = min(clearance, float(np.min(manual[:, 2] - trim_height(manual_angles))))
        print(f"Minimum guide-to-trim clearance: {clearance:.2f} mm.", flush=True)
        if args.cut and clearance < 6.5:
            raise ValueError(f"The estimated crown clearance is too small at one guide ({clearance:.2f} mm).")

    if args.cut:
        result = trim_scan(
            scan, reference, anchors, center, theta, trim_height,
            local_level=marked_left_trim if args.marked_band else None,
        )
        if args.prefix:
            name = f"{args.prefix}_cut"
        elif args.balance_front:
            name = "UpperJaw_335_balanced_front_cut"
        elif args.retain_front_mm:
            name = "UpperJaw_335_anterior_plus_1_cut"
        else:
            name = "UpperJaw_335_anterior_adjusted_cut"
        out = folder / f"{name}.stl"
        payload = result.export(file_type="stl")
        reloaded = trimesh.load_mesh(BytesIO(payload), file_type="stl")
        if reloaded.body_count != 1 or reloaded.is_empty:
            raise ValueError("The exported trim is not a single connected scan.")
        vertices = np.asarray(scan.vertices)
        angles = polar_positions(vertices[:, :2], center)
        front = (np.abs(angles) < 1.0) & (vertices[:, 2] > trim_height(angles) + 3.0)
        verify_protected_surface(vertices[front], reloaded)
        if args.reference:
            # Also check putative occlusal surfaces on both posterior arms.
            protected_anchors = np.vstack((anchors, manual)) if len(marked_targets) else anchors
            distance, index = cKDTree(protected_anchors[:, :2]).query(vertices[:, :2])
            crowns = (distance < 4) & (vertices[:, 2] > protected_anchors[index, 2] - 3.0)
            verify_protected_surface(vertices[crowns], reloaded)
        out.write_bytes(payload)
        poly = surface(reloaded)
        print(f"Verified connected STL and {front.sum()} anterior scan samples: {out.resolve()}", flush=True)

    if args.prefix and not args.cut:
        return
    screenshot = (
        f"{name}.png" if args.cut
        else "UpperJaw_335_red_yellow_lower_anterior_preview.png"
    )
    render_views(poly, reference, yellow, strokes, folder / screenshot, trimmed=args.cut)


if __name__ == "__main__":
    main()
