"""Join each printable jaw to its own articulator half."""

from io import BytesIO

import numpy as np
import trimesh

from .catalog import validate_final_stl
from .manifold_mesh import as_manifold


def connector_axes(connector):
    _, vectors = np.linalg.eigh(np.cov(connector.vertices[:, :2].T))
    depth = np.r_[vectors[:, 0], 0.]
    # On the supplied connector the round hinge sits on the negative-depth
    # side, and the broad flanges on the positive-depth side.
    if depth[1] > 0:
        depth = -depth
    up = np.array([0., 0., 1.])
    return np.column_stack((np.cross(depth, up), depth, up))


def connector_placement(connector, anchors, jaw_centers, jaw_bounds=None):
    """Fit across both rear ends using the printable base as the up plane."""
    points = np.asarray(anchors, dtype=float)
    center = points.mean(axis=0)
    up = np.array([0., 0., 1.])
    across = points[1] - points[0]
    across[2] = 0.
    width = np.linalg.norm(across)
    if width < 5.:
        raise ValueError("Choose the left and right ends of the rear wall on the same jaw.")
    across /= width
    outward = np.cross(up, across)
    jaw_centers = np.asarray(jaw_centers)
    if outward @ (center - jaw_centers.mean(axis=0)) < 0:
        outward *= -1
        across *= -1
    source_frame = connector_axes(connector)
    target_frame = np.column_stack((across, outward, up))
    halves = connector.split(only_watertight=False)
    if len(halves) != 2:
        raise ValueError("The articulator must contain two parts.")
    source_span = abs(halves[0].center_mass[2] - halves[1].center_mass[2])
    if source_span < 1e-5:
        raise ValueError("Could not determine the spacing of the articulator halves.")
    span = abs(jaw_centers[0, 2] - jaw_centers[1, 2])
    if span < 1.:
        raise ValueError("The jaw pair is not separated vertically. Check the bite alignment.")
    source_width = np.ptp(np.quantile(connector.vertices @ source_frame[:, 0], [.04, .96]))
    matrix = np.eye(4)
    z_scale = span / source_span
    if jaw_bounds is not None:
        base_low, base_high = np.asarray(jaw_bounds, dtype=float)
        z_scale = (base_high - base_low) / connector.extents[2]
    matrix[:3, :3] = target_frame @ np.diag([(width + 2.) / source_width, 1., z_scale]) @ source_frame.T
    source_center = (halves[0].center_mass + halves[1].center_mass) * .5
    depth = source_frame[:, 1]
    inner = np.quantile(connector.vertices @ depth, .12)
    source_center += depth * (inner - source_center @ depth)
    if jaw_bounds is None:
        center[2] += (jaw_centers[1, 2] - jaw_centers[0, 2]) * .5
    else:
        center[2] = (base_low + base_high) * .5
        source_center[2] = connector.bounds[:, 2].mean()
    matrix[:3, 3] = center - outward * .8 - matrix[:3, :3] @ source_center
    return matrix


def connector_hinge(connector, transform):
    frame = connector_axes(connector)
    points = connector.vertices @ frame
    middle = (points[:, 2].min() + points[:, 2].max()) * .5
    side = (points[:, 1] > np.quantile(points[:, 1], .78)) & (np.abs(points[:, 2] - middle) < 5.)
    section = points[side, 1:]
    depth, height = (np.quantile(section, .5, axis=0) if len(section) else
                     (np.quantile(points[:, 1], .85), middle))
    pivot = frame @ np.array([np.median(points[:, 0]), depth, height])
    direction = transform[:3, :3] @ frame[:, 0]
    return trimesh.transform_points([pivot], transform)[0], direction / np.linalg.norm(direction)


def engrave_connector(connector, text, *, text_height=1.6, depth=.22, font="Arial", autofit=True, upper_half=True, base=None):
    """Engrave one solid half on a broad outer face away from the hinge."""
    from .engraving import engrave_name

    frame = connector_axes(connector)
    halves = sorted(connector.split(only_watertight=False), key=lambda half: half.center_mass[2], reverse=True)
    if len(halves) != 2:
        raise ValueError("The articulator must have two separate halves.")
    index = 0 if upper_half else 1
    source_halves = (halves if base is None else
                     sorted(base.split(only_watertight=False), key=lambda half: half.center_mass[2], reverse=True))
    part = source_halves[index]
    if not text:
        halves[index] = part
        return trimesh.util.concatenate(halves)
    normal = frame[:, 1]
    centers = part.triangles_center
    errors = []
    for direction in (normal, -normal):
        exterior = (centers[:, 2] - part.center_mass[2]) * (1 if upper_half else -1)
        faces = (part.face_normals @ direction > .95) & (exterior > 0)
        if not faces.any():
            continue
        center = np.average(centers[faces], axis=0, weights=part.area_faces[faces])
        # The averaged height and width pick the patch center. Snap the depth
        # to its outermost near-parallel face so the cutter enters the wall.
        center += direction * (np.max(centers[faces] @ direction) - center @ direction)
        try:
            engraved = engrave_name(
                part, text, text_height=text_height, depth=depth, font=font, autofit=autofit, freehand=True,
                manual_placement=(center, direction, np.array([0., 0., 1.])),
            )
        except (ValueError, RuntimeError) as error:
            errors.append(str(error))
            continue
        halves[index] = engraved
        return trimesh.util.concatenate(halves)
    raise ValueError("The text did not fit an outer articulator wall." + (f" {errors[0]}" if errors else ""))


def export_pair_geometry(upper, lower, connector=None, *, partner_output_transform=None):
    jaws = (upper, lower)
    if connector is not None:
        halves = sorted(connector.split(only_watertight=False), key=lambda part: part.center_mass[2], reverse=True)
        if len(halves) != 2 or not all(part.is_volume for part in halves):
            raise ValueError("The articulator must contain two closed parts.")
        jaw_solids = [as_manifold(jaw) for jaw in jaws]
        parts = [as_manifold(half) for half in halves]
        overlap = np.array([[(jaw ^ part).volume() for part in parts] for jaw in jaw_solids])
        assignment = (0, 1) if np.trace(overlap) >= np.trace(overlap[:, ::-1]) else (1, 0)
        if any(overlap[i, j] <= 1e-5 for i, j in enumerate(assignment)):
            raise ValueError("Move the articulator so each half overlaps its own jaw.")
        if any(overlap[i, 1 - j] > 1e-5 for i, j in enumerate(assignment)):
            raise ValueError("An articulator half overlaps the opposite jaw. Adjust the connector before export.")
        joined = []
        for jaw, index in zip(jaw_solids, assignment, strict=True):
            result = (jaw + parts[index]).to_mesh64()
            joined.append(trimesh.Trimesh(result.vert_properties[:, :3], result.tri_verts, process=False))
        jaws = joined
    if partner_output_transform is not None:
        partner = jaws[1].copy()
        partner.apply_transform(partner_output_transform)
        jaws = jaws[0], partner
    output = tuple(mesh.export(file_type="stl") for mesh in jaws)
    for data in output:
        validate_final_stl(BytesIO(data))
    return output
