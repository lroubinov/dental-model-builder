"""Optional rear brace and an inclined, separate STL for upright printing."""

import numpy as np
from shapely import get_parts
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
import trimesh

from .catalog import validate_final_mesh
from .engraving import cutter_mesh, layer_polygons, text_outline
from .manifold_mesh import as_manifold
from .printable_edit import printable_edit_at_stl_precision


def rear_bar(mesh, anchors, *, depth, height, offset, overlap=1.5, lateral=0., level_ends=False):
    points = np.asarray(anchors, dtype=float)
    across = points[1] - points[0]
    if np.linalg.norm(across[:2]) < max(6., depth):
        raise ValueError("Choose one point on each rear end of the arch.")
    if not level_ends:
        across[2] = 0.
    span = np.linalg.norm(across)
    across /= span
    up = np.array([0., 0., 1.])
    inward = np.cross(up, across)
    inward /= np.linalg.norm(inward)
    middle = points.mean(axis=0)
    if np.dot(mesh.bounds.mean(axis=0) - middle, inward) < 0:
        across *= -1
        inward *= -1
    origin = middle - offset * inward + lateral * across
    frame = np.eye(4)
    frame[:3, :3] = np.column_stack((across, inward, np.cross(across, inward)))
    frame[:3, 3] = origin
    length = span + 2 * overlap
    bar = trimesh.creation.box(extents=[length, depth, height], transform=frame)
    if bar.bounds[0, 2] < mesh.bounds[0, 2] - 1e-5:
        raise ValueError("The bar reaches below the current base. Pick higher points or reduce its height.")
    return bar, frame


def _checked_mesh(solid, model_type=None):
    raw = solid.to_mesh64()
    mesh = trimesh.Trimesh(raw.vert_properties[:, :3], raw.tri_verts, process=False)
    return validate_final_mesh(printable_edit_at_stl_precision(mesh, closed=True), model_type)


def bar_lettering_plan(bar, frame, text, font, letter_height, letter_depth, *, autofit=True):
    local = bar.copy().apply_transform(np.linalg.inv(frame))
    length, depth, height = local.extents
    return _lettering_plan(text, font, letter_height, letter_depth, autofit, length, height, depth - 0.55)


def _lettering_plan(text, font, letter_height, letter_depth, autofit, length, height, cap_depth):
    shape = text_outline(text, font)
    x0, y0, x1, y1 = shape.bounds
    cap_height = min(height - 0.7, (length - 3.5) * (y1 - y0) / (x1 - x0))
    if cap_height < 1.05 or cap_depth < 0.05:
        raise ValueError(f"This name needs a larger bar. Current maximum text height is {max(0., cap_height):.2f} mm.")
    if autofit:
        letter_height = min(letter_height, cap_height)
        letter_depth = min(letter_depth, cap_depth)
    if not 1.05 <= letter_height <= cap_height or not 0.05 <= letter_depth <= cap_depth:
        raise ValueError(f"The bar fits up to {cap_height:.2f} mm text height and {cap_depth:.2f} mm engraving depth. "
                         "Turn on Auto-fit or adjust these values.")
    return shape, letter_height, letter_depth


def support_lettering(bar, frame, text, font, letter_height, letter_depth, *, autofit=True, foot=None):
    """Use the same glyphs and surface frame for the visible preview and the cut."""
    if foot is None:
        shape, height, depth = bar_lettering_plan(bar, frame, text, font, letter_height, letter_depth, autofit=autofit)
        outward, up = -frame[:3, 1], frame[:3, 2]
        center = bar.centroid + outward * bar.copy().apply_transform(np.linalg.inv(frame)).extents[1] / 2
        across = frame[:3, 0]
    else:
        points = np.asarray(foot.vertices)
        top = float(foot.bounds[1, 2])
        low, high = points[np.isclose(points[:, 2], 0)], points[np.isclose(points[:, 2], top)]
        a = np.array([foot.bounds[:, 0].mean(), low[:, 1].min(), 0.])
        b = np.array([a[0], high[:, 1].min(), top])
        rise = np.linalg.norm(b - a)
        across = np.array([1., 0., 0.])
        up = (b - a) / rise
        outward = np.cross(across, up)
        center = (a + b) / 2
        shape, height, depth = _lettering_plan(
            text, font, letter_height, letter_depth, autofit, foot.extents[0], rise,
            min(0.85, 0.30 / max(abs(outward[2]), 1e-6)),
        )
    cutter = cutter_mesh(shape, height, depth)
    plane = np.eye(4)
    plane[:3, :3] = np.column_stack((across, up, outward))
    plane[:3, 3] = center - up * height / 2
    points = np.asarray(cutter.vertices)
    outside = np.isclose(points[:, 2], depth + 0.48)
    marked = cutter.faces[outside[cutter.faces].all(axis=1)]
    overlay_points = points.copy()
    overlay_points[:, 2] = 0.035
    preview = trimesh.Trimesh(trimesh.transform_points(overlay_points, plane), marked, process=False)
    preview.remove_unreferenced_vertices()
    plane[:3, 3] -= depth * outward
    cutter.apply_transform(plane)
    return cutter, preview, height, depth


def _standing_foot(box, depth, length):
    ymin, ymax = box.bounds[:, 1]
    cy, cz = box.bounds.mean(axis=0)[1:]
    rise = cz - 0.15
    if rise > 9:
        raise ValueError("The bar is too far from the low end after tilting. Adjust the points or the angle.")
    if rise < 0.2:
        raise ValueError("The standing foot needs a bar above the print plane.")
    half = max(depth / 2, min(ymax - cy, cy - ymin) + 1.)
    tip = min(half - 0.4, (ymax - ymin) / 4)
    profile = Polygon([(cy - half, 0), (cy + half, 0), (cy + tip, rise), (cy - tip, rise)])
    foot = trimesh.creation.extrude_polygon(profile, length, engine="earcut")
    foot.vertices = np.asarray(foot.vertices)[:, [2, 0, 1]] - [length / 2, 0, 0]
    return foot


def standing_bed_transform(mesh, frame, tilt, bar=None):
    transform = trimesh.transformations.rotation_matrix(np.deg2rad(90. - tilt), [1., 0., 0.]) @ np.linalg.inv(frame)
    height_axis = transform[2, :3]
    lowest = (mesh.vertices @ height_axis).min()
    if bar is not None:
        lowest = min(lowest, (bar.vertices @ height_axis).min())
    transform[2, 3] = -lowest
    return transform


def standing_placement(mesh, bar, frame, tilt, foot_depth):
    """Return the exact bed transform and foot used by preview and export."""
    transform = standing_bed_transform(mesh, frame, tilt, bar)
    box = bar.copy().apply_transform(transform)
    length = bar.copy().apply_transform(np.linalg.inv(frame)).extents[0]
    return transform, _standing_foot(box, foot_depth, length)


def standing_foot_metrics(foot, center):
    points = np.asarray(foot.vertices)
    contact = MultiPoint(points[np.abs(points[:, 2]) < 1e-5, :2]).convex_hull
    projected_center = Point(center[:2])
    clearance = contact.boundary.distance(projected_center)
    return float(contact.area), float(clearance if contact.covers(projected_center) else -clearance)


def automatic_rear_anchors(mesh, height):
    """Sample the material at the two ends of the printable arch."""
    from shapely.affinity import affine_transform
    from experiments.crown_cut_line_preview import face_front

    rotation = np.asarray(mesh.metadata.get("engraving_rear_rotation", []))
    if rotation.shape != (2, 2):
        rotation = face_front(mesh)[:2, :2].T
    z = mesh.bounds[0, 2] + height / 2 + 0.65
    if z >= mesh.bounds[1, 2]:
        raise ValueError("The model is too short for the chosen rear bar height.")
    def cross_section(level):
        section = Polygon()
        for ring in layer_polygons(mesh, level):
            section = section.symmetric_difference(ring)
        return affine_transform(section, (*rotation.T.ravel(), 0., 0.))

    def horizontal_parts(material, y):
        xmin, _, xmax, _ = material.bounds
        line = LineString([(xmin - 1, y), (xmax + 1, y)])
        return [part for part in get_parts(material.intersection(line))
                if part.geom_type == "LineString" and part.length >= 0.6]

    material = cross_section(z)
    xmin, ymin, xmax, ymax = material.bounds
    mid = (xmin + xmax) / 2
    for distance in (0.65, 1.6, 3.2):
        y = ymax - distance
        if y < ymin + 0.65 * (ymax - ymin):
            break
        lobes = horizontal_parts(material, y)
        left = [part for part in lobes if part.bounds[2] < mid - 3.]
        right = [part for part in lobes if part.bounds[0] > mid + 3.]
        if left and right:
            x = [min(left, key=lambda part: part.centroid.x).centroid.x,
                 max(right, key=lambda part: part.centroid.x).centroid.x]
            yield np.c_[np.array([[x[0], y], [x[1], y]]) @ rotation.T, [z, z]]
    # Uneven ends may have no common rear slice. Locate each terminal
    # independently while keeping both candidates in the posterior region.
    sections = [(z, material)]
    for level in (z + 0.85, z + 1.65):
        if level < mesh.bounds[1, 2]:
            try:
                sections.append((level, cross_section(level)))
            except ValueError:
                continue
    for setback in (0.85, 2.3):
        sites = [[], []]
        for level, section in sections:
            guards = (
                box(xmin - 3., ymin, mid - 0.10 * (xmax - xmin), ymax + 5.),
                box(mid + 0.10 * (xmax - xmin), ymin, xmax + 3., ymax + 5.),
            )
            for side, guard in enumerate(guards):
                tissue = section.intersection(guard)
                if tissue.is_empty:
                    continue
                y = tissue.bounds[3] - setback
                if y <= ymin + 0.62 * (ymax - ymin):
                    continue
                spans = horizontal_parts(tissue, y)
                if spans:
                    sites[side].append([max(spans, key=lambda line: line.length).centroid.x, y, level])
        if all(sites):
            pair = np.asarray([max(options, key=lambda point: point[1]) for options in sites])
            span = pair[1, 0] - pair[0, 0]
            gap = LineString(pair[0, :2] + np.array([[0.30], [0.70]]) * (pair[1, :2] - pair[0, :2]))
            if (span >= 6 and abs(pair[1, 1] - pair[0, 1]) <= 0.28 * span
                    and material.intersection(gap).length < 0.15 * gap.length):
                yield np.c_[pair[:, :2] @ rotation.T, pair[:, 2]]


def build_automatic_standing(mesh, *, tilt, foot_depth, height, depth, **lettering):
    error = "Two rear attachment points could not be located."
    for anchors in automatic_rear_anchors(mesh, height):
        try:
            return add_print_support(mesh, anchors, depth=depth, height=height, offset=0.,
                                     overlap=2., tilt=tilt, foot_depth=foot_depth, level_ends=True, **lettering)
        except ValueError as exc:
            error = str(exc)
    raise ValueError(error)


def apply_standing_to_result(result, settings, patient_name=""):
    """Keep a valid flat result available for review if placement fails."""
    from .pipeline import MeshReport

    def build(text):
        return build_automatic_standing(
            result.final_mesh, tilt=settings.standing_tilt_deg, foot_depth=settings.standing_foot_depth_mm,
            height=settings.standing_bar_height_mm, depth=settings.standing_bar_thickness_mm,
            text=text, font=settings.engraving_font,
            letter_height=settings.engraving_height_mm or 1.8, letter_depth=settings.engraving_depth_mm,
            autofit=settings.engraving_autofit,
        )

    text = patient_name.strip() if settings.standing_engrave_foot else ""
    lettering_error = None
    try:
        if text:
            try:
                standing = build(text)
            except (ValueError, RuntimeError) as error:
                lettering_error = str(error)
                standing = build("")
        else:
            standing = build("")
            if settings.standing_engrave_foot:
                lettering_error = "The patient name is missing."
    except (ValueError, RuntimeError) as error:
        result.review_required = True
        result.auto_approved = False
        result.warnings.append(f"Standing base needs review. Kept the flat model. {error}")
        return False
    if lettering_error:
        result.review_required = True
        result.auto_approved = False
        result.warnings.append(f"Foot engraving needs review. Kept the standing model without foot lettering. {lettering_error}")
    result.stages["Printable model"] = standing
    result.report = MeshReport.from_mesh(standing)
    result.engraving_source = None
    result.warnings.append(f"Two rear attachment points were selected automatically. Standing base at "
                           f"{settings.standing_tilt_deg:g}° from vertical.")
    return True


def add_print_support(mesh, anchors, *, depth, height, offset, overlap=1.5, lateral=0., text="", font="Arial",
                      letter_height=2., letter_depth=0.45, autofit=True, tilt=None, foot_depth=10., level_ends=False):
    bar, frame = rear_bar(mesh, anchors, depth=depth, height=height, offset=offset, overlap=overlap, lateral=lateral,
                         level_ends=level_ends)
    model = as_manifold(mesh)
    length = bar.copy().apply_transform(np.linalg.inv(frame)).extents[0]
    anchor_positions = trimesh.transform_points(anchors, np.linalg.inv(frame))[:, 0]
    for anchor in anchor_positions:
        lower = max(-length / 2, anchor - max(depth, 2.))
        upper = min(length / 2, anchor + max(depth, 2.))
        if upper - lower < 0.2:
            raise ValueError("Both ends of the bar must overlap the model. Adjust the lateral offset or the overlap.")
        probe = np.eye(4)
        probe[0, 3] = (lower + upper) / 2
        end = trimesh.creation.box([upper - lower, depth, height], transform=frame @ probe)
        if (model ^ as_manifold(end)).volume() < 0.05:
            raise ValueError("Both ends of the bar must overlap the model. Adjust the points or the offset.")
    tool = as_manifold(bar)
    if text and tilt is None:
        lettering, _, _, _ = support_lettering(bar, frame, text, font, letter_height, letter_depth, autofit=autofit)
        tool -= as_manifold(lettering)
    joined = model + tool
    result = _checked_mesh(joined, mesh.metadata.get("model_type"))
    if tilt is None:
        result.metadata.update(mesh.metadata)
        return result

    bed_transform, foot = standing_placement(mesh, bar, frame, tilt, foot_depth)
    # Keep the corners and the bottom of the Hollow opening in the original
    # frame when deciding if the tilted foot would block access.
    if mesh.metadata.get("model_type") == "Hollow":
        original_foot = foot.copy().apply_transform(np.linalg.inv(bed_transform))
        floor = float(mesh.bounds[0, 2])
        if original_foot.bounds[0, 2] <= floor < original_foot.bounds[1, 2]:
            from .pipeline import _boundary_loops

            on_floor = np.abs(mesh.vertices[:, 2] - floor) < 1e-5
            band = trimesh.Trimesh(mesh.vertices, mesh.faces[on_floor[mesh.faces].all(1)], process=False)
            opening = min((Polygon(mesh.vertices[r, :2]) for r in _boundary_loops(band)), key=lambda p: p.area)
            section = original_foot.section(plane_normal=[0, 0, 1], plane_origin=[0, 0, floor + 1e-4])
            if section is not None and any(opening.intersection(Polygon(loop[:, :2])).area > 0.01
                                           for loop in section.discrete):
                raise ValueError("The standing foot would cover the Hollow opening. Move the bar farther back.")
    supported = joined.transform(bed_transform[:3]) + as_manifold(foot)
    if text:
        lettering, _, _, _ = support_lettering(bar, frame, text, font, letter_height, letter_depth,
                                               autofit=autofit, foot=foot)
        carved = supported - as_manifold(lettering)
        if supported.volume() - carved.volume() < 0.01:
            raise ValueError("The name did not intersect the visible face of the foot.")
        supported = carved
    standing = _checked_mesh(supported)
    if not np.isclose(standing.bounds[0, 2], 0, atol=1e-5):
        raise ValueError("The standing model did not rest flat on the print plane.")
    source_type = mesh.metadata.get("model_type") or "Full Base"
    standing.metadata["model_type"] = f"Standing {source_type}"
    standing.metadata["standing_print_options"] = {
        "standing_print": True, "standing_tilt_deg": tilt, "standing_foot_depth_mm": foot_depth,
        "standing_bar_height_mm": height, "standing_bar_thickness_mm": depth,
        "standing_engrave_foot": bool(text),
    }
    area, clearance = standing_foot_metrics(foot, standing.center_mass)
    standing.metadata["standing_foot_area_mm2"] = area
    standing.metadata["standing_center_clearance_mm"] = clearance
    if mesh.metadata.get("color_crown_cells") or len(mesh.metadata.get("engraving_tooth_columns", ())):
        from .model_color import crown_mask, pack_crowns

        visible_teeth = mesh.vertices[crown_mask(mesh.vertices, mesh.metadata)]
        if len(visible_teeth):
            standing.metadata["color_crown_cells"] = pack_crowns(trimesh.transform_points(visible_teeth, bed_transform))
    for key in ("engraved_name", "engraved_height_mm"):
        if key in mesh.metadata:
            standing.metadata[key] = mesh.metadata[key]
    return standing


def overhang_faces(mesh, matrix, limit=0.7, bed_clearance=0.4):
    """Boolean mask of faces that face the build plate steeply enough to need support when the model is
    placed with `matrix`. Faces touching the plate (z = 0) are left out. `limit` is the downward normal component
    (0.7 is a surface within 45 degrees of horizontal)."""
    import numpy as np
    import trimesh

    rotation = np.asarray(matrix, dtype=float)[:3, :3]
    normals = np.asarray(mesh.face_normals) @ rotation.T
    heights = trimesh.transform_points(np.asarray(mesh.vertices), matrix)[:, 2]
    low = heights[np.asarray(mesh.faces)].max(axis=1) < bed_clearance
    return (normals[:, 2] < -limit) & ~low


def overhang_area(mesh, matrix, limit=0.7):
    """Total area in mm2 that would need support for this placement."""
    return float(mesh.area_faces[overhang_faces(mesh, matrix, limit)].sum())
