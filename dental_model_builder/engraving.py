"""Recessed text along the exterior base walls of a printable model."""

from functools import cache, lru_cache, reduce

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from shapely import get_parts, intersection, linestrings, make_valid, symmetric_difference
from shapely.geometry import Polygon
import trimesh


def engraving_geometry(mesh):
    """Store the small placement guide separately from the STL triangles."""
    return {
        key: np.asarray(value).tolist()
        for key in ("engraving_wall", "engraving_cut_height", "engraving_rear_rotation",
                    "engraving_molar_targets", "engraving_gingival_heights", "engraved_name",
                    "engraved_height_mm", "engraving_has_backing")
        if (value := mesh.metadata.get(key)) is not None
    }


def text_outline(text, family="Arial"):
    from PySide6.QtGui import QFont, QGuiApplication, QPainterPath, QTransform

    if not isinstance(QGuiApplication.instance(), QGuiApplication):
        raise ValueError("Open the desktop application to engrave text.")
    font = QFont(family)
    font.setPixelSize(100)
    font.setBold(True)
    path = QPainterPath()
    path.addText(0, 0, font, text)
    polygons = []
    # Qt performs the text layout, including right-to-left Hebrew.
    for contour in path.toSubpathPolygons(QTransform().scale(2, 2)):
        ring = Polygon([(point.x() / 2, -point.y() / 2) for point in contour])
        if ring.is_valid and ring.area > 0.05:
            polygons.append(ring)
    shape = reduce(symmetric_difference, polygons, Polygon())
    if shape.is_empty or not shape.is_valid:
        raise ValueError("The name could not be converted into printable lettering.")
    return shape


def layer_polygons(mesh, height, **section_options):
    layer = mesh.section(plane_normal=[0, 0, 1], plane_origin=[0, 0, height], **section_options)
    if layer is None:
        raise ValueError("There is no base wall at the proposed engraving height.")
    rings = []
    for loop in layer.discrete:
        if len(loop) >= 4:
            rings.extend(part for part in get_parts(make_valid(Polygon(loop[:, :2])))
                         if part.geom_type == "Polygon" and part.area > 1e-7)
    if not rings:
        raise ValueError("Could not verify the base wall at the engraving height.")
    return rings


def inferred_wall(mesh, cut_height):
    if cut_height is None:
        raise ValueError("The height of the cut line is unavailable for this model.")
    bottom = float(mesh.bounds[0, 2])
    rings = layer_polygons(mesh, bottom + 0.52 * (cut_height - bottom))
    polygon = max(rings, key=lambda ring: ring.area)
    simplified = polygon.simplify(0.015, preserve_topology=True)
    guide = np.asarray(simplified.exterior.coords[:-1])
    return np.c_[guide, np.full(len(guide), cut_height)]


def infer_engraving_geometry(mesh):
    """Estimate a usable wall for an upright STL whose CAD guide was not saved."""
    bottom = float(mesh.bounds[0, 2])
    cut_height = bottom + min(3.5, 0.50 * float(mesh.extents[2]))
    guide = inferred_wall(mesh, cut_height)
    from experiments.crown_cut_line_preview import face_front

    try:
        rotation = face_front(mesh)[:2, :2].T
    except ValueError:
        rotation = np.eye(2)
    return {"engraving_wall": guide, "engraving_cut_height": cut_height,
            "engraving_rear_rotation": rotation}


class BaseWall:
    def __init__(self, guide):
        self.guide = np.vstack((guide, guide[0]))
        self.distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.guide[:, :2], axis=0), axis=1))]
        self.length = self.distances[-1]
        self.direction = 1 if Polygon(guide[:, :2]).exterior.is_ccw else -1

    def at(self, distance):
        position = np.mod(distance, self.length)
        return np.column_stack([np.interp(position, self.distances, values) for values in self.guide.T])

    def normal(self, distance):
        tangent = self.at(distance + 0.24)[:, :2] - self.at(distance - 0.24)[:, :2]
        length = np.maximum(np.linalg.norm(tangent, axis=1), 1e-9)
        return self.direction * np.column_stack((tangent[:, 1], -tangent[:, 0])) / length[:, None]


def wall_sites(wall, width, height, bottom, top, rotation, forward_mm, gum_gap_mm, sides, molars,
               gingival_heights=None, *, near_molar=False):
    distances = np.arange(0, wall.length, 0.50)
    points = wall.at(distances)
    normals = wall.normal(distances)
    xy = points[:, :2] @ rotation
    outward = normals @ rotation
    x0, y0 = xy.min(axis=0)
    x1, y1 = xy.max(axis=0)
    for side in sides:
        targets = np.asarray(molars)
        middle = 0.5 * (x0 + x1)
        same_side = targets[side * (targets[:, 0] - middle) > 0] if len(targets) else []
        molar = max(same_side, key=lambda target: side * (target[0] - middle), default=None)
        lateral = side * (xy[:, 0] - 0.5 * (x0 + x1))
        eligible = np.flatnonzero(
            (lateral > 0.18 * (x1 - x0)) & (xy[:, 1] > y0 + 0.27 * (y1 - y0))
            & (side * outward[:, 0] > 0.38)
        )
        def candidate(index):
            center = distances[index]
            band = center + np.linspace(-width * 0.5 - 0.2, width * 0.5 + 0.2, max(8, int(width * 4)))
            strip = wall.at(band)
            letter_top = float(strip[:, 2].min()) - gum_gap_mm
            if molar is not None:
                if gingival_heights is not None:
                    seam = np.interp(np.mod(band, wall.length), wall.distances, gingival_heights)
                    letter_top = float(seam.min()) + 0.25 - gum_gap_mm
                letter_top = min(letter_top, molar[2])
            if letter_top >= top:
                return None
            elevation = letter_top - height
            if elevation < bottom + 0.85 or np.min((strip[:, :2] @ rotation)[:, 1]) < y0 + 0.19 * (y1 - y0):
                return None
            if np.min((wall.normal(band) @ rotation)[:, 0] * side) < 0.12:
                return None
            return center, elevation, band

        tested = {}
        if molar is not None:
            target_y = molar[1]
            if near_molar:
                eligible = eligible[np.abs(xy[eligible, 1] - target_y) <= 3.0]
        elif near_molar:
            yield []
            continue
        else:
            for index in eligible[np.argsort(xy[eligible, 1])[::-1]]:
                tested[index] = candidate(index)
                if tested[index] is not None:
                    target_y = xy[index, 1] - forward_mm
                    break
            else:
                yield []
                continue
        alignment_weight = 0.15 if near_molar else 0.8
        score = -np.abs(xy[:, 1] - target_y) + alignment_weight * side * outward[:, 0]
        sites = []
        for index in eligible[np.argsort(score[eligible])[::-1]]:
            if any(abs(distances[index] - other[0]) < 1.8 for other in sites):
                continue
            site = tested[index] if index in tested else candidate(index)
            if site is not None:
                sites.append(site)
            if len(sites) == (3 if near_molar else 6):
                break
        yield sites


def cutter_mesh(shape, height, depth, width_factor=1.0):
    from shapely import affinity

    x0, y0, x1, y1 = shape.bounds
    scale = height / (y1 - y0)
    glyphs = affinity.scale(
        affinity.translate(shape, -0.5 * (x0 + x1), -y0),
        xfact=scale * width_factor, yfact=scale, origin=(0, 0),
    )
    pieces = [trimesh.creation.extrude_polygon(p, depth + 0.48, engine="earcut") for p in get_parts(glyphs)]
    return trimesh.util.concatenate(pieces)


def outer_wall_interval(hit, center, normal):
    intervals = (
        np.sort((np.asarray(part.coords)[[0, -1]] - center) @ normal)
        for part in get_parts(hit) if part.geom_type == "LineString" and not part.is_empty
    )
    return max(intervals, key=lambda interval: interval[1], default=None)


def raised_wall_offsets(material_at, wall, site, arc, heights, height, depth):
    """Follow the actual outer surface where the text extends above the base seam."""
    _, elevation, band = site
    xy = wall.at(band)[:, :2]
    normals = wall.normal(band)
    reach = max(4.0, depth + 4.0)
    rays = linestrings(np.stack((xy - reach * normals, xy + 2.0 * normals), axis=1))
    offsets = []
    for level in (elevation, elevation + 0.5 * height, elevation + height):
        try:
            material = material_at(level)
        except ValueError:
            return None
        section = []
        for center, normal, hit in zip(xy, normals, intersection(material, rays), strict=True):
            interval = outer_wall_interval(hit, center, normal)
            if interval is None:
                return None
            inner, outer = interval
            if outer >= 1.98 or outer - inner < depth + 0.60:
                return None
            section.append(outer)
        if np.max(np.abs(np.diff(section)), initial=0) > 0.75:
            return None
        offsets.append(np.interp(arc, band, section))
    t = np.clip(2 * heights / height, 0, 2)
    low, mid, high = offsets
    return np.where(t <= 1, low + t * (mid - low), mid + (t - 1) * (high - mid))


def place_lettering(material_at, wall, flat, site, height, depth, *, follow_surface, preview):
    center, elevation, band = site
    strip = wall.at(band)
    normals = wall.normal(band)
    # Check that the wall still contains material deeper than the cutter at
    # several heights all along the line of text.
    flat_points = np.asarray(flat.vertices)
    arc = center + wall.direction * flat_points[:, 0]
    offset = np.full(len(flat_points), 0.08) if preview else flat_points[:, 2] - depth
    if follow_surface:
        profile = raised_wall_offsets(material_at, wall, site, arc, flat_points[:, 1], height, depth)
        if profile is None:
            return None
        offset = offset + profile
    else:
        xy = strip[:, :2]
        guard_offset = -(depth + 0.60)
        rays = linestrings(np.stack((xy + 0.48 * normals, xy + guard_offset * normals), axis=1))
        for level in (elevation, elevation + 0.5 * height, elevation + height):
            try:
                material = material_at(level)
            except ValueError:
                return None
            for center_xy, normal, hit in zip(xy, normals, intersection(material, rays), strict=True):
                interval = outer_wall_interval(hit, center_xy, normal)
                if interval is None or interval[0] > guard_offset + 1e-6 or interval[1] < -depth + 0.025:
                    return None
    xy = wall.at(arc)[:, :2] + wall.normal(arc) * offset[:, None]
    points = np.c_[xy, flat_points[:, 1] + elevation]
    if preview:
        return lettering_preview(flat, points)
    result = flat.copy()
    result.vertices = points
    # Changing from the letter's (horizontal, vertical, depth) coordinates
    # to the wall can reverse the volume orientation.
    if result.volume < 0:
        result.invert()
    return result


def lettering_shape(text, font):
    text = " ".join(text.split())
    if not text:
        raise ValueError("No patient name could be read from the STL filename.")
    return text_outline(text, font)


def lettering_heights(text_height, autofit):
    if text_height is None:
        return (1.80, 1.55, 1.30, 1.05)
    if autofit and text_height > 1.05:
        return np.linspace(text_height, 1.05, min(9, int(np.ceil((text_height - 1.05) / 0.15)) + 1))
    return (text_height,)


def _lettering_layout(mesh, text, cut_height, rear_rotation, text_height, depth, font,
                      forward_mm, gum_gap_mm, autofit, wall_side, auto_molar):
    if not np.isfinite(gum_gap_mm):
        raise ValueError("Enter a finite gum line offset in millimeters.")
    shape = lettering_shape(text, font)
    guide = mesh.metadata.get("engraving_wall")
    if guide is None:
        guide = inferred_wall(mesh, cut_height)
    guide = np.asarray(guide)
    bottom, top = mesh.bounds[:, 2]
    if gum_gap_mm < float(guide[:, 2].min()) - top:
        raise ValueError("The selected gum line offset places the text above the model. Choose a value closer to zero.")
    wall = BaseWall(guide)
    rotation = np.eye(2) if rear_rotation is None else np.asarray(rear_rotation)
    molars = np.asarray(mesh.metadata.get("engraving_molar_targets", [])) if auto_molar else np.empty((0, 3))
    if len(molars):
        molars = np.c_[molars[:, :2] @ rotation, molars[:, 2]]
    # The generated shoulder is below the retained scan rim. Aim near the
    # gingiva before trying lower placements on the same side of the base.
    positions = [(gum_gap_mm, None)]
    if len(molars):
        gingival = np.asarray(mesh.metadata.get("engraving_gingival_heights", []))
        if gingival.shape == (len(guide),):
            positions.insert(0, (gum_gap_mm, np.r_[gingival, gingival[0]]))
        elif gum_gap_mm >= 0:
            positions.insert(0, (-0.75, None))
    sides = {"both": (-1, 1), "left": (-1,), "right": (1,)}[wall_side]
    x0, y0, x1, y1 = shape.bounds
    width_factors = (1.0, 0.90, 0.82) if autofit else (1.0,)
    heights = lettering_heights(text_height, autofit)
    aspect = (x1 - x0) / (y1 - y0)

    @cache
    def lettering(height, width_factor):
        return cutter_mesh(shape, height, depth, width_factor)

    if len(molars):
        height = heights[0]
        gap, gingival = positions[0]
        nearby = list(wall_sites(wall, height * aspect, height, bottom, top, rotation,
                                 forward_mm, gap, sides, molars, gingival, near_molar=True))
        if all(nearby):
            yield wall, height, lettering(height, 1.0), nearby, gap < 0 or gingival is not None

    for height in heights:
        for width_factor in width_factors:
            width = height * width_factor * aspect
            for gap, gingival in positions:
                sites = list(wall_sites(wall, width, height, bottom, top, rotation, forward_mm, gap, sides, molars, gingival))
                if all(sites):
                    yield wall, height, lettering(height, width_factor), sites, gap < 0 or gingival is not None


def _lettering_cap(flat):
    points = np.asarray(flat.vertices)
    return np.asarray(flat.faces)[(points[flat.faces, 2] == points[:, 2].max()).all(axis=1)]


def _manual_lettering_layout(text, text_height, depth, font, autofit, placement):
    shape = lettering_shape(text, font)
    origin, normal, up = (np.asarray(value, dtype=float) for value in placement)
    normal = normal / np.linalg.norm(normal)
    right = np.cross(up, normal)
    if np.linalg.norm(right) < 1e-8:
        right = np.cross(np.eye(3)[np.argmin(np.abs(normal))], normal)
    right = right / np.linalg.norm(right)
    basis = np.vstack((right, np.cross(normal, right), normal))
    for height in lettering_heights(text_height, autofit):
        for width in ((1.0, 0.9, 0.82) if autofit else (1.0,)):
            flat = cutter_mesh(shape, height, depth, width)
            yield height, flat, origin, basis


def _manual_support_error(surface, points, normal, depth):
    # The outside wall must enter the cutter and retain material beyond the
    # engraving depth. Test the outlines and interiors of the glyphs.
    for point in points:
        hits, _ = surface.ray_trace(point + 0.48 * normal, point - (depth + 0.60) * normal)
        if not len(hits) or (hits[0] - point) @ normal < -depth + 0.025:
            return "Part of the text misses the wall. Pick a flatter spot away from the edges, or reduce the letter height."
        if len(hits) > 1:
            return f"The wall is too thin or interrupted for {depth:g} mm of engraving. Reduce Depth or pick a thicker surface."
    return None


def validate_engraving_depth(mesh, depth):
    if not np.isfinite(depth) or depth <= 0:
        raise ValueError("Engraving depth must be a positive, finite number of millimeters.")
    if depth >= np.linalg.norm(mesh.extents):
        raise ValueError("The engraving depth exceeds the dimensions of this model.")


def lettering_preview(flat, points):
    lettering = trimesh.Trimesh(points, _lettering_cap(flat), process=False)
    lettering.remove_unreferenced_vertices()
    return lettering


def backed_lettering(flat, depth, sample, to_world, cap_is_clear, *, preview):
    """Build a short internal support under lettering on a thin Hollow wall."""
    points = np.asarray(flat.vertices)
    low, high = points[:, :2].min(axis=0) - 0.14, points[:, :2].max(axis=0) + 0.14
    xs = np.linspace(low[0], high[0], max(5, int(np.ceil(6 * (high[0] - low[0]))) + 1))
    ys = np.linspace(low[1], high[1], max(5, int(np.ceil(6 * (high[1] - low[1]))) + 1))
    # Reject impossible backing sites at the extremes and the center before
    # paying for every layer. These points also belong to the full grid.
    priority = [0, len(ys) - 1, len(ys) // 2]
    order = np.r_[priority, np.setdiff1d(np.arange(len(ys)), priority)]
    profile = sample(xs, ys[order])
    if profile is None:
        return None
    outer, inner, _ = profile[:, np.argsort(order)]
    missing = depth + 0.65 - (outer - inner)
    backing_depth = depth + 0.65
    if (not np.any(missing > 0) or np.max(np.abs(np.diff(outer, axis=0))) > 0.45
            or np.max(np.abs(np.diff(outer, axis=1))) > 0.45):
        return None
    profile_at = RegularGridInterpolator((ys, xs), outer)
    outside = profile_at(points[:, [1, 0]])
    grid = np.column_stack([coord.ravel() for coord in np.meshgrid(xs, ys)])
    corners = np.arange(len(grid)).reshape(len(ys), len(xs))
    a, b = corners[:-1, :-1].ravel(), corners[:-1, 1:].ravel()
    c, d = corners[1:, :-1].ravel(), corners[1:, 1:].ravel()
    faces = np.vstack((np.column_stack((a, b, d)), np.column_stack((a, d, c))))
    backing = trimesh.creation.extrude_triangulation(grid, faces, backing_depth - 0.20)
    x, y, z = np.asarray(backing.vertices).T
    outer_cap = backing.faces[(z[backing.faces] == z.max()).all(axis=1)]
    backing.vertices = to_world(x, y, profile_at(np.c_[y, x]) + z - backing_depth)
    if not cap_is_clear(backing.vertices, outer_cap):
        return None
    if preview:
        return lettering_preview(flat, to_world(points[:, 0], points[:, 1], outside + 0.08)), None
    cutter = flat.copy()
    cutter.vertices = to_world(points[:, 0], points[:, 1], outside + points[:, 2] - depth)
    for volume in (cutter, backing):
        if volume.volume < 0:
            volume.invert()
        if not volume.is_volume:
            return None
    return cutter, backing


def _backing_row_fits(row, depth):
    outer, inner, next_surface = np.asarray(row).T
    thickness = outer - inner
    required = depth + 0.65
    return not (
        np.any(thickness < 0.40) or np.any(required - thickness > 1.0)
        or np.any((thickness < required) & (outer - required - 0.20 <= next_surface))
    )


def wall_backing_profile(material_at, wall, center, elevation, xs, ys, depth):
    arc = center + wall.direction * xs
    xy = wall.at(arc)[:, :2]
    normals = wall.normal(arc)
    reach = depth + 3.0
    rays = linestrings(np.stack((xy - reach * normals, xy + 2.0 * normals), axis=1))
    profile = []
    for y in ys:
        try:
            hits = intersection(material_at(elevation + y), rays)
        except ValueError:
            return None
        row = []
        for hit, point, normal in zip(hits, xy, normals, strict=True):
            intervals = sorted((np.sort((np.asarray(part.coords)[[0, -1]] - point) @ normal)
                                for part in get_parts(hit) if part.geom_type == "LineString" and not part.is_empty),
                               key=lambda item: item[1], reverse=True)
            if not intervals or intervals[0][1] >= 1.98:
                return None
            inner, outer = intervals[0]
            row.append((outer, inner, intervals[1][1] if len(intervals) > 1 else -reach))
        if not _backing_row_fits(row, depth):
            return None
        profile.append(row)
    return np.moveaxis(np.asarray(profile), -1, 0)


def manual_backing_profile(poly, to_world, xs, ys, depth):
    profile = []
    reach = depth + 3.0
    for y in ys:
        row = []
        for x in xs:
            origin = to_world(x, y, 0.0)
            start = to_world(x, y, 2.0)
            hits, _ = poly.ray_trace(start, to_world(x, y, -reach))
            if not len(hits):
                return None
            offsets = np.sort((hits - origin) @ ((start - origin) * 0.5))[::-1]
            if offsets[0] >= 1.98:
                return None
            row.append(tuple(np.pad(offsets[:3], (0, max(0, 3 - len(offsets))), constant_values=-reach)))
        if not _backing_row_fits(row, depth):
            return None
        profile.append(row)
    return np.moveaxis(np.asarray(profile), -1, 0)


def _position_engraving(mesh, text, *, cut_height, rear_rotation, text_height, depth, font,
                        forward_mm, gum_gap_mm, autofit, wall_side, manual_placement, auto_molar, preview, hollow):
    validate_engraving_depth(mesh, depth)

    @cache
    def backing_locator():
        from .printable_edit import patch_locator

        return patch_locator(mesh)

    def cap_is_clear(vertices, faces):
        from .printable_edit import patch_intersects_retained

        # These tools use different vertex indices. Offset the backing faces
        # so a collision cannot be mistaken for a shared mesh edge.
        original = np.asarray(mesh.vertices)
        combined = np.vstack((original, vertices))
        return not patch_intersects_retained(combined, faces + len(original), mesh.faces, backing_locator())

    if manual_placement is not None:
        from experiments.designed_base_preview import surface

        poly = surface(mesh)
        for height, flat, origin, basis in _manual_lettering_layout(
            text, text_height, depth, font, autofit, manual_placement,
        ):
            points = np.asarray(flat.vertices).copy()
            points[:, 1] -= height * 0.5
            cap = _lettering_cap(flat)
            samples = np.vstack((points[np.unique(cap)], points[cap].mean(axis=1)))
            samples[:, 2] = 0.0
            support_error = _manual_support_error(poly, samples @ basis + origin, basis[2], depth)
            if support_error is not None:
                if hollow and "too thin" in support_error:
                    def to_world(x, y, offset):
                        return np.stack(np.broadcast_arrays(x, y - height * 0.5, offset), axis=-1) @ basis + origin

                    backed = backed_lettering(
                        flat, depth, lambda xs, ys: manual_backing_profile(poly, to_world, xs, ys, depth),
                        to_world, cap_is_clear, preview=preview,
                    )
                    if backed is not None:
                        return [backed], height
                continue
            if preview:
                points[:, 2] = 0.08
                return [(lettering_preview(flat, points @ basis + origin), None)], height
            flat.vertices = (points - [0, 0, depth]) @ basis + origin
            return [(flat, None)], height
        raise ValueError(support_error)

    heights = np.asarray(mesh.vertices)[:, 2]
    triangles_z = heights[np.asarray(mesh.faces)]
    lower, upper = triangles_z.min(axis=1), triangles_z.max(axis=1)

    @lru_cache(maxsize=192)
    def section_at(level):
        tolerance = trimesh.constants.tol.merge
        indices = np.flatnonzero((lower <= level + tolerance) & (upper >= level - tolerance))
        try:
            rings = layer_polygons(mesh, level, local_faces=indices, cached_dots=heights - level)
        except ValueError:
            return None
        return reduce(symmetric_difference, rings, Polygon())

    def material_at(level):
        section = section_at(level)
        if section is None:
            raise ValueError("Could not verify the wall at this engraving height.")
        return section

    backing_layouts = []
    for wall, height, flat, sides, follow_surface in _lettering_layout(
        mesh, text, cut_height, rear_rotation, text_height, depth, font,
        forward_mm, gum_gap_mm, autofit, wall_side, auto_molar,
    ):
        lettering = []
        for sites in sides:
            for site in sites:
                part = place_lettering(
                    material_at, wall, flat, site, height, depth, follow_surface=follow_surface, preview=preview,
                )
                if part is not None:
                    lettering.append((part, None))
                    break
            else:
                lettering.append(None)
            if lettering[-1] is None and not hollow:
                break
        if all(part is not None for part in lettering):
            return lettering, height
        if hollow:
            backing_layouts.append((wall, height, flat, sides, lettering))

    for wall, height, flat, sides, direct_parts in backing_layouts:
        lettering = []
        for sites, direct in zip(sides, direct_parts, strict=True):
            if direct is not None:
                lettering.append(direct)
                continue
            for center, elevation, _ in sites:
                def to_world(x, y, offset):
                    arc = center + wall.direction * x
                    xy = wall.at(arc)[:, :2] + wall.normal(arc) * offset[:, None]
                    return np.c_[xy, elevation + y]

                backed = backed_lettering(
                    flat, depth,
                    lambda xs, ys: wall_backing_profile(material_at, wall, center, elevation, xs, ys, depth),
                    to_world, cap_is_clear, preview=preview,
                )
                if backed is not None:
                    lettering.append(backed)
                    break
            else:
                break
        if len(lettering) == len(sides):
            return lettering, height
    raise ValueError("There is not enough continuous wall at this position and depth. Try a smaller height, less depth or one side.")


def preview_engraving(mesh, text, *, cut_height=None, rear_rotation=None,
                      text_height=None, font="Arial", depth=0.30, forward_mm=6.0, gum_gap_mm=0.15,
                      autofit=True, wall_side="both", manual_placement=None, auto_molar=True, hollow=None):
    """Display the supported lettering layout without cutting the mesh."""
    lettering, height = _position_engraving(
        mesh, text, cut_height=cut_height, rear_rotation=rear_rotation, text_height=text_height,
        depth=depth, font=font, forward_mm=forward_mm, gum_gap_mm=gum_gap_mm, autofit=autofit,
        wall_side=wall_side, manual_placement=manual_placement, auto_molar=auto_molar, preview=True,
        hollow=mesh.metadata.get("model_type") == "Hollow" if hollow is None else hollow,
    )
    return trimesh.util.concatenate([part for part, _ in lettering]), height


class EngravingVolumeError(ValueError):
    """The cut passed placement checks but failed at STL coordinate precision."""


def _separate_touching_edges(solid, mesh):
    """Resolve isolated contacts at STL precision, retaining one closed solid."""
    from manifold3d import Manifold, OpType
    from experiments.widened_base_example import as_manifold

    counts = np.bincount(mesh.edges_unique_inverse)
    edges = mesh.edges_unique[counts > 2]
    if (not 0 < len(edges) <= 16 or np.any(counts == 1) or
            not mesh.is_winding_consistent or mesh.body_count != 1):
        return None
    segments = np.asarray(mesh.vertices)[edges]
    vectors = segments[:, 1] - segments[:, 0]
    lengths = np.linalg.norm(vectors, axis=1)
    if lengths.sum() > 12 or (lengths <= 0).any():
        return None
    # A short coplanar chain can be a zero-thickness join between two
    # surfaces. Give that join a finite thickness before trying a clearance.
    boxes = []
    pad = 0.001
    for ids in trimesh.graph.connected_components(edges, nodes=np.unique(edges)):
        points = np.asarray(mesh.vertices)[ids]
        span = np.ptp(points, axis=0)
        if span.min() > 0.00001:
            break
        if span.max() <= 0.35:
            boxes.append(points)
        else:
            boxes.extend(segments[np.isin(edges[:, 0], ids)])
    else:
        extents = [np.ptp(box, axis=0) + 2 * pad for box in boxes]
        if all(extent.max() <= 0.36 and extent.prod() <= 0.0003 for extent in extents):
            bridges = [Manifold.cube(extent).translate(box.min(axis=0) - pad)
                       for box, extent in zip(boxes, extents)]
            raw = Manifold.batch_boolean([solid, *bridges], OpType.Add).to_mesh64()
            candidate = trimesh.Trimesh(raw.vert_properties[:, :3].astype(np.float32), raw.tri_verts)
            if (candidate.is_volume and candidate.body_count == 1
                    and np.allclose(candidate.bounds, mesh.bounds, rtol=0, atol=2e-5)):
                return candidate
    radius = 0.0005  # mm, smaller than the protected-surface tolerance
    tools = []
    for (a, b), delta, length in zip(segments, vectors, lengths):
        extension = delta * (radius / length)
        tool = trimesh.creation.cylinder(radius=radius, sections=12, segment=[a-extension, b+extension])
        tools.append(as_manifold(tool))
    repaired = Manifold.batch_boolean([solid, *tools], OpType.Subtract)
    if repaired.is_empty():
        return None
    raw = repaired.to_mesh64()
    candidate = trimesh.Trimesh(raw.vert_properties[:, :3].astype(np.float32), raw.tri_verts)
    if candidate.is_volume and candidate.body_count == 1:
        return candidate
    return None


def engrave_name(mesh, text, *, cut_height=None, rear_rotation=None, hollow=False,
                 text_height=None, depth=0.30, font="Arial", forward_mm=6.0, gum_gap_mm=0.15,
                 autofit=True, wall_side="both", manual_placement=None, auto_molar=True, protected_surface=None,
                 progress=None):
    options = dict(cut_height=cut_height, rear_rotation=rear_rotation, hollow=hollow,
                   text_height=text_height, depth=depth, font=font, forward_mm=forward_mm,
                   autofit=autofit, wall_side=wall_side, manual_placement=manual_placement,
                   auto_molar=auto_molar, protected_surface=protected_surface, progress=progress)
    try:
        return _engrave_at_gap(mesh, text, gum_gap_mm=gum_gap_mm, **options)
    except EngravingVolumeError as error:
        if manual_placement is not None or not autofit:
            raise
        for offset in (0.1, -0.1):
            if progress:
                progress("retrying a nearby engraving position")
            try:
                return _engrave_at_gap(mesh, text, gum_gap_mm=gum_gap_mm + offset, **options)
            except ValueError:
                continue
        raise EngravingVolumeError(f"{error} Two nearby positions also failed validation.") from error


def _engrave_at_gap(mesh, text, *, cut_height, rear_rotation, hollow, text_height, depth, font,
                    forward_mm, gum_gap_mm, autofit, wall_side, manual_placement, auto_molar,
                    protected_surface, progress):
    from manifold3d import Manifold, OpType

    from .catalog import validate_final_mesh
    from experiments.aligned_silhouette_base import verify_protected_surface
    from experiments.widened_base_example import as_manifold

    if progress is not None:
        progress("finding a safe position")
    cutters, height = _position_engraving(
        mesh, text, cut_height=cut_height, rear_rotation=rear_rotation, text_height=text_height,
        depth=depth, font=font, forward_mm=forward_mm, gum_gap_mm=gum_gap_mm, autofit=autofit,
        wall_side=wall_side, manual_placement=manual_placement, auto_molar=auto_molar, preview=False, hollow=hollow,
    )
    if progress is not None:
        progress("cutting the letters")
    result = as_manifold(mesh)
    volume = result.volume()
    tools = [(as_manifold(cutter), backing) for cutter, backing in cutters]
    raw = None
    if len(tools) == 2 and all(backing is None for _, backing in tools):
        left, right = (cutter.bounds for cutter, _ in cutters)
        if np.any(left[1] < right[0]) or np.any(right[1] < left[0]):
            originals = [tool.as_original() for tool, _ in tools]
            engraved = Manifold.batch_boolean([result, *originals], OpType.Subtract)
            if not engraved.is_empty() and volume - engraved.volume() >= 0.05:
                combined = engraved.to_mesh64()
                surface_ids = {
                    original for original, faces in zip(combined.run_original_id, np.diff(combined.run_index), strict=True)
                    if faces > 0
                }
                if all(tool.original_id() in surface_ids for tool in originals):
                    result, raw = engraved, combined
    if raw is None:
        for tool, backing in tools:
            if backing is not None:
                result = result + as_manifold(backing)
                volume = result.volume()
            engraved = result - tool
            engraved_volume = engraved.volume()
            if engraved.is_empty() or volume - engraved_volume < 0.025:
                raise ValueError("The lettering did not cut into the selected surface.")
            result, volume = engraved, engraved_volume
        raw = result.to_mesh64()
    if progress is not None:
        progress("validating the result")
    # Validate at binary STL precision without serializing and reloading the triangles.
    output = trimesh.Trimesh(raw.vert_properties[:, :3].astype(np.float32), raw.tri_verts)
    if not output.is_volume or output.body_count != 1:
        # An intersection very close to a vertex can weld two ends of an
        # engraving edge together when converted to binary STL precision.
        faces = np.asarray(output.faces)
        collapsed = (faces == np.roll(faces, 1, axis=1)).any(axis=1)
        if collapsed.any():
            output.update_faces(~collapsed)
            output.remove_unreferenced_vertices()
        if not output.is_volume or output.body_count != 1:
            separated = _separate_touching_edges(result, output)
            if separated is not None:
                output = separated
        if not output.is_volume or output.body_count != 1:
            result = result.simplify(0.00001)
            raw = result.to_mesh64()
            output = trimesh.Trimesh(raw.vert_properties[:, :3].astype(np.float32), raw.tri_verts)
            if not output.is_volume or output.body_count != 1:
                separated = _separate_touching_edges(result, output)
                if separated is not None:
                    output = separated
    if not output.is_volume or output.body_count != 1:
        counts = np.bincount(output.edges_unique_inverse)
        before = trimesh.Trimesh(np.asarray(mesh.vertices, dtype=np.float32), mesh.faces)
        before_counts = np.bincount(before.edges_unique_inverse)
        raise EngravingVolumeError(
            f"The engraved surface is not one closed volume at STL precision "
            f"({output.body_count} components, {(counts == 1).sum()} open edges, "
            f"{(counts > 2).sum()} edges shared by more than two faces, "
            f"consistent winding: {output.is_winding_consistent}). Before engraving: "
            f"{(before_counts == 1).sum()} open edges and {(before_counts > 2).sum()} shared by more than two faces."
        )
    checked = validate_final_mesh(output, "Hollow" if hollow else None)
    if not np.allclose(checked.bounds, mesh.bounds, rtol=0, atol=2e-5):
        raise ValueError("The lettering changed the overall model bounds.")
    top = max(cutter.bounds[1, 2] for cutter, _ in cutters)
    above = np.asarray(mesh.vertices)[mesh.vertices[:, 2] > top + 0.05]
    if len(above):
        verify_protected_surface(above, checked)
    if protected_surface is not None and len(protected_surface):
        verify_protected_surface(protected_surface, checked)
    checked.metadata.update(mesh.metadata)
    checked.metadata.pop("hollow_face_counts", None)
    checked.metadata["engraved_name"] = True
    checked.metadata["engraved_height_mm"] = float(height)
    if any(backing is not None for _, backing in cutters):
        checked.metadata["engraving_has_backing"] = True
    return checked
