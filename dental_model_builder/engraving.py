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
                    "engraving_molar_targets", "engraving_gingival_heights", "engraving_tooth_columns", "engraved_name",
                    "engraved_height_mm", "engraved_raised", "engraving_has_backing", "color_crown_cells", "color_restored_crown_points",
                    "hollow_effective_wall_thickness_mm",
                    "attached_crowns", "crown_overlaps",
                    "standing_print_options", "standing_foot_area_mm2", "standing_center_clearance_mm")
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
               gingival_heights=None, *, near_molar=False, auto_molar=True):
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
            if gingival_heights is not None:
                seam = np.interp(np.mod(band, wall.length), wall.distances, gingival_heights)
                letter_top = float(np.median(seam)) + height * 0.65 - gum_gap_mm
            if molar is not None:
                # Stored molar Z is already 0.35 mm below the lower crown.
                # Align the top of the letters to the gingival edge of the crown.
                ceiling = molar[2] - max(0., gum_gap_mm)
                letter_top = min(letter_top, ceiling) if gingival_heights is not None else ceiling
            elif auto_molar and gingival_heights is None and letter_top - height < bottom + 0.85:
                # A legacy guide may be a constant-height base section. Slide the
                # label just enough to clear the bottom, still straddling the guide.
                letter_top = min(bottom + 0.85 + height, letter_top + height / 2)
            if letter_top >= top:
                return None
            elevation = letter_top - height
            if elevation < bottom + 0.85 - 1e-6 or np.min((strip[:, :2] @ rotation)[:, 1]) < y0 + 0.19 * (y1 - y0):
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
            if len(sites) == (3 if near_molar else 12 if gingival_heights is not None else 6):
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


def groove_reference(xy, offsets):
    """Fit the broad curvature with positive relief downweighted, preserving recesses."""
    xy = np.asarray(xy)
    x, y = ((xy - xy.mean(axis=0)) / np.maximum(np.ptp(xy, axis=0), 1e-6)).T
    design = np.column_stack((np.ones_like(x), x, y, x*x, x*y, y*y))
    weights = np.ones_like(offsets)
    for _ in range(5):
        coefficients = np.linalg.lstsq(design * weights[:, None], offsets * weights, rcond=None)[0]
        trend = design @ coefficients
        weights = np.where(offsets > trend + 0.04, 0.18, 1.)
    return np.minimum(offsets, trend)


def raised_wall_offsets(material_at, wall, site, arc, heights, height, depth):
    """Follow the actual outer surface where the text extends above the base seam."""
    _, elevation, band = site
    xy = wall.at(band)[:, :2]
    normals = wall.normal(band)
    reach = max(4.0, depth + 4.0)
    rays = linestrings(np.stack((xy - reach * normals, xy + reach * normals), axis=1))
    offsets = []
    inners = []
    levels = np.linspace(elevation, elevation + height, max(3, int(np.ceil(height / 0.5)) + 1))
    for level in levels:
        try:
            material = material_at(level)
        except ValueError:
            return None
        section, inside = [], []
        for center, normal, hit in zip(xy, normals, intersection(material, rays), strict=True):
            interval = outer_wall_interval(hit, center, normal)
            if interval is None:
                return None
            inner, outer = interval
            if outer >= reach - 0.02 or outer - inner < depth + 0.60:
                return None
            section.append(outer)
            inside.append(inner)
        if np.max(np.abs(np.diff(section)), initial=0) > 1.25:
            return None
        offsets.append(section)
        inners.append(inside)
    outside = np.asarray(offsets)
    coordinates = np.column_stack([v.ravel() for v in np.meshgrid(band, levels)])
    floor = groove_reference(coordinates, outside.ravel()).reshape(outside.shape)
    if np.any(floor - depth - np.asarray(inners) < 0.59999):
        return None
    samples = np.c_[np.clip(heights + elevation, levels[0], levels[-1]), np.clip(arc, band[0], band[-1])]
    def interpolate(field):
        return RegularGridInterpolator((levels, band), field)(samples)
    return interpolate(outside), interpolate(floor)


def place_on_gum_rim(locator, wall, flat, site, depth, preview):
    """Keep the baseline horizontal and measure the wall beneath each stroke."""
    from vtkmodules.vtkCommonCore import vtkPoints, vtkIdList
    from vtkmodules.vtkCommonDataModel import vtkGenericCell

    center, elevation, _ = site
    subdivided = flat.subdivide().subdivide()
    pts = subdivided.vertices
    samples, inverse = np.unique(pts[:, :2], axis=0, return_inverse=True)
    # Parallel rays keep strokes from folding over one another at an uneven rim.
    tangent = (wall.at(center + 1.5)[0, :2] - wall.at(center - 1.5)[0, :2]) * wall.direction
    tangent /= max(np.linalg.norm(tangent), 1e-9)
    points = np.c_[wall.at(center)[0, :2] + samples[:, :1] * tangent, elevation + samples[:, 1]]
    normals = np.broadcast_to([tangent[1], -tangent[0], 0.], points.shape)
    found, ids, cell = vtkPoints(), vtkIdList(), vtkGenericCell()
    reach = max(6., depth + 3.)
    outer, inner = np.empty(len(points)), np.empty(len(points))
    tissue = np.empty(len(points))
    pending = []
    for i, (p, n) in enumerate(zip(points, normals)):
        found.Reset()
        ids.Reset()
        locator.IntersectWithLine(p + reach*n, p - reach*n, 1e-7, found, ids, cell)
        if not found.GetNumberOfPoints():
            return None
        levels = sorted(((np.asarray(found.GetPoint(j)) - p) @ n for j in range(found.GetNumberOfPoints())), reverse=True)
        levels = [level for j, level in enumerate(levels) if j == 0 or levels[j-1] - level > 1e-4]
        outer[i] = tissue[i] = levels[0]
        if len(levels) % 2:
            levels.append(-reach)
        inner[i] = levels[1]
        # At the scan seam a thin folded lip can sit just outside the wall.
        # Anchor the floor in the underlying wall only for a shallow intervening
        # gap and only when that wall retains material beyond the requested cut.
        if (len(levels) >= 4 and levels[0] - levels[1] < depth + 0.30
                and levels[0] - levels[2] < 2.5 and levels[1] - levels[2] < 1.
                and levels[2] - levels[3] >= depth + 0.60):
            tissue[i], inner[i] = levels[2:4]
        elif (len(levels) >= 4 and levels[0] - levels[1] < depth + 0.30
              and levels[0] - levels[2] <= 3.5 and levels[2] - levels[3] >= depth + 0.60):
            pending.append((i, levels[2], levels[3]))
    if pending:
        # Confirm the deeper sheet against nearby supported strokes before
        # crossing a fold in the gingival lip.
        from scipy.spatial import cKDTree

        support = tissue - inner >= depth + 0.60
        if np.count_nonzero(support) >= 3:
            tree = cKDTree(samples[support])
            supported_depth = tissue[support]
            for i, front, back in pending:
                dist, idx = tree.query(samples[i], k=3)
                if dist[-1] <= 1.5 and abs(np.median(supported_depth[idx]) - front) <= 0.65:
                    tissue[i], inner[i] = front, back
    if np.any(tissue - inner < depth + 0.30):
        return None
    floor = np.maximum(groove_reference(samples, tissue) - depth, inner + 0.30)
    fraction = pts[:, 2] / (depth + 0.48)
    offsets = (outer[inverse] + 0.08 if preview else
               floor[inverse] + fraction * (outer.max() + 0.6 - floor[inverse]))
    positions = points[inverse] + normals[inverse] * offsets[:, None]
    if preview:
        return lettering_preview(subdivided, positions)
    subdivided.vertices = positions
    if subdivided.volume < 0:
        subdivided.invert()
    return subdivided if subdivided.is_volume else None


def place_lettering(material_at, wall, flat, site, height, depth, *, follow_surface, preview):
    center, elevation, band = site
    if follow_surface:
        flat = flat.subdivide().subdivide()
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
        outside, floor = profile
        fraction = flat_points[:, 2] / (depth + 0.48)
        # Start every stroke above the highest sampled relief, including the
        # middle of long triangles spanning the edge of a raised gingival lip.
        offset = offset + (outside if preview else floor + fraction * (outside.max() + 1.0 - floor))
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
    recovered_rim = None
    if (auto_molar and "engraving_wall" in mesh.metadata and np.ptp(guide[:, 2]) < 0.01
            and not len(mesh.metadata.get("engraving_molar_targets", ()))
            and not len(mesh.metadata.get("engraving_tooth_columns", ()))):
        # Older reviews sometimes store a horizontal section several mm below
        # the real rim. Trace only upright walls connected to the bottom.
        from scipy.spatial import cKDTree
        upright = np.abs(mesh.face_normals[:, 2]) < 0.08
        adj = mesh.face_adjacency
        labels = trimesh.graph.connected_component_labels(adj[upright[adj].all(axis=1)], node_count=len(mesh.faces))
        seed = upright & (mesh.vertices[mesh.faces, 2].min(axis=1) < mesh.bounds[0, 2] + 0.3)
        wall_faces = upright & np.isin(labels, np.unique(labels[seed]))
        vertices = mesh.vertices[np.unique(mesh.faces[wall_faces])]
        if len(vertices):
            neighbors = cKDTree(vertices[:, :2]).query_ball_point(guide[:, :2], 0.65)
            guide = guide.copy()
            for j, indices in enumerate(neighbors):
                if indices:
                    guide[j, 2] = max(guide[j, 2], vertices[indices, 2].max() - 0.25)
            if np.ptp(guide[:, 2]) > 0.5:
                recovered_rim = np.r_[guide[:, 2], guide[0, 2]]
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
    wall.gum_rim = None
    if recovered_rim is not None:
        wall.gum_rim = recovered_rim
        # The recoverable upright section ends below the rounded shoulder.
        positions = [(gum_gap_mm - lift, recovered_rim) for lift in (2.5, 2., 1., 0., -1.)] + positions
    if len(molars) or (auto_molar and "engraving_tooth_columns" in mesh.metadata):
        gingival = np.asarray(mesh.metadata.get("engraving_gingival_heights", []))
        if gingival.shape == (len(guide),):
            rim = np.r_[gingival, gingival[0]]
            wall.gum_rim = rim
            positions = [(gum_gap_mm + drop, rim) for drop in (0., 0.5, 1., 2.)] + positions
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
                sites = list(wall_sites(wall, width, height, bottom, top, rotation, forward_mm, gap, sides, molars,
                                        gingival, auto_molar=auto_molar))
                if all(sites):
                    yield wall, height, lettering(height, width_factor), sites, gap < 0 or gingival is not None


def _lettering_cap(flat):
    points = np.asarray(flat.vertices)
    return np.asarray(flat.faces)[(points[flat.faces, 2] == points[:, 2].max()).all(axis=1)]


def _manual_frame(placement):
    origin, normal, up = (np.asarray(value, dtype=float) for value in placement)
    normal = normal / np.linalg.norm(normal)
    right = np.cross(up, normal)
    if np.linalg.norm(right) < 1e-8:
        right = np.cross(np.eye(3)[np.argmin(np.abs(normal))], normal)
    right = right / np.linalg.norm(right)
    basis = np.vstack((right, np.cross(normal, right), normal))
    return origin, basis


def _manual_lettering_layout(text, text_height, depth, font, autofit, placement):
    shape = lettering_shape(text, font)
    origin, basis = _manual_frame(placement)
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
            thickness = abs(float((hits[0] - hits[1]) @ normal))
            return (f"The wall is too thin or interrupted for {depth:g} mm of engraving. "
                    f"Two surfaces were detected {thickness:.2f} mm apart under the text. "
                    "Reduce Depth or pick a thicker surface.")
    return None


def _shell_between(faces, top, bottom):
    """A closed solid from a patch of faces, with `top` and `bottom` the two copies of its vertices."""
    n = len(top)
    edges = trimesh.geometry.faces_to_edges(faces)
    boundary = edges[trimesh.grouping.group_rows(np.sort(edges, axis=1), require_count=1)]
    a, b = boundary.T
    shell = np.vstack((faces, faces[:, ::-1] + n, np.c_[b, a, a+n], np.c_[b, a+n, b+n]))
    solid = trimesh.Trimesh(np.vstack((top, bottom)), shell, process=False)
    solid.remove_unreferenced_vertices()
    return solid


def freehand_cutter(mesh, text, font, height, depth, placement, *, locator=None, complete=False, hollow=False,
                    raised=False, allow_backing=False):
    """The tool for lettering at a picked point.

    Engraving returns a groove cutter. With `allow_backing`, a thin Hollow wall is thickened locally: the pad is
    returned in `cutter.metadata["freehand_backing"]`. With `raised` the tool is a solid that stands `depth` mm
    above the surface (to be added to the model) and is embedded 0.25 mm into it.
    """
    from .printable_edit import patch_locator

    if locator is None:
        locator = patch_locator(mesh)
    points, faces, contact, cosine, normal = _project_freehand(
        locator, text, font, height, placement,
    )
    if complete and not contact.all():
        return None
    faces = faces[contact[faces].all(axis=1)]
    if not len(faces):
        raise ValueError("The text does not overlap the picked surface.")
    if raised:
        solid = _shell_between(faces, points + depth * normal, points - 0.25 * normal)
        return solid
    # Offset along parallel rays to keep the glyph outlines aligned. On a
    # sloped facet the ray travels farther to reach the requested normal depth.
    n = len(points)
    origin, basis = _manual_frame(placement)
    local = (points[contact] - origin) @ basis.T
    extra = np.zeros(n)
    extra[contact] = local[:, 2] - groove_reference(local[:, :2], local[:, 2])
    travel = depth / np.maximum(cosine, 0.45) + extra
    top = local[:, 2].max() + 1.5
    cap = points + (top - (points - origin) @ normal)[:, None] * normal
    vertices = np.vstack((cap, points - travel[:, None] * normal))
    needs_backing = False
    if hollow or mesh.metadata.get("model_type") == "Hollow":
        from vtkmodules.vtkCommonCore import reference
        t, sub, cell = reference(0.), reference(0), reference(0)
        hit, param = [0.] * 3, [0.] * 3
        # The flat common floor can run deeper than the wall on curved or stepped surfaces. Where the
        # cavity is closer than the floor, make the groove shallower there (keeping a 0.4 mm skin) and only
        # refuse, or thicken the wall locally, when the wall cannot hold the requested depth at all.
        for i in np.unique(faces):
            start = points[i] - 0.01 * normal
            if not locator.IntersectWithLine(start, vertices[n+i] - 0.20 * normal, 1e-7, t, hit, param, sub, cell):
                continue
            wall = float(np.linalg.norm(np.asarray(hit) - points[i]))
            if wall < 0.05:  # the surface skin itself, not the cavity
                if not locator.IntersectWithLine(points[i] - 0.06 * normal, vertices[n+i] - 0.20 * normal,
                                                 1e-7, t, hit, param, sub, cell):
                    continue
                wall = float(np.linalg.norm(np.asarray(hit) - points[i]))
            needed = depth / max(cosine[i], 0.45) + 0.2
            if wall - 0.4 < needed:
                if complete:
                    return None
                if allow_backing:
                    needs_backing = True
                    continue
                raise ValueError(
                    "The engraving floor would enter the Hollow cavity: the wall under the text is "
                    f"{wall:.2f} mm but {needed + 0.4:.2f} mm is needed. Move the text or reduce depth.")
            vertices[n+i] = points[i] - (wall - 0.4) * normal
    if needs_backing:
        # Follow the surface at a constant depth instead of a common flat floor, then fill the wall behind it.
        contour = depth / np.maximum(cosine, 0.45)
        vertices = np.vstack((cap, points - contour[:, None] * normal))
        cutter = _shell_between(faces, vertices[:n], vertices[n:])
        cutter.metadata["freehand_backing"] = _backing_pad(locator, text, font, height, placement,
                                                           float(contour[np.unique(faces)].max()) + 0.65)
        return cutter
    return _shell_between(faces, vertices[:n], vertices[n:])


def _backing_pad(locator, text, font, height, placement, thickness):
    """A slab under and around the lettering that fills the thin wall, `thickness` mm deep."""
    from scipy import ndimage

    flat = _freehand_label(text, font)
    low, high = flat.vertices[:, :2].min(axis=0), flat.vertices[:, :2].max(axis=0)
    margin = 1.2 / height
    step = 0.3 / height
    xs = np.arange(low[0] - margin, high[0] + margin + step, step)
    ys = np.arange(low[1] - margin, high[1] + margin + step, step)
    grid = np.array([[x, y, 0.] for y in ys for x in xs])
    width, rows = len(xs), len(ys)
    index = np.arange(width * rows).reshape(rows, width)
    plate = trimesh.Trimesh(grid, np.vstack((
        np.c_[index[:-1, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, 1:].ravel()],
        np.c_[index[:-1, :-1].ravel(), index[1:, 1:].ravel(), index[1:, :-1].ravel()],
    )), process=False)
    points, faces, contact, _, normal = _project_freehand(locator, text, font, height, placement, label=plate)
    ok = contact.reshape(rows, width)
    cells = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
    cells = ndimage.binary_opening(cells, structure=np.ones((3, 3)))
    labels, count = ndimage.label(cells)
    if not count:
        raise ValueError("The text does not overlap the picked surface.")
    cells = labels == (1 + int(np.argmax(ndimage.sum(cells, labels, range(1, count + 1)))))
    quad = index[:-1, :-1][cells]
    pad_faces = np.vstack((np.c_[quad, quad + 1, quad + width + 1], np.c_[quad, quad + width + 1, quad + width]))
    pad = _shell_between(pad_faces, points - 0.02 * normal, points - thickness * normal)
    if not pad.is_volume:
        raise ValueError("The wall behind the text is too thin and uneven here. Move the text to a thicker area.")
    return pad


@lru_cache(maxsize=8)
def _freehand_label(text, font):
    flat = cutter_mesh(lettering_shape(text, font), 1.0, 0.3)
    points = flat.vertices.copy()
    points[:, 1] -= 0.5
    points[:, 2] = 0
    return lettering_preview(flat, points).subdivide().subdivide()


def _project_freehand(locator, text, font, height, placement, label=None):
    """Drape glyph samples onto the outward-facing sheet near the picked point."""
    from vtkmodules.vtkCommonCore import reference
    from vtkmodules.util.numpy_support import vtk_to_numpy

    if label is None:
        label = _freehand_label(text, font)
    origin, basis = _manual_frame(placement)
    normal = basis[2]
    points = label.vertices * height @ basis + origin
    contact = np.zeros(len(points), dtype=bool)
    cosine = np.ones(len(points))
    reach = np.clip(np.ptp(label.vertices[:, 0]) * height * 0.45, 3., 12.)
    surface = locator.GetDataSet()
    hit_cells = np.full(len(points), -1, dtype=int)
    intersections = points.copy()
    t, sub, cell = reference(0.), reference(0), reference(0)
    hit, param = [0.] * 3, [0.] * 3
    for i, p in enumerate(points):
        if locator.IntersectWithLine(p + reach * normal, p - reach * normal, 1e-7,
                                     t, hit, param, sub, cell):
            hit_cells[i] = int(cell)
            intersections[i] = hit
    found = np.flatnonzero(hit_cells >= 0)
    indices = vtk_to_numpy(surface.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    triangles = vtk_to_numpy(surface.GetPoints().GetData())[indices[hit_cells[found]]]
    facets = trimesh.triangles.cross(triangles)
    alignment = (facets @ normal) / np.maximum(np.linalg.norm(facets, axis=1), 1e-12)
    good = alignment >= 0.18
    contact[found[good]] = True
    cosine[found[good]] = alignment[good]
    # Do not bridge separate sheets across a sudden jump in ray distance.
    edges = label.edges_unique
    a, b = edges[contact[edges].all(axis=1)].T
    jump = np.abs((intersections[a] - intersections[b]) @ normal)
    discontinuous = jump > 0.35 + 4.5 * np.linalg.norm(points[a] - points[b], axis=1)
    contact[a[discontinuous]] = contact[b[discontinuous]] = False
    points[contact] = intersections[contact]
    return points, label.faces, contact, cosine, normal


def freehand_preview(locator, text, font, height, depth, placement):
    points, faces, contact, _, normal = _project_freehand(locator, text, font, height, placement)
    return trimesh.Trimesh(points + 0.05 * normal, faces, process=False), contact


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
    outer, inner, next_surface = profile[:, np.argsort(order)]
    grid = np.column_stack([coord.ravel() for coord in np.meshgrid(xs, ys)])
    floor = groove_reference(grid, outer.ravel()).reshape(outer.shape)
    missing = depth + 0.65 - (floor - inner)
    if np.any((missing > 0) & (floor - depth - 0.85 <= next_surface)):
        return None
    backing_depth = depth + 0.65
    if (not np.any(missing > 0) or np.max(np.abs(np.diff(outer, axis=0))) > 0.45
            or np.max(np.abs(np.diff(outer, axis=1))) > 0.45):
        return None
    profile_at = RegularGridInterpolator((ys, xs), outer)
    outside = profile_at(points[:, [1, 0]])
    floor_at = RegularGridInterpolator((ys, xs), floor)
    corners = np.arange(len(grid)).reshape(len(ys), len(xs))
    a, b = corners[:-1, :-1].ravel(), corners[:-1, 1:].ravel()
    c, d = corners[1:, :-1].ravel(), corners[1:, 1:].ravel()
    faces = np.vstack((np.column_stack((a, b, d)), np.column_stack((a, d, c))))
    backing = trimesh.creation.extrude_triangulation(grid, faces, backing_depth - 0.20)
    x, y, z = np.asarray(backing.vertices).T
    outer_cap = backing.faces[(z[backing.faces] == z.max()).all(axis=1)]
    backing.vertices = to_world(x, y, np.where(z > 0, profile_at(np.c_[y, x]), floor_at(np.c_[y, x])) + z - backing_depth)
    if not cap_is_clear(backing.vertices, outer_cap):
        return None
    if preview:
        return lettering_preview(flat, to_world(points[:, 0], points[:, 1], outside + 0.08)), None
    cutter = flat.copy()
    cutter.vertices = to_world(points[:, 0], points[:, 1],
                               np.where(points[:, 2] > 0, outside, floor_at(points[:, [1, 0]])) + points[:, 2] - depth)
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
        np.any(thickness < 0.40)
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
                        forward_mm, gum_gap_mm, autofit, wall_side, manual_placement, auto_molar, preview, hollow,
                        protected_surface=None, anchors=None, rim_level=None):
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

    tooth_bounds = None
    if protected_surface is not None and len(protected_surface):
        from scipy.spatial import cKDTree

        # Include gingiva/tooth transition triangles and a clearance margin.
        nearest = cKDTree(protected_surface).query(mesh.vertices, distance_upper_bound=0.25)[0]
        marked = np.isfinite(nearest)[mesh.faces].any(axis=1)
        triangles = mesh.vertices[mesh.faces[marked]]
        tooth_bounds = (np.vstack((triangles.min(axis=1), protected_surface)) - 0.25,
                       np.vstack((triangles.max(axis=1), protected_surface)) + 0.25)

    columns = np.asarray(mesh.metadata.get("engraving_tooth_columns", []))
    def clears_teeth(part):
        if len(columns) and hits_tooth_columns(part, columns):
            return False
        if tooth_bounds is None:
            return True
        lo, hi = part.bounds
        return not np.any(np.all(tooth_bounds[0] <= hi, axis=1) & np.all(tooth_bounds[1] >= lo, axis=1))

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
        if tooth_bounds is not None or len(columns) or (auto_molar and len(mesh.metadata.get("engraving_molar_targets", ()))):
            # Rank local shifts from the preferred molar site by travel in mm.
            bottom = mesh.bounds[0, 2] + 0.85
            sides = [sorted(
                ((c, z - drop, band) for c, z, band in sites for drop in (0., 0.5, 1., 2., 3.)
                 if z - drop >= bottom),
                key=lambda site: np.hypot(site[0] - sites[0][0], site[1] - sites[0][1]),
            ) for sites in sides]
        if anchors is not None:
            for anchor, sites in zip(anchors, sides, strict=True):
                xy = wall.guide[:-1, :2]
                center = wall.distances[np.argmin(np.linalg.norm(xy - anchor[:2], axis=1))]
                elevation = anchor[2] - height
                if sites and elevation >= max(mesh.bounds[0, 2] + 0.85, sites[0][1] - 0.25):
                    band = sites[0][2] - sites[0][0] + center
                    # Prefer the displayed height on the same wall. Small arc
                    # shifts can find support under the end letters of a long name.
                    sites[:0] = [(center + shift, elevation, band + shift)
                                 for shift in (0., -0.75, 0.75, -1.5, 1.5, -3., 3.)]
        if rim_level is not None and wall.gum_rim is not None:
            for sites in sides:
                center, _, band = sites[0]
                sites[:0] = [(center + shift, rim_level - drop, band + shift)
                             for drop in (0., 0.25, 0.5)
                             for shift in (0., -1., 1., -2., 2., -3., 3., -4., 4.)]
            rim_level = None
        lettering = []
        for sites in sides:
            for site in sites:
                if follow_surface and wall.gum_rim is not None:
                    part = place_on_gum_rim(backing_locator(), wall, flat, site, depth, preview)
                else:
                    part = place_lettering(
                        material_at, wall, flat, site, height, depth,
                        follow_surface=follow_surface or tooth_bounds is not None or bool(len(columns)), preview=preview,
                    )
                if part is not None and clears_teeth(part):
                    lettering.append((part, None))
                    break
            else:
                # A section of the rectangular text band can miss the wall
                # between letters. Try just the actual strokes at nearby sites.
                direct = None
                for center, elevation, _ in sites[:3]:
                    xy = wall.at(center)[0, :2]
                    normal = np.r_[wall.normal(center)[0], 0.]
                    placement = (np.r_[xy, elevation + height / 2], normal, [0., 0., 1.])
                    candidate = freehand_cutter(mesh, text, font, height, depth, placement,
                                                locator=backing_locator(), complete=True, hollow=hollow)
                    if candidate is not None and clears_teeth(candidate):
                        if preview:
                            candidate, _ = freehand_preview(backing_locator(), text, font, height, depth, placement)
                        direct = (candidate, None)
                        break
                lettering.append(direct)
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
                if backed is not None and all(clears_teeth(p) for p in backed if p is not None):
                    lettering.append(backed)
                    break
            else:
                break
        if len(lettering) == len(sides):
            return lettering, height
    raise ValueError("Automatic engraving could not fit the full text on a continuous wall at the requested position and depth.")


def hits_tooth_columns(part, columns):
    lo, hi = part.bounds
    xy = columns[:, :2] * 0.5
    return np.any(((xy <= hi[:2] + 0.25) & (xy + 0.5 >= lo[:2] - 0.25)).all(axis=1)
                  & (columns[:, 2] <= hi[2] + 0.25))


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


def automatic_engraving_plan(mesh, text, *, hollow, protected_surface=None, **options):
    if (options["wall_side"] == "both" and options["text_height"] and not options["autofit"]
            and options["manual_placement"] is None):
        # A difficult wall must not force the other name down to its fallback level.
        parts = []
        level = None
        if (options["auto_molar"] and not len(mesh.metadata.get("engraving_tooth_columns", ()))
                and not len(mesh.metadata.get("engraving_molar_targets", ()))):
            layout = next(_lettering_layout(
                mesh, text, options["cut_height"], options["rear_rotation"], options["text_height"],
                options["depth"], options["font"], options["forward_mm"], options["gum_gap_mm"],
                False, "both", True,
            ), None)
            if layout and layout[0].gum_rim is not None:
                level = np.mean([sites[0][1] for sites in layout[3]])
        for side in ("left", "right"):
            side_options = {**options, "wall_side": side}
            if level is None:
                single, height = automatic_engraving_plan(
                    mesh, text, hollow=hollow, protected_surface=protected_surface, **side_options)
            else:
                single, height = _position_engraving(
                    mesh, text, hollow=hollow, protected_surface=protected_surface,
                    preview=False, rim_level=level, **side_options)
            parts.extend(single)
        return parts, height
    anchors = None
    if (options["text_height"] or 0) > 1.8 and "engraving_wall" in mesh.metadata:
        try:
            reference, _ = _position_engraving(
                mesh, text, **{**options, "text_height": 1.8, "autofit": True},
                preview=True, hollow=hollow, protected_surface=protected_surface,
            )
        except ValueError:
            pass
        else:
            anchors = [np.r_[part.bounds.mean(axis=0)[:2], part.bounds[1, 2]] for part, _ in reference]
    return _position_engraving(mesh, text, **options, preview=False, hollow=hollow,
                               protected_surface=protected_surface, anchors=anchors)


def engraving_contact_patch(mesh, plan):
    """Extract the original surface inside the exact Boolean cutters used on Apply."""
    from .manifold_mesh import as_manifold

    original = as_manifold(mesh).as_original()
    patches = []
    for cutter, _ in plan[0]:
        clipped = (original ^ as_manifold(cutter)).to_mesh64()
        for owner, start, stop in zip(clipped.run_original_id, clipped.run_index[:-1], clipped.run_index[1:], strict=True):
            if owner == original.original_id() and stop > start:
                patch = trimesh.Trimesh(clipped.vert_properties[:, :3],
                                        clipped.tri_verts[int(start)//3:int(stop)//3], process=False)
                patch.remove_unreferenced_vertices()
                patches.append(patch)
    if not patches:
        raise ValueError("The lettering does not touch the model.")
    return trimesh.util.concatenate(patches)


class EngravingVolumeError(ValueError):
    """The cut passed placement checks but failed at STL coordinate precision."""


def _separate_touching_edges(solid, mesh):
    """Resolve isolated contacts at STL precision, retaining one closed solid."""
    from manifold3d import Manifold, OpType
    from .manifold_mesh import as_manifold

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


def automatic_raised_sites(mesh, text, *, hollow, protected_surface=None, **options):
    """Picked-spot style placements (origin, outward normal, up) for raised letters, taken from the
    positions the automatic engraving plan chooses on each wall."""
    options.setdefault("manual_placement", None)
    cutters, height = automatic_engraving_plan(mesh, text, hollow=hollow, protected_surface=protected_surface, **options)
    if not cutters:
        raise ValueError("No safe place was found for raised letters.")
    centers = np.array([cutter.bounds.mean(axis=0) for cutter, _ in cutters])
    from scipy.spatial import cKDTree

    # Nearest surface triangle by centroid (no rtree dependency); the draping step refines the exact contact.
    _, triangles = cKDTree(mesh.triangles_center).query(centers)
    sites = []
    for center, triangle in zip(centers, triangles):
        normal = mesh.face_normals[triangle]
        point = center - normal * float((center - mesh.triangles_center[triangle]) @ normal)
        sites.append((point, normal, np.array([0., 0., 1.])))
    return sites, height


def engrave_name(mesh, text, *, cut_height=None, rear_rotation=None, hollow=False,
                 text_height=None, depth=0.30, font="Arial", forward_mm=6.0, gum_gap_mm=0.15,
                 autofit=True, wall_side="both", manual_placement=None, auto_molar=True, protected_surface=None,
                 progress=None, freehand=False, prepared_plan=None, raised=False):
    if raised and manual_placement is None:
        # No picked spot (Batch, Folder Watch): find where the automatic engraving would go and
        # raise the letters on the same wall, one pass per wall.
        sites, found_height = automatic_raised_sites(
            mesh, text, cut_height=cut_height, rear_rotation=rear_rotation, hollow=hollow,
            text_height=text_height, depth=depth, font=font, forward_mm=forward_mm, gum_gap_mm=gum_gap_mm,
            autofit=autofit, wall_side=wall_side, auto_molar=auto_molar, protected_surface=protected_surface)
        result = mesh
        for placement in sites:
            result = engrave_name(result, text, hollow=hollow, text_height=found_height, depth=depth, font=font,
                                  manual_placement=placement, freehand=True, raised=True, progress=progress)
        return result
    if raised and not freehand:
        raise ValueError("Raised letters need a picked position. Use Pick engraving spot and click the surface.")
    options = dict(raised=raised, cut_height=cut_height, rear_rotation=rear_rotation, hollow=hollow,
                   text_height=text_height, depth=depth, font=font, forward_mm=forward_mm,
                   autofit=autofit, wall_side=wall_side, manual_placement=manual_placement,
                   auto_molar=auto_molar, protected_surface=protected_surface, progress=progress, freehand=freehand, prepared_plan=prepared_plan)
    try:
        return _engrave_at_gap(mesh, text, gum_gap_mm=gum_gap_mm, **options)
    except EngravingVolumeError as error:
        if manual_placement is not None or prepared_plan is not None:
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
                    protected_surface, progress, freehand=False, prepared_plan=None, raised=False):
    from manifold3d import Manifold, OpType

    from .catalog import validate_final_mesh
    from experiments.aligned_silhouette_base import verify_protected_surface
    from experiments.widened_base_example import as_manifold

    if progress is not None:
        progress("finding a safe position")
    if prepared_plan is not None:
        cutters, height = prepared_plan
    elif freehand and manual_placement is not None:
        validate_engraving_depth(mesh, depth)
        height = text_height if text_height is not None else 1.8
        tool = freehand_cutter(mesh, text, font, height, depth, manual_placement, hollow=hollow,
                               raised=raised, allow_backing=True)
        cutters = [(tool, tool.metadata.pop("freehand_backing", None))]
        columns = np.asarray(mesh.metadata.get("engraving_tooth_columns", []))
        if len(columns) and hits_tooth_columns(cutters[0][0], columns):
            raise ValueError("The lettering is too close to a recognized tooth. Move it toward the base.")
    else:
        planner = automatic_engraving_plan if manual_placement is None else _position_engraving
        extra = {} if manual_placement is None else {"preview": False}
        cutters, height = planner(
            mesh, text, cut_height=cut_height, rear_rotation=rear_rotation, text_height=text_height,
            depth=depth, font=font, forward_mm=forward_mm, gum_gap_mm=gum_gap_mm, autofit=autofit,
            wall_side=wall_side, manual_placement=manual_placement, auto_molar=auto_molar,
            hollow=hollow, protected_surface=protected_surface, **extra,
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
            if raised:
                engraved = result + tool
                engraved_volume = engraved.volume()
                if engraved.is_empty() or engraved_volume - volume < 0.025:
                    raise ValueError("The raised lettering did not attach to the selected surface.")
            else:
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
    if output.body_count > 1 and mesh.is_volume and mesh.body_count == 1:
        pieces = sorted(result.decompose(), key=lambda p: p.volume(), reverse=True)
        def engraving_speck(piece):
            lo, hi = np.reshape(piece.bounding_box(), (2, 3))
            return (abs(piece.volume()) < 1e-4 and np.linalg.norm(hi - lo) < 0.5
                    and (any(backing is not None for _, backing in cutters) or any(np.all(lo >= tool.bounds[0] - 0.15) and np.all(hi <= tool.bounds[1] + 0.15)
                            for tool in [cutter for cutter, _ in cutters] + [pad for _, pad in cutters if pad is not None])))
        if len(pieces) > 1 and all(engraving_speck(piece) for piece in pieces[1:]):
            result = pieces[0]
            raw = result.to_mesh64()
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
    if raised:
        grown = np.r_[mesh.bounds[0] - checked.bounds[0], checked.bounds[1] - mesh.bounds[1]]
        if grown.min() < -2e-5 or grown.max() > depth + 0.1:
            raise ValueError("The raised lettering changed the overall model bounds more than its height.")
    elif not np.allclose(checked.bounds, mesh.bounds, rtol=0, atol=2e-5):
        raise ValueError("The lettering changed the overall model bounds.")
    top = max(cutter.bounds[1, 2] for cutter, _ in cutters)
    above = np.asarray(mesh.vertices)[mesh.vertices[:, 2] > top + 0.05]
    for _, backing in cutters:
        if backing is not None and len(above):
            low, high = backing.bounds[0] - 0.1, backing.bounds[1] + 0.1
            above = above[~np.all((above >= low) & (above <= high), axis=1)]
    if len(above) and not raised:
        verify_protected_surface(above, checked)
    if protected_surface is not None and len(protected_surface):
        verify_protected_surface(protected_surface, checked)
    checked.metadata.update(mesh.metadata)
    checked.metadata.pop("hollow_face_counts", None)
    checked.metadata["engraved_name"] = True
    checked.metadata["engraved_height_mm"] = float(height)
    checked.metadata["engraved_raised"] = bool(raised)
    if any(backing is not None for _, backing in cutters):
        checked.metadata["engraving_has_backing"] = True
    return checked
