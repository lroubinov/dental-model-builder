"""Local edits to a closed Hollow STL, leaving its bottom opening intact."""

from contextvars import ContextVar

import networkx as nx
import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from shapely import contains_xy
from shapely.geometry import LineString, Point, Polygon
import trimesh
from vtkmodules.vtkCommonCore import mutable, vtkIdList
from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator
from vtkmodules.vtkFiltersGeneral import vtkIntersectionPolyDataFilter

from dental_model_builder.pipeline import ModelBuildError, _boundary_edges, _boundary_loops
from dental_model_builder.brush import triangle_neighbors
from experiments.approved_base_hollow import verify_exported_opening
from experiments.build_trimmed_scan_base import join_generated_faces, opening_projection_is_clear
from experiments.designed_base_preview import cap, orient_volume_faces, surface


def edit_hollow(mesh, selected, *, smooth=False):
    return edit_printable(mesh, selected, smooth=smooth, hollow=True)


def refine_printable_for_editing(mesh, max_edge_mm=2.5):
    """Split long editable edges without changing the shape of any triangle."""
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    changed = False
    while True:
        ends = np.roll(faces, -1, axis=1)
        delta = vertices[faces] - vertices[ends]
        split = np.einsum("fij,fij->fi", delta, delta) > max_edge_mm**2
        affected = split.any(axis=1)
        if not affected.any():
            break
        changed = True
        local_faces = faces[affected]
        local_split = split[affected]
        edges = np.sort(np.column_stack((local_faces[local_split], ends[affected][local_split])), axis=1)
        edges, inverse = np.unique(edges, axis=0, return_inverse=True)
        midpoints = np.full(local_faces.shape, -1, dtype=np.int64)
        midpoints[local_split] = inverse + len(vertices)
        vertices = np.vstack((vertices, vertices[edges].mean(axis=1)))
        refined = [faces[~affected]]
        for start in range(3):
            a, b, c = np.roll(local_faces, -start, axis=1).T
            ab, bc, ca = np.roll(midpoints, -start, axis=1).T
            one = (ab >= 0) & (bc < 0) & (ca < 0)
            two = (ab >= 0) & (bc >= 0) & (ca < 0)
            refined.extend((
                np.column_stack((a[one], ab[one], c[one])),
                np.column_stack((ab[one], b[one], c[one])),
                np.column_stack((a[two], ab[two], c[two])),
                np.column_stack((ab[two], bc[two], c[two])),
                np.column_stack((ab[two], b[two], bc[two])),
            ))
        a, b, c = local_faces.T
        ab, bc, ca = midpoints.T
        all_edges = local_split.all(axis=1)
        refined.extend(np.column_stack(triangle)[all_edges] for triangle in (
            (a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca),
        ))
        faces = np.vstack(refined)
    if not changed:
        return mesh
    return trimesh.Trimesh(vertices, faces, metadata=mesh.metadata.copy(), process=False)


def remove_pinched_selection(mesh, marked):
    """Leave ambiguous corner faces intact until the marked patch has loops."""
    selected = marked.copy()
    faces = np.asarray(mesh.faces)
    edges_by_face = mesh.edges_unique_inverse.reshape(-1, 3)
    edges = mesh.edges_unique
    total = np.bincount(edges_by_face.ravel(), minlength=len(edges))
    for _ in range(6):
        count = np.bincount(edges_by_face[selected].ravel(), minlength=len(edges))
        seam = edges[(count > 0) & (count < total)]
        degrees = np.bincount(seam.ravel(), minlength=len(mesh.vertices))
        ambiguous = (degrees > 0) & (degrees != 2)
        if not ambiguous.any():
            return selected
        selected &= ~ambiguous[faces].any(axis=1)
    return selected


def crosses_at_shared_vertex(first, second, shared):
    """Check whether the common line of the face planes enters both faces."""
    edges = [triangle[np.any(triangle != shared, axis=1)] - shared for triangle in (first, second)]
    if any(len(pair) != 2 for pair in edges):
        return True
    normals = [np.cross(*pair) for pair in edges]
    direction = np.cross(*normals)
    length = np.linalg.norm(direction)
    if length <= 1e-12 * np.linalg.norm(normals[0]) * np.linalg.norm(normals[1]):
        return True
    direction /= length
    signs = []
    for (u, v), normal in zip(edges, normals, strict=True):
        coefficients = np.array([np.dot(np.cross(direction, v), normal),
                                 np.dot(np.cross(u, direction), normal)])
        tolerance = 1e-10 * np.linalg.norm(normal) * np.linalg.norm([v, u], axis=1)
        signs.append((np.all(coefficients >= -tolerance), np.all(coefficients <= tolerance)))
    return any(a and b for a, b in zip(*signs, strict=True))


# Each worker can retain one rejected candidate for display if all retries fail.
closure_preview = ContextVar("closure_preview", default=None)


def patch_intersects_retained(vertices, patch, nearby, locator, *, self_check=False):
    """Test the lifted triangles in 3D and allow only their shared rim contacts."""
    if not len(nearby):
        return False
    ids = vtkIdList()
    tolerance = 1e-7
    other_triangles = vertices[nearby]
    other_min = other_triangles.min(axis=1)
    other_max = other_triangles.max(axis=1)
    def collision(other_triangle):
        preview = closure_preview.get()
        if not self_check and preview is not None and not preview:
            preview.update(patch=vertices[patch].copy(), contact=other_triangle.copy())
        return True

    for face_index, face in enumerate(patch):
        triangle = vertices[face]
        lower, upper = triangle.min(axis=0) - tolerance, triangle.max(axis=0) + tolerance
        locator.FindCellsWithinBounds(np.column_stack((lower, upper)).ravel(), ids)
        candidates = np.fromiter((ids.GetId(i) for i in range(ids.GetNumberOfIds())), dtype=np.int64)
        if self_check:
            candidates = candidates[candidates > face_index]
        overlaps = (other_min[candidates] <= upper).all(axis=1) & (other_max[candidates] >= lower).all(axis=1)
        for other_index in candidates[overlaps]:
            other = nearby[other_index]
            other_triangle = other_triangles[other_index]
            coplanar = mutable(0)
            start, end, owners = [0.] * 3, [0.] * 3, [0.] * 2
            hit = vtkIntersectionPolyDataFilter.TriangleTriangleIntersection(
                *triangle, *other_triangle, coplanar, start, end, owners, tolerance,
            )
            if not hit and not coplanar:
                continue
            common = face[:, None] == other
            shared = triangle[common.any(axis=1)]
            # In the coplanar case VTK reports the plane, but does not compute
            # the overlap. Project onto the two best-conditioned axes.
            if coplanar:
                if len(shared) == 2 and np.count_nonzero(common.any(axis=0)) == 2:
                    edge = shared[1] - shared[0]
                    first = triangle[~common.any(axis=1)][0]
                    second = other_triangle[~common.any(axis=0)][0]
                    if np.dot(np.cross(edge, first - shared[0]), np.cross(edge, second - shared[0])) < 0:
                        continue
                normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
                axes = np.arange(3) != np.argmax(np.abs(normal))
                overlap = Polygon(triangle[:, axes]).intersection(Polygon(other_triangle[:, axes]))
                if overlap.is_empty:
                    continue
                if len(shared) == 0 or len(shared) == 3:
                    return collision(other_triangle)
                contact = Point(shared[0, axes]) if len(shared) == 1 else LineString(shared[:, axes])
                if not contact.buffer(tolerance).covers(overlap):
                    return collision(other_triangle)
            elif len(shared) == 0 or len(shared) == 3:
                return collision(other_triangle)
            elif len(shared) == 1:
                # Noncoplanar triangles sharing an entire edge can only
                # intersect along that edge. A shared vertex needs testing
                # because the intersection can extend beyond it.
                endpoints = np.asarray([start, end])
                spacing = float(np.spacing(np.float32(np.max(np.abs(shared)))))
                contact_tolerance = min(2e-5, max(1e-5, 4 * spacing))
                if (np.any(np.linalg.norm(endpoints - shared[0], axis=1) > contact_tolerance)
                        and crosses_at_shared_vertex(triangle, other_triangle, shared[0])):
                    return collision(other_triangle)
    return False


def patch_locator(mesh):
    locator = vtkStaticCellLocator()
    locator.SetDataSet(surface(mesh))
    locator.BuildLocator()
    return locator


def triangulate_spatial_ring(vertices, ring, *, area_weight):
    """Try local diagonals directly on a rim that folds in projection."""
    remaining = ring.copy()
    triangles = []
    while len(remaining) > 3:
        candidates = np.column_stack((np.roll(remaining, 1), remaining, np.roll(remaining, -1)))
        points = vertices[candidates]
        diagonal = np.linalg.norm(points[:, 2] - points[:, 0], axis=1)
        area = np.linalg.norm(trimesh.triangles.cross(points), axis=1)
        # Avoid long chords and near-collinear ears. The final candidate is
        # checked for actual crossings, including intersections with itself.
        weights = diagonal + area_weight * np.sqrt(area)
        weights[area <= 1e-10] = np.inf
        index = int(np.argmin(weights))
        if not np.isfinite(weights[index]):
            return None
        triangles.append(candidates[index])
        remaining = np.delete(remaining, index)
    triangles.append(remaining)
    patch = np.asarray(triangles)
    if np.any(np.linalg.norm(trimesh.triangles.cross(vertices[patch]), axis=1) <= 1e-10):
        return None
    return patch


class CutClosureError(ModelBuildError):
    """The exposed rim cannot be capped with the tested diagonals."""


def make_local_patch(retained, ring):
    vertices = np.asarray(retained.vertices)
    rim = vertices[ring]
    center = rim.mean(axis=0)
    centered = rim - center
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    limit = max(0.12, 0.15 * np.linalg.norm(np.ptp(rim, axis=0)))
    nearby = np.asarray(retained.faces)
    # The cap uses the existing rim vertices, so its triangles fit entirely
    # inside their 3D bounds. Check nearby faces once for all candidate planes.
    for axis in range(3):
        coord = vertices[nearby, axis]
        nearby = nearby[(coord.min(axis=1) <= rim[:, axis].max() + 1e-8)
                        & (coord.max(axis=1) >= rim[:, axis].min() - 1e-8)]
    context = trimesh.Trimesh(vertices, nearby, process=False)
    context.remove_unreferenced_vertices()
    bases = [axes, *(Rotation.from_rotvec(np.radians(angle) * axes[axis]).apply(axes)
                      for angle in (-8, 8, -15, 15) for axis in range(2))]
    crossed = False
    blocked = []
    warped = []
    for basis in bases:
        local = centered @ basis.T
        outline = Polygon(local[:, :2])
        if not outline.is_valid or outline.area <= 1e-8 or len(np.unique(local[:, :2], axis=0)) != len(ring):
            crossed = True
        elif np.ptp(local[:, 2]) > limit:
            warped.append((basis, local, outline))
        elif not opening_projection_is_clear(context, center, basis, local, outline):
            blocked.append((local, outline))
        else:
            return cap(outline, [ring], [local[:, :2]])
    # Triangulate a simple projection, then connect the original 3D boundary
    # vertices. The resulting patch can bend with the edge without moving it.
    for basis, local, outline in warped:
        if opening_projection_is_clear(context, center, basis, local, outline, include_edge_on=True):
            return cap(outline, [ring], [local[:, :2]])
        blocked.append((local, outline))
    # A brush can wrap around a ridge. If the usual near-flat projections
    # fail, try more oblique views and test their caps in actual 3D.
    locator = patch_locator(context) if len(nearby) else None
    checked = set()
    rim_edges = {tuple(sorted(edge)) for edge in zip(ring, np.roll(ring, -1), strict=True)}
    retained_edges = {tuple(edge) for edge in np.sort(trimesh.geometry.faces_to_edges(nearby), axis=1)}

    def clears_wall(patch):
        signature = frozenset(tuple(sorted(face)) for face in patch)
        if signature in checked:
            return False
        checked.add(signature)
        if any(tuple(edge) in retained_edges and tuple(edge) not in rim_edges
               for edge in np.sort(trimesh.geometry.faces_to_edges(patch), axis=1)):
            return False
        return not patch_intersects_retained(vertices, patch, nearby, locator)

    for local, outline in blocked:
        patch = cap(outline, [ring], [local[:, :2]])
        if clears_wall(patch):
            return patch
    if crossed:
        for tilt in (30, 50, 70):
            for angle in np.arange(8) * np.pi / 4:
                axis = np.cos(angle) * axes[0] + np.sin(angle) * axes[1]
                basis = Rotation.from_rotvec(np.radians(tilt) * axis).apply(axes)
                xy = centered @ basis[:2].T
                outline = Polygon(xy)
                if outline.is_valid and outline.area > 1e-8 and len(np.unique(xy, axis=0)) == len(ring):
                    patch = cap(outline, [ring], [xy])
                    if clears_wall(patch):
                        return patch
        # Large painted areas retain the existing intersection checks;
        # limit the quadratic diagonal search to local holes.
        if len(ring) <= 512:
            for weight in (0.4, -0.2, 1.0):
                patch = triangulate_spatial_ring(vertices, ring, area_weight=weight)
                if patch is None or not clears_wall(patch):
                    continue
                patch_mesh = trimesh.Trimesh(vertices, patch, process=False)
                patch_mesh.remove_unreferenced_vertices()
                if not patch_intersects_retained(vertices, patch, patch, patch_locator(patch_mesh), self_check=True):
                    return patch
    if blocked:
        reason = "The closure intersects another surface of the model."
    elif crossed:
        reason = "The folded cut edge could not be closed without crossing the model."
    else:
        reason = "No valid closure plane was found."
    raise CutClosureError(f"{reason} Select a smaller patch on a single side of the wall.")


def remesh_cut_rim(retained, ring):
    """Create a new patch with interior vertices and the original 3D seam."""
    if not 3 <= len(ring) <= 1024:
        return None
    vertices = np.asarray(retained.vertices)
    rim = vertices[ring]
    lengths = np.linalg.norm(np.roll(rim, -1, axis=0) - rim, axis=1)
    if np.any(lengths < 1e-8):
        return None
    # A slight bow can keep the new patch on the near side of a thin wall.
    # The rim itself stays fixed on all attempts.
    bow_limit = min(0.65, float(np.linalg.norm(np.ptp(rim, axis=0))) * 0.06)
    extents = np.array([rim.min(axis=0) - bow_limit, rim.max(axis=0) + bow_limit])
    nearby = np.asarray(retained.faces)
    for axis in range(3):
        coord = vertices[nearby, axis]
        nearby = nearby[(coord.min(axis=1) <= extents[1, axis]) & (coord.max(axis=1) >= extents[0, axis])]
    context = trimesh.Trimesh(vertices, nearby, process=False)
    context.remove_unreferenced_vertices()
    locator = patch_locator(context) if len(nearby) else None

    # A convex chart preserves rim order even when its 3D projection folds.
    # Use one strip of interior samples near the rim and a coarser grid within.
    count = len(ring)
    rim_ids = np.arange(count)
    expected = np.sort(np.column_stack((rim_ids, np.roll(rim_ids, -1))), axis=1)
    expected = expected[np.lexsort((expected[:, 1], expected[:, 0]))]
    centered = rim - rim.mean(axis=0)
    normal = np.cross(centered, np.roll(centered, -1, axis=0)).sum(axis=0)
    normal /= max(np.linalg.norm(normal), 1e-12)
    size = int(np.clip(np.sqrt(count), 6, 18))
    grid = np.linspace(-1, 1, size + 1)
    seeds = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    seeds = seeds[np.linalg.norm(seeds, axis=1) < 0.72]
    retained_edges = {tuple(edge) for edge in np.sort(trimesh.geometry.faces_to_edges(nearby), axis=1)}
    for steps in (np.sqrt(lengths), np.ones(count)):
        angles = 2 * np.pi * np.r_[0.0, np.cumsum(steps[:-1])] / steps.sum()
        boundary = np.column_stack((np.cos(angles), np.sin(angles)))
        band_angles = np.linspace(0, 2 * np.pi, size * 3, endpoint=False)
        band = 0.84 * np.column_stack((np.cos(band_angles), np.sin(band_angles)))
        interior_seeds = np.vstack((band, seeds))
        interior_seeds = interior_seeds[contains_xy(Polygon(boundary), *interior_seeds.T)]
        chart = np.vstack((boundary, interior_seeds))
        try:
            patch = Delaunay(chart).simplices
        except QhullError:
            continue
        local_edges, uses = np.unique(np.sort(trimesh.geometry.faces_to_edges(patch), axis=1), axis=0,
                                     return_counts=True)
        if not np.array_equal(local_edges[uses == 1], expected):
            continue
        rim_diagonals = local_edges[(uses == 2) & (local_edges[:, 1] < count)]
        if any(tuple(edge) in retained_edges for edge in np.sort(ring[rim_diagonals], axis=1)):
            continue
        interior = len(chart) - count
        directed = np.vstack((local_edges, local_edges[:, ::-1]))
        a, b = directed[directed[:, 0] >= count].T
        rows = a - count
        weights = 1 / np.maximum(np.linalg.norm(chart[a] - chart[b], axis=1), 0.01)
        inside = b >= count
        system = diags(np.bincount(rows, weights=weights, minlength=interior), format="csc") + coo_matrix(
            (-weights[inside], (rows[inside], b[inside] - count)), shape=(interior, interior),
        ).tocsc()
        rhs = np.zeros((interior, 3))
        np.add.at(rhs, rows[~inside], weights[~inside, None] * rim[b[~inside]])
        points = spsolve(system, rhs)
        if not np.isfinite(points).all():
            continue
        lookup = np.r_[ring, np.arange(len(vertices), len(vertices) + interior)]
        combined, generated = np.vstack((vertices, points)), lookup[patch]
        bulge = np.sqrt(1 - np.linalg.norm(chart[count:], axis=1)**2)[:, None] * normal
        for fraction in (0.0, 0.4, -0.4, 1.0, -1.0):
            interior_points = points + fraction * bow_limit * bulge
            combined[len(vertices):] = interior_points
            triangles = combined[generated]
            if np.any(np.linalg.norm(trimesh.triangles.cross(triangles), axis=1) <= 1e-10):
                continue
            if patch_intersects_retained(combined, generated, nearby, locator):
                continue
            local = trimesh.Trimesh(np.vstack((rim, interior_points)), patch, process=False)
            if not patch_intersects_retained(combined, generated, generated, patch_locator(local), self_check=True):
                return trimesh.Trimesh(combined, np.vstack((retained.faces, generated)), process=False)
    return None


def close_cut_rim(retained, ring):
    try:
        patch = make_local_patch(retained, ring)
    except CutClosureError:
        replacement = remesh_cut_rim(retained, ring)
        if replacement is None:
            raise
        return replacement
    vertices, faces = join_generated_faces(retained.vertices, retained.faces, patch)
    return trimesh.Trimesh(vertices, faces, process=False)


def flat_fill_cut_rim(retained, ring):
    """Build a planar center with a short transition to the original rim."""
    vertices = np.asarray(retained.vertices)
    rim = vertices[ring]
    center = rim.mean(axis=0)
    centered = rim - center
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    bases = [axes, *(Rotation.from_rotvec(np.radians(angle) * axes[axis]).apply(axes)
                    for angle in (-10, 10, -25, 25, -45, 45) for axis in (0, 1))]
    for basis in bases:
        local = centered @ basis.T
        xy = local[:, :2]
        outline = Polygon(xy)
        if not outline.is_valid or outline.area <= 1e-8 or len(np.unique(xy, axis=0)) != len(ring):
            continue
        combined = vertices
        try:
            if np.ptp(local[:, 2]) <= 1e-5:
                patch = cap(outline, [ring], [xy])
            else:
                width = min(0.35, 0.30 * outline.area / outline.length)
                inset = outline.buffer(-width)
                islands = [inset] if inset.geom_type == "Polygon" else list(inset.geoms)
                if not islands or any(part.is_empty or len(part.interiors) for part in islands):
                    continue
                inner_xy = [np.asarray(part.exterior.coords[:-1]) for part in islands]
                inner = np.vstack(inner_xy)
                index = len(vertices) + np.r_[0, np.cumsum([len(coords) for coords in inner_xy])]
                inner_rings = [np.arange(first, last) for first, last in zip(index[:-1], index[1:], strict=True)]
                collar = Polygon(xy, inner_xy)
                if not collar.is_valid:
                    continue
                patch = np.vstack((
                    cap(collar, [ring, *inner_rings], [xy, *inner_xy]),
                    *(cap(part, [ids], [coords])
                      for part, ids, coords in zip(islands, inner_rings, inner_xy, strict=True)),
                ))
                flat = np.c_[inner, np.full(len(inner), np.median(local[:, 2]))]
                combined = np.vstack((vertices, flat @ basis + center))
        except (ValueError, KeyError):
            continue
        triangles = combined[patch]
        if np.any(np.linalg.norm(trimesh.triangles.cross(triangles), axis=1) <= 1e-10):
            continue
        low, high = triangles.min(axis=(0, 1)) - 1e-7, triangles.max(axis=(0, 1)) + 1e-7
        nearby = np.asarray(retained.faces)
        for axis in range(3):
            coord = vertices[nearby, axis]
            nearby = nearby[(coord.min(axis=1) <= high[axis]) & (coord.max(axis=1) >= low[axis])]
        context = trimesh.Trimesh(vertices, nearby, process=False)
        context.remove_unreferenced_vertices()
        if len(nearby) and patch_intersects_retained(combined, patch, nearby, patch_locator(context)):
            continue
        merged, faces = join_generated_faces(combined, retained.faces, patch)
        return trimesh.Trimesh(merged, faces, process=False)
    raise CutClosureError("Flat fill could not find a plane that joins the selected opening without crossing the model.")


def delete_printable_faces(mesh, selected):
    """Remove exactly the selected triangles. Keep the result as an editable draft."""
    marked = np.zeros(len(mesh.faces), dtype=bool)
    marked[selected] = True
    count = int(marked.sum())
    if not count or marked.all():
        raise ModelBuildError("Select some triangles and leave part of the model in place.")
    candidate = trimesh.Trimesh(mesh.vertices, mesh.faces[~marked], process=False)
    candidate.remove_unreferenced_vertices()
    candidate.metadata.update(mesh.metadata)
    candidate.metadata["printable_open_draft"] = True
    candidate.metadata["marked_faces_requested"] = count
    candidate.metadata["marked_faces_applied"] = count
    if len(_boundary_edges(candidate)):
        return candidate
    if candidate.is_volume and candidate.body_count == 1 and np.isclose(
        candidate.bounds[0, 2], mesh.bounds[0, 2], atol=1e-5, rtol=0,
    ):
        if candidate.metadata.get("model_type") != "Hollow":
            candidate.metadata.pop("printable_open_draft", None)
        else:
            from experiments.approved_base_hollow import HollowOpeningError

            try:
                verify_exported_opening(candidate)
            except HollowOpeningError:
                pass
            else:
                candidate.metadata.pop("printable_open_draft", None)
    return candidate


def find_printable_holes(mesh):
    """Return unambiguous open-edge loops and the count of remaining open edges."""
    edges = _boundary_edges(mesh)
    degrees = np.bincount(edges.ravel(), minlength=len(mesh.vertices))
    loops = [ring for ring in _boundary_loops(mesh, edges=edges) if np.all(degrees[ring] == 2)]
    return loops, len(edges) - sum(map(len, loops))


def find_touching_holes(mesh):
    """Split consistently oriented boundary circuits at shared vertices."""
    counts = np.bincount(mesh.edges_unique_inverse)
    boundary = np.asarray(mesh.edges)[counts[mesh.edges_unique_inverse] == 1]
    graph = nx.DiGraph()
    graph.add_edges_from(boundary.tolist())
    groups = []
    for component in nx.weakly_connected_components(graph):
        if all(graph.degree(vertex) == 2 for vertex in component):
            continue
        subgraph = graph.subgraph(component)
        if not nx.is_eulerian(subgraph):
            continue
        rings = []
        path = []
        positions = {}
        for first, last in nx.eulerian_circuit(subgraph, source=min(component)):
            if not path:
                path.append(first)
                positions[first] = 0
            if last in positions:
                start = positions[last]
                rings.append(np.asarray(path[start:], dtype=np.int64))
                for vertex in path[start + 1:]:
                    del positions[vertex]
                del path[start + 1:]
            else:
                positions[last] = len(path)
                path.append(last)
        if len(rings) > 1 and all(len(ring) >= 3 for ring in rings):
            groups.append(tuple(rings))
    return groups


def fill_printable_hole(mesh, ring, *, hollow=False):
    return fill_printable_holes(mesh, (ring,), hollow=hollow)


def reopen_junction_corners(mesh, rings, junctions, *, clip_mm=0.18):
    """Join openings by trimming a tiny corner of the retained surface fans."""
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    floor = mesh.bounds[0, 2] + 1e-5
    selected_edges = {
        tuple(sorted((int(a), int(b))))
        for ring in rings for a, b in zip(ring, np.roll(ring, -1), strict=True)
    }
    untouched = set(map(tuple, _boundary_edges(mesh))) - selected_edges
    for junction in junctions:
        incident = np.argwhere(faces == junction)
        face_ids, corners = incident.T
        if len(np.unique(face_ids)) != len(face_ids):
            raise CutClosureError("A boundary corner contains a degenerate triangle.")
        rim_edges = faces[face_ids[:, None], (corners[:, None] + [1, 2]) % 3]
        link = nx.from_edgelist(rim_edges.tolist())
        fans = []
        for nodes in nx.connected_components(link):
            if sum(link.degree(point) == 1 for point in nodes) != 2 or any(link.degree(point) > 2 for point in nodes):
                raise CutClosureError("The boundary corner does not have separate open surface fans.")
            indices = np.flatnonzero(np.isin(rim_edges[:, 0], list(nodes)))
            crosses_base = np.any(vertices[list(nodes), 2] <= floor)
            area = trimesh.triangles.area(vertices[faces[face_ids[indices]]]).sum()
            fans.append((crosses_base, area, indices))
        fans.sort(key=lambda fan: (fan[0], fan[1]), reverse=True)
        removed = np.zeros(len(faces), dtype=bool)
        replacements = []
        for crosses_base, _, indices in fans[1:]:
            if crosses_base or vertices[junction, 2] <= floor:
                raise CutClosureError("Local junction repair would alter the bottom rim.")
            original_rim = rim_edges[indices]
            nodes, inverse = np.unique(original_rim, return_inverse=True)
            branches = vertices[nodes] - vertices[junction]
            lengths = np.linalg.norm(branches, axis=1)
            if np.any(lengths <= 5e-5):
                raise CutClosureError("The boundary corner has edges too short to separate.")
            fractions = np.minimum(0.30, clip_mm / lengths)
            cuts = inverse.reshape(original_rim.shape) + len(vertices)
            a, b = original_rim.T
            cut_a, cut_b = cuts.T
            replacements.extend((np.column_stack((cut_a, a, b)), np.column_stack((cut_a, b, cut_b))))
            removed[face_ids[indices]] = True
            vertices = np.vstack((vertices, vertices[junction] + fractions[:, None] * branches))
        if replacements:
            faces = np.vstack((faces[~removed], *replacements))
    adjusted = trimesh.Trimesh(vertices, faces, process=False)
    edges = _boundary_edges(adjusted)
    if not untouched.issubset(map(tuple, edges)):
        raise CutClosureError("The junction repair would change another opening.")
    repaired_edges = np.asarray([edge for edge in edges if tuple(edge) not in untouched], dtype=np.int64).reshape(-1, 2)
    repaired_rings = _boundary_loops(adjusted, edges=repaired_edges)
    degrees = np.bincount(repaired_edges.ravel(), minlength=len(vertices))
    if (not repaired_rings or np.any((degrees != 0) & (degrees != 2))
            or sum(map(len, repaired_rings)) != len(repaired_edges)):
        raise CutClosureError("The joined openings still do not form complete boundaries.")
    return adjusted, repaired_rings


def repair_rim_band(mesh, rings, expected, *, hollow, flat):
    """Retreat a jagged cut by at most two face layers inside a 0.45 mm band."""
    original_boundary = {tuple(edge) for edge in _boundary_edges(mesh)}
    selected = {tuple(sorted((a, b))) for ring in rings for a, b in zip(ring, np.roll(ring, -1))}
    untouched = original_boundary - selected
    protected = np.unique(list(untouched)) if untouched else np.empty(0, dtype=np.int64)
    rim = np.unique(np.concatenate(rings))
    vertices = np.asarray(mesh.vertices)
    rim_tree = cKDTree(vertices[rim])
    floor = mesh.bounds[0, 2] + 1e-5
    current = mesh
    for _ in range(2):
        # Keep original vertex IDs so other open edges must match exactly.
        faces = np.asarray(current.faces)
        adjacent = np.flatnonzero(np.isin(faces, rim).any(axis=1))
        local = faces[adjacent]
        triangles = vertices[local]
        centers = triangles.mean(axis=1)
        radius = np.linalg.norm(triangles - centers[:, None], axis=2).max(axis=1)
        inside = rim_tree.query(centers)[0] + radius <= 0.45
        removable = inside & (vertices[local, 2] > floor).all(axis=1) & ~np.isin(local, protected).any(axis=1)
        if not removable.any():
            break
        current = trimesh.Trimesh(vertices, np.delete(faces, adjacent[removable], axis=0), process=False)
        boundary = {tuple(edge) for edge in _boundary_edges(current)}
        if not untouched.issubset(boundary) or not boundary - untouched:
            break
        edges = np.asarray(sorted(boundary - untouched), dtype=np.int64)
        rim, degree = np.unique(edges, return_counts=True)
        if np.any(degree != 2):
            continue
        loops = _boundary_loops(current, edges=edges)
        if sum(map(len, loops)) != len(edges):
            continue
        try:
            result = finish_hole_group(mesh, current, loops, expected, [], hollow=hollow, flat=flat)
        except CutClosureError:
            continue
        if not expected and (not result.is_volume or result.body_count != 1):
            continue
        result.metadata["rim_band_repair"] = True
        return result
    raise CutClosureError("The local cut boundary could not be rebuilt within 0.45 mm.")


def fill_selected_openings(mesh, groups, *, hollow=False, flat=False):
    if len(groups) == 1:
        return fill_printable_holes(mesh, groups[0], hollow=hollow, flat=flat)
    loops, unresolved = find_printable_holes(mesh)
    if all(len(group) == 1 for group in groups):
        rings = [group[0] for group in groups]
        if all(len(ring) < 128 and any(np.array_equal(ring, loop) for loop in loops) for ring in rings):
            expected = sum(map(len, loops)) + unresolved - sum(map(len, rings))
            try:
                return finish_hole_group(mesh, mesh, rings, expected, [], hollow=hollow, flat=flat)
            except CutClosureError:
                pass

    def key(current, group):
        return frozenset(frozenset(map(tuple, current.vertices[ring].astype(np.float32))) for ring in group)

    wanted = [key(mesh, group) for group in groups]
    result = mesh
    for index, target in enumerate(wanted):
        if not index:
            selected = groups[0]
        else:
            loops, unresolved = find_printable_holes(result)
            options = [(loop,) for loop in loops]
            if unresolved:
                options.extend(find_touching_holes(result))
            selected = next((group for group in options if key(result, group) == target), None)
            if selected is None:
                raise CutClosureError("Another selected opening changed during repair. Fill the openings separately.")
        result = fill_printable_holes(result, selected, hollow=hollow, flat=flat)
    return result


def fill_printable_holes(mesh, rings, *, hollow=False, flat=False):
    """Replace one opening or a group sharing a junction, as a single edit."""
    loops, unresolved = find_printable_holes(mesh)
    options = [(loop,) for loop in loops] if len(rings) == 1 else find_touching_holes(mesh)
    if not any(len(rings) == len(option) and all(
        np.array_equal(ring, loop) for ring, loop in zip(rings, option, strict=True)
    ) for option in options):
        raise ModelBuildError("This opening has changed. Find holes again.")
    rim_ids, rim_counts = np.unique(np.concatenate(rings), return_counts=True)
    junction_ids = rim_ids[rim_counts > 1]
    expected = sum(map(len, loops)) + unresolved - sum(map(len, rings))
    if max(map(len, rings)) >= 128:
        from .local_hole_fill import remesh_opening

        rebuilt = remesh_opening(mesh, rings, flat=flat)
        if rebuilt is not None:
            # Detached one-triangle scraps near the repaired rim have no
            # enclosed volume and must not be filled into double-sided shells.
            boundary = _boundary_edges(rebuilt)
            if len(boundary):
                counts = np.bincount(rebuilt.edges_unique_inverse)
                scraps = (counts[rebuilt.edges_unique_inverse].reshape(-1, 3) == 1).all(axis=1)
                if scraps.any() and 3 * scraps.sum() == len(boundary):
                    points = rebuilt.vertices[np.unique(rebuilt.faces[scraps])]
                    if cKDTree(mesh.vertices[rim_ids]).query(points)[0].max() <= 2.0:
                        rebuilt.update_faces(~scraps)
                        rebuilt.remove_unreferenced_vertices()
                        expected = 0
            if expected or (rebuilt.is_volume and rebuilt.body_count == 1):
                rebuilt.metadata.update(mesh.metadata)
                rebuilt.metadata["printable_open_draft"] = bool(expected)
                if not expected and hollow:
                    verify_exported_opening(rebuilt)
                return rebuilt
    try:
        return finish_hole_group(mesh, mesh, rings, expected, junction_ids, hollow=hollow, flat=flat)
    except CutClosureError as original_error:
        if not len(junction_ids):
            try:
                return repair_rim_band(mesh, rings, expected, hollow=hollow, flat=flat)
            except CutClosureError:
                raise original_error
        try:
            candidate, repaired_rings = reopen_junction_corners(mesh, rings, junction_ids)
            result = finish_hole_group(mesh, candidate, repaired_rings, expected, junction_ids, hollow=hollow, flat=flat)
            result.metadata["junction_corner_repair"] = True
            return result
        except CutClosureError as repair_error:
            try:
                return repair_rim_band(mesh, rings, expected, hollow=hollow, flat=flat)
            except CutClosureError:
                raise CutClosureError(
                    f"Shared corner repair: {repair_error} The local rim repair also failed."
                ) from repair_error


def finish_hole_group(mesh, candidate, rings, expected_open_edges, junction_ids, *, hollow, flat=False):
    for ring in sorted(rings, key=len, reverse=True):
        candidate = flat_fill_cut_rim(candidate, ring) if flat else close_cut_rim(candidate, ring)
    orient_volume_faces(candidate)
    result = printable_edit_at_stl_precision(candidate, closed=expected_open_edges == 0)
    remaining, remaining_unresolved = find_printable_holes(result)
    if sum(map(len, remaining)) + remaining_unresolved != expected_open_edges:
        raise CutClosureError("The patch did not close just the selected open edges.")
    if not result.is_winding_consistent or not np.isclose(result.bounds[0, 2], mesh.bounds[0, 2], atol=1e-5, rtol=0):
        raise CutClosureError("The patch did not preserve the original base and surface orientation.")
    if np.any(np.bincount(result.edges_unique_inverse) > 2):
        raise CutClosureError("The patch created an edge shared by more than two faces.")
    junctions = np.asarray(mesh.vertices[np.asarray(junction_ids, dtype=np.int64)], dtype=np.float32)
    if len(junctions):
        distances, indices = cKDTree(result.vertices).query(junctions)
        if np.any(distances > 1e-5):
            raise CutClosureError("The repair changed the shared boundary points.")
        for vertex in indices:
            incident = result.faces[(result.faces == vertex).any(axis=1)]
            link = nx.from_edgelist(incident[incident != vertex].reshape(-1, 2).tolist())
            if not nx.is_connected(link) or any(degree != 2 for _, degree in link.degree):
                raise CutClosureError("The patches did not form one continuous surface at the shared vertex.")
    result.metadata.update(mesh.metadata)
    result.metadata.pop("junction_corner_repair", None)
    result.metadata.pop("rim_band_repair", None)
    result.metadata["printable_open_draft"] = True
    if not remaining and not remaining_unresolved and result.is_volume and result.body_count == 1:
        if hollow:
            verify_exported_opening(result)
        result.metadata.pop("printable_open_draft", None)
    return result


def printable_edit_at_stl_precision(candidate, *, closed):
    result = trimesh.Trimesh(np.asarray(candidate.vertices, dtype=np.float32), candidate.faces)
    if not closed or result.is_volume or not candidate.is_volume or candidate.body_count != 1:
        return result
    counts = np.bincount(result.edges_unique_inverse)
    if not 0 < np.count_nonzero(counts > 2) <= 16 or np.any(counts == 1):
        return result
    # STL rounding can collapse a nearly coincident sliver away from the edit.
    # Simplify the closed double-precision surface by 10 nanometres before casting.
    from experiments.widened_base_example import as_manifold

    try:
        raw = as_manifold(candidate).simplify(1e-5).to_mesh64()
    except (ValueError, RuntimeError):
        return result
    fixed = trimesh.Trimesh(raw.vert_properties[:, :3].astype(np.float32), raw.tri_verts)
    if fixed.is_volume and fixed.body_count == 1 and np.allclose(fixed.bounds, result.bounds, atol=1e-5, rtol=0):
        return fixed
    return result


def simplify_closure_patch(vertices, patch, retained, *, target_faces=6000, max_faces=8000, tolerance=None):
    """Reduce only the disposable interior of a dense patch."""
    indices, local = np.unique(patch, return_inverse=True)
    compact = trimesh.Trimesh(vertices[indices], local.reshape(patch.shape), process=False)
    original_edges = _boundary_edges(compact)
    if not len(original_edges):
        return None
    reduced = surface(compact).decimate_pro(
        1 - target_faces / len(patch), preserve_topology=True, boundary_vertex_deletion=False,
    )
    if not 0 < reduced.n_cells <= max_faces:
        return None
    reduced_mesh = trimesh.Trimesh(reduced.points, reduced.regular_faces, process=False)
    reduced_edges = _boundary_edges(reduced_mesh)
    rim = np.unique(original_edges)
    new_rim = np.unique(reduced_edges)
    if len(new_rim) != len(rim):
        return None
    distances, matched = cKDTree(compact.vertices[rim]).query(reduced_mesh.vertices[new_rim])
    if np.any(distances > 1e-6) or len(np.unique(matched)) != len(rim):
        return None
    remap = np.full(len(reduced_mesh.vertices), -1, dtype=np.int64)
    remap[new_rim] = indices[rim[matched]]
    if {tuple(edge) for edge in np.sort(remap[reduced_edges], axis=1)} != {
        tuple(edge) for edge in np.sort(indices[original_edges], axis=1)
    }:
        return None
    if tolerance is not None:
        for source, target in ((compact, reduced), (reduced_mesh, surface(compact))):
            samples = np.vstack((source.vertices, source.triangles_center))
            _, nearest = target.find_closest_cell(samples, return_closest_point=True)
            if np.max(np.linalg.norm(samples - nearest, axis=1)) > tolerance:
                return None
    interior = remap < 0
    remap[interior] = np.arange(len(vertices), len(vertices) + interior.sum())
    return trimesh.Trimesh(
        np.vstack((vertices, reduced_mesh.vertices[interior])),
        np.vstack((retained, remap[reduced_mesh.faces])), process=False,
    )


def recessed_surface_patch(mesh, marked, *, smooth_join=False):
    """Fit a replacement surface with the same fixed rim and local connectivity."""
    original = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    patch, retained = faces[marked], faces[~marked]
    if len(patch) > 8_000:
        reduced = simplify_closure_patch(original, patch, retained)
        if reduced is None:
            return None
        return recessed_surface_patch(reduced, np.arange(len(reduced.faces)) >= len(retained), smooth_join=smooth_join)
    free = np.zeros(len(original), dtype=bool)
    free[patch] = True
    free[retained] = False
    movable = np.flatnonzero(free)
    if not len(movable):
        # A coarse cut can have no interior vertices to move. Insert vertices
        # within the marked region only, leaving its rim and neighbors intact.
        refined, chosen = subdivide_smoothing_patch(mesh, marked)
        return recessed_surface_patch(refined, chosen, smooth_join=smooth_join)
    edges = np.unique(np.sort(trimesh.geometry.faces_to_edges(patch), axis=1), axis=0)
    directed = np.vstack((edges, edges[:, ::-1]))
    start, end = directed[free[directed[:, 0]]].T
    rows = np.searchsorted(movable, start)
    internal = free[end]
    columns = np.searchsorted(movable, end[internal])

    def fitted_offsets(weights):
        diagonal = np.bincount(rows, weights=weights, minlength=len(movable))
        matrix = diags(diagonal, format="csc") + coo_matrix(
            (-weights[internal], (rows[internal], columns)), shape=(len(movable), len(movable)),
        ).tocsc()
        rhs = np.zeros((len(movable), 3))
        np.add.at(rhs, rows[~internal], weights[~internal, None] * original[end[~internal]])
        return spsolve(matrix, rhs) - original[movable]

    weights = 1 / np.maximum(np.linalg.norm(original[start] - original[end], axis=1), 1e-6)
    delta = fitted_offsets(weights)
    if not np.isfinite(delta).all():
        return None
    if smooth_join:
        # Ease the displacement to zero at the pinned boundary so the new
        # surface follows the direction of the retained triangles there.
        rim = np.unique(patch[~free[patch]])
        if not len(rim):
            return None
        distance = cKDTree(original[rim]).query(original[movable])[0]
        t = np.minimum(distance / 0.55, 1.0)
        delta *= (t**2 * (3.0 - 2.0 * t))[:, None]

    # Both the original patch and its fitted interior are inside the convex
    # hull of these points, so only this surrounding wall can be affected.
    low, high = original[patch].reshape(-1, 3).min(axis=0), original[patch].reshape(-1, 3).max(axis=0)
    nearby = retained
    for axis in range(3):
        coords = original[nearby, axis]
        nearby = nearby[(coords.min(axis=1) <= high[axis]) & (coords.max(axis=1) >= low[axis])]
    context = trimesh.Trimesh(original, nearby, process=False)
    context.remove_unreferenced_vertices()
    locator = patch_locator(context) if len(nearby) else None
    before = trimesh.triangles.cross(original[patch])
    datum = (low + high) * 0.5
    original_volume = np.einsum("ij,ij->", original[patch[:, 0]] - datum, before) / 6
    vertices = original.copy()

    def checked_surface(after, *, allow_local_fill=False):
        if np.any(np.linalg.norm(after, axis=1) <= 1e-10):
            return None
        volume = np.einsum("ij,ij->", vertices[patch[:, 0]] - datum, after) / 6
        if original_volume - volume < 0.001:
            if not allow_local_fill:
                return None
            # Flattening a folded patch can fill a nearby depression as well
            # as take off a ridge. Require a real inward change and less area.
            offset = (vertices[patch] - original[patch]).mean(axis=1)
            inward = -np.einsum("ij,ij->i", offset, before)
            if np.maximum(inward, 0).sum() < 0.02:
                return None
            if np.linalg.norm(after, axis=1).sum() >= np.linalg.norm(before, axis=1).sum():
                return None
        if patch_intersects_retained(vertices, patch, nearby, locator):
            return None
        local = trimesh.Trimesh(vertices, patch, process=False)
        local.remove_unreferenced_vertices()
        if patch_intersects_retained(vertices, patch, patch, patch_locator(local), self_check=True):
            return None
        return trimesh.Trimesh(vertices, faces, process=False)

    if not smooth_join:
        # A replacement across a folded ridge can rotate faces past 90 degrees
        # from the painted surface. Test the fitted patch itself for crossings.
        # Uniform weights give short edges less influence on irregular meshes.
        for fit in (lambda: delta, lambda: fitted_offsets(np.ones(len(start)))):
            offset = fit()
            if not np.isfinite(offset).all():
                continue
            for fraction in (1.0, 0.65):
                vertices[movable] = original[movable] + fraction * offset
                candidate = checked_surface(trimesh.triangles.cross(vertices[patch]), allow_local_fill=True)
                if candidate is not None:
                    return candidate

    for blend in ((1.0, 0.7, 0.4) if smooth_join else (0.8, 0.45, 0.25)):
        offset = delta * blend
        for _ in range(10):
            vertices[movable] = original[movable] + offset
            after = trimesh.triangles.cross(vertices[patch])
            folded = np.einsum("ij,ij->i", before, after) <= 0
            if not folded.any():
                break
            affected = np.unique(patch[folded])
            offset[np.searchsorted(movable, affected[free[affected]])] *= 0.5
        else:
            continue
        candidate = checked_surface(after)
        if candidate is not None:
            return candidate
    return None


def carve_folded_selection(mesh, marked):
    """Subtract a local solid from a protrusion, protecting every retained facet."""
    import pyvista as pv
    from manifold3d import Manifold, Mesh64

    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    patch = trimesh.Trimesh(vertices, faces[marked], process=False)
    patch.remove_unreferenced_vertices()
    edges = _boundary_edges(patch)
    loops = _boundary_loops(patch, edges=edges)
    if len(loops) != 1 or len(loops[0]) != len(edges):
        return None
    rim = patch.vertices[loops[0]]
    center = rim.mean(axis=0)
    normal = np.linalg.svd(rim - center, full_matrices=False)[2][-1]
    relief = np.median((patch.triangles_center - center) @ normal)
    pitch = 0.18
    if abs(relief) < pitch:
        return None
    normal *= np.sign(relief)
    lower, upper = patch.bounds + np.array([[-2.0], [2.0]])
    dimensions = np.ceil((upper - lower) / pitch).astype(int) + 1
    if np.prod(dimensions) > 1_500_000:
        return None

    kept = faces[~marked]
    nearby = kept
    for axis in range(3):
        coords = vertices[nearby, axis]
        nearby = nearby[(coords.min(axis=1) < upper[axis]) & (coords.max(axis=1) > lower[axis])]
    if not len(nearby):
        return None
    wall = trimesh.Trimesh(vertices, nearby, process=False)
    wall.remove_unreferenced_vertices()
    grid = pv.ImageData(dimensions=dimensions, spacing=(pitch,) * 3, origin=lower)
    def distance(local):
        return np.abs(grid.compute_implicit_distance(surface(local))["implicit_distance"])
    painted = distance(patch)
    protected = distance(wall)
    # Fade the cutter before the unpainted surface. Both its depth and its
    # footprint are bounded, so it cannot continue through the other wall.
    grid["cut"] = np.minimum.reduce([1.6 - painted, protected - painted - pitch,
                                     (grid.points - center) @ normal])
    if grid["cut"].max() <= 0:
        return None
    shape = grid.contour([0.0], scalars="cut", method="flying_edges")
    cutter = trimesh.Trimesh(shape.points, shape.regular_faces)
    cutter.fix_normals()
    if not cutter.is_volume:
        return None

    def solid(part):
        return Manifold(Mesh64(vert_properties=np.ascontiguousarray(part.vertices, dtype=np.float64),
                               tri_verts=np.ascontiguousarray(part.faces, dtype=np.uint64)))

    pieces = sorted((solid(mesh) - solid(cutter)).decompose(), key=lambda p: p.volume(), reverse=True)
    if not pieces or any(abs(part.volume()) > 0.01 for part in pieces[1:]):
        return None
    raw = pieces[0].to_mesh64()
    result = trimesh.Trimesh(raw.vert_properties.astype(np.float32), raw.tri_verts)
    if not result.is_volume or result.body_count != 1 or result.volume >= mesh.volume:
        return None
    if result.euler_number < mesh.euler_number:
        return None

    # Compare triangle connectivity as well as coordinates at export precision.
    def keys(array):
        triples = np.ascontiguousarray(np.sort(array.astype(np.int64), axis=1))
        return triples.view(np.dtype((np.void, 24))).ravel()

    distances, ids = cKDTree(result.vertices).query(vertices)
    unchanged = ((distances[faces] <= 4e-6).all(axis=1)
                 & np.isin(keys(ids[faces]), keys(result.faces)))
    if not unchanged[~marked].all() or mesh.area_faces[marked & ~unchanged].sum() < 0.5 * patch.area:
        return None
    return result, ~unchanged


def smooth_replacement(mesh, marked, on_floor):
    """Reconstruct the selected patch with one narrow ring for the transition."""
    adjacency = mesh.face_adjacency
    seam = marked[adjacency[:, 0]] != marked[adjacency[:, 1]]
    edges = mesh.face_adjacency_edges[seam]
    pairs = adjacency[seam]
    outside = np.where(marked[pairs[:, 0]], pairs[:, 1], pairs[:, 0])
    # A coarse triangle or sharp change in slope can cover a neighboring
    # feature. Keep those triangles, and all floor triangles, fixed.
    same_surface = np.einsum("ij,ij->i", mesh.face_normals[pairs[:, 0]], mesh.face_normals[pairs[:, 1]]) > 0.5
    edge_points = np.asarray(mesh.vertices)[edges]
    short = np.linalg.norm(edge_points[:, 1] - edge_points[:, 0], axis=1) <= 0.65
    narrow = np.linalg.norm(mesh.triangles_center[outside] - edge_points.mean(axis=1), axis=1) <= 0.45
    collar = np.unique(outside[same_surface & short & narrow & ~on_floor[mesh.faces[outside]].any(axis=1)])
    if not len(collar) or mesh.area_faces[collar].sum() > 0.75 * mesh.area_faces[marked].sum():
        return None, 0
    expanded = marked.copy()
    expanded[collar] = True
    removed = trimesh.Trimesh(mesh.vertices, mesh.faces[expanded], process=False)
    edges = _boundary_edges(removed)
    if not len(edges) or sum(map(len, _boundary_loops(removed, edges=edges))) != len(edges):
        return None, 0
    if np.count_nonzero(expanded) <= 600:
        # Refine the replacement triangles while leaving the join and the
        # geometry outside it untouched.
        local_mesh, local_mask = subdivide_smoothing_patch(mesh, expanded)
    else:
        local_mesh, local_mask = mesh, expanded
    patch = recessed_surface_patch(local_mesh, local_mask, smooth_join=True)
    if patch is None or patch.volume >= mesh.volume - 0.001:
        return None, 0
    return patch, len(collar)


def remove_cut_islands(mesh, marked, on_floor):
    if marked.all():
        raise ModelBuildError("The selection covers the entire model.")
    pairs = mesh.face_adjacency
    adjacency = pairs[~marked[pairs].any(axis=1)]
    labels = trimesh.graph.connected_component_labels(adjacency, node_count=len(mesh.faces))
    floor = np.unique(labels[~marked & on_floor[mesh.faces].any(axis=1)])
    if len(floor) != 1:
        raise ModelBuildError("The selection separates the flat base. Keep its rim connected.")
    islands = ~marked & (labels != floor[0])
    if not islands.any():
        return marked
    if mesh.area_faces[islands].sum() > 0.05 * mesh.area:
        raise ModelBuildError("The selection separates a large part of the model from its base.")
    marked[islands] = True
    return marked


def close_brush_gaps(mesh, marked, on_floor):
    """Include small holes between marked neighbors on the same surface."""
    neighbors = triangle_neighbors(mesh)
    valid = neighbors >= 0
    floor_faces = on_floor[mesh.faces].any(axis=1)
    initial_area = mesh.area_faces[marked].sum()
    added_area = 0.0
    for _ in range(2):
        adjacent = valid & marked[neighbors]
        possible = np.flatnonzero(~marked & ~floor_faces & (adjacent.sum(axis=1) >= 2)
                                  & (mesh.area_faces <= 0.15))
        if not len(possible):
            break
        cooriented = np.einsum("fij,fj->fi", mesh.face_normals[neighbors[possible]], mesh.face_normals[possible]) > 0.35
        fill = possible[(adjacent[possible] & cooriented).sum(axis=1) >= 2]
        fill = fill[np.argsort(mesh.area_faces[fill], kind="stable")]
        area = np.cumsum(mesh.area_faces[fill])
        fill = fill[area + added_area <= 0.08 * initial_area]
        if not len(fill):
            break
        marked[fill] = True
        added_area += mesh.area_faces[fill].sum()
    return marked


def edit_printable(mesh, selected, *, smooth=False, hollow=False, smooth_strength=0.5, brush_radius=3.0,
                   smoothed_vertices=None, shrink_smooth=False, add_volume=False):
    faces = np.asarray(mesh.faces)
    vertices = np.asarray(mesh.vertices)
    if not len(selected):
        raise ModelBuildError("Select part of the printable model first.")
    marked = np.zeros(len(faces), dtype=bool)
    marked[selected] = True
    requested = int(marked.sum())
    bottom = float(mesh.bounds[0, 2])
    on_floor = vertices[:, 2] <= bottom + 1e-5
    open_draft = bool(smooth and mesh.metadata.get("printable_open_draft"))
    if smooth:
        if smoothed_vertices is None:
            candidate, smoothing_peak = smooth_selection(
                mesh, marked, on_floor, smooth_strength, brush_radius, shrink=shrink_smooth,
            )
        else:
            candidate = trimesh.Trimesh(smoothed_vertices, faces, process=False)
            smoothing_peak = float(np.linalg.norm(smoothed_vertices - vertices, axis=1).max())
        collapsed = 0
        stroke_fraction = 1.0
        if shrink_smooth or open_draft:
            patch_options = {"reduce": False} if add_volume or open_draft else {}
            try:
                candidate, collapsed = finish_shrink_smooth(candidate, marked, **patch_options)
            except SmoothCollisionError:
                if smoothed_vertices is None:
                    raise
                # A long stroke can approach the opposite wall. Keep the
                # strongest tested version that passes the collision checks.
                for fraction in (0.5, 0.25):
                    reduced = trimesh.Trimesh(vertices + fraction * (smoothed_vertices - vertices), faces, process=False)
                    try:
                        candidate, collapsed = finish_shrink_smooth(reduced, marked, **patch_options)
                    except SmoothCollisionError:
                        continue
                    smoothing_peak *= fraction
                    stroke_fraction = fraction
                    break
                else:
                    raise
    else:
        original_marked = marked.copy()
        marked = close_brush_gaps(mesh, marked, on_floor)
        marked = remove_pinched_selection(mesh, marked)
        if not marked.any():
            raise ModelBuildError("The marked faces meet only at corners. Paint a continuous patch and try again.")
        if np.any(on_floor[faces[marked]]):
            detail = "Hollow opening" if hollow else "flat bottom"
            raise ModelBuildError(f"The selection touches the {detail}. Leave the bottom rim outside the selection.")
        selected_count = int((marked & original_marked).sum())
        gap_faces = int((marked & ~original_marked).sum())
        marked_count = int(marked.sum())
        before_islands = marked.copy()
        marked = remove_cut_islands(mesh, marked, on_floor)
        carved = None
        candidate = None
        blend_faces = 0
        if marked_count >= 128:
            from .local_hole_fill import remesh_opening

            removed = trimesh.Trimesh(vertices, faces[marked], process=False)
            rings, unresolved = find_printable_holes(removed)
            if unresolved:
                groups = find_touching_holes(removed)
                if sum(len(r) for group in groups for r in group) == unresolved:
                    rings.extend(r for group in groups for r in group)
                else:
                    rings = []
            if rings:
                retained = trimesh.Trimesh(vertices, faces[~marked], process=False)
                replacement = remesh_opening(retained, rings, flat=True)
                if replacement is not None and replacement.is_volume and replacement.body_count == 1:
                    candidate = replacement
        remeshed_cut = candidate is not None
        if candidate is None and marked_count > 8000:
            carved = carve_folded_selection(mesh, marked)
        if candidate is None and carved is None:
            candidate, blend_faces = smooth_replacement(mesh, marked, on_floor)
        elif carved is not None:
            candidate, changed = carved
            selected_count = int((changed & original_marked).sum())
            blend_faces = 0
        if candidate is None:
            retained = trimesh.Trimesh(vertices, faces[~marked], process=False)
            # The seam is shared by both sides of the cut on a closed input.
            # Find it from the small removed side without sorting the full model.
            removed = trimesh.Trimesh(vertices, faces[marked], process=False)
            edges = _boundary_edges(removed)
            loops = _boundary_loops(removed, edges=edges)
            try:
                if sum(map(len, loops)) != len(edges):
                    raise CutClosureError("The cut rim has a junction where several edges meet.")
                for ring in loops:
                    retained = close_cut_rim(retained, ring)
                candidate = retained
            except CutClosureError as error:
                candidate = recessed_surface_patch(mesh, marked)
                if candidate is None:
                    groups = find_touching_holes(removed)
                    simple, _ = find_printable_holes(removed)
                    boundaries = [*simple, *(ring for group in groups for ring in group)]
                    if boundaries and sum(map(len, boundaries)) == len(edges):
                        try:
                            candidate = repair_rim_band(
                                trimesh.Trimesh(vertices, faces[~marked], process=False),
                                boundaries, 0, hollow=hollow, flat=False,
                            )
                        except CutClosureError:
                            pass
                if candidate is None and marked_count <= 8000:
                    carved = carve_folded_selection(mesh, marked)
                    if carved is not None:
                        candidate, changed = carved
                        selected_count = int((changed & original_marked).sum())
                if candidate is None:
                    reason = str(error).split(" Select a smaller patch", 1)[0]
                    raise CutClosureError(
                        f"{reason}\nThe highlighted cut could not be closed with a valid replacement surface. "
                        "You can use Delete only and then Find & fill hole to handle the openings individually."
                    ) from error
        candidate.remove_unreferenced_vertices()
        orient_volume_faces(candidate)

    # Merge and validate at the coordinate precision the STL export will use.
    result = printable_edit_at_stl_precision(candidate, closed=not open_draft)
    if open_draft:
        before = vertices[_boundary_edges(mesh)].astype(np.float32).reshape(-1, 3)
        after = result.vertices[_boundary_edges(result)].reshape(-1, 3)
        if (len(before) != len(after) or result.body_count != mesh.body_count
                or not result.is_winding_consistent or np.any(np.bincount(result.edges_unique_inverse) > 2)
                or (len(after) and cKDTree(before).query(after)[0].max() > 1e-6)):
            raise ModelBuildError("The brush would change an open rim. Move farther from the opening.")
        result.metadata["printable_open_draft"] = True
    elif not result.is_volume or result.body_count != 1 or not np.isclose(result.bounds[0, 2], bottom, atol=1e-5, rtol=0):
        raise ModelBuildError("The edit did not leave one closed model at the original base height.")
    if hollow and not open_draft:
        verify_exported_opening(result)
    result.metadata["model_type"] = "Hollow" if hollow else mesh.metadata.get("model_type")
    for key in ("engraved_name", "engraved_height_mm", "engraving_wall", "engraving_cut_height",
                "engraving_rear_rotation", "engraving_molar_targets", "engraving_gingival_heights",
                "engraving_has_backing", "engraving_tooth_columns", "color_crown_cells", "attached_crowns", "crown_overlaps"):
        if key in mesh.metadata:
            result.metadata[key] = mesh.metadata[key]
    result.metadata["marked_faces_requested"] = requested
    result.metadata["marked_faces_applied"] = int(marked.sum()) if smooth else selected_count
    if not smooth:
        result.metadata["cut_island_faces"] = int(marked.sum()) - marked_count
        result.metadata["folded_rim_repair"] = carved is not None
        result.metadata["rim_band_repair"] = bool(candidate.metadata.get("rim_band_repair"))
        result.metadata["remeshed_cut"] = remeshed_cut
        if carved is not None:
            result.metadata["cut_island_faces"] = int((changed & marked & ~before_islands).sum())
            gap_faces = int((changed & before_islands & ~original_marked).sum())
        result.metadata["cut_gap_faces"] = gap_faces
        result.metadata["cut_blend_faces"] = blend_faces
    if smooth:
        result.metadata["smoothing_peak_mm"] = smoothing_peak
        if stroke_fraction < 1.0:
            result.metadata["smoothing_stroke_fraction"] = stroke_fraction
        if collapsed:
            result.metadata["smooth_removed_faces"] = collapsed
    return result


def subdivide_smoothing_patch(mesh, marked):
    """Add editable vertices inside coarse faces without splitting the rim."""
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    chosen = faces[marked]
    edges, counts = np.unique(
        np.sort(trimesh.geometry.faces_to_edges(chosen), axis=1), axis=0, return_counts=True,
    )
    inner = edges[counts == 2]
    midpoints = {tuple(edge): len(vertices) + index for index, edge in enumerate(inner)}
    center_start = len(vertices) + len(inner)
    triangles = []
    for index, face in enumerate(chosen):
        perimeter = []
        for a, b in zip(face, np.roll(face, -1), strict=True):
            perimeter.append(a)
            midpoint = midpoints.get((min(a, b), max(a, b)))
            if midpoint is not None:
                perimeter.append(midpoint)
        center = center_start + index
        triangles.extend((a, b, center) for a, b in zip(perimeter, perimeter[1:] + perimeter[:1], strict=True))
    retained = faces[~marked]
    refined = trimesh.Trimesh(
        np.vstack((vertices, vertices[inner].mean(axis=1), vertices[chosen].mean(axis=1))),
        np.vstack((retained, triangles)), process=False,
    )
    return refined, np.arange(len(refined.faces)) >= len(retained)


def smooth_selection(mesh, marked, on_floor, strength, brush_radius, *, shrink=False):
    faces = np.asarray(mesh.faces)
    original = np.asarray(mesh.vertices)
    selected_faces = faces[marked]
    movable_mask = np.zeros(len(original), dtype=bool)
    movable_mask[selected_faces] = True
    movable_mask[faces[~marked]] = False
    movable_mask &= ~on_floor
    movable = np.flatnonzero(movable_mask)
    if not len(movable):
        if np.any(on_floor[selected_faces]):
            raise ModelBuildError("Select a patch above the base rim to smooth its interior.")
        refined, refined_marked = subdivide_smoothing_patch(mesh, marked)
        floor = np.asarray(refined.vertices)[:, 2] <= mesh.bounds[0, 2] + 1e-5
        return smooth_selection(refined, refined_marked, floor, strength, brush_radius, shrink=shrink)
    updated = original.copy()
    updated[movable] += smooth_patch_offsets(original, selected_faces, movable, strength, brush_radius, shrink=shrink)
    peak = float(np.linalg.norm(updated[movable] - original[movable], axis=1).max())
    return trimesh.Trimesh(updated, faces, process=False), peak


class SmoothCollisionError(ModelBuildError):
    """The smoothed surface crosses the retained mesh or itself."""


def finish_shrink_smooth(candidate, marked, *, reduce=True):
    """Check the altered patch for crossings, then optionally reduce its interior."""
    vertices = np.asarray(candidate.vertices)
    faces = np.asarray(candidate.faces)
    if len(faces) != len(marked):
        # The coarse-face fallback appends its conforming local refinement.
        first = int((~marked).sum())
        marked = np.arange(len(faces)) >= first
    patch, retained = faces[marked], faces[~marked]
    limits = vertices[patch].reshape(-1, 3)
    lower, upper = limits.min(axis=0) - 1e-7, limits.max(axis=0) + 1e-7
    nearby = retained
    for axis in range(3):
        coord = vertices[nearby, axis]
        nearby = nearby[(coord.min(axis=1) <= upper[axis]) & (coord.max(axis=1) >= lower[axis])]
    context = trimesh.Trimesh(vertices, nearby, process=False)
    context.remove_unreferenced_vertices()
    locator = patch_locator(context) if len(nearby) else None

    def clear(points, triangles):
        if patch_intersects_retained(points, triangles, nearby, locator):
            return False
        local = trimesh.Trimesh(points, triangles, process=False)
        local.remove_unreferenced_vertices()
        return not patch_intersects_retained(points, triangles, triangles, patch_locator(local), self_check=True)

    if reduce and len(patch) >= 64:
        reduced = simplify_closure_patch(
            vertices, patch, retained, target_faces=int(0.8 * len(patch)), max_faces=len(patch) - 1, tolerance=0.06,
        )
        if reduced is not None and clear(np.asarray(reduced.vertices), reduced.faces[len(retained):]):
            reduced.remove_unreferenced_vertices()
            orient_volume_faces(reduced)
            if reduced.is_volume and reduced.body_count == 1:
                return reduced, len(faces) - len(reduced.faces)
    if not clear(vertices, patch):
        raise SmoothCollisionError("The brush edit would cross another part of the model. Try less strength or a smaller brush.")
    return candidate, 0


def smooth_brush_axis(face_cross):
    direction = face_cross.sum(axis=0)
    length = np.linalg.norm(direction)
    if length > 0.65 * np.linalg.norm(face_cross, axis=1).sum():
        return direction / length
    return None


def folded_smooth_faces(before, after, axis=None):
    folded = np.einsum("ij,ij->i", before, after) <= 0
    if axis is not None:
        projected = before @ axis
        aligned = projected > 0.15 * np.linalg.norm(before, axis=1)
        folded[aligned] = (after[aligned] @ axis) < 0.1 * projected[aligned]
    return folded


def smooth_patch_offsets(original, selected_faces, movable, strength, brush_radius, *, shrink=False, center=None):
    """Solve the same normal displacement using only vertices within the dab."""
    # Compact indices keep the trial coordinates and masks local to the patch.
    local_ids, inverse = np.unique(selected_faces, return_inverse=True)
    local_faces = inverse.reshape(selected_faces.shape)
    local_points = original[local_ids]
    movable = np.searchsorted(local_ids, movable)
    movable_mask = np.zeros(len(local_ids), dtype=bool)
    movable_mask[movable] = True
    edges = np.unique(np.sort(trimesh.geometry.faces_to_edges(local_faces), axis=1), axis=0)
    directed = np.vstack((edges, edges[:, ::-1]))
    targets, neighbors = directed[movable_mask[directed[:, 0]]].T
    indices = np.searchsorted(movable, targets)
    offsets = local_points[neighbors] - local_points[targets]
    strength = float(np.clip(strength, 0.05, 1.0))
    smoothing_length = float(np.clip((0.62 if shrink else 0.28) * brush_radius, 0.18, 3.0 if shrink else 1.4))
    # Implicit diffusion with weights in millimetres. A fixed number of
    # neighbor averages barely reaches beyond one vertex on dense scans.
    weights = (smoothing_length**2 * strength) / np.maximum(np.einsum("ij,ij->i", offsets, offsets), 1e-6)
    diagonal = np.bincount(indices, weights=1 + weights, minlength=len(movable))
    internal = movable_mask[neighbors]
    laplacian = coo_matrix(
        (-weights[internal], (indices[internal], np.searchsorted(movable, neighbors[internal]))),
        shape=(len(movable), len(movable)),
    )
    rhs = np.zeros((len(movable), 3))
    np.add.at(rhs, indices, weights[:, None] * offsets)
    offset = spsolve(diags(diagonal, format="csc") + laplacian.tocsc(), rhs)

    # Move along the local surface normal. This relieves bumps while leaving
    # the planar walls and their existing triangulation in place.
    before = trimesh.triangles.cross(local_points[local_faces])
    normals = np.zeros_like(offset)
    for corner in local_faces.T:
        free = movable_mask[corner]
        np.add.at(normals, np.searchsorted(movable, corner[free]), before[free])
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]
    depth = np.einsum("ij,ij->i", offset, normals)
    axis = smooth_brush_axis(before) if shrink else None
    if shrink:
        step = float(np.clip(0.38 * brush_radius, 0.55, 1.4)) * strength
        if axis is None:
            offset = 0.75 * normals * depth[:, None] + 0.25 * offset
        else:
            offset = (offset @ axis)[:, None] * axis
        if center is not None:
            vector = local_points[movable] - center
            if axis is not None:
                vector -= (vector @ axis)[:, None] * axis
            radial = np.linalg.norm(vector, axis=1) / max(brush_radius, 0.25)
            fade = np.clip((1.1 - radial) / 0.65, 0, 1)
            offset *= (fade**2 * (3 - 2 * fade))[:, None]
        offset *= np.minimum(1, step / np.maximum(np.linalg.norm(offset, axis=1), 1e-12))[:, None]
    else:
        offset = normals * np.clip(depth, -0.4 * strength, 0.4 * strength)[:, None]

    vertices = local_points.copy()
    # Reduce motion around an individual triangle that would flip. One small
    # or narrow triangle should not weaken the entire brush stroke.
    for _ in range(12):
        vertices[movable] = local_points[movable] + offset
        after = trimesh.triangles.cross(vertices[local_faces])
        folded = folded_smooth_faces(before, after, axis)
        if not folded.any():
            peak = float(np.max(np.linalg.norm(offset, axis=1)))
            if peak < 0.005:
                raise ModelBuildError("The selected surface is already smooth at this scale.")
            return offset
        affected = np.unique(local_faces[folded])
        offset[np.searchsorted(movable, affected[movable_mask[affected]])] *= 0.5
    raise ModelBuildError("Smoothing would fold a triangle. Try a smaller selection.")


def flatten_offsets(points, faces, ids, movable, center, radius, strength):
    """Project the interior toward the plane supported by the outer brush area."""
    triangles = points[faces]
    cross = trimesh.triangles.cross(triangles)
    centers = triangles.mean(axis=1)
    vectors = centers - center
    # Estimate the wall direction from the surrounding faces. A tall ridge
    # under the cursor can otherwise tilt the target plane toward itself.
    outer = np.linalg.norm(vectors, axis=1) >= 0.60 * radius
    axis = smooth_brush_axis(cross[outer]) if outer.sum() >= 3 else None
    if axis is None:
        axis = smooth_brush_axis(cross)
        if axis is None:
            return None
    radial = np.linalg.norm(vectors - (vectors @ axis)[:, None] * axis, axis=1)
    # The outer wall sets the level even when the pick is on top of a ridge.
    weights = np.linalg.norm(cross, axis=1) * np.clip(radial / radius - 0.35, 0, 0.65)
    if weights.sum() <= 1e-12:
        weights = np.linalg.norm(cross, axis=1)
    heights = vectors @ axis
    order = np.argsort(heights)
    middle = np.searchsorted(np.cumsum(weights[order]), 0.5 * weights.sum())
    level = heights[order[middle]]
    vectors = points[movable] - center
    distance = vectors @ axis
    radial = np.linalg.norm(vectors - distance[:, None] * axis, axis=1) / radius
    fade = np.clip((1 - radial) / 0.4, 0, 1)
    movement = np.clip(level - distance, -0.4 * radius, 0.4 * radius)
    delta = (strength * movement * fade**2 * (3 - 2 * fade))[:, None] * axis

    local = points[ids].copy()
    local_faces = np.searchsorted(ids, faces)
    free = np.searchsorted(ids, movable)
    for _ in range(12):
        local[free] = points[movable] + delta
        folded = folded_smooth_faces(cross, trimesh.triangles.cross(local[local_faces]), axis)
        if not folded.any():
            return delta
        affected = np.intersect1d(movable, faces[folded])
        delta[np.searchsorted(movable, affected)] *= 0.5
    return None


class LiveSmoothBrush:
    """Apply local dabs to a renderable copy without rebuilding the mesh."""

    def __init__(self, mesh):
        self.faces = np.asarray(mesh.faces)
        self.original = np.asarray(mesh.vertices)
        self.surface = surface(mesh).copy(deep=True)
        self.counts = np.bincount(self.faces.ravel(), minlength=len(mesh.vertices))
        self.floor = float(mesh.bounds[0, 2]) + 1e-5
        self.has_editable_interior = False
        self.open_rim = np.zeros(len(self.original), dtype=bool)
        if mesh.metadata.get("printable_open_draft"):
            self.open_rim[_boundary_edges(mesh)] = True
        self.offset_bound = 0.0
        points = self.surface.points
        self.normal_sums = np.zeros_like(points)
        cross = trimesh.triangles.cross(points[self.faces])
        for corner in self.faces.T:
            np.add.at(self.normal_sums, corner, cross)
        self.surface.point_data["Normals"] = self.normal_sums.copy()
        self.surface.point_data.active_normals_name = "Normals"
        self._refresh_normals(slice(None))

    def _refresh_normals(self, ids):
        sums = self.normal_sums[ids]
        self.surface.point_data["Normals"][ids] = sums / np.maximum(np.linalg.norm(sums, axis=1), 1e-12)[:, None]

    def dab(self, selected, strength, radius, *, shrink=False, flatten=False, add=False, center=None):
        faces = self.faces[selected]
        points = self.surface.points
        ids, counts = np.unique(faces, return_counts=True)
        movable = ids[(counts == self.counts[ids]) & (points[ids, 2] > self.floor) & ~self.open_rim[ids]]
        if not len(movable):
            return False
        self.has_editable_interior = True
        if add:
            center = points[ids].mean(axis=0) if center is None else center
            radial = np.linalg.norm(points[movable] - center, axis=1) / max(radius, 1e-6)
            falloff = np.maximum(0, 1 - radial**2)**2
            delta = self.surface.point_data["Normals"][movable] * (0.22 * strength * falloff[:, None])
        elif flatten:
            delta = flatten_offsets(points, faces, ids, movable, center, radius, strength)
            if delta is None:
                return False
        else:
            try:
                delta = smooth_patch_offsets(points, faces, movable, strength, radius, shrink=shrink, center=center)
            except ModelBuildError:
                return False
        offset = points[movable] + delta - self.original[movable]
        if not (shrink or flatten or add):
            distance = np.linalg.norm(offset, axis=1)
            limit = 0.4 * float(np.clip(strength, 0.05, 1.0))
            offset *= np.minimum(1, limit / np.maximum(distance, 1e-12))[:, None]
        destination = self.original[movable] + offset
        if np.any(destination[:, 2] <= self.floor):
            return False
        if np.max(np.linalg.norm(destination - points[movable], axis=1)) < 0.005:
            return False
        before = trimesh.triangles.cross(points[faces])
        local_indices = np.searchsorted(ids, faces)
        local_points = points[ids]
        local_points[np.searchsorted(ids, movable)] = destination
        after = trimesh.triangles.cross(local_points[local_indices])
        if folded_smooth_faces(before, after, smooth_brush_axis(before) if shrink or flatten else None).any():
            return False
        points[movable] = destination
        self.offset_bound = max(self.offset_bound, float(np.linalg.norm(offset, axis=1).max()))
        change = after - before
        for corner in faces.T:
            np.add.at(self.normal_sums, corner, change)
        self._refresh_normals(ids)
        return True
