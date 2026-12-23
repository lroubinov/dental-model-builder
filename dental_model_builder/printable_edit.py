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


def patch_intersects_retained(vertices, patch, nearby, locator, *, self_check=False, contact_ids=None):
    """Test the lifted triangles in 3D and allow only their shared rim contacts."""
    if not len(nearby):
        return False
    ids = vtkIdList()
    tolerance = 1e-7
    other_triangles = vertices[nearby]
    other_min = other_triangles.min(axis=1)
    other_max = other_triangles.max(axis=1)
    found_contact = False

    def collision(other_triangle):
        nonlocal found_contact
        found_contact = True
        if contact_ids is not None:
            contact_ids.extend(np.r_[face, other])
        preview = closure_preview.get()
        if not self_check and preview is not None and not preview:
            preview.update(patch=vertices[patch].copy(), contact=other_triangle.copy())
        return contact_ids is None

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
                    if collision(other_triangle):
                        return True
                    continue
                contact = Point(shared[0, axes]) if len(shared) == 1 else LineString(shared[:, axes])
                if not contact.buffer(tolerance).covers(overlap):
                    if collision(other_triangle):
                        return True
            elif len(shared) == 0 or len(shared) == 3:
                if collision(other_triangle):
                    return True
            elif len(shared) == 1:
                # Noncoplanar triangles sharing an entire edge can only
                # intersect along that edge. A shared vertex needs testing
                # because the intersection can extend beyond it.
                endpoints = np.asarray([start, end])
                spacing = float(np.spacing(np.float32(np.max(np.abs(shared)))))
                contact_tolerance = min(2e-5, max(1e-5, 4 * spacing))
                if (np.any(np.linalg.norm(endpoints - shared[0], axis=1) > contact_tolerance)
                        and crosses_at_shared_vertex(triangle, other_triangle, shared[0])):
                    if collision(other_triangle):
                        return True
    return found_contact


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


def disconnected_face_ids(mesh, *, face_adjacency=None):
    """Find every edge-connected component except the largest by surface area."""
    adjacency = mesh.face_adjacency if face_adjacency is None else face_adjacency
    groups = trimesh.graph.connected_components(adjacency, nodes=np.arange(len(mesh.faces)), min_len=1)
    if len(groups) < 2:
        return np.empty(0, dtype=np.int64), 0
    areas = mesh.area_faces
    main = max(range(len(groups)), key=lambda index: areas[groups[index]].sum())
    return np.concatenate([group for index, group in enumerate(groups) if index != main]), len(groups) - 1


def remove_printable_islands(mesh):
    ids, count = disconnected_face_ids(mesh)
    if not count:
        return mesh
    cleaned = delete_printable_faces(mesh, ids)
    if cleaned.metadata.get("model_type") is None and not cleaned.metadata.get("printable_open_draft"):
        from experiments.approved_base_hollow import HollowOpeningError

        try:
            verify_exported_opening(cleaned)
        except HollowOpeningError:
            cleaned.metadata["model_type"] = "Full Base"
        else:
            cleaned.metadata["model_type"] = "Hollow"
    cleaned.metadata["removed_islands"] = count
    return cleaned


def carry_printable_edits(original, edited, rebuilt):
    """Apply the material added/removed by manual edits to a new automatic cut."""
    from .catalog import validate_final_mesh
    from .manifold_mesh import as_manifold

    if edited.metadata.get("printable_open_draft"):
        raise ValueError("The edited model has open edges. Close them before rebuilding its cut.")
    model_type = rebuilt.metadata.get("model_type")
    if str(edited.metadata.get("model_type")).startswith("Standing "):
        raise ValueError("A standing model uses a different orientation. Its current geometry was kept.")
    spacing = np.spacing(np.float32(max(np.abs(mesh.bounds).max() for mesh in (original, edited, rebuilt))))
    tolerance = max(5e-7, 2 * float(spacing))
    old, changed, new = (as_manifold(mesh).set_tolerance(tolerance) for mesh in (original, edited, rebuilt))
    removed, added = old - changed, changed - old
    result = (new - removed) + added
    raw = result.set_tolerance(tolerance).to_mesh64()
    if not len(raw.tri_verts):
        raise ValueError("The saved edits cannot be joined to the new cut.")
    candidate = trimesh.Trimesh(raw.vert_properties[:, :3], raw.tri_verts, process=False)
    candidate = printable_edit_at_stl_precision(candidate, closed=True)
    validate_final_mesh(candidate, model_type)
    candidate.metadata.update(rebuilt.metadata)
    for key in ("attached_crowns", "crown_overlaps", "color_restored_crown_points",
                "engraved_name", "engraved_height_mm", "engraving_has_backing"):
        if key in edited.metadata:
            candidate.metadata[key] = edited.metadata[key]
        elif key in original.metadata:
            candidate.metadata.pop(key, None)
    return candidate


def edit_scan_surface(mesh, selected, *, smoothed_vertices=None, fixed_vertices=None, checked_live=False):
    """Edit a raw scan locally while keeping its existing open rim in place."""
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    rim = None
    if smoothed_vertices is not None and fixed_vertices is not None:
        fixed = np.asarray(fixed_vertices, dtype=bool)
        if fixed.shape != (len(vertices),):
            raise ModelBuildError("The scan boundary changed. Reopen the brush and try again.")
    else:
        rim = _boundary_edges(mesh)
        fixed = np.zeros(len(vertices), dtype=bool)
        fixed[rim] = True
    marked = np.zeros(len(faces), dtype=bool)
    marked[selected] = True
    if smoothed_vertices is not None:
        points = np.asarray(smoothed_vertices).copy()
        points[fixed] = vertices[fixed]
        changed = np.any(points != vertices, axis=1)
        if not changed.any():
            raise ModelBuildError("The scan brush did not move any editable points.")
        candidate = trimesh.Trimesh(points, faces, process=False)
        if not checked_live:
            candidate, _ = validate_added_volume(mesh, candidate, changed[faces].any(axis=1))
    else:
        marked = remove_pinched_selection(mesh, close_brush_gaps(mesh, marked, fixed))
        if not marked.any() or marked.all() or fixed[faces[marked]].any():
            raise ModelBuildError("Select the bracket and its attachment inside the scan rim.")
        candidate = recessed_surface_patch(mesh, marked)
        if candidate is None:
            raise ModelBuildError("The bracket area could not be flattened without crossing the surrounding scan.")
    # A sculpt stroke changes coordinates only. Connectivity, winding and
    # boundary edge IDs are unchanged when its triangle array is unchanged.
    same_topology = np.array_equal(candidate.faces, faces)
    if (not np.array_equal(candidate.vertices[fixed.nonzero()[0]], vertices[fixed])
            or (not same_topology and (not np.array_equal(_boundary_edges(candidate), rim)
                or candidate.body_count != mesh.body_count
                or (mesh.is_winding_consistent and not candidate.is_winding_consistent)))):
        raise ModelBuildError("The local repair would change the scan rim or connectivity.")
    candidate.metadata.update(mesh.metadata)
    return candidate


def delete_and_fill_scan(mesh, selected):
    """Replace the selected patch while preserving every pre-existing opening."""
    marked = np.zeros(len(mesh.faces), dtype=bool)
    marked[selected] = True
    boundary = _boundary_edges(mesh)
    if not marked.any() or marked.all() or np.isin(mesh.faces[marked], boundary).any():
        raise ModelBuildError("Delete & fill must stay inside the scan rim. Use Delete only to trim an open edge.")

    retained = trimesh.Trimesh(mesh.vertices, mesh.faces[~marked], metadata=mesh.metadata.copy(), process=False)
    retained_boundary = _boundary_edges(retained)
    loops, junction_edges = find_printable_holes(retained, edges=retained_boundary)
    groups = [(ring,) for ring in loops]
    if junction_edges:
        groups.extend(find_touching_holes(retained))
    existing = set(map(tuple, boundary))
    created = set(map(tuple, retained_boundary)) - existing
    selected_groups = [group for group in groups if _opening_edges(group) <= created]
    fill_edges = set().union(*(_opening_edges(group) for group in selected_groups))
    if not fill_edges or fill_edges != created:
        raise ModelBuildError("The selection did not create a separate opening that can be filled.")
    result = fill_selected_openings(retained, selected_groups)
    remaining = _boundary_edges(result)
    if len(remaining) != len(boundary):
        raise ModelBuildError("The fill would change an existing opening in the scan.")
    if len(remaining):
        rim_ids = np.unique(boundary)
        distances, ids = cKDTree(mesh.vertices[rim_ids].astype(np.float32)).query(result.vertices[remaining])
        if distances.max() > 4e-6 or set(map(tuple, np.sort(rim_ids[ids], axis=1))) != existing:
            raise ModelBuildError("The fill would change an existing opening in the scan.")
    if result.body_count != mesh.body_count:
        raise ModelBuildError("The selection would disconnect part of the scan.")
    return result


def find_printable_holes(mesh, *, edges=None):
    """Return unambiguous open-edge loops and the count of remaining open edges."""
    if edges is None:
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


def _opening_edges(rings):
    return {tuple(sorted((a, b))) for ring in rings for a, b in zip(ring, np.roll(ring, -1))}


def discard_selected_cut_scraps(mesh, groups):
    """Discard tiny loose sheets whose entire boundary was selected for repair."""
    if not any(len(group) > 1 for group in groups):
        return mesh, groups
    selected = _opening_edges([ring for group in groups for ring in group])
    labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    sizes = np.bincount(labels)
    loose = np.flatnonzero((sizes[labels] <= 4) & (sizes[labels] < sizes.max()))
    if not len(loose):
        return mesh, groups
    faces = np.asarray(mesh.faces)
    vertices = np.asarray(mesh.vertices)
    floor = mesh.bounds[0, 2] + 1e-5
    discarded = []
    for label in np.unique(labels[loose]):
        ids = loose[labels[loose] == label]
        if vertices[faces[ids], 2].min() <= floor or mesh.area_faces[ids].sum() > 0.10:
            continue
        sheet = trimesh.Trimesh(vertices, faces[ids], process=False)
        edges = set(map(tuple, _boundary_edges(sheet)))
        if edges and edges <= selected:
            discarded.extend(ids)
            selected.difference_update(edges)
    if not discarded:
        return mesh, groups
    retained = trimesh.Trimesh(vertices, np.delete(faces, discarded, axis=0), process=False, metadata=mesh.metadata)
    loops, unresolved = find_printable_holes(retained)
    options = [(loop,) for loop in loops]
    if unresolved:
        options.extend(find_touching_holes(retained))
    remaining = [option for option in options if _opening_edges(option) <= selected]
    if _opening_edges([ring for group in remaining for ring in group]) != selected:
        return mesh, groups
    retained.metadata["hole_fill_scrap_faces"] = len(discarded)
    return retained, remaining


def fill_selected_openings(mesh, groups, *, hollow=False, flat=False):
    if not groups:
        return mesh
    mesh, groups = discard_selected_cut_scraps(mesh, groups)
    if not groups:
        mesh.remove_unreferenced_vertices()
        if not len(_boundary_edges(mesh)) and mesh.is_volume and mesh.body_count == 1:
            if hollow:
                verify_exported_opening(mesh)
            mesh.metadata["printable_open_draft"] = False
        return mesh
    if len(groups) == 1:
        return fill_printable_holes(mesh, groups[0], hollow=hollow, flat=flat)
    boundary = _boundary_edges(mesh)
    loops, unresolved = find_printable_holes(mesh, edges=boundary)
    if all(len(group) == 1 for group in groups):
        rings = [group[0] for group in groups]
        if all(len(ring) < 128 and any(np.array_equal(ring, loop) for loop in loops) for ring in rings):
            expected = sum(map(len, loops)) + unresolved - sum(map(len, rings))
            try:
                result = finish_hole_group(mesh, mesh, rings, expected, [], hollow=hollow, flat=flat)
            except CutClosureError:
                pass
            else:
                from .model_color import inherit_patch_enamel

                inherit_patch_enamel(mesh, result, rings)
                return result

    def key(current, group):
        return frozenset(frozenset(map(tuple, current.vertices[ring].astype(np.float32))) for ring in group)

    wanted = [key(mesh, group) for group in groups]
    result = mesh
    for index, target in enumerate(wanted):
        if not index:
            selected = groups[0]
        else:
            boundary = _boundary_edges(result)
            loops, unresolved = find_printable_holes(result, edges=boundary)
            options = [(loop,) for loop in loops]
            if unresolved:
                options.extend(find_touching_holes(result))
            selected = next((group for group in options if key(result, group) == target), None)
            if selected is None:
                raise CutClosureError("Another selected opening changed during repair. Fill the openings separately.")
        result = _fill_printable_holes(result, selected, hollow=hollow, flat=flat, boundary=boundary, loops=loops)
    return result


def fill_printable_holes(mesh, rings, *, hollow=False, flat=False):
    """Replace one opening or a group sharing a junction, as a single edit."""
    boundary = _boundary_edges(mesh)
    loops, _ = find_printable_holes(mesh, edges=boundary)
    return _fill_printable_holes(mesh, rings, hollow=hollow, flat=flat, boundary=boundary, loops=loops)


def _fill_printable_holes(mesh, rings, *, hollow, flat, boundary, loops):
    from .model_color import inherit_patch_enamel

    result = _build_hole_patch(mesh, rings, hollow=hollow, flat=flat, boundary=boundary, loops=loops)
    inherit_patch_enamel(mesh, result, rings)
    return result


def _build_hole_patch(mesh, rings, *, hollow, flat, boundary, loops):
    options = [(loop,) for loop in loops] if len(rings) == 1 else find_touching_holes(mesh)
    if not any(len(rings) == len(option) and all(
        np.array_equal(ring, loop) for ring, loop in zip(rings, option, strict=True)
    ) for option in options):
        raise ModelBuildError("This opening has changed. Find holes again.")
    rim_ids, rim_counts = np.unique(np.concatenate(rings), return_counts=True)
    junction_ids = rim_ids[rim_counts > 1]
    expected = len(boundary) - sum(map(len, rings))
    diagnostics = {}

    def accept_remesh(rebuilt, expected):
        if rebuilt is None:
            return None
        # Detached one-triangle scraps near the repaired rim have no
        # enclosed volume and must not be filled into double-sided shells.
        counts = np.bincount(rebuilt.edges_unique_inverse)
        open_count = np.count_nonzero(counts == 1)
        if open_count:
            scraps = (counts[rebuilt.edges_unique_inverse].reshape(-1, 3) == 1).all(axis=1)
            if scraps.any() and 3 * scraps.sum() == open_count:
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
        return None

    if max(map(len, rings)) >= 128:
        from .local_hole_fill import remesh_opening

        rebuilt = accept_remesh(
            remesh_opening(mesh, rings, flat=flat, boundary=boundary, diagnostics=diagnostics), expected,
        )
        if rebuilt is not None:
            return rebuilt
    try:
        return _finish_or_repair(mesh, rings, expected, junction_ids, hollow=hollow, flat=flat,
                                 diagnostics=diagnostics)
    except CutClosureError as error:
        # Last resort: remove existing crossings next to the opening, then
        # rebuild the whole local area with MeshLib and verify it again.
        from .local_hole_fill import remesh_opening

        try:
            rebuilt = accept_remesh(remesh_opening(
                mesh, rings, flat=flat, boundary=boundary, diagnostics={}, clear_crossings=True,
            ), expected)
        except (ModelBuildError, ValueError):
            rebuilt = None
        if rebuilt is not None:
            rebuilt.metadata["crossing_clearance_repair"] = True
            return rebuilt
        # Folded rim that no repair can close without crossing: rebuild a band around it and
        # accept the crossings that remain next to the cut, marking the model for review.
        from .local_hole_fill import rebuild_band_opening

        band = {}
        try:
            rebuilt = accept_remesh(rebuild_band_opening(
                mesh, rings, flat=flat, boundary=boundary, diagnostics=band,
            ), expected)
        except (ModelBuildError, ValueError):
            rebuilt = None
        if rebuilt is None:
            if band.get("remesh_failure"):
                raise CutClosureError(f"{error} Band rebuild: {band['remesh_failure']}.") from error
            raise error
        rebuilt.metadata["band_rebuild"] = {
            "width_mm": band.get("band_width"), "new_crossings": band.get("band_new_crossings", 0),
            "max_change_mm": band.get("band_max_change_mm"), "tooth": bool(band.get("band_touches_tooth")),
        }
        return rebuilt


def _finish_or_repair(mesh, rings, expected, junction_ids, *, hollow, flat, diagnostics):
    try:
        return finish_hole_group(mesh, mesh, rings, expected, junction_ids, hollow=hollow, flat=flat)
    except CutClosureError as original_error:
        if not len(junction_ids):
            try:
                return repair_rim_band(mesh, rings, expected, hollow=hollow, flat=flat)
            except CutClosureError:
                if crossing_faces := diagnostics.get("crossing_faces"):
                    raise CutClosureError(
                        f"The mesh already has {crossing_faces} faces involved in crossings near this opening. "
                        "The hole remains open because a local patch could not be joined safely."
                    ) from original_error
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
    counts = np.bincount(result.edges_unique_inverse)
    if np.count_nonzero(counts == 1) != expected_open_edges:
        raise CutClosureError("The patch did not close just the selected open edges.")
    if not result.is_winding_consistent or not np.isclose(result.bounds[0, 2], mesh.bounds[0, 2], atol=1e-5, rtol=0):
        raise CutClosureError("The patch did not preserve the original base and surface orientation.")
    if np.any(counts > 2):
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
    if not expected_open_edges and result.is_volume and result.body_count == 1:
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
    from .manifold_mesh import as_manifold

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
    from manifold3d import Manifold
    from .manifold_mesh import mesh64_from_mesh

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

    subtraction = Manifold(mesh64_from_mesh(mesh)) - Manifold(mesh64_from_mesh(cutter))
    pieces = sorted(subtraction.decompose(), key=lambda p: p.volume(), reverse=True)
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
                   smoothed_vertices=None, shrink_smooth=False, add_volume=False, preserve_stroke=False,
                   interactive=False, checked_live=False):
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
        limited_vertices = 0
        if smoothed_vertices is not None and (add_volume or preserve_stroke):
            # Use exactly the changed patch. Neighbors of moved vertices are
            # also affected, including faces outside the original brush mask.
            moved = np.any(smoothed_vertices != vertices, axis=1)
            marked = moved[faces].any(axis=1)
            if not checked_live:
                candidate, limited_vertices = validate_added_volume(mesh, candidate, marked)
            smoothing_peak = float(np.linalg.norm(candidate.vertices - vertices, axis=1).max())
        elif shrink_smooth or open_draft:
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
        removed = trimesh.Trimesh(vertices, faces[marked], process=False)
        edges = _boundary_edges(removed)
        loops, unresolved = find_printable_holes(removed, edges=edges)
        carved = None
        candidate = None
        blend_faces = 0
        if marked_count >= 128:
            from .local_hole_fill import remesh_opening

            rings = loops
            if unresolved:
                groups = find_touching_holes(removed)
                if sum(len(r) for group in groups for r in group) == unresolved:
                    rings = [*loops, *(r for group in groups for r in group)]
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
                    boundaries = [*loops, *(ring for group in groups for ring in group)]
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
                    # Last resort: clear existing crossings around the cut and
                    # rebuild the whole opening with MeshLib, then verify it.
                    from .local_hole_fill import remesh_opening

                    groups = find_touching_holes(removed) if unresolved else []
                    boundaries = [*loops, *(ring for group in groups for ring in group)]
                    if boundaries and sum(map(len, boundaries)) == len(edges):
                        retained = trimesh.Trimesh(vertices, faces[~marked], process=False)
                        for flat in (True, False):
                            try:
                                replacement = remesh_opening(retained, boundaries, flat=flat, clear_crossings=True)
                            except (ModelBuildError, ValueError):
                                replacement = None
                            if replacement is not None and replacement.is_volume and replacement.body_count == 1:
                                candidate = replacement
                                remeshed_cut = True
                                break
                if candidate is None:
                    reason = str(error).split(" Select a smaller patch", 1)[0]
                    raise CutClosureError(
                        f"{reason}\nThe highlighted cut could not be closed with a valid replacement surface. "
                        "You can use Delete only and then Find & fill hole to handle the openings individually."
                    ) from error
        candidate.remove_unreferenced_vertices()
        orient_volume_faces(candidate)

    # Merge and validate at the coordinate precision the STL export will use.
    unchanged_floor = (interactive and smoothed_vertices is not None and len(candidate.vertices) == len(vertices) and
                       np.array_equal(candidate.vertices[on_floor], vertices[on_floor]))
    fast_stroke = interactive and smooth and smoothed_vertices is not None and unchanged_floor and not open_draft
    result = candidate if fast_stroke else printable_edit_at_stl_precision(candidate, closed=not open_draft)
    if fast_stroke:
        # The triangle indices and the bottom vertices are unchanged. STL
        # precision and the complete volume are checked on export.
        result.metadata["sculpt_export_validation_pending"] = True
    elif open_draft:
        before = vertices[_boundary_edges(mesh)].astype(np.float32).reshape(-1, 3)
        after = result.vertices[_boundary_edges(result)].reshape(-1, 3)
        if (len(before) != len(after) or result.body_count != mesh.body_count
                or not result.is_winding_consistent or np.any(np.bincount(result.edges_unique_inverse) > 2)
                or (len(after) and cKDTree(before).query(after)[0].max() > 1e-6)):
            raise ModelBuildError("The brush would change an open rim. Move farther from the opening.")
        result.metadata["printable_open_draft"] = True
    elif not result.is_volume or result.body_count != 1 or not np.isclose(result.bounds[0, 2], bottom, atol=1e-5, rtol=0):
        raise ModelBuildError("The edit did not leave one closed model at the original base height.")
    if hollow and not open_draft and not fast_stroke:
        verify_exported_opening(result)
    result.metadata["model_type"] = "Hollow" if hollow else mesh.metadata.get("model_type")
    for key in ("engraved_name", "engraved_height_mm", "engraving_wall", "engraving_cut_height",
                "engraving_rear_rotation", "engraving_molar_targets", "engraving_gingival_heights",
                "engraving_has_backing", "engraving_tooth_columns", "color_crown_cells", "color_restored_crown_points",
                "hollow_effective_wall_thickness_mm", "attached_crowns", "crown_overlaps"):
        if key in mesh.metadata:
            result.metadata[key] = mesh.metadata[key]
    result.metadata["marked_faces_requested"] = requested
    result.metadata["marked_faces_applied"] = int(marked.sum()) if smooth else selected_count
    if not smooth:
        from .model_color import inherit_patch_enamel

        inherit_patch_enamel(mesh, result, loops)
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
        if limited_vertices:
            result.metadata["sculpt_limited_vertices"] = limited_vertices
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

    def __init__(self, message, vertices=()):
        super().__init__(message)
        self.vertices = vertices


def validate_added_volume(original, candidate, marked, *, fast=False):
    """Retain the full stroke except at vertices involved in a collision."""
    base = np.asarray(original.vertices)
    points = candidate.vertices.copy()
    reduced = set()
    for step in range(12):
        try:
            verified, _ = finish_shrink_smooth(candidate, marked, reduce=False, report_contacts=True)
            return verified, len(reduced)
        except SmoothCollisionError as exc:
            local = np.unique(exc.vertices).astype(np.int64)
            local = local[np.linalg.norm(points[local] - base[local], axis=1) > 1e-7]
            if not len(local) or step == 11:
                raise
            reduced.update(local.tolist())
            if step < (1 if fast else 5):  # fast: halve once, then hold colliding vertices still
                points[local] = base[local] + (0.5 if fast else 0.55) * (points[local] - base[local])
            else:
                points[local] = base[local]
            moved = np.any(np.abs(points - base) > 1e-7, axis=1)
            if not moved.any():
                raise SmoothCollisionError("There is no room to add material at this spot without touching the opposite wall.") from exc
            marked = moved[candidate.faces].any(axis=1)
            candidate = trimesh.Trimesh(points.copy(), candidate.faces, process=False)
    raise AssertionError("Unreachable Add validation state.")


def finish_shrink_smooth(candidate, marked, *, reduce=True, report_contacts=False):
    """Check the altered patch for crossings, then optionally reduce its interior."""
    vertices = np.asarray(candidate.vertices)
    faces = np.asarray(candidate.faces)
    if len(faces) != len(marked):
        # The coarse-face fallback appends its conforming local refinement.
        first = int((~marked).sum())
        marked = np.arange(len(faces)) >= first
    patch, retained = faces[marked], faces[~marked]
    if not len(patch):
        return candidate, 0  # nothing moved, so there is nothing to check
    limits = vertices[patch].reshape(-1, 3)
    lower, upper = limits.min(axis=0) - 1e-7, limits.max(axis=0) + 1e-7
    nearby = retained
    for axis in range(3):
        coord = vertices[nearby, axis]
        nearby = nearby[(coord.min(axis=1) <= upper[axis]) & (coord.max(axis=1) >= lower[axis])]
    contacts = [] if report_contacts else None

    def clear(points, triangles):
        # MeshLib's native broad phase handles the common collision-free case
        # without testing every triangle in Python. Fall back to the detailed
        # check when the local mesh has invalid or intersecting faces.
        from meshlib import mrmeshnumpy as mn, mrmeshpy as mr

        local_faces = np.vstack((triangles, nearby))
        ids, inverse = np.unique(local_faces, return_inverse=True)
        native = mn.meshFromFacesVerts(inverse.reshape(-1, 3).astype(np.int32),
                                       points[ids].astype(np.float32))
        surroundings = nearby
        if native.topology.numValidFaces() == len(local_faces):
            hits = mr.findSelfCollidingTrianglesBS(mr.MeshPart(native))
            if not hits.any():
                return True
            # Only faces flagged by the native broad phase need the detailed
            # shared-edge/coplanar check. Retained-to-retained hits predate the stroke.
            if np.array_equal(mn.getNumpyFaces(native.topology), inverse.reshape(-1, 3)):
                suspects = np.flatnonzero(mn.getNumpyBitSet(hits))
                split = np.searchsorted(suspects, len(triangles))
                surroundings = nearby[suspects[split:] - len(triangles)]
                triangles = triangles[suspects[:split]]
                if not len(triangles):
                    return True
        context = trimesh.Trimesh(vertices, surroundings, process=False)
        context.remove_unreferenced_vertices()
        locator = patch_locator(context) if len(surroundings) else None
        if patch_intersects_retained(points, triangles, surroundings, locator, contact_ids=contacts):
            return False
        local = trimesh.Trimesh(points, triangles, process=False)
        local.remove_unreferenced_vertices()
        return not patch_intersects_retained(points, triangles, triangles, patch_locator(local), self_check=True,
                                             contact_ids=contacts)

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
        raise SmoothCollisionError("The brush edit would cross another part of the model. Try less strength or a smaller brush.",
                                   tuple(contacts or ()))
    return candidate, 0


def smooth_brush_axis(face_cross):
    direction = face_cross.sum(axis=0)
    length = np.linalg.norm(direction)
    if length > 0.65 * np.linalg.norm(face_cross, axis=1).sum():
        return direction / length
    return None


def compress_protrusion(points, faces, movable, crosses, center, radius, strength, ordinary):
    """Lower a protrusion as a sheet, preserving the spacing of folded sides."""
    axis = smooth_brush_axis(crosses)
    if axis is None or center is None:
        return ordinary
    verts = np.unique(faces)
    relative = np.asarray(points[verts]) - center
    h = relative @ axis
    r = np.sqrt(np.maximum(0., np.einsum("ij,ij->i", relative, relative) - h*h)) / radius
    collar = (r >= 0.60) & (r <= 1.)
    if collar.sum() < 6:
        return ordinary
    level = np.median(h[collar])
    # A tall feature with steep sides is a poor candidate for shrinking
    # along individual vertex normals: opposing sides pinch together.
    steep = crosses @ axis < 0.45 * np.linalg.norm(crosses, axis=1)
    if not steep.any() or not np.any((h > level + 0.10) & (r < 0.65)):
        return ordinary
    idx = np.searchsorted(verts, movable)
    fade = np.clip((1. - r[idx]) / 0.45, 0., 1.)
    drop = np.maximum(0., h[idx] - level) * fade**2 * (3. - 2.*fade)
    # A narrow pin should vanish in a few dabs, as with MeshMixer's Smooth.
    return -(min(0.55, 0.75 * strength) * drop)[:, None] * axis


def folded_smooth_faces(before, after, axis=None):
    folded = np.einsum("ij,ij->i", before, after) <= 0
    if axis is not None:
        projected = before @ axis
        aligned = projected > 0.15 * np.linalg.norm(before, axis=1)
        folded[aligned] = (after[aligned] @ axis) < 0.1 * projected[aligned]
    return folded


def relax_raised(points, original, faces, *, iterations=6, threshold=0.02, step=0.5):
    """Laplacian-relax only the vertices an Add stroke raised, fading out toward the untouched surface.

    Vertices that did not move stay exactly where they were, so the rim of the added volume is kept while the
    ridges left by overlapping dabs are leveled. `points` is changed in place; returns the number relaxed.
    """
    rise = np.linalg.norm(points - original, axis=1)
    active = rise > threshold
    if not active.any():
        return 0
    edges = sculpt_edges(np.asarray(faces), len(points))
    rows, cols = np.vstack((edges, edges[:, ::-1])).T
    degree = np.maximum(np.bincount(rows, minlength=len(points)), 1)[:, None]
    weight = np.clip(rise / max(float(rise.max()), 1e-9) * 2.0, 0.0, 1.0)[:, None] * active[:, None]
    for _ in range(iterations):
        mean = np.column_stack([np.bincount(rows, points[cols, k], minlength=len(points)) for k in range(3)]) / degree
        points += step * weight * (mean - points)
    return int(active.sum())


def sculpt_edges(faces, vertex_count):
    """Deduplicate undirected edges in a compact index space."""
    a, b = trimesh.geometry.faces_to_edges(faces).T
    keys = np.unique(np.minimum(a, b) * vertex_count + np.maximum(a, b))
    return np.column_stack((keys // vertex_count, keys % vertex_count))


def sum_sculpt_normals(faces, vectors, count):
    indices = faces.ravel()
    return np.column_stack([
        np.bincount(indices, weights=np.repeat(component, 3), minlength=count)
        for component in vectors.T
    ])


def smooth_patch_offsets(original, selected_faces, movable, strength, brush_radius, *,
                         shrink=False, center=None, before=None, check_folds=True):
    """Solve the same normal displacement using only vertices within the dab."""
    # Compact indices keep the trial coordinates and masks local to the patch.
    local_ids, inverse = np.unique(selected_faces, return_inverse=True)
    local_faces = inverse.reshape(selected_faces.shape)
    local_points = original[local_ids]
    movable = np.searchsorted(local_ids, movable)
    movable_mask = np.zeros(len(local_ids), dtype=bool)
    movable_mask[movable] = True
    # A lookup table replaces binary searches over every edge of a dense patch.
    slot = np.full(len(local_ids), -1, dtype=np.int64)
    slot[movable] = np.arange(len(movable))
    edges = sculpt_edges(local_faces, len(local_points))
    directed = np.vstack((edges, edges[:, ::-1]))
    targets, neighbors = directed[movable_mask[directed[:, 0]]].T
    indices = slot[targets]
    offsets = local_points[neighbors] - local_points[targets]
    strength = float(np.clip(strength, 0.05, 1.0))
    smoothing_length = float(np.clip((0.62 if shrink else 0.28) * brush_radius, 0.18, 3.0 if shrink else 1.4))
    # Implicit diffusion with weights in millimetres. A fixed number of
    # neighbor averages barely reaches beyond one vertex on dense scans.
    weights = (smoothing_length**2 * strength) / np.maximum(np.einsum("ij,ij->i", offsets, offsets), 1e-6)
    diagonal = np.bincount(indices, weights=1 + weights, minlength=len(movable))
    internal = movable_mask[neighbors]
    laplacian = coo_matrix(
        (-weights[internal], (indices[internal], slot[neighbors[internal]])),
        shape=(len(movable), len(movable)),
    )
    rhs = np.column_stack([
        np.bincount(indices, weights=weights * component, minlength=len(movable)) for component in offsets.T
    ])
    offset = spsolve(diags(diagonal, format="csc") + laplacian.tocsc(), rhs)

    # Move along the local surface normal. This relieves bumps while leaving
    # the planar walls and their existing triangulation in place.
    if before is None:
        before = trimesh.triangles.cross(local_points[local_faces])
    normals = sum_sculpt_normals(local_faces, before, len(local_points))[movable]
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]
    depth = np.einsum("ij,ij->i", offset, normals)
    axis = smooth_brush_axis(before) if shrink else None
    if shrink:
        step = float(np.clip(0.38 * brush_radius, 0.55, 1.4)) * strength
        if axis is None:
            offset = 0.75 * normals * depth[:, None] + 0.25 * offset
        else:
            offset = np.einsum("ij,j->i", offset, axis)[:, None] * axis
        if center is not None:
            vector = local_points[movable] - center
            if axis is not None:
                vector -= np.einsum("ij,j->i", vector, axis)[:, None] * axis
            radial = np.linalg.norm(vector, axis=1) / max(brush_radius, 0.25)
            fade = np.clip((1.1 - radial) / 0.65, 0, 1)
            offset *= (fade**2 * (3 - 2 * fade))[:, None]
        offset *= np.minimum(1, step / np.maximum(np.linalg.norm(offset, axis=1), 1e-12))[:, None]
    else:
        offset = normals * np.clip(depth, -0.4 * strength, 0.4 * strength)[:, None]
        # On a narrow spike the side normals point sideways. Move steep
        # vertices toward the surrounding sheet along its normal as well,
        # so repeated smoothing reduces height instead of just pinching it.
        sheet = smooth_brush_axis(before)
        if sheet is not None and (~movable_mask).any():
            heights = (local_points - local_points[0]) @ sheet
            relief = heights[movable] - np.median(heights[~movable_mask])
            steep = (1. - np.minimum(1., np.abs(normals @ sheet))) * np.clip(relief / smoothing_length, 0., 1.)
            drop = np.clip(relief, 0., 0.4 * strength)
            offset = offset * (1. - steep[:, None]) - (steep * drop)[:, None] * sheet

    if not check_folds:
        return offset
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


def _ridge_signal(points, normals, edges, scale):
    """Height of every vertex above the surface smoothed at `scale` mm (positive: sticks out)."""
    from scipy.sparse import coo_matrix, diags

    n = len(points)
    lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    step = max(float(np.mean(lengths)), 1e-6)
    graph = coo_matrix((np.ones(2 * len(edges)), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                       shape=(n, n)).tocsr()
    walk = diags(1. / np.maximum(np.asarray(graph.sum(axis=1)).ravel(), 1.)) @ graph
    smooth = points.copy()
    for _ in range(max(1, int(round((scale / step) ** 2 / 2)))):
        smooth = walk @ smooth
    return ((points - smooth) * normals).sum(axis=1)


def widen_marked_faces(vertices, faces, marked, distance, *, valley=-0.05, scale=1.0):
    """Grow a marked area by `distance` mm over the tooth surface only.

    Growth stops at concave valleys, which on a scan are the gaps between neighboring teeth and the gingival
    margin crease, so the widened area stays on the crowns instead of spilling onto the gums or between teeth.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces)
    marked = np.asarray(marked, dtype=np.int64)
    if not len(marked) or distance <= 0:
        return marked
    margin = distance + 2. * scale
    pts = vertices[faces[marked]].reshape(-1, 3)
    low, high = pts.min(axis=0) - margin, pts.max(axis=0) + margin
    inside = ((vertices >= low) & (vertices <= high)).all(axis=1)
    patch_faces = np.flatnonzero(inside[faces].all(axis=1))
    near = np.unique(faces[patch_faces])
    local_of = np.full(len(vertices), -1)
    local_of[near] = np.arange(len(near))
    patch = trimesh.Trimesh(vertices[near], local_of[faces[patch_faces]], process=False)
    height = _ridge_signal(patch.vertices, patch.vertex_normals, patch.edges_unique, scale)
    face_height = height[patch.faces].mean(axis=1)
    link = patch.face_adjacency
    degree = np.maximum(np.bincount(link.ravel(), minlength=len(face_height)), 1)
    for _ in range(8):  # average over neighboring triangles so scan noise does not punch holes in the area
        total = np.bincount(link[:, 0], face_height[link[:, 1]], minlength=len(face_height)) \
            + np.bincount(link[:, 1], face_height[link[:, 0]], minlength=len(face_height))
        face_height = 0.5 * face_height + 0.5 * total / degree
    blocked = face_height < valley
    face_of = np.full(len(faces), -1)
    face_of[patch_faces] = np.arange(len(patch_faces))
    seeds = face_of[marked]
    seeds = seeds[seeds >= 0]
    blocked[seeds] = False
    adjacent = patch.face_adjacency
    usable = ~blocked[adjacent[:, 0]] & ~blocked[adjacent[:, 1]]
    adjacent = adjacent[usable]
    centers = patch.triangles_center
    gap = np.linalg.norm(centers[adjacent[:, 0]] - centers[adjacent[:, 1]], axis=1)
    graph = coo_matrix((np.r_[gap, gap], (np.r_[adjacent[:, 0], adjacent[:, 1]], np.r_[adjacent[:, 1], adjacent[:, 0]])),
                       shape=(len(patch_faces),) * 2).tocsr()
    reach = dijkstra(graph, directed=False, indices=seeds, min_only=True, limit=distance)
    inside_mask = np.isfinite(reach)
    # Majority smoothing: fill pinholes and trim single-triangle spurs so the edge of the area is clean.
    pairs = patch.face_adjacency
    for _ in range(3):
        count = np.bincount(pairs[:, 0], inside_mask[pairs[:, 1]], minlength=len(inside_mask)) \
            + np.bincount(pairs[:, 1], inside_mask[pairs[:, 0]], minlength=len(inside_mask))
        inside_mask = np.where(inside_mask, count >= 2, (count >= 2) & ~blocked)
        inside_mask[seeds] = True
    return np.union1d(patch_faces[np.flatnonzero(inside_mask)], marked).astype(np.int64)


def segment_band_faces(vertices, faces, start, end, half_width=0.9):
    """Faces whose centers lie within `half_width` mm of the straight segment between two points."""
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces)
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    direction = end - start
    length_sq = float(direction @ direction)
    if length_sq < 1e-12:
        return np.empty(0, dtype=np.int64)
    low, high = np.minimum(start, end) - half_width, np.maximum(start, end) + half_width
    inside = ((vertices >= low) & (vertices <= high)).all(axis=1)
    candidates = np.flatnonzero(inside[faces].any(axis=1))
    centers = vertices[faces[candidates]].mean(axis=1)
    along = np.clip(((centers - start) @ direction) / length_sq, 0., 1.)
    distance = np.linalg.norm(centers - (start + along[:, None] * direction), axis=1)
    return candidates[distance < half_width].astype(np.int64)


def trace_retainer_path(vertices, faces, start, end, *, half_width=0.8, margin=8.):
    """Trace a retainer wire between two clicked points and return the faces that cover it.

    A bonded wire is a faint, sharp-edged strap, so its edges (strong local change of the surface normal) guide a
    shortest path from `start` to `end`; every face within `half_width` mm of that path is returned.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces)
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    low, high = np.minimum(start, end) - margin, np.maximum(start, end) + margin
    near = np.flatnonzero(((vertices >= low) & (vertices <= high)).all(axis=1))
    if len(near) < 20:
        return np.empty(0, dtype=np.int64)
    inside = np.zeros(len(vertices), dtype=bool)
    inside[near] = True
    patch_faces = np.flatnonzero(inside[faces].all(axis=1))
    local_of = np.full(len(vertices), -1)
    local_of[near] = np.arange(len(near))
    patch = trimesh.Trimesh(vertices[near], local_of[faces[patch_faces]], process=False)
    points, normals, edges = patch.vertices, patch.vertex_normals, patch.edges_unique
    lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    sharp = 1. - np.einsum("ij,ij->i", normals[edges[:, 0]], normals[edges[:, 1]])
    scale = max(float(np.percentile(sharp, 95)), 1e-6)
    # Cheap on creases, expensive on flat surface, so the path hugs the wire's edge instead of cutting across.
    cost = lengths / (0.05 + np.clip(sharp / scale, 0., 1.))
    graph = coo_matrix((np.r_[cost, cost], (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                       shape=(len(points),) * 2).tocsr()
    tree = cKDTree(points)
    first, last = int(tree.query(start)[1]), int(tree.query(end)[1])
    distance, before = dijkstra(graph, directed=False, indices=first, return_predecessors=True)
    if not np.isfinite(distance[last]):
        return np.empty(0, dtype=np.int64)
    path = [last]
    while path[-1] != first and before[path[-1]] >= 0:
        path.append(int(before[path[-1]]))
    close = cKDTree(points[path]).query(points)[0] < half_width
    marked = np.flatnonzero(close[patch.faces].sum(axis=1) >= 2)
    return patch_faces[marked].astype(np.int64)


def retainer_spacer_points(points, faces, selected, thickness):
    """Raise the marked surface by `thickness` mm along its normals, fading to zero at the marked border.

    The marked border stays where it is, so the added layer blends into the surrounding surface.
    Returns a copy of `points`; vertices outside the marked faces keep their place.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    points = np.asarray(points, dtype=float)
    faces = np.asarray(faces)
    selected = np.asarray(selected, dtype=np.int64)
    if not len(selected) or thickness <= 0:
        return points.copy()
    marked_faces = faces[selected]
    ids = np.unique(marked_faces)
    local = np.searchsorted(ids, marked_faces)
    # Vertices on the border of the marked patch: they belong to an edge used by a single marked face.
    edges = np.sort(np.vstack((local[:, [0, 1]], local[:, [1, 2]], local[:, [2, 0]])), axis=1)
    keys, inverse, counts = np.unique(edges[:, 0] * len(ids) + edges[:, 1], return_inverse=True, return_counts=True)
    border_edges = edges[counts[inverse] == 1]
    border = np.unique(border_edges)
    unique_edges = np.column_stack((keys // len(ids), keys % len(ids)))
    lengths = np.linalg.norm(points[ids[unique_edges[:, 0]]] - points[ids[unique_edges[:, 1]]], axis=1)
    graph = coo_matrix((np.r_[lengths, lengths], (np.r_[unique_edges[:, 0], unique_edges[:, 1]],
                                                  np.r_[unique_edges[:, 1], unique_edges[:, 0]])),
                       shape=(len(ids), len(ids))).tocsr()
    if len(border):
        distance = dijkstra(graph, directed=False, indices=border, min_only=True)
    else:
        distance = np.full(len(ids), np.inf)
    reach = float(np.max(distance[np.isfinite(distance)])) if np.isfinite(distance).any() else 1.
    ramp = max(0.4, min(1.2, 0.5 * reach))
    fade = np.clip(distance / ramp, 0., 1.)
    fade = fade * fade * (3. - 2. * fade)
    normals = sum_sculpt_normals(faces, trimesh.triangles.cross(points[faces]), len(points))[ids]
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]
    shift = (thickness * fade)[:, None] * normals
    # Average the shifts over neighbors twice so a noisy normal cannot leave a spike.
    rows, cols = graph.nonzero()
    degree = np.maximum(np.bincount(rows, minlength=len(ids)), 1)[:, None]
    for _ in range(2):
        mean = np.column_stack([np.bincount(rows, shift[cols, k], minlength=len(ids)) for k in range(3)]) / degree
        shift = 0.5 * shift + 0.5 * mean
        shift[distance <= 0] = 0.
    position = points[ids] + shift
    # Relax the raised patch itself (marked border fixed) so the added layer is smooth, not just offset.
    for _ in range(6):
        mean = np.column_stack([np.bincount(rows, position[cols, k], minlength=len(ids)) for k in range(3)]) / degree
        free = distance > 0
        position[free] = 0.5 * position[free] + 0.5 * mean[free]
    result = points.copy()
    result[ids] = position
    return result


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

    def __init__(self, mesh, *, scan_surface=False, renderable=True):
        self.faces = np.asarray(mesh.faces)
        self.original = np.asarray(mesh.vertices)
        self.surface = surface(mesh).copy(deep=True) if renderable else None
        self.points = self.surface.points if renderable else self.original.copy()
        self.counts = np.bincount(self.faces.ravel(), minlength=len(mesh.vertices))
        self.floor = None if scan_surface else float(mesh.bounds[0, 2]) + 1e-5
        self.has_editable_interior = False
        self._smooth_anchor = None
        self._smooth_passes = 0
        self.all_dabs_checked = True
        self.affected_faces = np.empty(0, dtype=np.int64)
        self._vertex_corners = None
        self._vertex_offsets = None
        self._add_locator = None
        self._add_ray_mesh = None
        self._add_rays_initialized = False
        self.add_clearance_limited = False
        self.open_rim = np.zeros(len(self.original), dtype=bool)
        if scan_surface or mesh.metadata.get("printable_open_draft"):
            self.open_rim[_boundary_edges(mesh)] = True
        self.offset_bound = 0.0
        if not renderable:
            return
        points = self.points
        cross = trimesh.triangles.cross(points[self.faces])
        self.normal_sums = sum_sculpt_normals(self.faces, cross, len(points))
        self.surface.point_data["Normals"] = self.normal_sums.copy()
        self.surface.point_data.active_normals_name = "Normals"
        self._refresh_normals(slice(None))

    def _refresh_normals(self, ids):
        sums = self.normal_sums[ids]
        self.surface.point_data["Normals"][ids] = sums / np.maximum(np.linalg.norm(sums, axis=1), 1e-12)[:, None]

    def reset_worker_positions(self, mesh):
        """Begin a dynamic dab with unchanged connectivity and current geometry."""
        self.original = np.asarray(mesh.vertices)
        np.copyto(self.points, self.original)
        self._add_locator = self._add_ray_mesh = None
        self._add_rays_initialized = False
        self.offset_bound = 0.

    def prepare_incidence(self):
        if self._vertex_corners is None:
            self._vertex_corners = np.argsort(self.faces.ravel(), kind="stable") // 3
            self._vertex_offsets = np.r_[0, np.cumsum(self.counts)]

    def prepare_collision(self):
        """Build the collision locator before the first dab so a stroke does not stall at its start."""
        if self._add_locator is None:
            self._add_locator = patch_locator(trimesh.Trimesh(self.original, self.faces, process=False))

    def prepare_add_clearance(self):
        if self._add_rays_initialized:
            return
        from meshlib import mrmeshnumpy

        try:
            native = mrmeshnumpy.meshFromFacesVerts(self.faces.astype(np.int32), self.original.astype(np.float32))
            if np.array_equal(mrmeshnumpy.getNumpyFaces(native.topology), self.faces):
                native.getAABBTree()
                self._add_ray_mesh = native
        except (RuntimeError, ValueError):
            pass  # VTK handles scans MeshLib cannot index without changing face IDs.
        self._add_rays_initialized = True

    def _limit_add_clearance(self, movable, points, destination):
        # Temporary slices in the ray loop need no VTK metadata. These are
        # views, so clipping the destination still updates the caller's array.
        points = np.asarray(points)
        destination = np.asarray(destination)
        self.prepare_add_clearance()
        gap = 0.025
        lookahead = 0.12
        t, sub, cell = mutable(0.), mutable(0), mutable(0)
        hit, param = [0.] * 3, [0.] * 3
        starts = points[movable]
        offsets = destination - starts
        lengths = np.linalg.norm(offsets, axis=1)
        indices = np.flatnonzero(lengths >= 0.003)
        if self._add_ray_mesh is not None and len(indices):
            from meshlib import mrmeshnumpy as mn, mrmeshpy as mr

            directions = offsets[indices] / lengths[indices, None]
            ray_length = lengths[indices] + lookahead
            origin = mn.pointCloudFromPoints((starts[indices] + directions * 1e-5).astype(np.float32))
            rays = mn.pointCloudFromPoints((directions * ray_length[:, None]).astype(np.float32))
            distances = mr.std_vector_float()
            faces = mr.std_vector_Id_FaceTag()
            intersecting = mr.BitSet()
            hits = mr.MultiRayMeshIntersectResult()
            hits.rayDistances, hits.isectFaces = distances, faces
            hits.intersectingRays = intersecting
            mr.multiRayMeshIntersect(mr.MeshPart(self._add_ray_mesh), mr.std_vector_Vector3_float(origin.points.vec),
                                     mr.std_vector_Vector3_float(rays.points.vec), hits, 0., 1.)
            found = np.flatnonzero(mn.getNumpyBitSet(intersecting))
            face_ids = np.fromiter((int(faces[int(i)]) for i in found), dtype=np.int64, count=len(found))
            triangles = self.faces[face_ids]
            incident = (triangles == movable[indices[found], None]).any(axis=1)
            ordinary = found[~incident]
            if len(ordinary):
                normals = trimesh.triangles.cross(self.original[triangles[~incident]])
                incidence = np.abs(np.einsum("ij,ij->i", normals, directions[ordinary]))
                incidence /= np.maximum(1e-12, np.linalg.norm(normals, axis=1))
                clearance = gap / np.maximum(gap / lookahead, incidence)
                distance = np.fromiter((distances[int(i)] for i in ordinary), dtype=float, count=len(ordinary))
                available = distance * ray_length[ordinary] + 1e-5 - clearance
                limited = available < lengths[indices[ordinary]]
                slots = indices[ordinary[limited]]
                destination[slots] = starts[slots] + np.maximum(0., available[limited, None]) * directions[ordinary[limited]]
                self.add_clearance_limited |= bool(limited.any())
            indices = indices[found[incident]]
        if len(indices) and self._add_locator is None:
            self._add_locator = patch_locator(trimesh.Trimesh(self.original, self.faces, process=False))
        for index in indices:
            vertex, start, length = movable[index], starts[index], lengths[index]
            direction = offsets[index] / length
            origin = start + direction * 1e-5
            stop = destination[index] + direction * lookahead
            for _ in range(4):
                if not self._add_locator.IntersectWithLine(origin, stop, 1e-7, t, hit, param, sub, cell):
                    break
                face = self.faces[int(cell)]
                if vertex not in face:
                    a, b, c = self.original[face]
                    normal = np.cross(b - a, c - a)
                    incidence = abs(float(normal @ direction)) / max(1e-12, np.linalg.norm(normal))
                    clearance = gap / max(gap / lookahead, incidence)
                    distance = float(np.dot(np.asarray(hit) - start, direction))
                    if distance < length + clearance:
                        destination[index] = start + max(0., distance - clearance) * direction
                        self.add_clearance_limited = True
                    break
                # Ignore the faces incident to the vertex the brush is moving.
                origin = np.asarray(hit) + direction * 1e-5
                if np.dot(stop - origin, direction) <= 0.:
                    break

    @staticmethod
    def _draw_offsets(relative, direction, radius, strength, hardness=0.):
        # Use the brush footprint for width. A recessed vertex at its centre
        # should receive a full dab even when the rim is closer to the cursor.
        elevation = relative @ direction
        radial_sq = np.maximum(0., np.einsum("ij,ij->i", relative, relative) - elevation**2)
        radial = np.sqrt(radial_sq) / radius
        radial = np.maximum(0., radial - hardness) / max(1e-6, 1. - hardness)
        profile = np.maximum(0., 1. - radial**2)**2
        base = 0.06 * radius * strength
        # Recesses get an extra lift without reducing growth on a convex crown.
        core = elevation[radial_sq <= (0.75 * radius)**2]
        if len(core) < 3:
            core = elevation
        level = np.quantile(core, 0.65)
        deficit = np.maximum(level - elevation, 0.)
        lift = base + 0.5 * np.minimum(deficit, 3. * base)
        return (lift * profile)[:, None] * direction

    def _checked_smooth_destination(self, selected, movable, destination):
        """Limit a dab against the last visible positions, before drawing it."""
        if self._add_locator is None:
            self._add_locator = patch_locator(trimesh.Trimesh(self.original, self.faces, process=False))
        points = np.asarray(self.points)
        moved_faces = self.faces[selected]
        bounds_points = np.vstack((points[np.unique(moved_faces)], destination))
        padding = self.offset_bound + 1e-5
        bounds = np.column_stack((bounds_points.min(0) - padding, bounds_points.max(0) + padding))
        hits = vtkIdList()
        self._add_locator.FindCellsWithinBounds(bounds.ravel(), hits)
        nearby = np.fromiter((hits.GetId(i) for i in range(hits.GetNumberOfIds())), dtype=np.int64)
        region = np.union1d(nearby, selected)
        vertices, indices = np.unique(self.faces[region], return_inverse=True)
        original = trimesh.Trimesh(points[vertices], indices.reshape(-1, 3), process=False)
        local = np.searchsorted(vertices, movable)
        proposed = np.array(original.vertices)
        proposed[local] = destination
        changed = np.any(proposed != original.vertices, axis=1)
        candidate = trimesh.Trimesh(proposed, original.faces, process=False)
        try:
            safe, _ = validate_added_volume(original, candidate, changed[original.faces].any(axis=1), fast=True)
        except SmoothCollisionError:
            return points[movable]
        return np.asarray(safe.vertices)[local]

    def _despike(self, selected, strength, threshold=0.08):
        """Lower pins and irregular spikes toward the mean of their neighbors, like MeshMixer's Smooth.

        Only vertices whose whole one-ring lies in the dab are touched, and only when they stick out of the
        neighbor average by more than `threshold` mm. Lowering a protrusion thins the model, so it does not need
        the collision test that stalls the regular smoothing step on thin spikes.
        """
        faces = self.faces[selected]
        points = self.points
        ids, counts = np.unique(faces, return_counts=True)
        interior = (counts == self.counts[ids]) & ~self.open_rim[ids]
        if self.floor is not None:
            interior &= points[ids, 2] > self.floor + 0.5
        if not interior.any():
            return False
        local_faces = np.searchsorted(ids, faces)
        before = trimesh.triangles.cross(points[faces])
        edges = sculpt_edges(local_faces, len(ids))
        rows, cols = np.vstack((edges, edges[:, ::-1])).T
        degree = np.maximum(np.bincount(rows, minlength=len(ids)), 1)[:, None]
        mean = np.column_stack([np.bincount(rows, points[ids][cols, k], minlength=len(ids)) for k in range(3)]) / degree
        normals = sum_sculpt_normals(local_faces, before, len(ids))
        normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]
        # Two rounds of neighbor averaging: a narrow pin sits well above the mean of its wider surroundings.
        wide = np.column_stack([np.bincount(rows, mean[cols, k], minlength=len(ids)) for k in range(3)]) / degree
        height = ((points[ids] - wide) * normals).sum(axis=1)
        spike = interior & (height > threshold)
        if not spike.any():
            return False
        factor = min(0.6, 0.8 * float(np.clip(strength, 0.05, 1.0)))
        trial = points[ids].copy()
        trial[spike] -= (factor * height[spike])[:, None] * normals[spike]
        for _ in range(4):  # back off the vertices whose triangles would fold over
            after = trimesh.triangles.cross(trial[local_faces])
            folded = np.einsum("ij,ij->i", before, after) <= 0
            if not folded.any():
                break
            bad = np.isin(np.arange(len(ids)), local_faces[folded])
            trial[bad & spike] = 0.5 * (trial[bad & spike] + points[ids][bad & spike])
        else:  # still folded: keep the original position for those vertices and move the rest
            after = trimesh.triangles.cross(trial[local_faces])
            folded = np.einsum("ij,ij->i", before, after) <= 0
            bad = np.isin(np.arange(len(ids)), local_faces[folded])
            trial[bad] = points[ids][bad]
            after = trimesh.triangles.cross(trial[local_faces])
        moved = np.linalg.norm(trial - points[ids], axis=1).max()
        if moved < 0.003:
            return False
        points[ids] = trial
        self.offset_bound = max(self.offset_bound, float(np.linalg.norm(trial[spike] - self.original[ids[spike]], axis=1).max()))
        self.affected_faces = selected
        self.has_editable_interior = True
        if self.surface is not None:
            self.normal_sums[ids] += sum_sculpt_normals(local_faces, after - before, len(ids))
            self._refresh_normals(ids)
        return True

    def dab(self, selected, strength, radius, *, shrink=False, flatten=False, add=False, **options):
        despiked = False
        if options.pop("despike", False) and not (add or flatten or shrink or options.get("subtract")):
            despiked = self._despike(selected, strength)
        return self._dab_core(selected, strength, radius, shrink=shrink, flatten=flatten, add=add, **options) or despiked

    def _dab_core(self, selected, strength, radius, *, shrink=False, flatten=False, add=False, center=None, subtract=False, hardness=0., auto_smooth=0., polish=False, check_smooth_collision=True):
        faces = self.faces[selected]
        points = self.points
        if add:
            # Sample the underlying surface before the stroke deforms it.
            # A single direction prevents neighboring points from inflating
            # away from each other on noisy scans.
            normals = trimesh.triangles.cross(self.original[faces])
            direction = normals.sum(axis=0)
            length = np.linalg.norm(direction)
            if length <= max(1e-12, 0.1 * np.linalg.norm(normals, axis=1).sum()):
                return False
            direction /= length
        ids, counts = np.unique(faces, return_counts=True)
        editable = ~self.open_rim[ids]
        if self.floor is not None:
            editable &= points[ids, 2] > self.floor
        movable = ids[editable & (counts == self.counts[ids])]
        expand_faces = add or not len(movable)
        if expand_faces:
            center = points[ids].mean(axis=0) if center is None else center
            relative = points[ids] - center
            distance_sq = np.einsum("ij,ij->i", relative, relative)
            if add:
                height = relative @ direction
                inside = (distance_sq - height**2 < radius**2) & (np.abs(height) < radius)
            else:
                inside = distance_sq < radius**2
            movable = ids[editable & inside]
        if not len(movable):
            return False
        self.has_editable_interior = True
        if expand_faces:
            self.prepare_incidence()
            counts = self.counts[movable]
            shifts = self._vertex_offsets[movable] - (np.cumsum(counts) - counts)
            corners = np.arange(counts.sum()) + np.repeat(shifts, counts)
            selected = np.union1d(selected, self._vertex_corners[corners])
            faces = self.faces[selected]
            ids = np.unique(faces)
        before = trimesh.triangles.cross(points[faces])
        if add:
            axis_draw = -direction if subtract else direction
            delta = self._draw_offsets(points[movable] - center, axis_draw, radius, strength, hardness)
            if auto_smooth:
                # Relax the raised surface inside the same dab, retaining its rim.
                edges = sculpt_edges(np.searchsorted(ids, faces), len(ids))
                rows, cols = np.vstack((edges, edges[:, ::-1])).T
                positions = points[ids].copy()
                local_movable = np.searchsorted(ids, movable)
                positions[local_movable] += delta
                mean = np.column_stack([np.bincount(rows, positions[cols, k], minlength=len(ids))
                                        for k in range(3)]) / np.maximum(1, np.bincount(rows, minlength=len(ids)))[:, None]
                weight = np.clip(1 - np.linalg.norm(points[movable] - center, axis=1) / radius, 0, 1)
                delta += auto_smooth * weight[:, None] * (mean[local_movable] - positions[local_movable])
        elif flatten:
            delta = flatten_offsets(points, faces, ids, movable, center, radius, strength)
            if delta is None:
                return False
        else:
            try:
                delta = smooth_patch_offsets(points, faces, movable, strength, radius, shrink=shrink,
                                             center=center, before=before, check_folds=False)
            except ModelBuildError:
                return False
            delta = compress_protrusion(points, faces, movable, before, center, radius, strength, delta)
        if not add and hardness and center is not None:
            radial = np.linalg.norm(points[movable] - center, axis=1) / radius
            t = np.clip((radial - hardness) / max(1e-6, 1 - hardness), 0, 1)
            delta *= (1 - t*t*(3 - 2*t))[:, None]
        # smooth_patch_offsets already limits each step. Repeated dabs must
        # start at the visible surface to continue reducing a tall spike.
        destination = points[movable] + delta
        if self.floor is not None:
            destination[:, 2] = np.maximum(destination[:, 2], (self.floor + points[movable, 2]) / 2)
        if add:
            self._limit_add_clearance(movable, points, destination)
        local_indices = np.searchsorted(ids, faces)
        local_points = points[ids].copy()
        local_movable = np.searchsorted(ids, movable)
        axis = smooth_brush_axis(before) if shrink or flatten else None
        fitted = False
        if center is not None and not (add or flatten):
            if self._smooth_anchor is None or np.linalg.norm(center - self._smooth_anchor) > radius * 0.65:
                self._smooth_anchor = np.array(center)
                self._smooth_passes = 0
            self._smooth_passes += float(np.clip(strength, 0.05, 1.0))
            sheet = smooth_brush_axis(before)
            if self._smooth_passes >= (2 if polish else 4) and sheet is not None:
                steep = before @ sheet < 0.5 * np.linalg.norm(before, axis=1)
                if steep.any():
                    # Solve the equilibrium of neighbor averaging with a fixed
                    # perimeter. This redistributes folded interior vertices in
                    # all three dimensions, including along the surface.
                    edges = sculpt_edges(local_indices, len(ids))
                    rows, cols = np.vstack((edges, edges[:, ::-1])).T
                    free = np.zeros(len(ids), dtype=bool)
                    free[local_movable] = True
                    if free.any() and (~free).any():
                        A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(ids), len(ids))).tocsr()
                        lap = diags(np.bincount(rows, minlength=len(ids)).astype(float)) - A
                        xyz = spsolve(lap[free][:, free].tocsc(), A[free][:, ~free] @ local_points[~free])
                        trial = np.array(local_points)
                        trial[local_movable] = xyz
                        orient = trimesh.triangles.cross(trial[local_indices]) @ sheet
                        if (np.all(orient > 1e-10) and np.isfinite(xyz).all()
                                and np.max(np.linalg.norm(xyz - points[movable], axis=1)) <= radius
                                and (self.floor is None or xyz[:, 2].min() >= self.floor)):
                            safe = self._checked_smooth_destination(selected, movable, xyz) if check_smooth_collision else xyz
                            if np.array_equal(safe, xyz):
                                destination = xyz
                                fitted = True
        for _ in range(8 if add else 12):
            local_points[local_movable] = destination
            after = trimesh.triangles.cross(local_points[local_indices])
            folded = folded_smooth_faces(before, after, axis)
            if fitted or not folded.any():
                break
            affected = np.isin(movable, faces[folded])
            destination[affected] = (destination[affected] + points[movable[affected]]) / 2
        else:
            return False
        if np.max(np.linalg.norm(destination - points[movable], axis=1)) < 0.003:
            return False
        if not add and not fitted and check_smooth_collision:
            # The collision limiter can shorten just one corner and thereby
            # fold its triangle. Pin those corners, then verify the remaining
            # motion instead of dropping the entire dab.
            pinned = np.zeros(len(movable), dtype=bool)
            for _ in range(6):
                destination = self._checked_smooth_destination(selected, movable, destination)
                if np.max(np.linalg.norm(destination - points[movable], axis=1)) < 0.003:
                    return False
                local_points[local_movable] = destination
                after = trimesh.triangles.cross(local_points[local_indices])
                folded = folded_smooth_faces(before, after, axis)
                if not folded.any():
                    break
                pinned |= np.isin(movable, faces[folded])
                destination[pinned] = points[movable[pinned]]
            else:
                return False
        points[movable] = destination
        self.all_dabs_checked &= not add
        self.offset_bound = max(self.offset_bound, float(np.linalg.norm(destination - self.original[movable], axis=1).max()))
        self.affected_faces = selected
        if self.surface is not None:
            self.normal_sums[ids] += sum_sculpt_normals(local_indices, after - before, len(ids))
            self._refresh_normals(ids)
        return True
