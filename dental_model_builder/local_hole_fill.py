"""Local triangulation and remeshing of folded printable cut boundaries."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import trimesh

from .pipeline import _boundary_edges


def face_keys(triangles):
    return np.ascontiguousarray(np.sort(triangles.astype(np.int64), axis=1)).view("V24").ravel()


def stitch_patch(points, kept, replaced, patch):
    """Carry new edge subdivisions across the seam without moving the retained side."""
    border = _boundary_edges(trimesh.Trimesh(points, replaced, process=False))
    outline = _boundary_edges(trimesh.Trimesh(points, patch, process=False))
    ids = np.unique(outline)
    if not len(ids):
        return None
    tree = cKDTree(points[ids])
    splits = {}
    for a, b in border:
        start, end = points[[a, b]]
        delta = end - start
        length = np.linalg.norm(delta)
        if length < 1e-7:
            continue
        nearby = ids[tree.query_ball_point((start + end) / 2, length / 2 + 4e-6)]
        offsets = points[nearby] - start
        along = offsets @ delta / length**2
        inside = ((along > 1e-5) & (along < 1-1e-5)
                  & (np.linalg.norm(offsets - along[:, None] * delta, axis=1) < 4e-6))
        if inside.any():
            splits[a, b] = nearby[inside][np.argsort(along[inside])].tolist()
    extra, centers = [], []
    keep = np.ones(len(kept), dtype=bool)
    if splits:
        for i in np.flatnonzero(np.isin(kept, np.unique(list(splits))).sum(axis=1) >= 2):
            ring = []
            for a, b in zip(kept[i], np.roll(kept[i], -1)):
                ring.append(a)
                ring.extend(splits.get((a, b), splits.get((b, a), [])[::-1]))
            if len(ring) > 3:
                center = len(points) + len(centers)
                centers.append(points[kept[i]].mean(axis=0))
                extra.extend((x, y, center) for x, y in zip(ring, np.roll(ring, -1)))
                keep[i] = False
    return trimesh.Trimesh(
        np.vstack((points, np.asarray(centers).reshape(-1, 3))).astype(np.float32),
        np.vstack((kept[keep], patch, np.asarray(extra, dtype=np.int64).reshape(-1, 3))),
    )


def _clearance_faces(native, part, vertices, ids, rim, floor, *, hops):
    """Faces to remove before a refill: existing crossings next to the opening, grown by a few rings.

    Returns a native FaceBitSet, or None when the cleared area would reach the region border or the base.
    """
    from meshlib import mrmeshpy as mr, mrmeshnumpy as mn

    colliding = mn.getNumpyBitSet(mr.findSelfCollidingTrianglesBS(part)).astype(bool)
    faces = mn.getNumpyFaces(native.topology)
    colliding = np.resize(colliding, len(faces)) if len(colliding) < len(faces) else colliding[:len(faces)]
    if not colliding.any():
        return None
    local = vertices[ids]
    near = cKDTree(vertices[rim]).query(local[faces].reshape(-1, 3))[0].reshape(-1, 3).max(axis=1) <= 2.5
    seeds = colliding & near
    if not seeds.any():
        return None
    region = mn.faceBitSetFromBools(seeds)
    mr.expand(native.topology, region, hops)
    chosen = mn.getNumpyBitSet(region).astype(bool)
    chosen = np.resize(chosen, len(faces)) if len(chosen) < len(faces) else chosen[:len(faces)]
    # Never remove faces on the printing floor, or faces near the edge of the local region.
    if (local[faces[chosen], 2] <= floor).any():
        return None
    border_ids = np.unique(_boundary_edges(trimesh.Trimesh(local, faces, process=False)))
    rim_local = np.flatnonzero(np.isin(ids, rim))
    border_ids = np.setdiff1d(border_ids, rim_local)
    if np.isin(faces[chosen], border_ids).any():
        return None
    return mn.faceBitSetFromBools(chosen)


def _fail(diagnostics, reason):
    if diagnostics is not None:
        diagnostics["remesh_failure"] = reason
    return None


def remesh_opening(mesh, rings, flat=False, *, boundary=None, diagnostics=None, clear_crossings=False):
    """Fill the openings with MeshLib and verify the result against the original model.

    With clear_crossings, existing crossings next to the opening are removed first. New crossings
    are then repaired either by refilling only their faces, or with MeshLib's local repair.
    """
    if not clear_crossings:
        return _remesh_opening(mesh, rings, flat, boundary=boundary, diagnostics=diagnostics,
                               clear_crossings=False, crossing_fix="meshlib")
    failures = []
    for crossing_fix in ("local", "meshlib"):
        attempt = {}
        result = _remesh_opening(mesh, rings, flat, boundary=boundary, diagnostics=attempt,
                                 clear_crossings=True, crossing_fix=crossing_fix)
        if diagnostics is not None:
            diagnostics.update(attempt)
        if result is not None:
            return result
        failures.append(f"{crossing_fix}: {attempt.get('remesh_failure')}")
    if diagnostics is not None:
        diagnostics["remesh_failure"] = "; ".join(failures)
    return None


def _remesh_opening(mesh, rings, flat, *, boundary, diagnostics, clear_crossings, crossing_fix):
    from meshlib import mrmeshpy as mr, mrmeshnumpy as mn
    from .printable_edit import CutClosureError, reopen_junction_corners

    original = mesh
    selected = {tuple(sorted((a, b))) for ring in rings for a, b in zip(ring, np.roll(ring, -1))}
    if boundary is None:
        boundary = _boundary_edges(mesh)
    other_edges = set(map(tuple, boundary)) - selected
    rim, counts = np.unique(np.concatenate(rings), return_counts=True)
    split_junctions = False
    if (counts > 1).any():
        try:
            mesh, rings = reopen_junction_corners(mesh, rings, rim[counts > 1])
        except CutClosureError:
            if not clear_crossings:
                return _fail(diagnostics, "junction")
            # MeshLib can split a vertex shared by two openings and fill each one.
            split_junctions = True
    floor = original.bounds[0, 2] + 1e-5
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces)
    rim = np.unique(np.concatenate(rings))
    margin = 4.0 if clear_crossings else 2.0
    lower, upper = vertices[rim].min(axis=0) - margin, vertices[rim].max(axis=0) + margin
    roi = np.arange(len(faces))
    for axis in range(3):
        coords = vertices[faces[roi], axis]
        roi = roi[(coords.min(axis=1) < upper[axis]) & (coords.max(axis=1) > lower[axis])]
    ids, indices = np.unique(faces[roi], return_inverse=True)
    native = mn.meshFromFacesVerts(indices.reshape(-1, 3).astype(np.int32), vertices[ids])
    part = mr.MeshPart(native)
    if native.topology.numValidFaces() != len(roi):
        return _fail(diagnostics, "native faces")
    targets = {tuple(sorted((a, b))) for ring in rings for a, b in zip(ring, np.roll(ring, -1))}
    cleared = np.empty(0, dtype=np.int64)
    collisions = mr.findSelfCollidingTrianglesBS(part)
    local_tree = cKDTree(vertices[ids])
    local_ids = ids

    def crossing_keys(points_arr, faces_arr, colliding):
        colliding = np.resize(colliding, len(faces_arr)) if len(colliding) < len(faces_arr) else colliding[:len(faces_arr)]
        triangles = faces_arr[colliding.astype(bool)]
        distances, positions = local_tree.query(points_arr[triangles.ravel()])
        keys = np.sort(local_ids[positions].reshape(-1, 3), axis=1)
        keys[(distances > 1e-6).reshape(-1, 3).any(axis=1)] = -1
        return set(map(tuple, keys.tolist()))

    def native_crossings():
        return crossing_keys(mn.getNumpyVerts(native), mn.getNumpyFaces(native.topology),
                             mn.getNumpyBitSet(mr.findSelfCollidingTrianglesBS(part)))

    # Crossings already in the model away from the opening are tolerated in
    # clearance mode; the repair must not add any new crossing.
    existing = native_crossings() if clear_crossings and collisions.any() else set()

    def new_crossings(keys):
        return bool(keys - existing)
    if collisions.any():
        if diagnostics is not None:
            diagnostics["crossing_faces"] = collisions.count()
        if not clear_crossings:
            return _fail(diagnostics, "crossings")
        region = None
        for hops in (2, 4, 1):
            region = _clearance_faces(native, part, vertices, ids, rim, floor, hops=hops)
            if region is not None:
                break
        if region is None:
            return _fail(diagnostics, "clearance")
        local_faces = mn.getNumpyFaces(native.topology)
        removed = mn.getNumpyBitSet(region).astype(bool)[:len(local_faces)]
        cleared = ids[np.unique(local_faces[removed])]
        native.topology.deleteFaces(region)
        native.invalidateCaches()
        if diagnostics is not None:
            diagnostics["cleared_faces"] = int(removed.sum())
    if split_junctions:
        mr.duplicateMultiHoleVertices(native)
    tree = cKDTree(vertices[ids])
    # Edges where the local region was cut out of the model, and other
    # openings of the model, must stay open. Everything else is filled.
    border = _boundary_edges(trimesh.Trimesh(vertices[ids], indices.reshape(-1, 3), process=False))
    keep_open = ({tuple(sorted(pair)) for pair in ids[border].tolist()} - targets) | other_edges

    def fill_openings(all_openings):
        count = 0
        points_now = mn.getNumpyVerts(native)
        for edge in list(native.topology.findHoleRepresentiveEdges()):
            loop = mr.trackRightBoundaryLoop(native.topology, edge)
            ends = np.array([[int(native.topology.org(item)), int(native.topology.dest(item))] for item in loop])
            distances, positions = tree.query(points_now[ends.ravel()])
            original_ids = np.where(distances <= 1e-7, ids[positions], -1).reshape(-1, 2)
            if all_openings:
                known = (original_ids >= 0).all(axis=1)
                if any(tuple(sorted(pair)) in keep_open for pair in original_ids[known].tolist()):
                    continue
            elif (original_ids < 0).any() or tuple(sorted(original_ids[0])) not in targets:
                continue
            settings = mr.FillHoleNicelySettings()
            settings.triangulateParams.metric = mr.getUniversalMetric(native)
            settings.smoothCurvature = not flat
            settings.subdivideSettings.maxEdgeLen = 0.30
            mr.fillHoleNicely(native, edge, settings)
            count += 1
        return count

    filled = fill_openings(clear_crossings)
    if filled < len(rings):
        return _fail(diagnostics, "unfilled openings")
    if clear_crossings and crossing_fix == "local":
        # Remove and refill only the faces involved in new crossings, so the
        # pre-existing surface near the edge of the local region is untouched.
        border_vertices = np.setdiff1d(np.unique(border), np.flatnonzero(np.isin(ids, rim)))
        for _ in range(6):
            points_now = mn.getNumpyVerts(native)
            local_faces = mn.getNumpyFaces(native.topology)
            colliding = mn.getNumpyBitSet(mr.findSelfCollidingTrianglesBS(part)).astype(bool)
            colliding = np.resize(colliding, len(local_faces)) if len(colliding) < len(local_faces) \
                else colliding[:len(local_faces)]
            valid = mn.getNumpyBitSet(native.topology.getValidFaces()).astype(bool)
            valid = np.resize(valid, len(local_faces)) if len(valid) < len(local_faces) else valid[:len(local_faces)]
            colliding &= valid
            if not colliding.any():
                break
            distances, positions = local_tree.query(points_now[local_faces[colliding].ravel()])
            keys = np.sort(local_ids[positions].reshape(-1, 3), axis=1)
            keys[(distances > 1e-6).reshape(-1, 3).any(axis=1)] = -1
            fresh_or_new = np.array([tuple(key) not in existing for key in keys.tolist()])
            if not fresh_or_new.any():
                break
            seeds = np.zeros(len(local_faces), dtype=bool)
            seeds[np.flatnonzero(colliding)[fresh_or_new]] = True
            region = mn.faceBitSetFromBools(seeds)
            mr.expand(native.topology, region, 1)
            chosen = mn.getNumpyBitSet(region).astype(bool)
            chosen = np.resize(chosen, len(local_faces)) if len(chosen) < len(local_faces) else chosen[:len(local_faces)]
            chosen &= valid
            touched = local_faces[chosen]
            original_touched = touched[touched < len(ids)]
            if np.isin(original_touched, border_vertices).any():
                return _fail(diagnostics, "crossing repair reached the region border")
            native.topology.deleteFaces(mn.faceBitSetFromBools(chosen))
            native.invalidateCaches()
            fill_openings(True)
    else:
        for _ in range(3 if clear_crossings else 1):
            for method in ("CutAndFill", "Relax", "CutAndFill", "SelfBoolean"):
                if not new_crossings(native_crossings()):
                    break
                settings = mr.SelfIntersections.Settings()
                settings.method = getattr(settings.Method, method)
                settings.relaxIterations = 12
                mr.localFixSelfIntersections(native, settings)
            # Fixing crossings can cut out and leave small openings.
            if not clear_crossings or not fill_openings(True):
                break
    if new_crossings(native_crossings()):
        return _fail(diagnostics, "fix crossings")
    if diagnostics is not None:
        diagnostics["native_open_edges"] = (len(border), sum(
            len(mr.trackRightBoundaryLoop(native.topology, e)) for e in native.topology.findHoleRepresentiveEdges()))
    native.pack()
    points = mn.getNumpyVerts(native)
    distances, mapped = tree.query(points)
    mapped = ids[mapped]
    fresh = distances > 1e-7
    mapped[fresh] = len(vertices) + np.arange(fresh.sum())
    points = np.vstack((vertices, points[fresh])).astype(float)
    repaired = mapped[mn.getNumpyFaces(native.topology)]
    new_keys, old_keys = face_keys(repaired), face_keys(faces[roi])
    added = repaired[~np.isin(new_keys, old_keys)]
    deleted_ids = roi[~np.isin(old_keys, new_keys)]
    changed = np.vstack((added, faces[deleted_ids]))
    links = trimesh.geometry.faces_to_edges(changed)
    graph = coo_matrix((np.ones(len(links), dtype=bool), links.T), shape=(len(points), len(points)))
    _, labels = connected_components(graph, directed=False)
    if not clear_crossings:
        # The clearance mode keeps every verified change inside the local region,
        # including crossings MeshLib fixed next to the opening.
        selected_components = np.unique(labels[rim])
        added = added[np.isin(labels[added[:, 0]], selected_components)]
        deleted_ids = deleted_ids[np.isin(labels[faces[deleted_ids, 0]], selected_components)]
    if not len(added):
        return _fail(diagnostics, "no patch")
    if clear_crossings:
        # An opening that reaches the base may use its existing floor vertices,
        # but new vertices and faces must not lie on the printing floor.
        base = original.bounds[0, 2]
        new_z = points[len(vertices):, 2]
        if (new_z < base - 0.05).any():
            return _fail(diagnostics, "new points below floor")
        points[len(vertices):, 2] = np.maximum(new_z, base)
        # Floor faces are allowed only where the model already has a flat
        # bottom rim; the caller then verifies the Hollow opening again.
        has_floor_rim = (np.asarray(original.vertices)[original.faces, 2] <= floor).all(axis=1).any()
        if not has_floor_rim and (points[added, 2] <= floor).all(axis=1).any():
            return _fail(diagnostics, "patch face on floor")
    elif points[added, 2].min() <= floor:
        return _fail(diagnostics, "patch on floor")
    kept = np.ones(len(faces), dtype=bool)
    kept[deleted_ids] = False
    result = stitch_patch(points, faces[kept], faces[deleted_ids], added)
    if result is None or not result.is_winding_consistent:
        return _fail(diagnostics, "stitch winding")
    counts = np.bincount(result.edges_unique_inverse)
    if np.any(counts > 2):
        return _fail(diagnostics, "non-manifold edge")
    if clear_crossings and result.body_count > 1:
        # Refilling crossed scraps can leave tiny closed pockets. Drop those
        # inside the repaired region and keep every larger shell.
        labels = trimesh.graph.connected_component_labels(result.face_adjacency, node_count=len(result.faces))
        sizes = np.bincount(labels)
        areas = np.bincount(labels, weights=result.area_faces)
        centers = np.vstack([result.triangles_center[labels == label].mean(axis=0) for label in range(len(sizes))])
        inside = ((centers >= lower) & (centers <= upper)).all(axis=1)
        scrap = (areas < 1.0) & inside & (np.arange(len(sizes)) != np.argmax(sizes))
        if scrap.any():
            result.update_faces(~scrap[labels])
            result.remove_unreferenced_vertices()
            if diagnostics is not None:
                diagnostics["removed_pockets"] = int(scrap.sum())
        counts = np.bincount(result.edges_unique_inverse)
    boundary = result.edges_unique[counts == 1]
    if len(boundary) != len(other_edges):
        return _fail(diagnostics, f"open edges: {len(boundary)} instead of {len(other_edges)} (filled {filled})")
    if other_edges:
        remaining = np.asarray(sorted(other_edges))
        dist, original_ids = cKDTree(vertices[np.unique(remaining)]).query(result.vertices[boundary])
        mapped_edges = np.sort(np.unique(remaining)[original_ids], axis=1)
        if dist.max() > 4e-6 or set(map(tuple, mapped_edges)) != other_edges:
            return _fail(diagnostics, "other openings changed")
    # Recheck the final welded STL-precision patch and its neighboring wall.
    faces = np.asarray(result.faces)
    vertices = np.asarray(result.vertices)
    roi = np.arange(len(faces))
    for axis in range(3):
        coords = vertices[faces[roi], axis]
        roi = roi[(coords.min(axis=1) < upper[axis]) & (coords.max(axis=1) > lower[axis])]
    ids, indices = np.unique(faces[roi], return_inverse=True)
    check = mn.meshFromFacesVerts(indices.reshape(-1, 3).astype(np.int32), vertices[ids].astype(np.float32))
    if check.topology.numValidFaces() != len(roi):
        return _fail(diagnostics, "final topology")
    colliding = mn.getNumpyBitSet(mr.findSelfCollidingTrianglesBS(mr.MeshPart(check)))
    if colliding.any() and new_crossings(crossing_keys(vertices[ids], indices.reshape(-1, 3), colliding)):
        return _fail(diagnostics, "final crossings")
    return result


def _centroid_keys(points, faces_arr, mask):
    centers = np.asarray(points, dtype=np.float32)[faces_arr[mask]].mean(axis=1)
    return set(map(tuple, np.round(centers, 4).tolist()))


def _colliding_keys(mr, mn, native):
    """Rounded centers of the triangles of a native mesh that cross another triangle."""
    pts = mn.getNumpyVerts(native)
    tris = mn.getNumpyFaces(native.topology)
    valid = mn.getNumpyBitSet(native.topology.getValidFaces()).astype(bool)
    valid = np.resize(valid, len(tris)) if len(valid) < len(tris) else valid[:len(tris)]
    col = mn.getNumpyBitSet(mr.findSelfCollidingTrianglesBS(mr.MeshPart(native))).astype(bool)
    col = np.resize(col, len(tris)) if len(col) < len(tris) else col[:len(tris)]
    return _centroid_keys(pts, tris, col & valid)


def rebuild_band_opening(mesh, rings, *, flat=False, boundary=None, diagnostics=None, widths=(1.5, 2.0, 3.0)):
    """Replace a band of surface around a ragged opening by a new MeshLib patch.

    Used when the opening itself cannot be closed because its rim is folded. A band of the given
    width around the rim is removed and the new hole is filled and smoothed. Crossings that the
    patch creates with neighbouring surface are counted, not repaired. Only the band and at most 2 mm beyond it may change; crown
    vertices, the printing floor, other openings and the rest of the model are never touched.
    Returns the repaired mesh, or None (the reason is stored in diagnostics).
    """
    failures, best = [], None
    for width in widths:
        attempt = {}
        result = _rebuild_band(mesh, rings, flat, boundary, width, attempt)
        if result is None:
            failures.append(f"{width:g} mm: {attempt.get('remesh_failure')}")
            continue
        attempt["band_width"] = width
        # Keep the width that adds the fewest crossings; the narrowest wins a tie.
        if best is None or attempt["band_new_crossings"] < best[1]["band_new_crossings"]:
            best = result, attempt
        if attempt["band_new_crossings"] == 0:
            break
    if best is not None:
        if diagnostics is not None:
            diagnostics.update(best[1])
        return best[0]
    if diagnostics is not None:
        diagnostics["remesh_failure"] = "; ".join(failures)
    return None


TOOTH_CHANGE_MM = 1.5


def _rebuild_band(mesh, rings, flat, boundary, width, diagnostics):
    from meshlib import mrmeshpy as mr, mrmeshnumpy as mn
    from .model_color import crown_mask

    original = mesh
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces)
    if boundary is None:
        boundary = _boundary_edges(mesh)
    selected = {tuple(sorted((a, b))) for ring in rings for a, b in zip(ring, np.roll(ring, -1))}
    other_edges = set(map(tuple, boundary)) - selected
    rim = np.unique(np.concatenate(rings))
    reach = width + 4.0
    lower, upper = vertices[rim].min(axis=0) - reach, vertices[rim].max(axis=0) + reach
    roi = np.arange(len(faces))
    for axis in range(3):
        coords = vertices[faces[roi], axis]
        roi = roi[(coords.min(axis=1) < upper[axis]) & (coords.max(axis=1) > lower[axis])]
    rim_tree = cKDTree(vertices[rim])
    distance = rim_tree.query(vertices[faces[roi]].mean(axis=1))[0]
    roi, distance = roi[distance <= reach], distance[distance <= reach]
    removed = distance <= width
    if not removed.any():
        return _fail(diagnostics, "nothing to remove")
    floor = original.bounds[0, 2] + 1e-5
    # A tooth may change only within TOOTH_CHANGE_MM of the rim: faces that touch a crown vertex
    # farther away stay exactly as they are.
    roi_vertices = np.unique(faces[roi])
    crown = np.zeros(len(vertices), dtype=bool)
    crown[roi_vertices] = crown_mask(np.asarray(original.vertices)[roi_vertices], original.metadata)
    far_from_rim = np.zeros(len(vertices), dtype=bool)
    far_from_rim[roi_vertices] = rim_tree.query(vertices[roi_vertices])[0] > TOOTH_CHANGE_MM
    locked = crown & far_from_rim
    removed = removed & ~locked[faces[roi]].any(axis=1)
    if not removed.any():
        return _fail(diagnostics, "nothing to remove")
    gone = np.unique(faces[roi[removed]])
    if (vertices[gone, 2] <= floor).any():
        return _fail(diagnostics, "band reaches the floor")
    diagnostics["band_touches_tooth"] = bool(crown[gone].any())

    # Region of the model that MeshLib may rebuild: the band and 4 mm of surrounding faces.
    region_ids, region_inverse = np.unique(faces[roi], return_inverse=True)
    region_tris = region_inverse.reshape(-1, 3)
    region_border = _boundary_edges(trimesh.Trimesh(vertices[region_ids], region_tris, process=False))
    keep_open = {tuple(sorted(pair)) for pair in region_ids[region_border].tolist()} | other_edges
    ids, indices = np.unique(faces[roi[~removed]], return_inverse=True)
    native = mn.meshFromFacesVerts(indices.reshape(-1, 3).astype(np.int32), vertices[ids])
    if native.topology.numValidFaces() != int((~removed).sum()):
        return _fail(diagnostics, "native faces")
    tree = cKDTree(vertices[ids])

    filled = 0
    points_now = mn.getNumpyVerts(native)
    for edge in list(native.topology.findHoleRepresentiveEdges()):
        loop = mr.trackRightBoundaryLoop(native.topology, edge)
        ends = np.array([[int(native.topology.org(item)), int(native.topology.dest(item))] for item in loop])
        distances, positions = tree.query(points_now[ends.ravel()])
        original_ids = np.where(distances <= 1e-7, ids[positions], -1).reshape(-1, 2)
        known = (original_ids >= 0).all(axis=1)
        pairs = [tuple(sorted(pair)) for pair in original_ids[known].tolist()]
        if any(pair in keep_open for pair in pairs):
            if any(pair in selected for pair in pairs):
                return _fail(diagnostics, "band did not clear the rim")
            continue
        settings = mr.FillHoleNicelySettings()
        settings.triangulateParams.metric = mr.getUniversalMetric(native)
        settings.smoothCurvature = not flat
        settings.subdivideSettings.maxEdgeLen = 0.30
        mr.fillHoleNicely(native, edge, settings)
        filled += 1
    if not filled:
        return _fail(diagnostics, "no new opening")

    native.pack()
    points = mn.getNumpyVerts(native)
    distances, mapped = tree.query(points)
    mapped = ids[mapped]
    fresh = distances > 1e-7
    mapped[fresh] = len(vertices) + np.arange(fresh.sum())
    points = np.vstack((vertices, points[fresh])).astype(float)
    repaired = mapped[mn.getNumpyFaces(native.topology)]
    new_keys, old_keys = face_keys(repaired), face_keys(faces[roi])
    added = repaired[~np.isin(new_keys, old_keys)]
    deleted_ids = roi[~np.isin(old_keys, new_keys)]
    if not len(added):
        return _fail(diagnostics, "no patch")
    changed = np.unique(np.concatenate((added.ravel(), faces[deleted_ids].ravel())))
    reach_of_change = rim_tree.query(points[changed])[0]
    diagnostics["band_max_change_mm"] = round(float(reach_of_change.max()), 2)
    if reach_of_change.max() > width + 2.5:
        return _fail(diagnostics, "repair reached beyond the band")
    # Every locked tooth vertex must still exist at exactly its old position.
    if not np.isin(roi_vertices[locked[roi_vertices]], repaired.ravel()).all():
        return _fail(diagnostics, "repair reached a tooth")
    new_z = points[len(vertices):, 2]
    if (new_z < original.bounds[0, 2] - 0.05).any() or (points[added, 2] <= floor).all(axis=1).any():
        return _fail(diagnostics, "patch on floor")
    kept = np.ones(len(faces), dtype=bool)
    kept[deleted_ids] = False
    result = stitch_patch(points, faces[kept], faces[deleted_ids], added)
    if result is None or not result.is_winding_consistent:
        return _fail(diagnostics, "stitch winding")
    counts = np.bincount(result.edges_unique_inverse)
    if np.any(counts > 2):
        return _fail(diagnostics, "non-manifold edge")
    if result.body_count > 1:
        labels = trimesh.graph.connected_component_labels(result.face_adjacency, node_count=len(result.faces))
        sizes = np.bincount(labels)
        areas = np.bincount(labels, weights=result.area_faces)
        centers = np.vstack([result.triangles_center[labels == label].mean(axis=0) for label in range(len(sizes))])
        inside = ((centers >= lower) & (centers <= upper)).all(axis=1)
        scrap = (areas < 2.0) & inside & (np.arange(len(sizes)) != np.argmax(sizes))
        if scrap.any():
            result.update_faces(~scrap[labels])
            result.remove_unreferenced_vertices()
            diagnostics["removed_pockets"] = int(scrap.sum())
        counts = np.bincount(result.edges_unique_inverse)
    if np.count_nonzero(counts == 1) != len(other_edges):
        return _fail(diagnostics, f"open edges: {np.count_nonzero(counts == 1)} instead of {len(other_edges)}")
    # Final check of the welded patch against the original crossings in the same region.
    rv, rf = np.asarray(result.vertices, dtype=np.float32), np.asarray(result.faces)
    box = np.arange(len(rf))
    for axis in range(3):
        coords = rv[rf[box], axis]
        box = box[(coords.min(axis=1) < upper[axis]) & (coords.max(axis=1) > lower[axis])]
    box_ids, box_inverse = np.unique(rf[box], return_inverse=True)
    check = mn.meshFromFacesVerts(box_inverse.reshape(-1, 3).astype(np.int32), rv[box_ids])
    if check.topology.numValidFaces() != len(box):
        return _fail(diagnostics, "final topology")
    wide = np.arange(len(faces))
    for axis in range(3):
        coords = vertices[faces[wide], axis]
        wide = wide[(coords.min(axis=1) < upper[axis]) & (coords.max(axis=1) > lower[axis])]
    wide_ids, wide_inverse = np.unique(faces[wide], return_inverse=True)
    baseline = _colliding_keys(mr, mn, mn.meshFromFacesVerts(
        wide_inverse.reshape(-1, 3).astype(np.int32), vertices[wide_ids]))
    # The patch may touch neighbouring surface that already crosses itself. That is accepted and
    # reported, up to a sanity limit, so the model can be reviewed before it is printed.
    new_crossings = len(_colliding_keys(mr, mn, check) - baseline)
    diagnostics["band_new_crossings"] = new_crossings
    if new_crossings > 400:
        return _fail(diagnostics, f"{new_crossings} new crossings")
    diagnostics["band_faces_removed"] = int(removed.sum())
    return result
