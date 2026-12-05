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


def remesh_opening(mesh, rings, flat=False, *, boundary=None, diagnostics=None):
    from meshlib import mrmeshpy as mr, mrmeshnumpy as mn
    from .printable_edit import CutClosureError, reopen_junction_corners

    original = mesh
    selected = {tuple(sorted((a, b))) for ring in rings for a, b in zip(ring, np.roll(ring, -1))}
    if boundary is None:
        boundary = _boundary_edges(mesh)
    other_edges = set(map(tuple, boundary)) - selected
    rim, counts = np.unique(np.concatenate(rings), return_counts=True)
    if (counts > 1).any():
        try:
            mesh, rings = reopen_junction_corners(mesh, rings, rim[counts > 1])
        except CutClosureError:
            return None
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces)
    rim = np.unique(np.concatenate(rings))
    lower, upper = vertices[rim].min(axis=0) - 2, vertices[rim].max(axis=0) + 2
    roi = np.arange(len(faces))
    for axis in range(3):
        coords = vertices[faces[roi], axis]
        roi = roi[(coords.min(axis=1) < upper[axis]) & (coords.max(axis=1) > lower[axis])]
    ids, indices = np.unique(faces[roi], return_inverse=True)
    native = mn.meshFromFacesVerts(indices.reshape(-1, 3).astype(np.int32), vertices[ids])
    part = mr.MeshPart(native)
    if native.topology.numValidFaces() != len(roi):
        return None
    collisions = mr.findSelfCollidingTrianglesBS(part)
    if collisions.any():
        if diagnostics is not None:
            diagnostics["crossing_faces"] = collisions.count()
        return None
    targets = {tuple(sorted((a, b))) for ring in rings for a, b in zip(ring, np.roll(ring, -1))}
    tree = cKDTree(vertices[ids])
    filled = 0
    for edge in list(native.topology.findHoleRepresentiveEdges()):
        ends = [int(native.topology.org(edge)), int(native.topology.dest(edge))]
        distances, positions = tree.query(mn.getNumpyVerts(native)[ends])
        if max(distances) > 1e-7 or tuple(sorted(ids[positions])) not in targets:
            continue
        settings = mr.FillHoleNicelySettings()
        settings.triangulateParams.metric = mr.getUniversalMetric(native)
        settings.smoothCurvature = not flat
        settings.subdivideSettings.maxEdgeLen = 0.30
        mr.fillHoleNicely(native, edge, settings)
        filled += 1
    if filled != len(rings):
        return None
    for method in ("CutAndFill", "Relax", "CutAndFill", "SelfBoolean"):
        if not mr.findSelfCollidingTrianglesBS(part).any():
            break
        settings = mr.SelfIntersections.Settings()
        settings.method = getattr(settings.Method, method)
        settings.relaxIterations = 12
        mr.localFixSelfIntersections(native, settings)
    if mr.findSelfCollidingTrianglesBS(part).any():
        return None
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
    selected_components = np.unique(labels[rim])
    added = added[np.isin(labels[added[:, 0]], selected_components)]
    deleted_ids = deleted_ids[np.isin(labels[faces[deleted_ids, 0]], selected_components)]
    if not len(added) or points[added, 2].min() <= original.bounds[0, 2] + 1e-5:
        return None
    kept = np.ones(len(faces), dtype=bool)
    kept[deleted_ids] = False
    result = stitch_patch(points, faces[kept], faces[deleted_ids], added)
    if result is None or not result.is_winding_consistent:
        return None
    counts = np.bincount(result.edges_unique_inverse)
    if np.any(counts > 2):
        return None
    boundary = result.edges_unique[counts == 1]
    if len(boundary) != len(other_edges):
        return None
    if other_edges:
        remaining = np.asarray(sorted(other_edges))
        dist, original_ids = cKDTree(vertices[np.unique(remaining)]).query(result.vertices[boundary])
        mapped_edges = np.sort(np.unique(remaining)[original_ids], axis=1)
        if dist.max() > 4e-6 or set(map(tuple, mapped_edges)) != other_edges:
            return None
    # Recheck the final welded STL-precision patch and its neighboring wall.
    faces = np.asarray(result.faces)
    vertices = np.asarray(result.vertices)
    roi = np.arange(len(faces))
    for axis in range(3):
        coords = vertices[faces[roi], axis]
        roi = roi[(coords.min(axis=1) < upper[axis]) & (coords.max(axis=1) > lower[axis])]
    ids, indices = np.unique(faces[roi], return_inverse=True)
    check = mn.meshFromFacesVerts(indices.reshape(-1, 3).astype(np.int32), vertices[ids].astype(np.float32))
    if check.topology.numValidFaces() != len(roi) or mr.findSelfCollidingTrianglesBS(mr.MeshPart(check)).any():
        return None
    return result
