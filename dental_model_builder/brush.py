"""A brush selects the surface connected to a pick, inside its cursor."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order
import trimesh


def lasso_surface_locator(vertices, faces, active):
    import pyvista as pv
    from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator

    face_ids = np.flatnonzero(active)
    geometry = pv.PolyData(vertices, pv.CellArray.from_regular_cells(faces[face_ids]))
    locator = vtkStaticCellLocator()
    locator.SetDataSet(geometry)
    locator.BuildLocator()
    return locator, face_ids


def visible_face_ids(vertices, faces, active, candidates, camera_position, direction, *, parallel,
                     local_depth=0.0, neighbors=None, surface_locator=None):
    """Select first-hit triangles and, optionally, their connected shallow sides."""
    from vtkmodules.vtkCommonCore import reference

    locator, face_ids = surface_locator if surface_locator is not None else lasso_surface_locator(vertices, faces, active)
    centers = vertices[faces[candidates]].mean(axis=1)
    origins = (centers - direction * (np.max(np.linalg.norm(vertices - camera_position, axis=1)) + 1.)
               if parallel else np.broadcast_to(camera_position, centers.shape))
    t, sub, cell = reference(0.), reference(0), reference(0)
    hit, param = [0.] * 3, [0.] * 3
    selected = []
    reachable = set()
    for face, start, center in zip(candidates, origins, centers, strict=True):
        ray = center - start
        end = center + ray * (1e-4 / max(np.linalg.norm(ray), 1e-9))
        if locator.IntersectWithLine(start, end, 1e-7, t, hit, param, sub, cell):
            if face_ids[int(cell)] == face:
                selected.append(face)
            elif local_depth > 0 and np.linalg.norm(center - hit) <= local_depth:
                reachable.add(face)
    if neighbors is not None and reachable:
        for face in selected:
            for adjacent in neighbors[face]:
                if adjacent in reachable:
                    reachable.remove(adjacent)
                    selected.append(adjacent)
        selected.sort()
    return np.asarray(selected, dtype=np.int64)


def triangle_neighbors(mesh):
    adj = mesh.face_adjacency
    links = np.vstack((adj, adj[:, ::-1]))
    result = np.full((len(mesh.faces), 3), -1, dtype=np.int64)
    if len(links):
        links = links[links[:, 0].argsort(kind="stable")]
        counts = np.bincount(links[:, 0], minlength=len(mesh.faces))
        slots = np.arange(len(links)) - np.repeat(counts.cumsum() - counts, counts)
        result[links[:, 0], slots] = links[:, 1]
    return result


def brush_patch(center, direction, radius, centers, triangles, candidates, neighbors, depth, *, sculpt=False):
    if not len(candidates):
        return candidates
    # Any point on a triangle bounds the distance to the closest surface.
    # A triangle whose bounding box is farther away cannot contain the seed.
    relative = centers - center
    bound = np.min(np.einsum("ij,ij->i", relative, relative))
    a, b, c = triangles.transpose(1, 0, 2)
    lower = np.minimum(np.minimum(a, b), c)
    upper = np.maximum(np.maximum(a, b), c)
    box_delta = np.maximum(0, np.maximum(lower - center, center - upper))
    possible = np.flatnonzero(np.einsum("ij,ij->i", box_delta, box_delta) <= bound + 1e-12)
    nearest = trimesh.triangles.closest_point(triangles[possible], np.broadcast_to(center, (len(possible), 3)))
    distances = np.linalg.norm(nearest - center, axis=1)
    index = distances.argmin()
    seed = int(candidates[possible[index]])
    if distances[index] > min(radius, depth):
        return np.empty(0, dtype=np.int64)
    along = np.einsum("ij,j->i", relative, direction)
    radial_squared = np.einsum("ij,ij->i", relative, relative) - along**2
    inside = (radial_squared <= radius**2) & (np.abs(along) <= depth)
    if sculpt:
        # Reach the attached floor of a pit (or the foot of a spike), even
        # when it falls outside the shallow screen-facing selection slab.
        # Keep this extension local and exclude faces looking away from the camera.
        normals = np.cross(b - a, c - a)
        extension = (np.einsum("ij,ij->i", relative, relative) <= radius**2)
        facing = normals @ direction
        sign = np.sign(facing[possible[index]])
        inside |= extension & (sign * facing > 0)
    inside[possible[index]] = True
    selected = np.sort(candidates[inside])
    adjacent = neighbors[selected]
    local = np.searchsorted(selected, adjacent)
    valid = selected[np.minimum(local, len(selected) - 1)] == adjacent
    rows, slots = np.nonzero(valid)
    graph = csr_matrix(
        (np.ones(len(rows), dtype=np.uint8), (rows, local[rows, slots])),
        shape=(len(selected), len(selected)),
    )
    ids = breadth_first_order(graph, np.searchsorted(selected, seed), directed=True, return_predecessors=False)
    return selected[ids]
