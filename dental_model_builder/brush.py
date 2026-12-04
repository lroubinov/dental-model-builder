"""A brush selects the surface connected to a pick, inside its cursor."""

import numpy as np
import trimesh


def visible_face_ids(vertices, faces, active, candidates, camera_position, direction, *, parallel):
    """Keep triangles whose centers are the first surface along their view rays."""
    import pyvista as pv
    from vtkmodules.vtkCommonCore import reference
    from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator

    face_ids = np.flatnonzero(active)
    geometry = pv.PolyData(vertices, pv.CellArray.from_regular_cells(faces[face_ids]))
    locator = vtkStaticCellLocator()
    locator.SetDataSet(geometry)
    locator.BuildLocator()
    centers = vertices[faces[candidates]].mean(axis=1)
    origins = (centers - direction * (np.max(np.linalg.norm(vertices - camera_position, axis=1)) + 1.)
               if parallel else np.broadcast_to(camera_position, centers.shape))
    t, sub, cell = reference(0.), reference(0), reference(0)
    hit, param = [0.] * 3, [0.] * 3
    selected = []
    for face, start, center in zip(candidates, origins, centers, strict=True):
        ray = center - start
        end = center + ray * (1e-4 / max(np.linalg.norm(ray), 1e-9))
        if locator.IntersectWithLine(start, end, 1e-7, t, hit, param, sub, cell):
            if face_ids[int(cell)] == face:
                selected.append(face)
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


def brush_patch(center, direction, radius, centers, triangles, candidates, neighbors, depth):
    if not len(candidates):
        return candidates
    # Any point on a triangle bounds the distance to the closest surface.
    # A triangle whose bounding box is farther away cannot contain the seed.
    relative = centers - center
    bound = np.min(np.einsum("ij,ij->i", relative, relative))
    box_delta = np.maximum(0, np.maximum(triangles.min(axis=1) - center, center - triangles.max(axis=1)))
    possible = np.flatnonzero(np.einsum("ij,ij->i", box_delta, box_delta) <= bound + 1e-12)
    nearest = trimesh.triangles.closest_point(triangles[possible], np.broadcast_to(center, (len(possible), 3)))
    distances = np.linalg.norm(nearest - center, axis=1)
    index = distances.argmin()
    seed = int(candidates[possible[index]])
    if distances[index] > min(radius, depth):
        return np.empty(0, dtype=np.int64)
    along = relative @ direction
    radial_squared = np.einsum("ij,ij->i", relative, relative) - along**2
    selected = set(candidates[(radial_squared <= radius**2) & (np.abs(along) <= depth)])
    selected.discard(seed)
    connected = [seed]
    for face in connected:
        for neighbor in neighbors[face]:
            if neighbor in selected:
                selected.remove(neighbor)
                connected.append(neighbor)
    return np.asarray(connected, dtype=np.int64)
