"""Spatial display chunks for a deforming triangular surface."""

import numpy as np
import pyvista as pv


def spatial_face_chunks(points, faces, limit=40000):
    centers = points[faces].mean(axis=1)
    pending, chunks = [np.arange(len(faces))], []
    while pending:
        ids = pending.pop()
        if len(ids) <= limit:
            chunks.append(ids)
            continue
        axis = np.ptp(centers[ids], axis=0).argmax()
        ordered = ids[np.argsort(centers[ids, axis], kind="stable")]
        mid = len(ordered) // 2
        pending.extend((ordered[:mid], ordered[mid:]))
    return chunks


class SculptChunks:
    """Mirror a single authoritative surface in independently rendered actors."""

    def __init__(self, plotter, source, actor):
        self.plotter, self.source, self.actor = plotter, source, actor
        self.parts = []
        faces = np.asarray(source.faces).reshape(-1, 4)[:, 1:]
        vertices, memberships = [], []
        try:
            for index, ids in enumerate(spatial_face_chunks(source.points, faces)):
                used, inverse = np.unique(faces[ids], return_inverse=True)
                part = pv.PolyData(source.points[used].copy(), pv.CellArray.from_regular_cells(inverse.reshape(-1, 3)))
                for name in source.point_data.keys():
                    part.point_data[name] = np.asarray(source.point_data[name])[used].copy()
                if "Normals" in part.point_data:
                    part.point_data.active_normals_name = "Normals"
                child = plotter.add_mesh(part, smooth_shading=False, reset_camera=False, render=False,
                                        pickable=True, color=actor.prop.color, show_scalar_bar=False)
                child.GetProperty().DeepCopy(actor.GetProperty())
                child.SetUserMatrix(actor.GetUserMatrix())
                if actor.mapper.GetScalarVisibility() and "Dental materials RGB" in part.point_data:
                    child.mapper.SetScalarModeToUsePointFieldData()
                    child.mapper.SelectColorArray("Dental materials RGB")
                    child.mapper.SetColorModeToDirectScalars()
                    child.mapper.SetScalarVisibility(True)
                else:
                    child.mapper.SetScalarVisibility(False)
                self.parts.append((used, part, child))
                vertices.append(used)
                memberships.append(np.full(len(used), index, dtype=np.int32))
            order = np.argsort(np.concatenate(vertices), kind="stable")
            self.vertex_ids = np.concatenate(vertices)[order]
            self.part_ids = np.concatenate(memberships)[order]
            actor.SetVisibility(False)
        except Exception:
            self.close()
            raise

    def update(self, vertex_ids):
        ids = np.unique(vertex_ids)
        starts = np.searchsorted(self.vertex_ids, ids, side="left")
        ends = np.searchsorted(self.vertex_ids, ids, side="right")
        if not len(ids):
            return
        counts = ends - starts
        offsets = np.arange(counts.sum()) + np.repeat(starts - (np.cumsum(counts) - counts), counts)
        for index in np.unique(self.part_ids[offsets]):
            used, part, _ = self.parts[int(index)]
            part.points[:] = self.source.points[used]
            if "Normals" in part.point_data:
                part.point_data["Normals"][:] = self.source.point_data["Normals"][used]
                part.point_data["Normals"].VTKObject.Modified()
            part.GetPoints().Modified()
            part.Modified()

    def rebind(self, source):
        """Keep the actors between strokes when connectivity is unchanged."""
        self.source = source
        for used, part, _ in self.parts:
            part.points[:] = source.points[used]
            if "Normals" in part.point_data and "Normals" in source.point_data:
                part.point_data["Normals"][:] = source.point_data["Normals"][used]
                part.point_data["Normals"].VTKObject.Modified()
            part.GetPoints().Modified()
            part.Modified()
        self.update_style()

    def update_style(self):
        enabled = bool(self.actor.mapper.GetScalarVisibility()) and "Dental materials RGB" in self.source.point_data
        for used, part, child in self.parts:
            child.GetProperty().DeepCopy(self.actor.GetProperty())
            if enabled:
                part.point_data["Dental materials RGB"] = np.asarray(self.source.point_data["Dental materials RGB"])[used].copy()
                child.mapper.SetScalarModeToUsePointFieldData()
                child.mapper.SelectColorArray("Dental materials RGB")
                child.mapper.SetColorModeToDirectScalars()
            child.mapper.SetScalarVisibility(enabled)

    def close(self):
        for _, _, actor in self.parts:
            self.plotter.remove_actor(actor, render=False)
        self.parts.clear()
        self.actor.SetVisibility(True)
