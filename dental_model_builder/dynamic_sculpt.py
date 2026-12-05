"""Local, fixed-rim topology edits for Draw and Simplify."""
import numpy as np
import trimesh
from meshlib import mrmeshpy as mr, mrmeshnumpy as mn

from .pipeline import ModelBuildError, _boundary_edges
from .brush import brush_patch, triangle_neighbors
from .printable_edit import (LiveSmoothBrush, SmoothCollisionError, finish_shrink_smooth,
                             subdivide_smoothing_patch)


def relax_region(native, region, strength):
    params = mr.MeshRelaxParams()
    params.region = mr.getInnerVerts(native.topology, region)
    params.iterations = 3
    params.force = strength
    params.updateCaches = True
    if params.region.any():
        mr.relax(native, params)


def _intersections(mesh, *, pairs=False):
    native = mn.meshFromFacesVerts(np.asarray(mesh.faces, dtype=np.int32),
                                   np.asarray(mesh.vertices, dtype=np.float32))
    native_faces = mn.getNumpyFaces(native.topology)
    if not np.array_equal(native_faces, mesh.faces):
        # MeshLib can duplicate vertex IDs on a non-manifold scan while
        # keeping each triangle and its face ID. Verify those rows by position.
        if native_faces.shape != mesh.faces.shape or native.topology.numValidFaces() != len(mesh.faces):
            return None
        different = (native_faces != mesh.faces).any(axis=1)
        if not np.array_equal(mn.getNumpyVerts(native)[native_faces[different]],
                              np.float32(mesh.vertices[mesh.faces[different]])):
            return None
    part = mr.MeshPart(native)
    if pairs:
        return {tuple(sorted((int(pair.aFace), int(pair.bFace))))
                for pair in mr.findSelfCollidingTriangles(part)}
    return np.flatnonzero(mn.getNumpyBitSet(mr.findSelfCollidingTrianglesBS(part)))


def _collapse_patch(tile, mask, target, tolerance):
    ids, faces = np.unique(tile.faces[mask], return_inverse=True)
    faces = faces.reshape(-1, 3)
    vertices = np.asarray(tile.vertices[ids], dtype=np.float32)
    native = mn.meshFromFacesVerts(np.int32(faces), vertices)
    if not np.array_equal(mn.getNumpyFaces(native.topology), faces):
        return None
    settings = mr.DecimateSettings()
    settings.packMesh = False
    settings.optimizeVertexPos = False
    settings.touchBdVerts = False
    settings.preventNormalFlips = True
    settings.maxDeletedFaces = len(faces) - target
    settings.maxError = tolerance
    if not mr.decimateMesh(native, settings).facesDeleted:
        return None
    remaining = mn.getNumpyFaces(native.topology)[np.flatnonzero(mn.getNumpyBitSet(native.topology.getValidFaces()))]
    kept = np.unique(remaining)
    if not np.array_equal(vertices[kept], mn.getNumpyVerts(native)[kept]):
        return None
    return trimesh.Trimesh(tile.vertices, np.vstack((tile.faces[~mask], ids[remaining])), process=False)


class DynamicStroke:
    def __init__(self, mesh, scan, *, ignore_smooth_crossings=False):
        self.base = mesh
        self.anchor = None
        self.tile = None
        self.tile_dirty = False
        self.face_bounds = None
        self.revision = 0
        self.smooth_anchor = None
        self.smooth_passes = 0
        self.scan = scan
        self.limited_at = None
        self.relaxed_fold = False
        self.ignore_smooth_crossings = ignore_smooth_crossings
        self.floor = None if scan else mesh.bounds[0, 2] + 1e-5

    def _initialize_blocks(self):
        self.mesh_rim = np.unique(_boundary_edges(self.base))
        self.vertex_incidence = np.bincount(self.base.faces.ravel(), minlength=len(self.base.vertices))
        self.vertex_count = len(self.base.vertices)
        self.points = np.empty((self.vertex_count + 1024, 3))
        self.points[:self.vertex_count] = self.base.vertices
        # Sort once by a spatial grid key. Repeated median splits scan and
        # sort the same triangles at every level before the first dab.
        faces = np.asarray(self.base.faces)
        a, b, c = self.points[faces].transpose(1, 0, 2)
        centers = (a + b + c) / 3
        lower = centers.min(axis=0)
        width = max(float((centers.max(axis=0) - lower).max()) / 16, 1e-6)
        cells = ((centers - lower) / width).astype(np.int32)
        key = cells[:, 0] + 17 * (cells[:, 1] + 17 * cells[:, 2])
        order = np.argsort(key, kind="stable")
        # Keep nearby cells together, splitting dense cells between blocks.
        parts = np.array_split(order, max(1, (len(faces) + 11999) // 12000))
        self.blocks = [faces[part] for part in parts]
        self.bounds = np.empty((len(parts), 2, 3))
        self.centers = np.empty((len(parts), 3))
        self.face_bounds = {}
        self.remeshed = False
        self.region = {}
        self.display_dirty = set(range(len(parts)))
        for i in range(len(parts)):
            self._index_block(i)
            self.centers[i] = self.bounds[i].mean(axis=0)

    def _index_block(self, i):
        faces = self.blocks[i]
        if len(faces):
            a, b, c = self.points[faces].transpose(1, 0, 2)
            lo, hi = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
            self.bounds[i, 0] = [axis.min() for axis in lo.T]
            self.bounds[i, 1] = [axis.max() for axis in hi.T]
        else:
            lo = hi = np.empty((0, 3))
            self.bounds[i] = [np.full(3, np.inf), np.full(3, -np.inf)]
        self.face_bounds[i] = lo, hi

    def _store_tile(self):
        if not self.tile_dirty:
            return
        pts = self.tile.vertices
        self.points[self.used] = pts[:len(self.used)]
        if self.tile_remeshed:
            extra = len(pts) - len(self.used)
            end = self.vertex_count + extra
            if end > len(self.points):
                grown = np.empty((max(end, len(self.points) * 2), 3))
                grown[:self.vertex_count] = self.points[:self.vertex_count]
                self.points = grown
            self.points[self.vertex_count:end] = pts[len(self.used):]
            remap = np.r_[self.used, np.arange(self.vertex_count, end)]
            self.vertex_count = end
            faces = remap[self.tile.faces]
            block_ids = list(self.region)
            centers = self.points[faces].mean(axis=1)
            owner = np.argmin([np.sum((centers-self.centers[i])**2, axis=1) for i in block_ids], axis=0)
            for j, i in enumerate(block_ids):
                self.blocks[i] = np.vstack((self.blocks[i][~self.region[i]], faces[owner == j]))
            self.remeshed = True
        for i in self.region:
            self._index_block(i)
        self.tile_dirty = False

    @property
    def mesh(self):
        if self.face_bounds is None:
            return self.base
        self._store_tile()
        self.display_dirty.update(self.region)
        self.region = {}
        self.anchor = None
        faces = np.vstack(self.blocks) if self.remeshed else self.base.faces
        result = trimesh.Trimesh(self.points[:self.vertex_count].copy(), faces,
                                 metadata=self.base.metadata.copy(), process=False)
        if self.relaxed_fold and not self.ignore_smooth_crossings:
            valid = (faces != np.roll(faces, 1, axis=1)).all(axis=1)
            baseline = trimesh.Trimesh(self.base.vertices, faces[valid], process=False)
            candidate = trimesh.Trimesh(result.vertices, faces[valid], process=False)
            if np.any((baseline.area_faces > 1e-12) & (candidate.area_faces <= 1e-12)):
                raise ModelBuildError("Smooth was reverted because the final surface collapsed a triangle.")
            old_pairs = _intersections(baseline, pairs=True)
            new_pairs = _intersections(candidate, pairs=True)
            original_faces = baseline.area_faces > 1e-12
            collapsed = np.any(original_faces & (candidate.area_faces <= 1e-12))
            if old_pairs is None or new_pairs is None or not new_pairs <= old_pairs or collapsed:
                if old_pairs is None:
                    raise ModelBuildError("Smooth was reverted because the original surface could not be checked.")
                displacement = result.vertices - self.base.vertices
                for fraction in (.75, .5, .25):
                    vertices = self.base.vertices + fraction * displacement
                    trial = trimesh.Trimesh(vertices, faces[valid], process=False)
                    pairs = _intersections(trial, pairs=True)
                    if pairs is not None and pairs <= old_pairs and np.all(np.isfinite(trial.area_faces)):
                        if np.any(original_faces & (trial.area_faces <= 1e-12)):
                            continue
                        result.vertices = vertices
                        result.metadata["smoothing_stroke_fraction"] = fraction
                        break
                else:
                    raise ModelBuildError("Smooth was reverted because the final surface would introduce a crossing.")
        if self.remeshed:
            result.remove_unreferenced_vertices()
        return result

    def _open_tile(self, point, radius, detail):
        if self.face_bounds is None:
            self._initialize_blocks()
        reach = 1.6 * radius + detail
        lower, upper = point - reach, point + reach
        self._store_tile()
        candidates = np.flatnonzero(((self.bounds[:, 0] <= upper) & (self.bounds[:, 1] >= lower)).all(axis=1))
        region = {}
        for i in candidates:
            lo, hi = self.face_bounds[i]
            mask = ((lo <= upper) & (hi >= lower)).all(axis=1)
            if mask.any():
                region[i] = mask
        if not region:
            # A committed topology change invalidates the former region masks.
            self.display_dirty.update(self.region)
            self.region = {}
            self.anchor = None
            self.tile = None
            self.revision += 1
            return False
        self.display_dirty.update(self.region)
        self.display_dirty.update(region)
        self.region = region
        faces = np.vstack([self.blocks[i][mask] for i, mask in region.items()])
        self.used, local = np.unique(faces, return_inverse=True)
        self.tile = trimesh.Trimesh(self.points[self.used], local.reshape(-1, 3), process=False)
        self.tile_remeshed = False
        self.neighbors = None
        self.worker_brush = None
        # Original scan openings can be softened. The artificial tile seam
        # must stay fixed, including where it cuts through an open boundary.
        self.editable_scan_rim = np.empty(0, dtype=int)
        if len(self.mesh_rim) and not self.remeshed:
            self.editable_scan_rim = np.flatnonzero(
                np.isin(self.used, self.mesh_rim)
                & (np.bincount(local.ravel(), minlength=len(self.used)) == self.vertex_incidence[self.used]))
        self.relax_mesh = None
        self.cached_hits = None
        self.anchor, self.tile_radius, self.brush_radius = np.array(point), reach, radius
        self.revision += 1
        return True

    def apply_path(self, batch):
        changed = False
        last_radius = batch[-1][2]
        message = ""
        for args in batch:
            try:
                moved, actual = self.apply_pointer(*args)
            except ModelBuildError as error:
                message = str(error)
                continue
            if moved:
                changed = True
                last_radius = actual
        return changed, last_radius, message

    def apply_pointer(self, point, view, radius, strength, detail, draw, options):
        scales = (1., 0.7, 0.5, 0.4, 0.33)
        start = 0
        if self.limited_at is not None:
            previous, previous_radius, index = self.limited_at
            if radius == previous_radius and np.linalg.norm(point - previous) < 0.25 * radius:
                start = index
        for index in range(start, len(scales)):
            actual = radius * scales[index]
            try:
                changed = self.dab(point, view, actual, strength, detail, draw, **options)
            except SmoothCollisionError:
                if index == len(scales) - 1:
                    raise
                continue
            if changed:
                self.limited_at = (point.copy(), radius, index) if index else None
            return changed, actual

    def dab(self, point, view, radius, strength, detail, draw, *, refine=None, subtract=False, hardness=0., auto_smooth=0., simplify=None, temporary_smooth=False):
        if (self.anchor is None or radius != self.brush_radius
                or np.linalg.norm(point - self.anchor) + radius > self.tile_radius):
            if not self._open_tile(point, radius, detail):
                return False
        tile = self.tile
        tri = tile.triangles
        if self.neighbors is None:
            self.neighbors = triangle_neighbors(tile)
        selected = brush_patch(point, view, radius, tile.triangles_center, tri,
                               np.arange(len(tri)), self.neighbors, radius, sculpt=True)
        if self.floor is not None:
            selected = selected[(tri[selected, :, 2] > self.floor).all(axis=1)]
        locked = ()
        repairing = False
        if self.scan or temporary_smooth:
            # Pre-existing intersections in a raw scan should not block edits
            # to the rest of the footprint or move either intersecting face.
            hits = self.cached_hits
            if hits is None:
                hits = _intersections(tile)
                self.cached_hits = hits
            if hits is not None and len(hits):
                locked = np.unique(tile.faces[hits])
                touches_collision = np.isin(tile.faces[selected], locked).any(axis=1)
                repairing = temporary_smooth and refine == "none" and not draw and not simplify and touches_collision.any()
                if repairing:
                    locked = ()
                else:
                    selected = selected[~touches_collision]
        finishing_peak = self.smooth_anchor is not None and np.linalg.norm(point - self.smooth_anchor) <= .65 * radius
        touches_scan_rim = temporary_smooth and np.isin(tile.faces[selected], self.editable_scan_rim).any()
        defer = (repairing or self.relaxed_fold) and temporary_smooth and not (self.remeshed or self.tile_remeshed)
        if len(selected) and (defer or (temporary_smooth and not hardness and not finishing_peak
                                        and not touches_scan_rim and not repairing)):
            changed = self._relax_selected(tile, selected, strength, defer=defer)
            if changed is not None:
                return changed
        if self.relaxed_fold and not temporary_smooth:
            return False  # Preserve face IDs until the stroke has been validated.
        self.relax_mesh = None
        return self._edit(tile, selected, point, radius, strength, detail, draw, locked,
                          refine or ("both" if draw else "collapse"), subtract, hardness, auto_smooth,
                          not draw if simplify is None else simplify, repairing)

    def _relax_selected(self, tile, selected, strength, *, defer=False):
        """Use native relaxation on regular surfaces; retain spike and fold handling."""
        before = tile.triangles_cross[selected]
        axis = before.sum(axis=0)
        if not defer and np.any(before @ axis < .5 * np.linalg.norm(axis) * np.linalg.norm(before, axis=1)):
            return None
        if self.relax_mesh is None:
            native = mn.meshFromFacesVerts(np.int32(tile.faces), np.float32(tile.vertices))
            if not np.array_equal(mn.getNumpyFaces(native.topology), tile.faces):
                return None
            self.relax_mesh = native
        mask = np.zeros(len(tile.faces), dtype=bool)
        mask[selected] = True
        relax_region(self.relax_mesh, mn.faceBitSetFromBools(mask), strength)
        relaxed = mn.getNumpyVerts(self.relax_mesh)
        moved = (relaxed != np.float32(tile.vertices)).any(axis=1)
        if not moved.any():
            return False
        xyz = np.array(tile.vertices)
        xyz[moved] = relaxed[moved]
        candidate = trimesh.Trimesh(xyz, tile.faces, process=False)
        if defer:
            if self.floor is not None and np.any(xyz[moved, 2] <= self.floor):
                return None
            self.relaxed_fold = True
            self.tile = candidate
            self.tile_dirty = True
            return True
        affected = moved[tile.faces].any(axis=1)
        if (self.floor is not None and np.any(xyz[moved, 2] <= self.floor)
                or np.any(np.einsum("ij,ij->i", tile.triangles_cross[affected],
                                    candidate.triangles_cross[affected]) <= 0)):
            return None
        hits = _intersections(candidate)
        if hits is None or affected[hits].any():
            return None
        self.cached_hits = hits
        self.tile = candidate
        self.tile_dirty = True
        return True

    def _edit(self, tile, selected, point, radius, strength, detail, draw, locked, refine, subtract, hardness, auto_smooth, simplify, repairing):
        if not len(selected):
            return False
        mask = np.zeros(len(tile.faces), bool)
        mask[selected] = True
        marked_area = tile.area_faces[selected].sum()
        target = max(4, int(marked_area / (0.433 * detail**2)))
        edited = tile
        if (refine in {"collapse", "both"} or (simplify and refine != "none")) and len(selected) > target * 1.25:
            target = max(target, int(len(selected) * (1 - 0.5 * strength)))
            reduced = _collapse_patch(tile, mask, target, detail * 0.5)
            if reduced is not None:
                edited = reduced
                selected = np.arange((~mask).sum(), len(edited.faces))
        if refine in {"subdivide", "both"}:
            faces = edited.triangles[selected]
            lengths = np.linalg.norm(faces - np.roll(faces, 1, axis=1), axis=2).max(axis=1)
            coarse = selected[lengths > 1.8 * detail]
            if len(coarse):
                # Bound refinement per dab, even when the initial scan is coarse.
                coarse = coarse[np.argsort(lengths[lengths > 1.8 * detail])[-256:]]
                split = np.zeros(len(edited.faces), bool)
                split[coarse] = True
                retained = np.isin(np.flatnonzero(~split), selected)
                edited, added = subdivide_smoothing_patch(edited, split)
                selected = np.r_[np.flatnonzero(retained), np.flatnonzero(added)]
        if edited is tile and self.worker_brush is not None:
            brush = self.worker_brush
            brush.reset_worker_positions(edited)
            brush.open_rim[:] = self.tile_boundary
        else:
            brush = LiveSmoothBrush(edited, scan_surface=True, renderable=False)
            boundary = brush.open_rim.copy()
        brush.floor = self.floor
        if not draw and not simplify and refine == "none" and not self.tile_remeshed:
            brush.open_rim[self.editable_scan_rim] = False
        if len(locked):
            brush.open_rim[locked] = True
        brush._smooth_anchor = self.smooth_anchor
        brush._smooth_passes = self.smooth_passes
        polish_strength = strength * auto_smooth if simplify else strength
        existing_pairs = _intersections(tile, pairs=True) if repairing else None
        if repairing and existing_pairs is None:
            return False
        moved = polish_strength > 0 and brush.dab(
            selected, polish_strength, radius, center=point, add=draw, subtract=subtract,
            hardness=hardness, auto_smooth=auto_smooth, polish=not draw and not simplify and refine == "none",
            check_smooth_collision=existing_pairs is None)
        self.smooth_anchor = brush._smooth_anchor
        self.smooth_passes = brush._smooth_passes
        if not moved and edited is tile:
            return False
        # A future stamp can reuse the scratch array; the committed tile
        # must own its coordinates even if that next stamp is rejected.
        pts = brush.points.copy()
        changed_faces = np.zeros(len(edited.faces), bool)
        if edited is not tile:
            changed_faces[selected] = True
        # Check just triangles whose geometry actually changed. Including
        # every neighbor of the footprint would reject pre-existing contacts.
        disp = pts - edited.vertices
        for fraction in (1.0, 0.5, 0.25):
            positions = pts if fraction == 1 else edited.vertices + fraction * disp
            marked = changed_faces | (np.any(positions != edited.vertices, axis=1)[edited.faces]).any(axis=1)
            if not marked.any():
                return False
            local = trimesh.Trimesh(positions, edited.faces, process=False)
            try:
                if existing_pairs is not None:
                    pairs = _intersections(local, pairs=True)
                    if pairs is None or not pairs <= existing_pairs:
                        raise SmoothCollisionError("The sculpt stroke would create a new crossing.")
                    hits = np.asarray(sorted({face for pair in pairs for face in pair}), dtype=int)
                    break
                hits = _intersections(local)
                if hits is None:
                    finish_shrink_smooth(local, marked, reduce=False)
                elif marked[hits].any():
                    # Keep the safe part of a Draw stroke when only a few
                    # moving corners collide. Recheck the resulting surface.
                    blocked = np.unique(edited.faces[hits[marked[hits]]])
                    if not draw or not np.any(disp[blocked]):
                        raise SmoothCollisionError("The sculpt stroke would cross a nearby surface.")
                    limited = positions.copy()
                    limited[blocked] = edited.vertices[blocked]
                    moving = np.any(limited != edited.vertices, axis=1)
                    if not moving.any() and edited is tile:
                        raise SmoothCollisionError("The sculpt stroke would cross a nearby surface.")
                    local = trimesh.Trimesh(limited, edited.faces, process=False)
                    hits = _intersections(local)
                    affected = changed_faces | moving[edited.faces].any(axis=1)
                    if hits is None or affected[hits].any():
                        raise SmoothCollisionError("The sculpt stroke would cross a nearby surface.")
                break
            except SmoothCollisionError:
                if fraction == 0.25:
                    raise
        self.cached_hits = hits
        if edited is not tile:
            self.neighbors = None
        if self.worker_brush is not brush:
            self.tile_boundary = boundary
            self.worker_brush = brush
        self.tile_remeshed |= edited is not tile
        self.tile = local
        self.tile_dirty = True
        return True

def detail_flood(mesh, length, refine):
    """Apply the explicit uniform-detail operation on a separate mesh."""
    native = mn.meshFromFacesVerts(np.asarray(mesh.faces, dtype=np.int32),
                                   np.asarray(mesh.vertices, dtype=np.float32))
    if not np.array_equal(mn.getNumpyFaces(native.topology), mesh.faces):
        raise ModelBuildError("Repair the non-manifold faces before applying Detail Flood Fill.")
    if refine in {"both", "collapse"}:
        collapse = mr.DecimateSettings()
        collapse.strategy = mr.DecimateStrategy.ShortestEdgeFirst
        collapse.maxError = length * 0.5
        collapse.maxEdgeLen = length
        collapse.touchBdVerts = False
        collapse.preventNormalFlips = True
        mr.decimateMesh(native, collapse)
    if refine in {"both", "subdivide"}:
        split = mr.SubdivideSettings()
        split.maxEdgeLen = length * 1.5
        split.subdivideBorder = False
        mr.subdivideMesh(native, split)
    native.pack()
    result = trimesh.Trimesh(mn.getNumpyVerts(native).copy(), mn.getNumpyFaces(native.topology).copy(),
                             metadata=mesh.metadata.copy(), process=False)
    if mesh.is_volume and not result.is_volume:
        raise ModelBuildError("Detail Flood Fill could not preserve the closed model.")
    return result
