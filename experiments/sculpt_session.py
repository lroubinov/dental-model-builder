"""Headless sculpt trial. All edits stay on a private MeshLib mesh."""
import numpy as np
from meshlib import mrmeshpy as mr, mrmeshnumpy as mn

from dental_model_builder.printable_edit import LiveSmoothBrush
from dental_model_builder.dynamic_sculpt import relax_region


class SculptSession:
    def __init__(self, source):
        vertices = np.asarray(source.vertices, dtype=np.float32)
        faces = np.asarray(source.faces, dtype=np.int32)
        repeated = (faces == np.roll(faces, 1, axis=1)).any(axis=1)
        self.skipped_degenerate_faces = int(repeated.sum())
        faces = faces[~repeated]
        self.mesh = mn.meshFromFacesVerts(faces, vertices)
        native = mn.getNumpyFaces(self.mesh.topology)
        if not np.array_equal(native, faces):
            if native.shape != faces.shape or not np.array_equal(
                    mn.getNumpyVerts(self.mesh)[native], vertices[faces]):
                raise ValueError("Conversion changed the input triangles")
        self.mesh.getAABBTree()

    def footprint(self, center, radius):
        """Return the edge-connected patch around the closest hit."""
        point = mr.Vector3f(*center)
        part = mr.MeshPart(self.mesh)
        hit = mr.findProjection(point, part, radius**2)
        region = mr.FaceBitSet(self.mesh.topology.faceSize())
        if hit.valid():
            def collect(result, ball):
                region.set(result.proj.face)
                return mr.Processing.Continue
            mr.findTrisInBall(part, mr.Ball3f(point, radius**2), collect)
            if region.test(hit.proj.face):
                region = mr.MeshComponents.getComponent(mr.MeshPart(self.mesh, region), hit.proj.face)
        return region

    def simplify(self, region, detail, strength):
        settings = mr.DecimateSettings()
        settings.region = region
        settings.packMesh = False
        settings.touchBdVerts = False
        settings.optimizeVertexPos = False
        settings.preventNormalFlips = True
        settings.maxError = detail * .5
        settings.maxEdgeLen = detail * 1.8
        settings.maxDeletedFaces = int(region.count() * .5 * strength)
        if settings.maxDeletedFaces == 0:
            return 0
        return mr.decimateMesh(self.mesh, settings).facesDeleted

    def smooth(self, region, strength):
        relax_region(self.mesh, region, strength)

    def draw(self, region, center, direction, radius, strength):
        direction = np.asarray(direction, dtype=float)
        direction = direction / np.linalg.norm(direction)
        inner = mr.getInnerVerts(self.mesh.topology, region)
        if not inner.any():
            return
        ids = list(inner)
        points = self.mesh.points
        xyz = np.array([list(points[v]) for v in ids])
        delta = LiveSmoothBrush._draw_offsets(xyz - center, direction, radius, strength)
        for vertex, position in zip(ids, xyz + delta):
            points[vertex] = mr.Vector3f(*position)
        self.mesh.updateCaches(inner)

    def preview_patch(self, region):
        local = self.mesh.cloneRegion(region)
        return mn.getNumpyVerts(local), mn.getNumpyFaces(local.topology)

    def collision_pairs(self):
        """Benchmark reference check including contacts with the opposite wall."""
        pairs = mr.findSelfCollidingTriangles(mr.MeshPart(self.mesh))
        return {tuple(sorted((int(pair.aFace), int(pair.bFace)))) for pair in pairs}
