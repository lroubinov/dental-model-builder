"""Geometry-first dental scan processing pipeline.

The MVP intentionally avoids tooth segmentation and mesh booleans.  It orients an
open scan from its boundary, clips it at a robust height, and stitches the exact
cut boundary to a flat bottom plate.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from io import BytesIO
import os
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np
import mapbox_earcut
import networkx as nx
import pyvista as pv
import trimesh
from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    label as label_components,
)

if TYPE_CHECKING:
    from dental_model_builder.tooth_based import ToothTrimCache
from scipy.spatial import Delaunay, cKDTree
from shapely.geometry import Point, Polygon
from shapely.ops import triangulate as shapely_triangulate
from shapely.validation import make_valid


ProgressCallback = Callable[[str, int], None]
ProcessPreviewCallback = Callable[[str, pv.PolyData, pv.PolyData | None], None]
DEFAULT_TOOTH_FACE_LIMIT = 45_000
MAX_GPU_TOOTH_FACE_LIMIT = 120_000


class ModelBuildError(RuntimeError):
    """Raised when a scan cannot safely be converted into a printable model."""

    def __init__(self, message, *, diagnostic_mesh=None, diagnostic_points=None, diagnostic_reason=None):
        super().__init__(message)
        self.diagnostic_mesh = diagnostic_mesh
        self.diagnostic_points = diagnostic_points
        self.diagnostic_reason = diagnostic_reason
        self.diagnostic_tooth = None  # FDI number of the recognized tooth nearest to the failure


def _is_hidden_fragment(part, main):
    """A small loose shell behind the scanned surface, such as scanner debris inside a crown.

    Faces are counted elsewhere, so a tiny but very dense shell can look large. A loose piece in front of the
    surface may be real anatomy and is never treated as debris here.
    """
    if part.area >= 0.02 * main.area:
        return False
    points = np.asarray(part.vertices)[:: max(1, len(part.vertices) // 2000)]
    distance, nearest = cKDTree(main.vertices).query(points)
    side = np.einsum("ij,ij->i", points - main.vertices[nearest], main.vertex_normals[nearest])
    return bool(np.mean(side < 0) >= 0.9 and distance.max() <= 8.0)


@dataclass(frozen=True)
class ModelSettings:
    model_type: str = "Full Base"
    model_scale_percent: float = 100.0
    model_height_mm: float | None = None
    rotation_x_deg: float = 0.0
    rotation_y_deg: float = 0.0
    source_is_oriented: bool = False
    base_height_mm: float = 3.0
    wall_thickness_mm: float = 4.0
    automatic_trim: bool = True
    smart_cleanup: bool = True
    trim_percentile: float = 8.0
    trim_height_mm: float | None = None
    keep_component_ratio: float = 0.03
    gingival_margin_mm: float | None = None
    gingival_margin_auto: bool = False
    auto_approve_verified_cut: bool = False
    batch_review_exceptions_only: bool = False
    standing_print: bool = False
    standing_tilt_deg: float = 12.0
    standing_foot_depth_mm: float = 10.0
    standing_bar_height_mm: float = 4.0
    standing_bar_thickness_mm: float = 4.0
    standing_engrave_foot: bool = False
    tooth_gpu: bool = False
    allow_thinner_wall: bool = False
    tooth_gpu_face_limit: int = DEFAULT_TOOTH_FACE_LIMIT
    engrave_name: bool = False
    engraving_text: str = ""
    engraving_height_mm: float | None = None
    engraving_depth_mm: float = 0.30
    engraving_font: str = "Arial"
    engraving_forward_mm: float = 6.0
    engraving_gum_gap_mm: float = 0.15
    engraving_autofit: bool = True
    engraving_side: str = "both"
    engraving_auto_molar: bool = True
    engraving_raised: bool = False
    local_margin_edits: tuple = ()
    local_tooth_edits: tuple = ()
    local_cut_strokes: tuple = ()

    @property
    def tooth_face_limit(self) -> int:
        return self.tooth_gpu_face_limit if self.tooth_gpu else DEFAULT_TOOTH_FACE_LIMIT

    def validate(self) -> None:
        if self.standing_print and not (0 <= self.standing_tilt_deg <= 45
                                        and 4 <= self.standing_foot_depth_mm <= 24
                                        and 1 <= self.standing_bar_height_mm <= 15
                                        and 1.5 <= self.standing_bar_thickness_mm <= 15):
            raise ModelBuildError("Check the standing base angle, foot depth and rear bar dimensions.")
        if self.engrave_name and not (np.isfinite(self.engraving_depth_mm) and self.engraving_depth_mm > 0):
            raise ModelBuildError("Engraving depth must be a positive, finite number of millimeters.")
        if self.engrave_name and self.engraving_height_mm is not None and not 1.05 <= self.engraving_height_mm <= 100.0:
            raise ModelBuildError("Engraving text height must be between 1.05 and 100 mm, or Auto.")
        if self.engrave_name and not (0 <= self.engraving_forward_mm <= 25
                                     and np.isfinite(self.engraving_gum_gap_mm)
                                     and self.engraving_gum_gap_mm <= 5.0):
            raise ModelBuildError("Choose an engraving position within the supported offsets.")
        if self.engrave_name and self.engraving_side not in {"both", "left", "right"}:
            raise ModelBuildError("Choose both walls, the left wall or the right wall for engraving.")
        if self.model_type not in {"Full Base", "Horseshoe", "Hollow"}:
            raise ModelBuildError("Choose Full Base, Horseshoe, or Hollow.")
        if not 1.0 <= self.base_height_mm <= 30.0:
            raise ModelBuildError("Base height must be between 1 and 30 mm.")
        if not 0.8 <= self.wall_thickness_mm <= 10.0:
            raise ModelBuildError("Wall thickness must be between 0.8 and 10 mm.")
        if not 50.0 <= self.model_scale_percent <= 150.0:
            raise ModelBuildError("Model scale must be between 50% and 150%.")
        if self.model_height_mm is not None and not 5.0 <= self.model_height_mm <= 60.0:
            raise ModelBuildError("Model height must be between 5 and 60 mm.")
        if abs(self.rotation_x_deg) > 45.0 or abs(self.rotation_y_deg) > 45.0:
            raise ModelBuildError("Model rotation must be between -45 and 45 degrees.")
        if not 0.0 <= self.trim_percentile <= 35.0:
            raise ModelBuildError("Automatic trim percentile must be between 0 and 35.")
        if self.gingival_margin_mm is not None and not 4.5 <= self.gingival_margin_mm <= 6.0:
            raise ModelBuildError("Gingival margin must be between 4.5 and 6 mm.")
        if self.tooth_gpu and (
            type(self.tooth_gpu_face_limit) is not int
            or not DEFAULT_TOOTH_FACE_LIMIT <= self.tooth_gpu_face_limit <= MAX_GPU_TOOTH_FACE_LIMIT
        ):
            raise ModelBuildError("GPU recognition triangles must be a whole number between 45,000 and 120,000.")
        if (self.gingival_margin_auto or self.gingival_margin_mm is not None) and self.model_type == "Horseshoe":
            raise ModelBuildError("Choose a plane cut for Horseshoe.")


@dataclass
class MeshReport:
    vertices: int
    faces: int
    components: int
    watertight: bool
    winding_consistent: bool
    volume_mm3: float | None
    bounds_mm: tuple[float, float, float]
    boundary_edges: int

    @classmethod
    def from_mesh(cls, mesh: trimesh.Trimesh) -> "MeshReport":
        extents = np.asarray(mesh.extents, dtype=float)
        volume = abs(float(mesh.volume)) if mesh.is_watertight else None
        face_components = trimesh.graph.connected_component_labels(
            mesh.face_adjacency, node_count=len(mesh.faces),
        )
        return cls(
            vertices=len(mesh.vertices),
            faces=len(mesh.faces),
            components=int(face_components.max(initial=-1)) + 1,
            watertight=bool(mesh.is_watertight),
            winding_consistent=bool(mesh.is_winding_consistent),
            volume_mm3=volume,
            bounds_mm=tuple(float(x) for x in extents),
            boundary_edges=0 if mesh.is_watertight else _boundary_edges(mesh).shape[0],
        )


@dataclass(frozen=True)
class SuccessfulCut:
    automatic_margin: bool
    margin_mm: float | None
    protect_possible_tooth: bool
    seam_center: np.ndarray | None


@dataclass
class PipelineResult:
    stages: dict[str, trimesh.Trimesh] = field(default_factory=dict)
    report: MeshReport | None = None
    trim_height_mm: float | None = None
    warnings: list[str] = field(default_factory=list)
    review_required: bool = False
    auto_approved: bool = False
    diagnostics: list[str] = field(default_factory=list)
    engraving_source: trimesh.Trimesh | None = None
    margin_edit_settings: ModelSettings | None = None
    margin_edit_recognition: tuple | None = None
    margin_edit_attempt: SuccessfulCut | None = None
    margin_edit_source: trimesh.Trimesh | None = None
    margin_edit_source_hash: int | None = None
    margin_edit_prepared: tuple[trimesh.Trimesh, trimesh.Trimesh] | None = None
    margin_edit_cache: ToothTrimCache | None = None
    build_settings: ModelSettings | None = None
    unedited_printable: trimesh.Trimesh | None = None

    @property
    def final_mesh(self) -> trimesh.Trimesh:
        return self.stages["Printable model"]


def _as_mesh(loaded: trimesh.Trimesh | trimesh.Scene) -> trimesh.Trimesh:
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ModelBuildError("The file does not contain a triangle mesh.")
        return trimesh.util.concatenate(meshes)
    if not isinstance(loaded, trimesh.Trimesh):
        raise ModelBuildError("Unsupported STL content.")
    return loaded


def _nearest_tooth(recognition, mesh, points):
    """FDI number of the recognized tooth closest to the failure, or None when it cannot be determined."""
    transform = mesh.metadata.get("diagnostic_source_transform") if mesh is not None else None
    if points is None or transform is None or not len(points):
        return None
    try:
        prediction = recognition[0]
        labels = np.asarray(prediction.point_data["DentalModelSegLabel"]).ravel().astype(int)
        teeth = (labels >= 1) & (labels <= 32)
        located = trimesh.transform_points(np.atleast_2d(points), np.linalg.inv(transform))
        distance, nearest = cKDTree(np.asarray(prediction.points)[teeth]).query(located)
        number = int(labels[teeth][nearest[np.argmin(distance)]])
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None
    quadrant, position = (number - 1) // 8, (number - 1) % 8
    return (quadrant + 1) * 10 + (position + 1 if quadrant % 2 else 8 - position)


def _boundary_edges(mesh: trimesh.Trimesh) -> np.ndarray:
    if len(mesh.faces) == 0:
        return np.empty((0, 2), dtype=np.int64)
    edges = np.asarray(mesh.edges)
    low = edges.min()
    high = edges.max()
    if low < 0 or high >= 1 << 32:
        unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        return unique[counts == 1]
    a, b = edges.T
    # Sorting scalar keys yields the same lexicographic edge order as sorting
    # integer pairs, while avoiding NumPy's slower structured-array sort.
    keys = np.minimum(a, b).astype(np.uint64) << 32
    keys |= np.maximum(a, b).astype(np.uint64)
    unique, counts = np.unique(keys, return_counts=True)
    boundary = unique[counts == 1]
    return np.column_stack((boundary >> 32, boundary & 0xFFFFFFFF)).astype(np.int64)


def _verified_cut_clearance(trimmed, protected, flagged):
    edges = _boundary_edges(trimmed)
    if not len(edges) or not len(protected):
        return False
    points = np.asarray(trimmed.vertices)[edges]
    lengths = np.linalg.norm(points[:, 1] - points[:, 0], axis=1)
    steps = np.maximum(1, np.ceil(lengths / 0.25).astype(np.int64))
    indices = np.repeat(np.arange(len(edges)), steps)
    positions = np.arange(steps.sum()) - np.repeat(np.cumsum(steps) - steps, steps)
    fraction = (positions + 0.5) / steps[indices]
    samples = points[indices, 0] + fraction[:, None] * (points[indices, 1] - points[indices, 0])
    # Include half a sample interval in the clearance requirement.
    if np.min(cKDTree(protected).query(samples)[0]) < 1.375:
        return False
    return flagged is None or bool(np.all(cKDTree(samples).query(flagged)[0] >= 1.375))


def _sample_wall_outline(points, spacing=1.8):
    """Add samples along straight outline edges without shifting the contour."""
    following = np.roll(points, -1, axis=0)
    spans = np.linalg.norm(following[:, :2] - points[:, :2], axis=1)
    counts = np.maximum(1, np.ceil(spans / spacing).astype(np.int64))
    edge_ids = np.repeat(np.arange(len(points)), counts)
    steps = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    return points[edge_ids] + (steps / counts[edge_ids])[:, None] * (following - points)[edge_ids]


def _refine_wall_height(vertices, wall_faces, spacing=1.2):
    """Bisect tall interior edges while keeping every wall boundary edge."""
    wall_faces = np.asarray(wall_faces, dtype=np.int64)
    if not len(wall_faces):
        return vertices, wall_faces
    span = np.ptp(vertices[wall_faces, 2], axis=1).max()
    if span <= spacing:
        return vertices, wall_faces
    indices, inverse = np.unique(wall_faces, return_inverse=True)
    faces = inverse.reshape(wall_faces.shape)
    points = vertices[indices]
    # The rim may itself slope steeply. Cap iterations since the adjacent
    # scan and cap edges must remain exact.
    rounds = int(np.ceil(np.log2(span / spacing))) + 2
    for _ in range(rounds):
        directed = np.stack((faces, np.roll(faces, -1, axis=1)), axis=2).reshape(-1, 2)
        edges, owners, counts = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
        split = (counts == 2) & (np.abs(np.diff(points[edges, 2], axis=1)[:, 0]) > spacing)
        if not split.any():
            break
        midpoints = np.full(len(edges), -1, dtype=np.int64)
        midpoints[split] = np.arange(len(points), len(points) + split.sum())
        points = np.vstack((points, points[edges[split]].mean(axis=1)))
        mids = midpoints[owners].reshape(faces.shape)
        selected = mids >= 0
        split_count = selected.sum(axis=1)
        children = [faces[split_count == 0]]
        for start in range(3):
            pair = (start + 1) % 3
            end = (start + 2) % 3
            single = (split_count == 1) & selected[:, start]
            a, b, c = faces[single][:, [start, pair, end]].T
            ab = mids[single, start]
            children.extend((np.column_stack((a, ab, c)), np.column_stack((ab, b, c))))
            double = (split_count == 2) & ~selected[:, end]
            a, b, c = faces[double][:, [start, pair, end]].T
            ab, bc = mids[double][:, [start, pair]].T
            children.extend((np.column_stack((a, ab, c)), np.column_stack((ab, bc, c)),
                             np.column_stack((ab, b, bc))))
        a, b, c = faces[split_count == 3].T
        ab, bc, ca = mids[split_count == 3].T
        children.extend((np.column_stack((a, ab, ca)), np.column_stack((ab, b, bc)),
                         np.column_stack((ca, bc, c)), np.column_stack((ab, bc, ca))))
        faces = np.vstack(children)
    interior = points[len(indices):]
    mapping = np.r_[indices, np.arange(len(vertices), len(vertices) + len(interior))]
    return np.vstack((vertices, interior)), mapping[faces]


def _close_boundary_wedges(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Close tiny missing triangles identified by two-edge open boundary chains."""
    repaired = mesh.copy()
    for _ in range(3):
        boundary = _boundary_edges(repaired)
        if not len(boundary):
            break
        adjacency: dict[int, list[int]] = {}
        for first, second in boundary:
            adjacency.setdefault(int(first), []).append(int(second))
            adjacency.setdefault(int(second), []).append(int(first))
        all_edges = np.sort(np.asarray(repaired.edges, dtype=np.int64), axis=1)
        unique_edges, counts = np.unique(all_edges, axis=0, return_counts=True)
        edge_counts = {tuple(map(int, edge)): int(count) for edge, count in zip(unique_edges, counts)}
        additions: list[list[int]] = []
        used: set[int] = set()
        for center, neighbors in adjacency.items():
            if len(neighbors) != 2 or center in used:
                continue
            first, second = neighbors
            closing_edge = tuple(sorted((first, second)))
            if edge_counts.get(closing_edge) == 1:
                additions.append([first, center, second])
                used.update((first, center, second))
        if not additions:
            break
        repaired = trimesh.Trimesh(
            vertices=np.asarray(repaired.vertices),
            faces=np.vstack([np.asarray(repaired.faces), np.asarray(additions)]),
            process=False,
        )
        repaired.merge_vertices(digits_vertex=7)
        repaired.remove_unreferenced_vertices()
    return repaired


def _close_short_boundary_chains(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Cap sub-millimetre open seams without bridging genuine scan openings."""
    repaired = mesh.copy()
    boundary = _boundary_edges(repaired)
    if not len(boundary):
        return repaired
    adjacency: dict[int, list[int]] = {}
    for first, second in boundary:
        adjacency.setdefault(int(first), []).append(int(second))
        adjacency.setdefault(int(second), []).append(int(first))
    visited_edges: set[tuple[int, int]] = set()
    additions: list[list[int]] = []
    for start, neighbors in adjacency.items():
        if len(neighbors) != 1:
            continue
        path = [start]
        previous = -1
        current = start
        for _ in range(64):
            candidates = [
                vertex
                for vertex in adjacency.get(current, [])
                if vertex != previous
                and tuple(sorted((current, vertex))) not in visited_edges
            ]
            if not candidates:
                break
            nxt = candidates[0]
            visited_edges.add(tuple(sorted((current, nxt))))
            path.append(nxt)
            previous, current = current, nxt
            if len(adjacency.get(current, [])) == 1:
                break
        if len(path) < 3 or len(path) > 64:
            continue
        points = np.asarray(repaired.vertices[path], dtype=float)
        if float(np.linalg.norm(np.ptp(points, axis=0))) > 1.0:
            continue
        additions.extend(
            [[path[0], path[index], path[index + 1]] for index in range(1, len(path) - 1)]
        )
    if additions:
        repaired = trimesh.Trimesh(
            vertices=np.asarray(repaired.vertices),
            faces=np.vstack([np.asarray(repaired.faces), np.asarray(additions)]),
            process=False,
        )
        repaired.merge_vertices(digits_vertex=7)
        repaired.remove_unreferenced_vertices()
    return repaired

def _boundary_loops(mesh: trimesh.Trimesh, *, edges: np.ndarray | None = None) -> list[np.ndarray]:
    """Return ordered closed manifold boundary loops as vertex indices."""
    if edges is None:
        edges = _boundary_edges(mesh)
    if not len(edges):
        return []
    adjacency: dict[int, list[int]] = {}
    for a, b in edges:
        adjacency.setdefault(int(a), []).append(int(b))
        adjacency.setdefault(int(b), []).append(int(a))
    unused = {tuple(map(int, edge)) for edge in edges}
    unused |= {(b, a) for a, b in list(unused)}
    loops: list[np.ndarray] = []
    visited_vertices: set[int] = set()
    for start in adjacency:
        if start in visited_vertices or len(adjacency[start]) != 2:
            continue
        loop = [start]
        previous = -1
        current = start
        for _ in range(len(adjacency) + 1):
            candidates = [v for v in adjacency[current] if v != previous]
            if not candidates:
                break
            nxt = candidates[0]
            if nxt == start:
                if len(loop) >= 3:
                    loops.append(np.asarray(loop, dtype=np.int64))
                    visited_vertices.update(loop)
                break
            if nxt in loop:
                break
            loop.append(nxt)
            previous, current = current, nxt
    return loops


def _collapse_collinear_boundary_triangles(
    mesh: trimesh.Trimesh,
) -> trimesh.Trimesh:
    """Dissolve zero-area triangular boundary slivers without adding bad faces.

    A planar cut can occasionally leave a three-edge loop whose three points
    are collinear. Capping that loop would add a degenerate triangle which
    many slicers discard. If its middle boundary vertex is used by exactly
    two adjacent triangles, replace those triangles by their combined valid
    triangle instead.
    """
    repaired = mesh.copy()
    for _ in range(8):
        loops = _boundary_loops(repaired)
        changed = False
        vertices = np.asarray(repaired.vertices, dtype=float)
        faces = np.asarray(repaired.faces, dtype=np.int64)
        open_edges_before = len(_boundary_edges(repaired))
        for loop in loops:
            if len(loop) != 3:
                continue
            points = vertices[loop]
            twice_area = float(
                np.linalg.norm(
                    np.cross(points[1] - points[0], points[2] - points[0])
                )
            )
            span = max(float(np.linalg.norm(np.ptp(points, axis=0))), 1e-9)
            if twice_area > max(1e-9, span * span * 1e-6):
                continue
            for middle_index in range(3):
                middle = int(loop[middle_index])
                first = int(loop[(middle_index - 1) % 3])
                second = int(loop[(middle_index + 1) % 3])
                incident = np.flatnonzero(np.any(faces == middle, axis=1))
                if len(incident) != 2:
                    continue
                first_face = set(map(int, faces[incident[0]]))
                second_face = set(map(int, faces[incident[1]]))
                shared = (first_face & second_face) - {middle}
                if len(shared) != 1:
                    continue
                opposite = int(next(iter(shared)))
                if (
                    first not in first_face | second_face
                    or second not in first_face | second_face
                    or first in shared
                    or second in shared
                    or opposite in {first, second}
                ):
                    continue
                kept = np.delete(faces, incident, axis=0)
                candidates: list[trimesh.Trimesh] = []
                for triangle in (
                    [first, second, opposite],
                    [first, opposite, second],
                ):
                    candidate = trimesh.Trimesh(
                        vertices=vertices,
                        faces=np.vstack(
                            [kept, np.asarray([triangle], dtype=np.int64)]
                        ),
                        process=False,
                    )
                    candidate.remove_unreferenced_vertices()
                    candidates.append(candidate)
                best = min(
                    candidates,
                    key=lambda candidate: (
                        len(_boundary_edges(candidate)),
                        not candidate.is_winding_consistent,
                    ),
                )
                if len(_boundary_edges(best)) < open_edges_before:
                    repaired = best
                    changed = True
                    break
            if changed:
                break
        if not changed:
            break
    return repaired


def _close_microscopic_boundary_cycles(
    mesh: trimesh.Trimesh,
) -> trimesh.Trimesh:
    """Cap only tiny planar cycles attached to a dominant cut boundary."""
    repaired = mesh.copy()
    for _ in range(8):
        boundary = _boundary_edges(repaired)
        if not len(boundary):
            break
        graph = nx.Graph()
        graph.add_edges_from(map(tuple, boundary))
        cycles = [
            np.asarray(cycle, dtype=np.int64)
            for cycle in nx.cycle_basis(graph)
        ]
        candidates = []
        for cycle in cycles:
            if len(cycle) > 64:
                continue
            points = np.asarray(repaired.vertices[cycle], dtype=float)
            perimeter = _loop_perimeter(points)
            if perimeter > 0.5 or float(np.ptp(points[:, 2])) > 1e-5:
                continue
            coordinates = np.ascontiguousarray(points[:, :2], dtype=np.float64)
            try:
                local = np.asarray(
                    mapbox_earcut.triangulate_float64(
                        coordinates,
                        np.asarray([len(cycle)], dtype=np.uint32),
                    ),
                    dtype=np.int64,
                ).reshape((-1, 3))
            except Exception:
                continue
            additions = cycle[local]
            if not len(additions):
                continue
            candidate = trimesh.Trimesh(
                vertices=np.asarray(repaired.vertices),
                faces=np.vstack(
                    [np.asarray(repaired.faces), additions]
                ),
                process=False,
            )
            all_edges = np.sort(
                np.asarray(candidate.edges, dtype=np.int64), axis=1
            )
            _, counts = np.unique(all_edges, axis=0, return_counts=True)
            open_count = int(np.count_nonzero(counts == 1))
            nonmanifold_count = int(np.count_nonzero(counts > 2))
            if nonmanifold_count == 0 and open_count < len(boundary):
                candidates.append((open_count, candidate))
        if not candidates:
            break
        repaired = min(candidates, key=lambda item: item[0])[1]
    return repaired


def _loop_perimeter(points: np.ndarray) -> float:    return float(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).sum())


def _rotation_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = source / np.linalg.norm(source)
    target = target / np.linalg.norm(target)
    cross = np.cross(source, target)
    dot = float(np.clip(np.dot(source, target), -1.0, 1.0))
    matrix = np.eye(4)
    if np.linalg.norm(cross) < 1e-10:
        if dot > 0:
            return matrix
        axis = np.array([1.0, 0.0, 0.0])
        if abs(source[0]) > 0.9:
            axis = np.array([0.0, 1.0, 0.0])
        axis -= source * np.dot(axis, source)
        axis /= np.linalg.norm(axis)
        rot = 2.0 * np.outer(axis, axis) - np.eye(3)
    else:
        skew = np.array([[0, -cross[2], cross[1]], [cross[2], 0, -cross[0]], [-cross[1], cross[0], 0]])
        rot = np.eye(3) + skew + skew @ skew * ((1.0 - dot) / np.dot(cross, cross))
    matrix[:3, :3] = rot
    return matrix


def _signed_area_xy(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


class DentalModelPipeline:
    STAGE_NAMES = (
        "Loaded scan",
        "Cleaned",
        "Oriented",
        "Dental region",
        "Trimmed",
        "Printable model",
    )

    def __init__(
        self, progress: ProgressCallback | None = None, *, process_preview: ProcessPreviewCallback | None = None
    ):
        self.progress = progress or (lambda _message, _percent: None)
        self.process_preview = process_preview

    def load(self, path: str | Path) -> trimesh.Trimesh:
        path = Path(path)
        if path.suffix.lower() != ".stl":
            raise ModelBuildError("Please choose an STL file.")
        if not path.is_file():
            raise ModelBuildError(f"File not found: {path}")
        mesh = _as_mesh(trimesh.load_mesh(path, process=False))
        if len(mesh.faces) < 4:
            raise ModelBuildError("The STL has too few triangles.")
        return mesh

    def clean(self, source: trimesh.Trimesh, settings: ModelSettings) -> trimesh.Trimesh:
        mesh = source.copy()
        mesh.remove_infinite_values()
        mesh.update_faces(mesh.unique_faces())
        mesh.update_faces(mesh.nondegenerate_faces(height=1e-8))
        mesh.remove_unreferenced_vertices()
        mesh.merge_vertices(merge_tex=True, merge_norm=True)
        parts = mesh.split(only_watertight=False)
        if parts:
            largest_faces = max(len(part.faces) for part in parts)
            kept = [part for part in parts if len(part.faces) >= largest_faces * settings.keep_component_ratio]
            main = max(kept, key=lambda part: part.area)
            hidden = [part for part in kept if part is not main and _is_hidden_fragment(part, main)]
            kept = [part for part in kept if not any(part is other for other in hidden)]
            mesh = trimesh.util.concatenate(kept)
            if hidden:
                mesh.metadata["hidden_fragments_removed"] = len(hidden)
        trimesh.repair.fix_normals(mesh, multibody=True)
        if len(mesh.faces) < 4:
            raise ModelBuildError("No usable scan surface remains after cleanup.")
        return mesh

    def orient(self, source: trimesh.Trimesh) -> trimesh.Trimesh:
        mesh = source.copy()
        vertices = np.asarray(mesh.vertices, dtype=float)
        center = vertices.mean(axis=0)
        covariance = np.cov(vertices.T)
        values, vectors = np.linalg.eigh(covariance)
        normal = vectors[:, np.argmin(values)]

        loops = _boundary_loops(mesh)
        if loops:
            loop = max(loops, key=lambda item: _loop_perimeter(mesh.vertices[item]))
            boundary = vertices[loop]
            boundary_center = boundary.mean(axis=0)
            _, _, boundary_axes = np.linalg.svd(
                boundary - boundary_center, full_matrices=False
            )
            boundary_normal = boundary_axes[-1]
            boundary_residual = float(np.std(
                (boundary - boundary_center) @ boundary_normal
            ))
            if boundary_residual < 0.5:
                normal = boundary_normal
            surface_projection = (vertices - center) @ normal
            boundary_projection = (boundary - center) @ normal
            # Crowns and usable gingiva occupy the side away from the open scan edge.
            if np.median(surface_projection) < np.median(boundary_projection):
                normal = -normal
        else:
            surface_projection = (vertices - center) @ normal
            upper_span = np.percentile(surface_projection, 98) - np.median(surface_projection)
            lower_span = np.median(surface_projection) - np.percentile(surface_projection, 2)
            if upper_span < lower_span:
                normal = -normal
        mesh.apply_transform(_rotation_between(normal, np.array([0.0, 0.0, 1.0])))
        mesh.apply_translation(-np.array([mesh.centroid[0], mesh.centroid[1], 0.0]))

        # Make the longest in-plane PCA direction the X axis for a stable preview.
        xy = np.asarray(mesh.vertices)[:, :2]
        values, vectors = np.linalg.eigh(np.cov(xy.T))
        axis = vectors[:, np.argmax(values)]
        angle = np.arctan2(axis[1], axis[0])
        transform = trimesh.transformations.rotation_matrix(-angle, [0, 0, 1])
        mesh.apply_transform(transform)
        return mesh

    def choose_trim_height(self, mesh: trimesh.Trimesh, settings: ModelSettings) -> float:
        if not settings.automatic_trim:
            if settings.trim_height_mm is None:
                raise ModelBuildError("A manual trim height is required when automatic trim is off.")
            z = np.asarray(mesh.vertices)[:, 2]
            height = float(np.min(z) + settings.trim_height_mm)
            if height >= float(np.percentile(z, 75)):
                raise ModelBuildError("The manual cut line is too high and would remove dental anatomy.")
            return height
        z = np.asarray(mesh.vertices)[:, 2]
        return float(np.percentile(z, settings.trim_percentile))

    def trim(self, source: trimesh.Trimesh, height: float) -> trimesh.Trimesh:
        mesh = source.slice_plane(
            plane_origin=np.array([0.0, 0.0, height]),
            plane_normal=np.array([0.0, 0.0, 1.0]),
            cap=False,
        )
        if mesh is None or len(mesh.faces) < 4:
            raise ModelBuildError("The trim plane does not intersect a usable scan surface.")
        # Trimesh creates a separate intersection vertex for many cut triangles.
        # Welding these coincident vertices turns the visual cut into real, continuous
        # boundary loops which can be capped by the base builder.
        mesh.merge_vertices()
        mesh.remove_unreferenced_vertices()
        parts = mesh.split(only_watertight=False)
        if parts:
            mesh = max(parts, key=lambda part: len(part.faces))
            mesh.remove_unreferenced_vertices()
        return mesh

    def remove_low_scan_flaps(self, source: trimesh.Trimesh, height: float) -> trimesh.Trimesh:
        """Remove shallow lateral scan sheets which are far from elevated anatomy."""
        centers = np.asarray(source.triangles_center, dtype=float)
        if len(centers) < 100:
            return source
        relief = max(float(np.ptp(np.asarray(source.vertices)[:, 2])), 1.0)
        clearance = max(3.0, min(relief * 0.24, 4.5))
        high = centers[:, 2] >= height + clearance
        if np.count_nonzero(high) < 30:
            return source
        distances, _ = cKDTree(centers[high, :2]).query(centers[:, :2], k=1)
        shallow = centers[:, 2] <= height + clearance * 0.90
        remove = shallow & (distances > max(3.0, clearance * 0.85))
        remove_count = int(np.count_nonzero(remove))
        if remove_count == 0 or remove_count > len(source.faces) * 0.30:
            return source
        pruned = source.copy()
        pruned.update_faces(~remove)
        pruned.remove_unreferenced_vertices()
        parts = pruned.split(only_watertight=False)
        if parts:
            pruned = max(parts, key=lambda part: len(part.faces))
            pruned.remove_unreferenced_vertices()
        return pruned

    def extract_dental_band(self, source: trimesh.Trimesh) -> trimesh.Trimesh:
        """Extract a conservative arch-aware gingival corridor.

        Elevated crown samples define the arch. Isolated high scan artifacts are
        rejected on a small XY grid, then the corridor widens only when a narrow
        setting would split the arch or produce an excessively winding outline.
        """
        centers = np.asarray(source.triangles_center, dtype=float)
        if len(centers) < 100:
            return source
        crown_level = float(np.percentile(centers[:, 2], 80.0))
        crown_seeds = centers[:, 2] >= crown_level
        if np.count_nonzero(crown_seeds) < 50:
            return source
        crown_xy = centers[crown_seeds, :2]

        # Raster clustering is much cheaper than segmenting the full mesh. A
        # small dilation connects neighbouring teeth while isolated high scan
        # fragments remain separate; only the dominant arch cluster is used.
        grid_pitch = 0.75
        grid_min = np.min(crown_xy, axis=0) - grid_pitch * 2.0
        grid_indices = np.floor((crown_xy - grid_min) / grid_pitch).astype(int)
        grid_shape = tuple(np.max(grid_indices, axis=0) + 3)
        if int(np.prod(grid_shape)) <= 250_000:
            seed_grid = np.zeros(grid_shape, dtype=bool)
            seed_grid[grid_indices[:, 0], grid_indices[:, 1]] = True
            joined_grid = binary_dilation(seed_grid, iterations=3)
            grid_labels, grid_count = label_components(joined_grid)
            if grid_count > 1:
                grid_sizes = np.bincount(grid_labels.ravel())
                grid_sizes[0] = 0
                arch_label = int(np.argmax(grid_sizes))
                seed_labels = grid_labels[
                    grid_indices[:, 0], grid_indices[:, 1]
                ]
                arch_seed_mask = seed_labels == arch_label
                if np.count_nonzero(arch_seed_mask) >= max(50, int(len(crown_xy) * 0.70)):
                    crown_xy = crown_xy[arch_seed_mask]

        distances, _ = cKDTree(crown_xy).query(centers[:, :2], k=1, workers=-1)
        original_loops = _boundary_loops(source)
        original_perimeter = (
            max(_loop_perimeter(source.vertices[loop]) for loop in original_loops)
            if original_loops
            else 0.0
        )
        source_z = np.asarray(source.vertices)[:, 2]

        # Start tight for effective wing removal. Widen only when necessary to
        # preserve one continuous dental arch and a compact printable outline.
        for corridor_width in (4.5, 5.25, 6.0, 7.0):
            remove = distances > corridor_width
            remove_count = int(np.count_nonzero(remove))
            removal_ratio = remove_count / max(len(source.faces), 1)
            if (
                remove_count == 0
                or removal_ratio > 0.30
            ):
                continue
            dental = source.copy()
            dental.update_faces(~remove)
            dental.remove_unreferenced_vertices()

            raw_loops = _boundary_loops(dental)
            if not raw_loops:
                continue
            smart_perimeter = max(
                _loop_perimeter(dental.vertices[loop]) for loop in raw_loops
            )
            if (
                original_perimeter > 1e-8
                and smart_perimeter > original_perimeter * 1.25
            ):
                continue

            parts = dental.split(only_watertight=False)
            if not parts:
                continue
            largest_faces = max(len(part.faces) for part in parts)
            significant_parts = [
                part for part in parts if len(part.faces) >= largest_faces * 0.05
            ]
            if len(significant_parts) > 1:
                continue
            dental = max(parts, key=lambda part: len(part.faces))
            dental.remove_unreferenced_vertices()
            dental_z = np.asarray(dental.vertices)[:, 2]
            if (
                len(dental.faces) < len(source.faces) * 0.70
                or len(dental.faces) < 100
                or float(np.max(dental_z)) < float(np.max(source_z)) - 0.25
            ):
                continue
            dental.metadata["smart_cleanup_corridor_mm"] = corridor_width
            return dental
        return source

    def level_open_boundaries(self, source: trimesh.Trimesh, height: float) -> trimesh.Trimesh:
        """Drop ragged open scan edges to the cut plane, filling missing side scan data."""
        loops = _boundary_loops(source)
        vertices = np.asarray(source.vertices, dtype=float).copy()
        faces = np.asarray(source.faces, dtype=np.int64).tolist()
        added = False
        for loop in loops:
            points = vertices[loop]
            if float(np.ptp(points[:, 2])) < 1e-4:
                continue
            projected = points.copy()
            projected[:, 2] = height
            projected_ids = np.arange(len(vertices), len(vertices) + len(loop), dtype=np.int64)
            vertices = np.vstack([vertices, projected])
            for index, top_id in enumerate(loop):
                nxt = (index + 1) % len(loop)
                next_top = int(loop[nxt])
                bottom_id = int(projected_ids[index])
                next_bottom = int(projected_ids[nxt])
                faces.extend(
                    [[int(top_id), bottom_id, next_top], [next_top, bottom_id, next_bottom]]
                )
            added = True
        if not added:
            return source
        repaired = trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces), process=False)
        repaired.merge_vertices(digits_vertex=7)
        repaired.update_faces(repaired.nondegenerate_faces(height=1e-8))
        repaired.update_faces(repaired.unique_faces())
        repaired.remove_unreferenced_vertices()
        return repaired

    def automatic_trim(
        self,
        source: trimesh.Trimesh,
        settings: ModelSettings,
        prune_flaps: bool = True,
    ) -> tuple[trimesh.Trimesh, float]:
        """Find the least aggressive horizontal crop which leaves one clean boundary."""
        z = np.asarray(source.vertices)[:, 2]
        start = float(settings.trim_percentile)
        percentiles = np.unique(
            [start, min(start + 6.0, 35.0), min(start + 12.0, 35.0), 35.0]
        )
        heights = [float(np.percentile(z, percentile)) for percentile in percentiles]
        source_loops = _boundary_loops(source)
        if source_loops:
            dominant = max(
                source_loops, key=lambda item: _loop_perimeter(source.vertices[item])
            )
            boundary_floor = float(np.median(np.asarray(source.vertices)[dominant, 2]))
            heights = [max(height, boundary_floor) for height in heights]
            boundary_vertices = np.unique(np.concatenate(source_loops))
            boundary_ceiling = float(np.max(np.asarray(source.vertices)[boundary_vertices, 2]))
            heights.append(boundary_ceiling + max(float(np.ptp(z)), 1.0) * 1e-7)
        for height in np.unique(heights):
            candidate = self.trim(source, float(height))
            if prune_flaps:
                candidate = self.remove_low_scan_flaps(candidate, float(height))
            if len(candidate.faces) < len(source.faces) * 0.40:
                continue
            loops = _boundary_loops(candidate)
            complete = sum(len(loop) for loop in loops) == len(_boundary_edges(candidate))
            if loops and complete:
                candidate = self.level_open_boundaries(candidate, float(height))
                leveled_loops = _boundary_loops(candidate)
                if leveled_loops and all(
                    float(np.ptp(np.asarray(candidate.vertices[loop])[:, 2])) < 1e-4
                    for loop in leveled_loops
                ):
                    return candidate, height

        raise ModelBuildError(
            "No single horizontal cut can pass through this scan yet. "
            "Large scan flaps or holes cross the cut line. Use Brush/Lasso to remove them, "
            "or turn off Automatic trim and raise Cut line."
        )

    def prepare_clean_cut(
        self, source: trimesh.Trimesh, height: float
    ) -> trimesh.Trimesh:
        """Create one simple planar cut outline before base construction."""
        cleaned = source.copy()
        parts = cleaned.split(only_watertight=False)
        if parts:
            cleaned = max(parts, key=lambda part: len(part.faces))
            cleaned.remove_unreferenced_vertices()

        loops = _boundary_loops(cleaned)
        planar = [
            loop
            for loop in loops
            if float(np.ptp(np.asarray(cleaned.vertices[loop])[:, 2])) < 1e-4
        ]
        if not planar:
            raise ModelBuildError("The cleaned cut has no planar model outline.")
        main_loop = max(
            planar, key=lambda loop: abs(_signed_area_xy(cleaned.vertices[loop]))
        )

        vertices = np.asarray(cleaned.vertices, dtype=float).copy()
        faces = np.asarray(cleaned.faces, dtype=np.int64)
        directed_edges = {
            (int(face[index]), int(face[(index + 1) % 3]))
            for face in faces
            for index in range(3)
        }
        additions: list[list[int]] = []
        added_vertices: list[np.ndarray] = []
        main_area = max(abs(_signed_area_xy(vertices[main_loop])), 1e-8)
        for loop in loops:
            if np.array_equal(loop, main_loop):
                continue
            points = vertices[loop]
            loop_area = abs(_signed_area_xy(points))
            if loop_area > main_area * 0.01 or _loop_perimeter(points) > 8.0:
                raise ModelBuildError(
                    "The cut contains another substantial boundary. "
                    "Remove it with Brush/Lasso before continuing."
                )
            center_id = len(vertices) + len(added_vertices)
            added_vertices.append(points.mean(axis=0))
            for index, first_id in enumerate(loop):
                first_id = int(first_id)
                second_id = int(loop[(index + 1) % len(loop)])
                if (first_id, second_id) in directed_edges:
                    additions.append([second_id, first_id, center_id])
                else:
                    additions.append([first_id, second_id, center_id])

        if added_vertices:
            vertices = np.vstack([vertices, np.asarray(added_vertices)])
            faces = np.vstack([faces, np.asarray(additions, dtype=np.int64)])

        outline = Polygon(vertices[main_loop, :2])
        if not outline.is_valid:
            valid_geometry = make_valid(outline)
            valid_parts: list[Polygon] = []
            pending = [valid_geometry]
            while pending:
                geometry = pending.pop()
                if geometry.geom_type == "Polygon":
                    valid_parts.append(geometry)
                elif hasattr(geometry, "geoms"):
                    pending.extend(geometry.geoms)
            valid_parts.sort(key=lambda polygon: polygon.area, reverse=True)
            if not valid_parts:
                raise ModelBuildError("The cut outline cannot be repaired safely.")
            dominant = valid_parts[0]
            discarded_area = sum(polygon.area for polygon in valid_parts[1:])
            if dominant.area <= 1e-8 or discarded_area > dominant.area * 0.001:
                raise ModelBuildError(
                    "The cut outline has a significant fold. "
                    "Remove the marked area with Brush/Lasso."
                )
            exterior = dominant.exterior
            vertices[main_loop, :2] = np.asarray(
                [
                    exterior.interpolate(
                        exterior.project(Point(float(x), float(y)))
                    ).coords[0]
                    for x, y in vertices[main_loop, :2]
                ],
                dtype=float,
            )

        result = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        result.merge_vertices(digits_vertex=7)
        result.update_faces(result.nondegenerate_faces(height=1e-9))
        result.update_faces(result.unique_faces())
        result.remove_unreferenced_vertices()
        result = _close_microscopic_boundary_cycles(result)
        if not result.is_winding_consistent:
            trimesh.repair.fix_winding(result)

        final_edges = _boundary_edges(result)
        final_loops = _boundary_loops(result)
        complete = sum(len(loop) for loop in final_loops) == len(final_edges)
        final_planar = [
            loop
            for loop in final_loops
            if float(np.ptp(np.asarray(result.vertices[loop])[:, 2])) < 1e-4
        ]
        if not complete or len(final_planar) != 1:
            raise ModelBuildError(
                "The cleaned cut still has branched or disconnected edges."
            )
        final_polygon = Polygon(result.vertices[final_planar[0], :2])
        if not final_polygon.is_valid:
            raise ModelBuildError("The cleaned cut outline still intersects itself.")
        result.metadata["cleaned_cut_height_mm"] = float(height)
        return result

    def add_horseshoe_base(self, source: trimesh.Trimesh, trim_height: float, base_height: float) -> trimesh.Trimesh:
        loops = _boundary_loops(source)
        if not loops:
            raise ModelBuildError("No open trim boundary was found. Try changing the trim amount.")
        planar_loops = [
            loop
            for loop in loops
            if float(np.ptp(np.asarray(source.vertices[loop])[:, 2])) < 1e-4
        ]
        if not planar_loops:
            raise ModelBuildError("No horizontal base outline was found at the cut plane.")
        main_loop = max(
            planar_loops, key=lambda item: abs(_signed_area_xy(source.vertices[item]))
        )
        top = np.asarray(source.vertices[main_loop], dtype=float)
        if len(top) < 3 or abs(_signed_area_xy(top)) < 1e-5:
            raise ModelBuildError("The detected trim boundary is degenerate.")

        def triangulate_loop(
            loop_ids: np.ndarray,
            vertices: np.ndarray,
            face_down: bool,
            best_fit: bool = False,
        ) -> list[list[int]]:
            points_3d = np.asarray(vertices[loop_ids], dtype=float)
            if best_fit:
                centered = points_3d - points_3d.mean(axis=0)
                _, _, vh = np.linalg.svd(centered, full_matrices=False)
                polygon_xy = centered @ vh[:2].T
                target_normal = vh[2]
            else:
                polygon_xy = points_3d[:, :2]
                target_normal = np.array([0.0, 0.0, 1.0])
            try:
                simplices = Delaunay(polygon_xy).simplices
            except Exception as exc:
                raise ModelBuildError("Could not triangulate a cut boundary.") from exc

            def inside(point: np.ndarray) -> bool:
                x, y = point
                xi, yi = polygon_xy[:, 0], polygon_xy[:, 1]
                xj, yj = np.roll(xi, 1), np.roll(yi, 1)
                crossings = ((yi > y) != (yj > y)) & (
                    x < (xj - xi) * (y - yi) / (yj - yi + 1e-30) + xi
                )
                return bool(np.count_nonzero(crossings) % 2)

            faces: list[list[int]] = []
            for triangle in simplices:
                if not inside(polygon_xy[triangle].mean(axis=0)):
                    continue
                ids = np.asarray(loop_ids)[triangle].astype(int).tolist()
                points = vertices[ids]
                normal_up = np.dot(
                    np.cross(points[1] - points[0], points[2] - points[0]), target_normal
                ) > 0
                if normal_up == face_down:
                    ids[1], ids[2] = ids[2], ids[1]
                faces.append(ids)
            return faces

        # The horizontal cut loop becomes the model base. Other closed loops are
        # scan holes and are capped in their own best-fit plane.
        secondary_caps: list[list[int]] = []
        for secondary in loops:
            if np.array_equal(secondary, main_loop):
                continue
            # These are small scan holes, not the model outline. A local fan
            # uses every boundary edge exactly once and avoids global repair
            # algorithms touching nearby dental anatomy.
            secondary_caps.extend(
                [
                    [int(secondary[0]), int(secondary[index]), int(secondary[index + 1])]
                    for index in range(1, len(secondary) - 1)
                ]
            )

        bottom = top.copy()
        bottom[:, 2] = trim_height - base_height
        combined_vertices = np.vstack([np.asarray(source.vertices), bottom])
        bottom_ids = np.arange(
            len(source.vertices), len(source.vertices) + len(main_loop), dtype=np.int64
        )

        side_faces: list[list[int]] = []
        for i, top_id in enumerate(main_loop):
            j = (i + 1) % len(main_loop)
            next_top = int(main_loop[j])
            b0, b1 = int(bottom_ids[i]), int(bottom_ids[j])
            side_faces.extend([[int(top_id), b0, next_top], [next_top, b0, b1]])

        # Triangulate the actual concave cut outline.  A fan connected to the
        # average point would bridge the open centre of a horseshoe-shaped arch
        # and create the large false wedge seen in the preview.
        coordinates = np.ascontiguousarray(bottom[:, :2], dtype=np.float64)
        ring_ends = np.asarray([len(coordinates)], dtype=np.uint32)
        try:
            local_indices = mapbox_earcut.triangulate_float64(coordinates, ring_ends)
        except Exception as exc:
            raise ModelBuildError("Could not close the concave model base.") from exc
        if len(local_indices) < 3:
            raise ModelBuildError("The model base outline could not be triangulated.")

        # Earcut intentionally drops redundant collinear outline samples.  The
        # side wall still contains those samples, so expand every resulting
        # boundary chord back over the skipped vertices.  This preserves the
        # exact STL cut loop and prevents microscopic open seams.
        raw_triangles = np.asarray(local_indices, dtype=np.int64).reshape(-1, 3)
        local_triangles = [
            triangle.tolist()
            for triangle in raw_triangles
            if abs(
                (coordinates[triangle[1], 0] - coordinates[triangle[0], 0])
                * (coordinates[triangle[2], 1] - coordinates[triangle[0], 1])
                - (coordinates[triangle[1], 1] - coordinates[triangle[0], 1])
                * (coordinates[triangle[2], 0] - coordinates[triangle[0], 0])
            )
            > 1e-10
        ]
        used = {vertex for triangle in local_triangles for vertex in triangle}
        edge_owners: dict[tuple[int, int], list[int]] = {}
        for face_index, triangle in enumerate(local_triangles):
            for start, end in zip(triangle, triangle[1:] + triangle[:1]):
                edge_owners.setdefault(tuple(sorted((start, end))), []).append(face_index)

        replacements: dict[int, list[list[int]]] = {}
        vertex_count = len(coordinates)
        for (start, end), owners in edge_owners.items():
            if len(owners) != 1:
                continue

            def forward_path(first: int, last: int) -> list[int]:
                path = [first]
                while path[-1] != last:
                    path.append((path[-1] + 1) % vertex_count)
                return path

            paths = (forward_path(start, end), forward_path(end, start))
            expanded = next(
                (path for path in paths if len(path) > 2 and not (set(path[1:-1]) & used)),
                None,
            )
            if expanded is None:
                continue
            face_index = owners[0]
            triangle = local_triangles[face_index]
            opposite = next(vertex for vertex in triangle if vertex not in (start, end))
            replacements[face_index] = [
                [opposite, expanded[index], expanded[index + 1]]
                for index in range(len(expanded) - 1)
            ]

        if replacements:
            local_triangles = [
                replacement
                for face_index, triangle in enumerate(local_triangles)
                for replacement in replacements.get(face_index, [triangle])
            ]

        bottom_faces: list[list[int]] = []
        for triangle in local_triangles:
            ids = np.asarray(bottom_ids)[triangle].astype(int).tolist()
            points = combined_vertices[ids]
            normal_up = np.cross(
                points[1] - points[0], points[2] - points[0]
            )[2] > 0
            if normal_up:
                ids[1], ids[2] = ids[2], ids[1]
            bottom_faces.append(ids)

        combined_vertices, side_faces = _refine_wall_height(combined_vertices, side_faces)
        face_groups = [np.asarray(source.faces), side_faces, np.asarray(bottom_faces)]
        if secondary_caps:
            face_groups.insert(1, np.asarray(secondary_caps))
        result = trimesh.Trimesh(
            vertices=combined_vertices,
            faces=np.vstack(face_groups),
            process=False,
        )
        if result.is_watertight and result.is_winding_consistent:
            return result
        result.merge_vertices(digits_vertex=7)
        result.update_faces(result.nondegenerate_faces(height=1e-8))
        result.update_faces(result.unique_faces())
        result.remove_unreferenced_vertices()
        trimesh.repair.fill_holes(result)
        result = _close_boundary_wedges(result)
        result = _close_short_boundary_chains(result)
        parts = result.split(only_watertight=False)
        if len(parts) > 1:
            result = max(parts, key=lambda part: len(part.faces))
            result.remove_unreferenced_vertices()
        for _ in range(3):
            small_caps = [
                [int(loop[0]), int(loop[index]), int(loop[index + 1])]
                for loop in _boundary_loops(result)
                if len(loop) <= 64
                for index in range(1, len(loop) - 1)
            ]
            if not small_caps:
                break
            result = trimesh.Trimesh(
                vertices=np.asarray(result.vertices),
                faces=np.vstack([np.asarray(result.faces), np.asarray(small_caps)]),
                process=False,
            )
            result.merge_vertices(digits_vertex=7)
            result.remove_unreferenced_vertices()
        trimesh.repair.fix_normals(result, multibody=True)
        return result

    def add_full_base(
        self, source: trimesh.Trimesh, trim_height: float, base_height: float
    ) -> trimesh.Trimesh:
        """Build a solid full footprint, closing the centre of a U-shaped arch."""
        loops = _boundary_loops(source)
        planar_loops = [
            loop
            for loop in loops
            if float(np.ptp(np.asarray(source.vertices[loop])[:, 2])) < 1e-4
        ]
        if not planar_loops:
            raise ModelBuildError("No horizontal base outline was found at the cut plane.")
        main_loop = max(
            planar_loops, key=lambda item: abs(_signed_area_xy(source.vertices[item]))
        )
        top = np.asarray(source.vertices[main_loop], dtype=float)
        if len(top) < 3:
            raise ModelBuildError("The detected trim boundary is degenerate.")

        footprint = Polygon(top[:, :2])
        if not footprint.is_valid:
            footprint = footprint.buffer(0)
        if footprint.is_empty:
            raise ModelBuildError("Could not create a full base footprint.")
        if footprint.geom_type == "MultiPolygon":
            footprint = max(footprint.geoms, key=lambda geometry: geometry.area)

        # A tiny outward margin keeps the source trim loop strictly inside the
        # full outline. This lets the top plate stitch to every scan boundary
        # edge while the convex footprint bridges the centre of the arch.
        outer_polygon = footprint.convex_hull.buffer(0.15, join_style=2)
        outer_xy = np.asarray(outer_polygon.exterior.coords[:-1], dtype=float)
        if len(outer_xy) < 3:
            raise ModelBuildError("Could not create the outer full-base outline.")

        source_vertices = np.asarray(source.vertices, dtype=float)
        outer_top = np.column_stack(
            [outer_xy, np.full(len(outer_xy), float(trim_height))]
        )
        outer_bottom = outer_top.copy()
        outer_bottom[:, 2] = float(trim_height - base_height)
        vertices = np.vstack([source_vertices, outer_top, outer_bottom])
        outer_top_ids = np.arange(
            len(source_vertices), len(source_vertices) + len(outer_xy), dtype=np.int64
        )
        outer_bottom_ids = outer_top_ids + len(outer_xy)

        try:
            bottom_local = mapbox_earcut.triangulate_float64(
                np.ascontiguousarray(outer_xy, dtype=np.float64),
                np.asarray([len(outer_xy)], dtype=np.uint32),
            )
        except Exception as exc:
            raise ModelBuildError("Could not triangulate the full model base.") from exc
        if len(bottom_local) < 3:
            raise ModelBuildError("The full model base outline could not be triangulated.")

        # GEOS triangulation preserves every vertex of both rings. Filtering
        # triangles by the actual difference polygon gives a constrained top
        # plate whose inner edges match the scan boundary one-for-one.
        top_region = outer_polygon.difference(footprint)
        coordinate_ids: dict[tuple[float, float], int] = {}
        for coordinate, vertex_id in zip(outer_xy, outer_top_ids):
            coordinate_ids[(round(float(coordinate[0]), 8), round(float(coordinate[1]), 8))] = int(vertex_id)
        for coordinate, vertex_id in zip(top[:, :2], main_loop):
            coordinate_ids[(round(float(coordinate[0]), 8), round(float(coordinate[1]), 8))] = int(vertex_id)
        lookup_coordinates = np.vstack([outer_xy, top[:, :2]])
        lookup_ids = np.concatenate([outer_top_ids, np.asarray(main_loop, dtype=np.int64)])

        top_faces: list[list[int]] = []
        for triangle_polygon in shapely_triangulate(top_region):
            if not top_region.covers(triangle_polygon):
                continue
            triangle_xy = np.asarray(triangle_polygon.exterior.coords[:3], dtype=float)
            ids: list[int] = []
            for coordinate in triangle_xy:
                key = (round(float(coordinate[0]), 8), round(float(coordinate[1]), 8))
                vertex_id = coordinate_ids.get(key)
                if vertex_id is None:
                    nearest = int(np.argmin(np.linalg.norm(lookup_coordinates - coordinate, axis=1)))
                    vertex_id = int(lookup_ids[nearest])
                ids.append(vertex_id)
            points = vertices[ids]
            if np.cross(points[1] - points[0], points[2] - points[0])[2] < 0:
                ids[1], ids[2] = ids[2], ids[1]
            top_faces.append(ids)
        if not top_faces:
            raise ModelBuildError("Could not create the top surface of the full base.")
        bottom_faces: list[list[int]] = []
        for triangle in np.asarray(bottom_local, dtype=np.int64).reshape(-1, 3):
            ids = outer_bottom_ids[np.asarray(triangle, dtype=np.int64)].astype(int).tolist()
            points = vertices[ids]
            if np.cross(points[1] - points[0], points[2] - points[0])[2] > 0:
                ids[1], ids[2] = ids[2], ids[1]
            bottom_faces.append(ids)

        side_faces: list[list[int]] = []
        for index, top_id in enumerate(outer_top_ids):
            nxt = (index + 1) % len(outer_top_ids)
            next_top = int(outer_top_ids[nxt])
            bottom_id = int(outer_bottom_ids[index])
            next_bottom = int(outer_bottom_ids[nxt])
            side_faces.extend(
                [[int(top_id), bottom_id, next_top], [next_top, bottom_id, next_bottom]]
            )

        secondary_caps = [
            [int(loop[0]), int(loop[index]), int(loop[index + 1])]
            for loop in loops
            if not np.array_equal(loop, main_loop)
            for index in range(1, len(loop) - 1)
        ]
        vertices, side_faces = _refine_wall_height(vertices, side_faces)
        face_groups = [np.asarray(source.faces, dtype=np.int64)]
        for group in (secondary_caps, top_faces, side_faces, bottom_faces):
            if len(group):
                face_groups.append(np.asarray(group, dtype=np.int64))
        result = trimesh.Trimesh(
            vertices=vertices,
            faces=np.vstack(face_groups),
            process=False,
        )
        if result.is_watertight and result.is_winding_consistent:
            return result
        result.merge_vertices(digits_vertex=7)
        result.update_faces(result.nondegenerate_faces(height=1e-8))
        result.update_faces(result.unique_faces())
        result.remove_unreferenced_vertices()
        trimesh.repair.fill_holes(result)
        result = _close_boundary_wedges(result)
        result = _close_short_boundary_chains(result)
        for _ in range(3):
            small_caps = [
                [int(loop[0]), int(loop[index]), int(loop[index + 1])]
                for loop in _boundary_loops(result)
                if len(loop) <= 64
                for index in range(1, len(loop) - 1)
            ]
            if not small_caps:
                break
            result = trimesh.Trimesh(
                vertices=np.asarray(result.vertices),
                faces=np.vstack([np.asarray(result.faces), np.asarray(small_caps)]),
                process=False,
            )
            result.merge_vertices(digits_vertex=7)
            result.remove_unreferenced_vertices()
        trimesh.repair.fix_normals(result, multibody=True)
        return result

    def add_hollow_base(
        self,
        source: trimesh.Trimesh,
        trim_height: float,
        base_height: float,
        wall_thickness: float,
    ) -> trimesh.Trimesh:
        """Create a smooth open-bottom shell using a volumetric offset."""
        loops = _boundary_loops(source)
        planar_loops = [
            loop for loop in loops
            if float(np.ptp(np.asarray(source.vertices[loop])[:, 2])) < 1e-4
        ]
        if not planar_loops:
            raise ModelBuildError("No horizontal trim outline was found for Hollow.")
        main_loop = max(
            planar_loops, key=lambda item: abs(_signed_area_xy(source.vertices[item]))
        )

        # Close small scan holes before remeshing. A gently raised centroid
        # avoids the long flat fan that previously produced star artifacts.
        source_vertices = np.asarray(source.vertices, dtype=float)
        source_faces = np.asarray(source.faces, dtype=np.int64)
        directed_edges = {
            (int(face[index]), int(face[(index + 1) % 3]))
            for face in source_faces for index in range(3)
        }
        source_normals = np.asarray(source.vertex_normals, dtype=float)
        cap_vertices: list[np.ndarray] = []
        cap_faces: list[list[int]] = []
        for loop in loops:
            if np.array_equal(loop, main_loop):
                continue
            points = source_vertices[loop]
            center = points.mean(axis=0)
            average_normal = source_normals[loop].mean(axis=0)
            normal_length = float(np.linalg.norm(average_normal))
            if normal_length > 1e-8:
                average_normal /= normal_length
                radius = float(np.mean(np.linalg.norm(points - center, axis=1)))
                center += average_normal * min(radius * 0.15, 0.4)
            center_id = len(source_vertices) + len(cap_vertices)
            cap_vertices.append(center)
            for index, first_id in enumerate(loop):
                first_id = int(first_id)
                second_id = int(loop[(index + 1) % len(loop)])
                if (first_id, second_id) in directed_edges:
                    cap_faces.append([second_id, first_id, center_id])
                else:
                    cap_faces.append([first_id, second_id, center_id])

        prepared_vertices = (
            np.vstack([source_vertices, np.asarray(cap_vertices, dtype=float)])
            if cap_vertices else source_vertices.copy()
        )
        prepared_faces = (
            np.vstack([source_faces, np.asarray(cap_faces, dtype=np.int64)])
            if cap_faces else source_faces.copy()
        )
        prepared = trimesh.Trimesh(
            vertices=prepared_vertices, faces=prepared_faces, process=False
        )

        # Remove only microscopic folded lobes from the horizontal cut edge.
        # Projecting those boundary samples onto the dominant valid outline
        # repairs the real mesh boundary before any wall zippering is attempted.
        prepared_outline = Polygon(prepared_vertices[main_loop, :2])
        if not prepared_outline.is_valid:
            valid_geometry = make_valid(prepared_outline)
            valid_parts: list[Polygon] = []
            pending = [valid_geometry]
            while pending:
                geometry = pending.pop()
                if geometry.geom_type == "Polygon":
                    valid_parts.append(geometry)
                elif hasattr(geometry, "geoms"):
                    pending.extend(geometry.geoms)
            valid_parts.sort(key=lambda polygon: polygon.area, reverse=True)
            if valid_parts:
                dominant_polygon = valid_parts[0]
                discarded_area = sum(
                    polygon.area for polygon in valid_parts[1:]
                )
                if (
                    dominant_polygon.area > 1e-8
                    and discarded_area <= dominant_polygon.area * 0.001
                ):
                    exterior = dominant_polygon.exterior
                    repaired_boundary = np.asarray(
                        [
                            exterior.interpolate(
                                exterior.project(Point(float(x), float(y)))
                            ).coords[0]
                            for x, y in prepared_vertices[main_loop, :2]
                        ],
                        dtype=float,
                    )
                    prepared_vertices[main_loop, :2] = repaired_boundary
                    prepared = trimesh.Trimesh(
                        vertices=prepared_vertices,
                        faces=prepared_faces,
                        process=False,
                    )
                    prepared.merge_vertices(digits_vertex=7)
                    prepared.update_faces(
                        prepared.nondegenerate_faces(height=1e-9)
                    )
                    prepared.update_faces(prepared.unique_faces())
                    prepared.remove_unreferenced_vertices()
                    if not prepared.is_winding_consistent:
                        trimesh.repair.fix_winding(prepared)
                    prepared = _close_microscopic_boundary_cycles(prepared)
                    if not prepared.is_winding_consistent:
                        trimesh.repair.fix_winding(prepared)
                    prepared_vertices = np.asarray(
                        prepared.vertices, dtype=float
                    ).copy()
                    prepared_faces = np.asarray(
                        prepared.faces, dtype=np.int64
                    ).copy()
                    repaired_loops = _boundary_loops(prepared)
                    repaired_planar = [
                        loop
                        for loop in repaired_loops
                        if float(
                            np.ptp(prepared_vertices[loop, 2])
                        )
                        < 1e-4
                    ]
                    if repaired_planar:
                        main_loop = max(
                            repaired_planar,
                            key=lambda loop: abs(
                                _signed_area_xy(prepared_vertices[loop])
                            ),
                        )

        # Build the closed construction volume from a lightweight proxy first.
        # The full-resolution prepared mesh is retained untouched for output.
        self.progress("Preparing fast Hollow proxy", 76)
        construction_source = prepared
        if len(prepared_faces) > 100_000:
            prepared_packed = np.column_stack(
                [np.full(len(prepared_faces), 3, dtype=np.int64), prepared_faces]
            ).ravel()
            prepared_poly = pv.PolyData(prepared_vertices, prepared_packed).triangulate()
            reduction = 1.0 - 100_000.0 / float(len(prepared_faces))
            proxy_poly = prepared_poly.decimate_pro(
                reduction,
                preserve_topology=True,
                boundary_vertex_deletion=False,
            ).triangulate()
            proxy_faces = np.asarray(proxy_poly.faces, dtype=np.int64).reshape((-1, 4))
            construction_source = trimesh.Trimesh(
                vertices=np.asarray(proxy_poly.points, dtype=float),
                faces=proxy_faces[:, 1:4],
                process=False,
            )

        self.progress("Building hollow volume", 78)
        # Build one millimetre below the requested model height. The completed
        # shell is cut back to the exact final plane later, so irregular zipper
        # triangles never become part of the printable bottom edge.
        bottom_overshoot = 1.0
        final_bottom_level = float(trim_height - base_height)
        construction_bottom_level = final_bottom_level - bottom_overshoot
        solid = self.add_horseshoe_base(
            construction_source, trim_height, base_height + bottom_overshoot
        )
        if not solid.is_watertight:
            trimesh.repair.fill_holes(solid)
        if not solid.is_watertight:
            # A microscopic folded cut edge can make the original construction
            # outline self-intersect. Build only the cavity proxy from a higher,
            # valid section; the final exterior still uses the untouched scan.
            construction_z = np.asarray(construction_source.vertices)[:, 2]
            relief = max(float(np.ptp(construction_z)), 1.0)
            safe_solid: trimesh.Trimesh | None = None
            for fraction in (0.15, 0.30, 0.45, 0.60, 0.72):
                safe_height = min(
                    trim_height + relief * fraction,
                    float(np.max(construction_z)) - 1.0,
                )
                if safe_height <= trim_height + 0.25:
                    continue
                safe_source = self.trim(construction_source, safe_height)
                safe_loops = _boundary_loops(safe_source)
                safe_planar = [
                    loop
                    for loop in safe_loops
                    if float(
                        np.ptp(np.asarray(safe_source.vertices[loop])[:, 2])
                    )
                    < 1e-4
                ]
                if not safe_planar:
                    continue
                safe_main = max(
                    safe_planar,
                    key=lambda loop: abs(
                        _signed_area_xy(safe_source.vertices[loop])
                    ),
                )
                if not Polygon(safe_source.vertices[safe_main, :2]).is_valid:
                    continue
                candidate_solid = self.add_horseshoe_base(
                    safe_source,
                    safe_height,
                    safe_height - construction_bottom_level,
                )
                if not candidate_solid.is_watertight:
                    trimesh.repair.fill_holes(candidate_solid)
                if candidate_solid.is_watertight:
                    safe_solid = candidate_solid
                    break
            if safe_solid is None:
                raise ModelBuildError(
                    "The scan cut outline intersects itself and no safe Hollow "
                    "construction section was found."
                )
            solid = safe_solid

        # A 0.50 mm field is sufficient for the smoothed inner wall. Dental
        # anatomy is not voxelized and therefore keeps its original resolution.
        pitch = 0.50
        estimated_shape = np.ceil(np.asarray(solid.extents) / pitch).astype(int) + 5
        estimated_cells = int(np.prod(estimated_shape))
        if estimated_cells > 3_000_000:
            pitch *= (estimated_cells / 3_000_000.0) ** (1.0 / 3.0)
        pitch = float(min(max(pitch, 0.50), 0.65))

        self.progress("Voxelizing inner cavity", 81)
        voxel_grid = solid.voxelized(pitch).fill()
        occupied = np.asarray(voxel_grid.matrix, dtype=bool)
        if not occupied.any():
            raise ModelBuildError("The Hollow volume is empty.")

        self.progress("Creating inner wall", 84)
        distance = distance_transform_edt(occupied, sampling=pitch)
        core = occupied & (distance >= float(wall_thickness))
        if not core.any():
            raise ModelBuildError(
                "Wall thickness is too large for this model. Reduce Wall thickness."
            )
        # Preserve the complete arch cavity. A thick erosion can split a narrow
        # anterior bridge into two similarly-sized halves; keeping only the
        # largest component would silently fill half of the model. Relax the
        # requested thickness in small steps until all substantial components
        # reconnect. Tiny isolated voxel specks are still discarded.
        effective_wall_thickness = float(wall_thickness)
        core_labels, component_count = label_components(core)
        if component_count > 1:
            component_sizes = np.bincount(core_labels.ravel())
            component_sizes[0] = 0
            largest_size = int(component_sizes.max())
            substantial = np.flatnonzero(
                component_sizes >= max(8, int(largest_size * 0.15))
            )
            if len(substantial) <= 1:
                core = core_labels == int(np.argmax(component_sizes))
            else:
                minimum_wall = max(
                    0.8,
                    float(wall_thickness) * 0.75,
                    float(wall_thickness) - 1.0,
                )
                connected_core: np.ndarray | None = None
                step = max(pitch * 0.5, 0.2)
                candidate_wall = float(wall_thickness) - step
                while candidate_wall >= minimum_wall - 1e-9:
                    relaxed = occupied & (distance >= candidate_wall)
                    relaxed_labels, _ = label_components(relaxed)
                    mapped_labels: list[int] = []
                    for component_label in substantial:
                        component_voxels = core_labels == int(component_label)
                        labels_here = relaxed_labels[component_voxels]
                        labels_here = labels_here[labels_here > 0]
                        if not len(labels_here):
                            mapped_labels = []
                            break
                        mapped_labels.append(int(labels_here[0]))
                    if (
                        mapped_labels
                        and len(set(mapped_labels)) == 1
                        and mapped_labels[0] > 0
                    ):
                        connected_core = relaxed_labels == mapped_labels[0]
                        effective_wall_thickness = candidate_wall
                        break
                    candidate_wall -= step
                if connected_core is None:
                    raise ModelBuildError(
                        "Wall thickness splits the Hollow cavity. Reduce Wall thickness."
                    )
                core = connected_core

        z_indices = np.arange(occupied.shape[2], dtype=np.int32)[None, None, :]
        highest_core = np.where(core, z_indices, -1).max(axis=2)
        cavity = occupied & (highest_core[:, :, None] >= 0) & (
            z_indices <= highest_core[:, :, None]
        )
        if not cavity.any():
            raise ModelBuildError("Could not create the Hollow cavity.")

        self.progress("Smoothing inner wall", 87)
        padded = np.pad(cavity, 1, mode="constant", constant_values=False)
        origin = np.asarray(voxel_grid.transform[:3, 3], dtype=float) - pitch
        image = pv.ImageData(
            dimensions=tuple(int(value) for value in padded.shape),
            spacing=(pitch, pitch, pitch),
            origin=tuple(float(value) for value in origin),
        )
        image.point_data["inside"] = padded.astype(np.uint8).ravel(order="F")
        inner_surface = image.contour([0.5], scalars="inside").triangulate()
        if inner_surface.n_points == 0 or inner_surface.n_cells == 0:
            raise ModelBuildError("Could not extract the Hollow inner wall.")
        inner_surface = inner_surface.smooth_taubin(
            n_iter=20,
            pass_band=0.09,
            boundary_smoothing=True,
            feature_smoothing=False,
        ).triangulate()

        inner_points = np.asarray(inner_surface.points, dtype=float)
        inner_packed = np.asarray(inner_surface.faces, dtype=np.int64).reshape((-1, 4))
        inner_triangles = inner_packed[:, 1:4]
        # Remove only the artificial lid produced where the cavity meets the
        # bottom of the voxel grid. The remaining boundary is the inner rim.
        bottom_lid = np.all(
            inner_points[inner_triangles, 2]
            <= construction_bottom_level + pitch * 0.85,
            axis=1,
        )
        inner = trimesh.Trimesh(
            vertices=inner_points,
            faces=inner_triangles[~bottom_lid],
            process=False,
        )
        inner.remove_unreferenced_vertices()
        self.progress("Connecting Hollow walls", 89)
        inner_loops = _boundary_loops(inner)
        if not inner_loops:
            raise ModelBuildError("Could not open the underside of the Hollow cavity.")
        inner_loop = max(
            inner_loops, key=lambda item: abs(_signed_area_xy(inner.vertices[item]))
        ).copy()
        inner_vertices = np.asarray(inner.vertices, dtype=float).copy()
        inner_vertices[inner_loop, 2] = construction_bottom_level
        inner_faces = np.asarray(inner.faces, dtype=np.int64)

        # Match both bottom loops before zippering them into a flat annular rim.
        outer_loop = main_loop.copy()
        outer_xy = prepared_vertices[outer_loop, :2]
        # Some scans contain a microscopic folded lobe at the cut plane. The
        # raw loop then self-intersects and resampling it can send rim triangles
        # across the whole arch. Use the dominant valid polygon only as the
        # generated rim reference while retaining the original scan vertices.
        outer_reference_xy = outer_xy
        raw_outer_polygon = Polygon(outer_xy)
        if not raw_outer_polygon.is_valid:
            valid_geometry = make_valid(raw_outer_polygon)
            valid_parts: list[Polygon] = []
            pending = [valid_geometry]
            while pending:
                geometry = pending.pop()
                if geometry.geom_type == "Polygon":
                    valid_parts.append(geometry)
                elif hasattr(geometry, "geoms"):
                    pending.extend(geometry.geoms)
            if not valid_parts:
                raise ModelBuildError(
                    "The Hollow cut outline intersects itself and cannot be repaired."
                )
            valid_parts.sort(key=lambda polygon: polygon.area, reverse=True)
            dominant_polygon = valid_parts[0]
            discarded_area = sum(polygon.area for polygon in valid_parts[1:])
            if (
                dominant_polygon.area <= 1e-8
                or discarded_area > dominant_polygon.area * 0.001
            ):
                raise ModelBuildError(
                    "The Hollow cut outline has a significant self-intersection. "
                    "Raise Cut line or remove the folded scan edge with Brush/Lasso."
                )
            outer_reference_xy = np.asarray(
                dominant_polygon.exterior.coords[:-1], dtype=float
            )
            if np.sign(_signed_area_xy(outer_reference_xy)) != np.sign(
                _signed_area_xy(outer_xy)
            ):
                outer_reference_xy = outer_reference_xy[::-1]

        inner_xy = inner_vertices[inner_loop, :2]
        if np.sign(_signed_area_xy(outer_reference_xy)) != np.sign(
            _signed_area_xy(inner_xy)
        ):
            inner_loop = inner_loop[::-1]
            inner_xy = inner_xy[::-1]
        def resample_closed_loop(points: np.ndarray, count: int = 128) -> np.ndarray:
            segment_lengths = np.linalg.norm(
                np.roll(points, -1, axis=0) - points, axis=1
            )
            total = float(np.sum(segment_lengths))
            if total <= 1e-8:
                raise ModelBuildError("The Hollow rim loop is degenerate.")
            breaks = np.concatenate([[0.0], np.cumsum(segment_lengths)]) / total
            targets = np.arange(count, dtype=float) / float(count)
            segment_ids = np.searchsorted(breaks, targets, side="right") - 1
            segment_ids = np.clip(segment_ids, 0, len(points) - 1)
            local = (targets - breaks[segment_ids]) / np.maximum(
                breaks[segment_ids + 1] - breaks[segment_ids], 1e-12
            )
            return points[segment_ids] + local[:, None] * (
                points[(segment_ids + 1) % len(points)] - points[segment_ids]
            )

        # A nearest-point start is ambiguous on a U-shaped arch and can pair
        # opposite arms. Align the complete closed curves cyclically instead.
        sample_count = 128
        outer_samples = resample_closed_loop(outer_reference_xy, sample_count)
        inner_samples = resample_closed_loop(inner_xy, sample_count)
        alignment_scores = np.asarray(
            [
                np.median(
                    np.linalg.norm(
                        outer_samples - np.roll(inner_samples, shift, axis=0),
                        axis=1,
                    )
                )
                for shift in range(sample_count)
            ]
        )
        best_shift = int(np.argmin(alignment_scores))
        start_fraction = ((-best_shift) % sample_count) / float(sample_count)
        inner_segment_lengths = np.linalg.norm(
            np.roll(inner_xy, -1, axis=0) - inner_xy, axis=1
        )
        inner_vertex_fractions = np.concatenate(
            [[0.0], np.cumsum(inner_segment_lengths[:-1])]
        ) / max(float(np.sum(inner_segment_lengths)), 1e-12)
        circular_delta = np.abs(inner_vertex_fractions - start_fraction)
        circular_delta = np.minimum(circular_delta, 1.0 - circular_delta)
        start_index = int(np.argmin(circular_delta))
        inner_loop = np.roll(inner_loop, -start_index)
        inner_xy = np.roll(inner_xy, -start_index, axis=0)

        # Resample both bottom contours uniformly. The raw scan boundary and
        # voxel cavity can differ by thousands of unevenly spaced vertices;
        # connecting those lists directly creates long crossing triangles.
        outer_perimeter = float(
            np.sum(
                np.linalg.norm(
                    np.roll(outer_reference_xy, -1, axis=0)
                    - outer_reference_xy,
                    axis=1,
                )
            )
        )
        inner_perimeter = float(
            np.sum(np.linalg.norm(np.roll(inner_xy, -1, axis=0) - inner_xy, axis=1))
        )
        ring_count = int(
            np.clip(np.ceil(max(outer_perimeter, inner_perimeter) / 0.55), 192, 768)
        )
        outer_ring_xy = resample_closed_loop(outer_reference_xy, ring_count)

        # Offset each uniformly sampled outer point along the local inward
        # normal. Unlike a polygon buffer, this preserves one-to-one cyclic
        # correspondence even at the two narrow posterior ends of a U arch.
        tangent_step = max(2, ring_count // 192)
        tangents = (
            np.roll(outer_ring_xy, -tangent_step, axis=0)
            - np.roll(outer_ring_xy, tangent_step, axis=0)
        )
        tangent_lengths = np.linalg.norm(tangents, axis=1)
        if np.any(tangent_lengths <= 1e-8):
            raise ModelBuildError("The Hollow outside rim contains a degenerate segment.")
        tangents /= tangent_lengths[:, None]
        left_normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
        inward_normals = (
            left_normals
            if _signed_area_xy(outer_ring_xy) > 0.0
            else -left_normals
        )
        # Average neighbouring normals to round the build-plane edge without
        # moving or smoothing any dental anatomy.
        for _ in range(3):
            inward_normals = (
                np.roll(inward_normals, 1, axis=0)
                + 2.0 * inward_normals
                + np.roll(inward_normals, -1, axis=0)
            ) / 4.0
            inward_normals /= np.maximum(
                np.linalg.norm(inward_normals, axis=1)[:, None], 1e-12
            )
        inner_ring_xy = outer_ring_xy + float(wall_thickness) * inward_normals
        wall_spans = np.linalg.norm(outer_ring_xy - inner_ring_xy, axis=1)
        if not np.all(np.isfinite(inner_ring_xy)) or float(
            np.max(np.abs(wall_spans - float(wall_thickness)))
        ) > 0.05:
            raise ModelBuildError("Could not create a uniform Hollow bottom rim.")
        outer_bottom = np.column_stack(
            [outer_ring_xy, np.full(ring_count, construction_bottom_level)]
        )
        inner_bottom = np.column_stack(
            [inner_ring_xy, np.full(ring_count, construction_bottom_level)]
        )
        prepared_count = len(prepared_vertices)
        inner_offset = prepared_count
        outer_ring_offset = inner_offset + len(inner_vertices)
        inner_ring_offset = outer_ring_offset + ring_count
        outer_bottom_ids = np.arange(
            outer_ring_offset, outer_ring_offset + ring_count, dtype=np.int64
        )
        inner_bottom_ids = np.arange(
            inner_ring_offset, inner_ring_offset + ring_count, dtype=np.int64
        )
        inner_global_loop = inner_loop + inner_offset
        vertices = np.vstack(
            [prepared_vertices, inner_vertices, outer_bottom, inner_bottom]
        )

        def normalized_breaks(points: np.ndarray) -> np.ndarray:
            lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
            total = float(np.sum(lengths))
            if total <= 1e-8:
                raise ModelBuildError("The Hollow bottom rim is degenerate.")
            return np.concatenate([[0.0], np.cumsum(lengths) / total])

        def zipper_faces(
            first_ids: np.ndarray,
            first_points: np.ndarray,
            second_ids: np.ndarray,
            second_points: np.ndarray,
        ) -> list[list[int]]:
            first_breaks = normalized_breaks(first_points)
            second_breaks = normalized_breaks(second_points)
            faces: list[list[int]] = []
            first_index = 0
            second_index = 0
            while first_index < len(first_ids) or second_index < len(second_ids):
                next_first = (
                    first_breaks[first_index + 1]
                    if first_index < len(first_ids)
                    else float("inf")
                )
                next_second = (
                    second_breaks[second_index + 1]
                    if second_index < len(second_ids)
                    else float("inf")
                )
                first_id = int(first_ids[first_index % len(first_ids)])
                second_id = int(second_ids[second_index % len(second_ids)])
                if next_first <= next_second:
                    faces.append(
                        [
                            first_id,
                            int(first_ids[(first_index + 1) % len(first_ids)]),
                            second_id,
                        ]
                    )
                    first_index += 1
                else:
                    faces.append(
                        [
                            first_id,
                            int(second_ids[(second_index + 1) % len(second_ids)]),
                            second_id,
                        ]
                    )
                    second_index += 1
            return faces

        outer_side_faces = zipper_faces(
            outer_loop,
            outer_xy,
            outer_bottom_ids,
            outer_ring_xy,
        )
        inner_lower_faces = zipper_faces(
            inner_global_loop,
            inner_xy,
            inner_bottom_ids,
            inner_ring_xy,
        )
        vertices, outer_side_faces = _refine_wall_height(vertices, outer_side_faces)
        side_faces = np.vstack((outer_side_faces, inner_lower_faces))

        # Equal sampling makes the printable bottom a simple quad strip with no
        # ambiguous correspondence and no triangles spanning across the arch.
        rim_faces: list[list[int]] = []
        for index in range(ring_count):
            nxt = (index + 1) % ring_count
            triangles = [
                [
                    int(outer_bottom_ids[index]),
                    int(outer_bottom_ids[nxt]),
                    int(inner_bottom_ids[index]),
                ],
                [
                    int(outer_bottom_ids[nxt]),
                    int(inner_bottom_ids[nxt]),
                    int(inner_bottom_ids[index]),
                ],
            ]
            for triangle in triangles:
                points = vertices[triangle]
                if np.cross(points[1] - points[0], points[2] - points[0])[2] > 0:
                    triangle[1], triangle[2] = triangle[2], triangle[1]
                rim_faces.append(triangle)

        rim_array = np.asarray(rim_faces, dtype=np.int64)
        rim_triangles = vertices[rim_array]
        rim_edge_lengths = np.concatenate(
            [
                np.linalg.norm(rim_triangles[:, 1] - rim_triangles[:, 0], axis=1),
                np.linalg.norm(rim_triangles[:, 2] - rim_triangles[:, 1], axis=1),
                np.linalg.norm(rim_triangles[:, 0] - rim_triangles[:, 2], axis=1),
            ]
        )
        if float(np.percentile(rim_edge_lengths, 99.0)) > 8.0:
            raise ModelBuildError(
                "The Hollow resampled bottom rim is not safe to export."
            )
        inner_global_faces = inner_faces + inner_offset
        generated_groups = [
            inner_global_faces,
            np.asarray(side_faces, dtype=np.int64),
            rim_array,
        ]
        generated_counts = [len(group) for group in generated_groups]
        generated_faces = np.vstack(generated_groups)

        # Repair winding only on the generated cavity/walls. The original scan
        # is already consistent and is far larger; traversing it added almost a
        # minute on TestScan1 without changing its geometry.
        self.progress("Orienting Hollow walls", 90)
        generated_mesh = trimesh.Trimesh(
            vertices=vertices, faces=generated_faces, process=False
        )
        if not generated_mesh.is_winding_consistent:
            trimesh.repair.fix_winding(generated_mesh)
        generated_faces = np.asarray(generated_mesh.faces, dtype=np.int64)

        def boundary_direction(
            faces: np.ndarray, first_id: int, second_id: int
        ) -> int:
            candidates = faces[
                np.any(faces == first_id, axis=1)
                & np.any(faces == second_id, axis=1)
            ]
            for face in candidates:
                for edge_index in range(3):
                    first = int(face[edge_index])
                    second = int(face[(edge_index + 1) % 3])
                    if first == first_id and second == second_id:
                        return 1
                    if first == second_id and second == first_id:
                        return -1
            return 0

        seam_first = int(outer_loop[0])
        seam_second = int(outer_loop[1])
        source_direction = boundary_direction(
            prepared_faces, seam_first, seam_second
        )
        generated_direction = boundary_direction(
            generated_faces, seam_first, seam_second
        )
        if source_direction != 0 and source_direction == generated_direction:
            generated_faces = generated_faces[:, ::-1]

        split_at = np.cumsum(generated_counts)[:-1]
        fixed_generated_groups = np.split(generated_faces, split_at)
        face_groups = [prepared_faces, *fixed_generated_groups]
        result = trimesh.Trimesh(
            vertices=vertices,
            faces=np.vstack(face_groups),
            process=False,
        )
        if not result.is_winding_consistent:
            # Rare fallback for an unusual seam. Correctness in slicers takes
            # priority, but ordinary scans use the much faster generated-only
            # repair above.
            self.progress("Repairing Hollow orientation", 91)
            trimesh.repair.fix_winding(result)
        if not result.is_winding_consistent or not result.is_watertight:
            raise ModelBuildError(
                "The Hollow shell could not be closed consistently. "
                "The model was not exported as a false solid."
            )

        # The construction rim deliberately sits below the requested model
        # height. Keep only the geometry above the exact final plane, without
        # asking VTK to create partial cap faces. The general contour hierarchy
        # below is the sole owner of the printable bottom surface.
        self.progress("Finishing Hollow bottom", 92)
        result_faces = np.asarray(result.faces, dtype=np.int64)
        result_packed = np.column_stack(
            [np.full(len(result_faces), 3, dtype=np.int64), result_faces]
        ).ravel()
        result_surface = pv.PolyData(
            np.asarray(result.vertices, dtype=float), result_packed
        ).triangulate()
        try:
            finished_surface = result_surface.clip(
                normal=(0.0, 0.0, 1.0),
                origin=(0.0, 0.0, final_bottom_level),
                invert=False,
            ).triangulate().clean()
        except Exception as exc:
            raise ModelBuildError(
                "Could not make and close the final Hollow bottom cut."
            ) from exc
        if finished_surface.n_points == 0 or finished_surface.n_cells < 4:
            raise ModelBuildError("The final Hollow bottom cut is empty.")
        finished_packed = np.asarray(
            finished_surface.faces, dtype=np.int64
        ).reshape((-1, 4))
        if np.any(finished_packed[:, 0] != 3):
            raise ModelBuildError("The final Hollow bottom is not triangulated.")
        result = trimesh.Trimesh(
            vertices=np.asarray(finished_surface.points, dtype=float),
            faces=finished_packed[:, 1:4],
            process=False,
        )
        result.remove_unreferenced_vertices()
        # Closed-surface clipping can leave duplicate cut vertices or a handful
        # of zero-area cap triangles on dense scans. Repair only those local
        # defects; fill_holes in trimesh is limited to triangle/quad holes and
        # therefore cannot cap the large Hollow cavity.
        result.merge_vertices(digits_vertex=7)
        result.update_faces(result.unique_faces())
        result.update_faces(result.nondegenerate_faces(height=1e-9))
        result.remove_unreferenced_vertices()
        if not result.is_watertight:
            initial_open_loops = _boundary_loops(result)
            initial_planar_loops = [
                loop
                for loop in initial_open_loops
                if float(
                    np.max(
                        np.abs(
                            np.asarray(result.vertices)[loop, 2]
                            - final_bottom_level
                        )
                    )
                )
                <= 1e-5
            ]
            direct_bottom_cap = bool(initial_open_loops) and (
                len(initial_planar_loops) == len(initial_open_loops)
            )
            if not direct_bottom_cap:
                result = _close_boundary_wedges(result)
                trimesh.repair.fill_holes(result)
                result.merge_vertices(digits_vertex=7)
                result.remove_unreferenced_vertices()

        # Build a general planar-region hierarchy from every cut contour. Even
        # nesting depths are printable material; odd depths are holes. A
        # make_valid copy is used only for containment classification, while
        # triangulation still references the exact mesh boundary vertices.
        def append_planar_caps(
            mesh: trimesh.Trimesh,
            ring_groups: list[list[np.ndarray]],
        ) -> trimesh.Trimesh:
            vertices = np.asarray(mesh.vertices, dtype=float)
            additions: list[list[int]] = []
            for rings in ring_groups:
                if not rings:
                    continue
                coordinates = np.ascontiguousarray(
                    np.vstack([vertices[ring, :2] for ring in rings]),
                    dtype=np.float64,
                )
                vertex_ids = np.concatenate(rings)
                ring_ends = np.cumsum(
                    [len(ring) for ring in rings], dtype=np.uint32
                )
                try:
                    local_triangles = np.asarray(
                        mapbox_earcut.triangulate_float64(
                            coordinates, ring_ends
                        ),
                        dtype=np.int64,
                    ).reshape((-1, 3))
                except Exception as exc:
                    raise ModelBuildError(
                        "Could not triangulate the final Hollow bottom regions."
                    ) from exc
                for local_triangle in local_triangles:
                    triangle = vertex_ids[local_triangle].astype(int).tolist()
                    points = vertices[triangle]
                    cross_z = np.cross(
                        points[1] - points[0], points[2] - points[0]
                    )[2]
                    if abs(float(cross_z)) <= 1e-12:
                        continue
                    if cross_z > 0:
                        triangle[1], triangle[2] = triangle[2], triangle[1]
                    additions.append(triangle)
            if not additions:
                return mesh
            capped = trimesh.Trimesh(
                vertices=vertices,
                faces=np.vstack(
                    [
                        np.asarray(mesh.faces, dtype=np.int64),
                        np.asarray(additions, dtype=np.int64),
                    ]
                ),
                process=False,
            )
            capped.merge_vertices(digits_vertex=7)
            capped.remove_unreferenced_vertices()
            return capped

        remaining_loops = _boundary_loops(result)
        if remaining_loops:
            result_vertices = np.asarray(result.vertices, dtype=float)
            if any(
                float(
                    np.max(
                        np.abs(
                            result_vertices[loop, 2] - final_bottom_level
                        )
                    )
                )
                > 1e-5
                for loop in remaining_loops
            ):
                raise ModelBuildError(
                    "The Hollow shell has a non-planar open contour after cutting."
                )

            classification_polygons: list[Polygon] = []
            for loop in remaining_loops:
                geometry = make_valid(Polygon(result_vertices[loop, :2]))
                polygon_parts: list[Polygon] = []
                pending_geometries = [geometry]
                while pending_geometries:
                    candidate = pending_geometries.pop()
                    if candidate.geom_type == "Polygon":
                        polygon_parts.append(candidate)
                    elif hasattr(candidate, "geoms"):
                        pending_geometries.extend(candidate.geoms)
                if not polygon_parts:
                    raise ModelBuildError(
                        "A final Hollow bottom contour has no valid planar area."
                    )
                classification_polygons.append(
                    max(polygon_parts, key=lambda polygon: polygon.area)
                )

            parents: list[int | None] = []
            for index, polygon in enumerate(classification_polygons):
                representative = polygon.representative_point()
                containers = [
                    candidate_index
                    for candidate_index, candidate in enumerate(
                        classification_polygons
                    )
                    if candidate_index != index
                    and candidate.area > polygon.area
                    and candidate.contains(representative)
                ]
                parents.append(
                    min(
                        containers,
                        key=lambda candidate_index: classification_polygons[
                            candidate_index
                        ].area,
                    )
                    if containers
                    else None
                )

            depths: list[int] = []
            for index in range(len(remaining_loops)):
                depth = 0
                parent = parents[index]
                visited = {index}
                while parent is not None:
                    if parent in visited:
                        raise ModelBuildError(
                            "The Hollow bottom contour hierarchy is cyclic."
                        )
                    visited.add(parent)
                    depth += 1
                    parent = parents[parent]
                depths.append(depth)

            initial_groups: list[list[np.ndarray]] = []
            for index, loop in enumerate(remaining_loops):
                if depths[index] % 2 != 0:
                    continue
                holes = [
                    remaining_loops[child]
                    for child, parent in enumerate(parents)
                    if parent == index and depths[child] % 2 == 1
                ]
                initial_groups.append([loop, *holes])
            result = append_planar_caps(result, initial_groups)

        # Self-intersections or redundant collinear samples can make Earcut
        # leave several small planar gap loops. They are no longer semantic
        # holes: the hierarchy above has already represented every real cavity.
        # Cap all residual planar loops iteratively, accepting only passes which
        # strictly reduce the number of open edges.
        for _ in range(4):
            residual_loops = _boundary_loops(result)
            if not residual_loops:
                break
            residual_vertices = np.asarray(result.vertices, dtype=float)
            if any(
                float(
                    np.max(
                        np.abs(
                            residual_vertices[loop, 2]
                            - final_bottom_level
                        )
                    )
                )
                > 1e-5
                for loop in residual_loops
            ):
                break
            open_edges_before = len(_boundary_edges(result))
            candidate = append_planar_caps(
                result, [[loop] for loop in residual_loops]
            )
            open_edges_after = len(_boundary_edges(candidate))
            if open_edges_after >= open_edges_before:
                break
            result = candidate
        # A three-edge remainder can be a zero-area sliver made from a
        # collinear split point. Dissolve its two adjacent triangles instead
        # of exporting a degenerate cap which a slicer would simply discard.
        if _boundary_loops(result):
            result = _collapse_collinear_boundary_triangles(result)
        if not result.is_winding_consistent:
            trimesh.repair.fix_winding(result)
        if not result.is_winding_consistent:
            trimesh.repair.fix_normals(result, multibody=True)
        if not result.is_winding_consistent or not result.is_watertight:
            open_edges = int(len(_boundary_edges(result)))
            diagnostic_loops = _boundary_loops(result)
            open_loops = int(len(diagnostic_loops))
            diagnostic_path = os.environ.get("DENTAL_HOLLOW_DIAGNOSTICS")
            if diagnostic_path:
                diagnostic_dir = Path(diagnostic_path)
                diagnostic_dir.mkdir(parents=True, exist_ok=True)
                result.export(diagnostic_dir / "failed_bottom_shell.stl")
                for loop_index, loop in enumerate(diagnostic_loops):
                    np.savetxt(
                        diagnostic_dir / f"bottom_loop_{loop_index}.csv",
                        np.asarray(result.vertices)[loop],
                        delimiter=",",
                        header="x,y,z",
                        comments="",
                    )
            from experiments.aligned_silhouette_base import verify_protected_surface
            from experiments.approved_base_hollow import build_hollow, verify_exported_opening

            self.progress("Rebuilding the Hollow opening from the closed outer base", 90)
            try:
                solid = self.add_full_base(source, trim_height, base_height)
                rebuilt = build_hollow(solid, seam_height=min(1.02, base_height * 0.9), thickness=wall_thickness)
                rebuilt = trimesh.load_mesh(BytesIO(rebuilt.export(file_type="stl")), file_type="stl")
                if not rebuilt.is_volume or rebuilt.body_count != 1:
                    raise ValueError("The rebuilt STL did not remain one closed volume.")
                verify_exported_opening(rebuilt)
                verify_protected_surface(np.asarray(source.vertices), rebuilt)
                if abs(float(rebuilt.bounds[0, 2]) - final_bottom_level) > 1e-4:
                    raise ValueError("The rebuilt Hollow bottom height is incorrect.")
            except ValueError as error:
                raise ModelBuildError(
                    f"The original Hollow bottom left {open_edges} open edges in {open_loops} loops. "
                    f"The alternate opening also failed validation. {error}"
                ) from error
            return rebuilt
        if abs(float(np.min(result.vertices[:, 2])) - final_bottom_level) > 1e-4:
            raise ModelBuildError("The final Hollow bottom height is incorrect.")
        # Clipping can reorder faces, so expose the completed shell as one
        # preview group while retaining the higher Hollow display budget.
        result.metadata["hollow_face_counts"] = [len(result.faces)]
        result.metadata["hollow_voxel_pitch_mm"] = pitch
        result.metadata["hollow_effective_wall_thickness_mm"] = (
            effective_wall_thickness
        )
        result.metadata["hollow_bottom_overshoot_mm"] = bottom_overshoot
        return result

    def prepare_scan(
        self, source: trimesh.Trimesh, settings: ModelSettings,
    ) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
        self.progress("Cleaning mesh", 15)
        # GUI-loaded scans are already cleaned and oriented. Avoid repeating an
        # expensive full-mesh cleanup when the user presses Create Model.
        cleaned = source if settings.source_is_oriented else self.clean(source, settings)
        self.progress("Detecting orientation", 35)
        return cleaned, cleaned if settings.source_is_oriented else self.orient(cleaned)

    def _engrave_result(self, final, settings, result, *, rear_rotation=None, protected_surface=None):
        if not settings.engrave_name:
            return final
        from .engraving import engrave_name

        try:
            engraved = engrave_name(
                final, settings.engraving_text,
                cut_height=final.metadata.get("engraving_cut_height", result.trim_height_mm),
                rear_rotation=final.metadata.get("engraving_rear_rotation") if rear_rotation is None else rear_rotation,
                hollow=settings.model_type == "Hollow",
                text_height=settings.engraving_height_mm, depth=settings.engraving_depth_mm,
                font=settings.engraving_font, forward_mm=settings.engraving_forward_mm,
                gum_gap_mm=settings.engraving_gum_gap_mm, autofit=settings.engraving_autofit,
                wall_side=settings.engraving_side, auto_molar=settings.engraving_auto_molar,
                raised=settings.engraving_raised, protected_surface=protected_surface,
                progress=lambda stage: self.progress(f"Engraving patient name · {stage}", 96),
            )
        except (ImportError, ValueError, RuntimeError) as error:
            result.review_required = True
            result.warnings.append(f"Name engraving could not be applied safely. The model has no engraving. {error}")
            result.diagnostics.append(f"Name engraving — {error}")
            return final
        result.engraving_source = final
        return engraved

    def _build_from_standard_recognition(self, source, settings, prepared_scan, recognition, missing_crowns, failures):
        """Last chance after every cut failed: use the first complete recognition, as Batch does.

        A suspected extra crown widens the protected area with extra recognitions. When that area cannot be cut but
        all 14 standard teeth were recognized without it, build from those teeth. The result always needs review.
        """
        from dental_model_builder.tooth_based import recognize_tooth_scan

        self.progress("Trying again from the standard teeth only", 58)
        standard = recognize_tooth_scan(
            prepared_scan[1], replace(settings, batch_review_exceptions_only=True), self.progress,
        )
        if standard[1] is not None or (missing_crowns is None and np.array_equal(standard[0][1], recognition[1])):
            return None
        try:
            result = self.run(source, settings, prepared_scan=prepared_scan, tooth_recognition=standard)
        except (ValueError, ModelBuildError):
            return None  # the first failure is the one to report
        result.review_required = True
        result.auto_approved = False
        result.warnings.append("Built from the 14 standard teeth only. Check the area behind the last tooth on both sides.")
        result.diagnostics[:0] = [f"{label} — {error}" for label, error in failures]
        return result

    def run(
        self, source: trimesh.Trimesh, settings: ModelSettings | None = None,
        *, prepared_scan: tuple[trimesh.Trimesh, trimesh.Trimesh] | None = None, tooth_recognition=None,
        previous_cut: PipelineResult | None = None,
    ) -> PipelineResult:
        settings = settings or ModelSettings()
        settings.validate()
        if previous_cut is not None:
            old = previous_cut.margin_edit_settings
            if (previous_cut.margin_edit_source is not source or previous_cut.margin_edit_source_hash != hash(source)
                    or old is None or tooth_recognition is None
                    or tooth_recognition is not previous_cut.margin_edit_recognition
                    or settings.source_is_oriented != old.source_is_oriented
                    or settings.keep_component_ratio != old.keep_component_ratio
                    or settings.model_scale_percent != old.model_scale_percent
                    or settings.rotation_x_deg != old.rotation_x_deg or settings.rotation_y_deg != old.rotation_y_deg):
                previous_cut = None
            else:
                prepared_scan = previous_cut.margin_edit_prepared
                self.progress("Reusing the prepared scan and tooth recognition", 46)
        loaded_stage = source if settings.source_is_oriented else source.copy()
        result = PipelineResult(stages={"Loaded scan": loaded_stage})
        cleaned, scan_orientation = prepared_scan if prepared_scan is not None else self.prepare_scan(source, settings)
        result.stages["Cleaned"] = cleaned
        oriented = scan_orientation.copy()
        rotation_center = np.asarray(oriented.vertices).mean(axis=0)
        if settings.rotation_x_deg:
            oriented.apply_transform(
                trimesh.transformations.rotation_matrix(
                    np.radians(settings.rotation_x_deg), [1, 0, 0], rotation_center
                )
            )
        if settings.rotation_y_deg:
            oriented.apply_transform(
                trimesh.transformations.rotation_matrix(
                    np.radians(settings.rotation_y_deg), [0, 1, 0], rotation_center
                )
            )
        result.stages["Oriented"] = oriented

        def apply_smart_cleanup(region: trimesh.Trimesh) -> trimesh.Trimesh:
            result.stages.pop("Dental region", None)
            result.warnings = [
                warning
                for warning in result.warnings
                if not warning.startswith("Smart cleanup")
            ]
            if not settings.smart_cleanup:
                return region
            self.progress("Detecting dental region", 65)
            smart_region = self.extract_dental_band(region)
            if smart_region is region:
                return region

            # A valid dental-band cut shortens the outside while adding only a
            # modest gingival outline. A large perimeter jump means the mask
            # wandered between teeth or split the arch (41% on the rejected
            # TestScan1 case versus 10% on the accepted Test_sacn case).
            original_loops = _boundary_loops(region)
            raw_smart_loops = _boundary_loops(smart_region)
            if not original_loops or not raw_smart_loops:
                return region
            original_perimeter = max(
                _loop_perimeter(region.vertices[loop]) for loop in original_loops
            )
            smart_perimeter = max(
                _loop_perimeter(smart_region.vertices[loop])
                for loop in raw_smart_loops
            )
            if (
                original_perimeter <= 1e-8
                or smart_perimeter > original_perimeter * 1.25
            ):
                result.warnings.append(
                    "Smart cleanup was skipped because its dental outline was not safe."
                )
                return region

            corridor_width = smart_region.metadata.get("smart_cleanup_corridor_mm")
            removed_percent = 100.0 * (
                1.0 - len(smart_region.faces) / max(len(region.faces), 1)
            )
            # Phase 1 is deliberately preview-only. Do not project its open
            # edges to the base or feed it to a model builder until the user has
            # approved the proposed dental region on representative scans.
            result.stages["Dental region"] = smart_region
            result.warnings.append(
                f"Smart cleanup preview ({removed_percent:.1f}% proposed removal, "
                f"{float(corridor_width):.2f} mm corridor). Printable model still uses Trimmed."
            )
            return region

        if settings.gingival_margin_auto or settings.gingival_margin_mm is not None:
            from dental_model_builder.tooth_based import (
                ToothTrimCache, finish_tooth_model, recognize_tooth_scan, trim_by_teeth,
            )
            from experiments.build_trimmed_scan_base import CutBoundaryError, ProjectedSeamError, ScanOpeningError

            recoverable_cut_errors = (ProjectedSeamError, CutBoundaryError)
            candidates = deque([(settings, True, None)])
            repairs = deque()
            drafts = deque()
            last_resort = deque()
            seam_margin = None
            # Closing holes beside a tooth and keeping enclosed areas starts only after every normal attempt failed.
            rescue = False
            if tooth_recognition is not None:
                recognition, missing_crowns, coverage_notices = tooth_recognition
            else:
                recognition, missing_crowns, coverage_notices = recognize_tooth_scan(
                    scan_orientation, settings, self.progress,
                )
            if settings.gingival_margin_auto:
                candidates.extend(
                    (replace(settings, gingival_margin_auto=False, gingival_margin_mm=margin), True, None)
                    for margin in (5.0, 4.5, 6.0)
                )
                seam_margin = replace(settings, gingival_margin_auto=False, gingival_margin_mm=5.5)
                candidates.append((seam_margin, True, None))
                if missing_crowns is not None:
                    # A draft can still be useful for review when an unproven
                    # protective band folds the rim at every allowed margin.
                    drafts.extend(
                        (replace(settings, gingival_margin_auto=False, gingival_margin_mm=margin), False, None)
                        for margin in (5.0, 4.5, 6.0)
                    )
            trim_cache = ToothTrimCache()
            preferred = None
            if previous_cut is not None:
                previous_settings = previous_cut.margin_edit_settings
                if (settings.gingival_margin_auto, settings.gingival_margin_mm) == (
                        previous_settings.gingival_margin_auto, previous_settings.gingival_margin_mm):
                    preferred = previous_cut.margin_edit_attempt
            if preferred is not None:
                attempt = replace(settings, gingival_margin_auto=preferred.automatic_margin,
                                  gingival_margin_mm=preferred.margin_mm)
                # A draft that skipped protection must not outrank the protected
                # alternatives after the user changes the cut or corrects labels.
                if preferred.protect_possible_tooth:
                    if preferred.seam_center is None:
                        candidates = deque(c for c in candidates if c[0] != attempt or not c[1])
                    # Keep the normal candidates available even after a seam repair.
                    candidates.appendleft((attempt, True, preferred.seam_center))
                    label = "Auto" if preferred.automatic_margin else f"{preferred.margin_mm:g} mm"
                    self.progress(f"Starting with the last successful cut ({label})", 55)
            if previous_cut is not None and previous_cut.margin_edit_cache is not None:
                prior_cache = previous_cut.margin_edit_cache
                trim_cache.alignment = prior_cache.alignment
                if settings.local_tooth_edits == previous_cut.margin_edit_settings.local_tooth_edits:
                    trim_cache.distance = prior_cache.distance
                    trim_cache.distance_margin = prior_cache.distance_margin
                    trim_cache.automatic_margin = prior_cache.automatic_margin
                    trim_cache.suspect = prior_cache.suspect
                    trim_cache.guard = prior_cache.guard
            failures = []
            last_trimmed = None
            located_failure = None
            normal_attempts = tuple(candidates), tuple(drafts)

            def start_rescue():
                nonlocal rescue
                if rescue or not any(isinstance(error, ScanOpeningError) for _, error in failures):
                    return False
                rescue = True
                candidates.extend(normal_attempts[0])
                drafts.extend(normal_attempts[1])
                return True

            while candidates or repairs or drafts or last_resort or start_rescue():
                strong_repair = not (candidates or repairs or drafts)
                attempt, protect_possible_tooth, local_center = (
                    candidates or repairs or drafts or last_resort
                ).popleft()
                if (attempt is seam_margin and local_center is None
                        and not any(isinstance(error, recoverable_cut_errors) for _, error in failures)):
                    continue
                margin = attempt.gingival_margin_mm
                label = "Auto" if attempt.gingival_margin_auto else f"{margin:g} mm"
                if not protect_possible_tooth:
                    label += " review draft"
                if local_center is not None:
                    label += " strong local seam repair" if strong_repair else " local seam repair"
                if rescue:
                    label += " opening repair"
                if failures:
                    self.progress(f"Trying {label} from saved tooth recognition", 58)
                attempt_trimmed = None
                try:
                    oriented, trimmed, protected, notices = trim_by_teeth(
                        scan_orientation, attempt, self.progress, preview=self.process_preview,
                        recognition=recognition, missing_crowns=missing_crowns,
                        protect_possible_tooth=protect_possible_tooth, trim_cache=trim_cache,
                        local_seam_center=local_center, strong_seam_repair=strong_repair,
                        **({"keep_enclosed_areas": True} if rescue else {}),
                    )
                    last_trimmed = trimmed
                    attempt_trimmed = trimmed
                    final, build_notices = finish_tooth_model(
                        trimmed, protected, attempt, self.progress,
                        **({"close_holes_near_teeth": True} if rescue else {}),
                    )
                except (ValueError, ModelBuildError) as exc:
                    failures.append((label, exc))
                    points = getattr(exc, "diagnostic_points", None)
                    if attempt_trimmed is not None and points is not None:
                        located_failure = (attempt_trimmed, points, f"{label} — {exc}")
                        if (isinstance(exc, recoverable_cut_errors) and local_center is None
                                and protect_possible_tooth and 0 < len(points) <= 8):
                            # Runs only after every other attempt has failed.
                            last_resort.append((attempt, True, np.array(points)))
                        if (isinstance(exc, recoverable_cut_errors) and local_center is None
                                and protect_possible_tooth and 0 < len(points) <= 8 and len(protected)
                                and np.all(cKDTree(protected).query(points)[0] > 2.5)):
                            centers = points[0] if len(points) == 1 else points
                            repair = (attempt, True, centers.copy())
                            if attempt is seam_margin:
                                repairs.appendleft(repair)
                            else:
                                repairs.append(repair)
                    continue
                if rescue:
                    notices.append("A hole in the scan or an enclosed area beside a tooth was repaired. Check the teeth and gum there.")
                if strong_repair:
                    notices.append("Loose tissue beside a tooth was trimmed to repair the cut edge. Check the gum there.")
                elif local_center is not None:
                    notices.append("The gingival margin was shortened locally to repair the cut edge.")
                elif failures and attempt.gingival_margin_auto:
                    notices.append("The automatic margin passed after retrying the previous successful cut.")
                elif failures:
                    notices.append(
                        f"The model was built with a fixed {attempt.gingival_margin_mm:g} mm alternative."
                    )
                elif settings.gingival_margin_auto and not attempt.gingival_margin_auto:
                    notices.append(f"Used the previously validated {attempt.gingival_margin_mm:g} mm cut as the starting margin.")
                if not protect_possible_tooth:
                    notices.append(
                        "The protective outline around the possible unmarked tooth could not be built. "
                        "This draft may trim part of the purple area. Check it before approving."
                    )
                break
            else:
                standard = self._build_from_standard_recognition(
                    source, settings, (cleaned, scan_orientation), recognition, missing_crowns, failures,
                ) if tooth_recognition is None and coverage_notices and not settings.batch_review_exceptions_only else None
                if standard is not None:
                    return standard
                if len(failures) == 1:
                    detail = str(failures[0][1])
                else:
                    detail = "Automatic cut attempts failed:\n" + "\n".join(f"• {label} — {error}" for label, error in failures)
                diagnostic, points, reason = located_failure or (last_trimmed, None, None)
                if diagnostic is None:
                    # No cut was completed: mark the loose area on the prepared scan itself.
                    for label, error in failures:
                        points = getattr(error, "diagnostic_points", None)
                        if points is not None:
                            diagnostic, reason = scan_orientation.copy(), f"{label} — {error}"
                            diagnostic.apply_scale(settings.model_scale_percent / 100)
                            diagnostic.metadata["diagnostic_source_transform"] = np.diag(
                                [settings.model_scale_percent / 100] * 3 + [1.0])
                            break
                failure = ModelBuildError(detail, diagnostic_mesh=diagnostic, diagnostic_points=points,
                                          diagnostic_reason=reason)
                failure.diagnostic_tooth = _nearest_tooth(recognition, diagnostic, points)
                raise failure from failures[0][1]
            result.stages["Oriented"] = oriented
            apply_smart_cleanup(trimmed)
            result.stages["Trimmed"] = trimmed
            if self.process_preview is not None:
                result.margin_edit_settings = settings
                result.margin_edit_recognition = recognition, missing_crowns, coverage_notices
                fixed_fallback = trimmed.metadata.get("tooth_trim_fixed_fallback_mm")
                result.margin_edit_attempt = SuccessfulCut(
                    attempt.gingival_margin_auto and fixed_fallback is None,
                    attempt.gingival_margin_mm if fixed_fallback is None else fixed_fallback,
                    protect_possible_tooth,
                    local_center.copy() if local_center is not None and not strong_repair else None,
                )
                result.margin_edit_source = source
                result.margin_edit_source_hash = hash(source)
                result.margin_edit_prepared = cleaned, scan_orientation
                result.margin_edit_cache = trim_cache
            hidden_fragments = cleaned.metadata.get("hidden_fragments_removed", 0)
            if hidden_fragments:
                notices.append("A loose scan fragment behind the surface was removed. Check the teeth and gum there.")
            result.review_required = bool(
                failures or hidden_fragments or trimmed.metadata.get("automatic_trim_review_required")
                or final.metadata.get("scan_openings_for_review")
            )
            final = self._engrave_result(final, settings, result, protected_surface=protected)
            result.stages["Printable model"] = final
            final.metadata["model_type"] = settings.model_type
            result.warnings.extend(coverage_notices + notices + build_notices)
            result.diagnostics.extend(f"{label} — {error}" for label, error in failures)
            result.report = MeshReport.from_mesh(final)
            if settings.batch_review_exceptions_only:
                result.warnings.append(f"Detected {trim_cache.supported_crowns} well-supported teeth.")
                exceptions = []
                if settings.engrave_name and not final.metadata.get("engraved_name"):
                    exceptions.append("the requested name engraving is missing")
                if trim_cache.alignment is not None and not trim_cache.alignment[1]:
                    exceptions.append("the direction of the dental arch could not be confirmed")
                if trim_cache.supported_crowns < 6 or not len(protected):
                    exceptions.append("there were too few reliable tooth surfaces to check the cut")
                if missing_crowns is not None and (
                    not protect_possible_tooth or trim_cache.suspect is None or not trim_cache.suspect.any()
                ):
                    exceptions.append("a possible unlabeled tooth could not be protected by the cut")
                if rescue:
                    exceptions.append("a scan hole or an enclosed area beside a tooth was repaired")
                if hidden_fragments:
                    exceptions.append("a loose scan fragment behind the surface was removed")
                if strong_repair:
                    exceptions.append("loose tissue beside a tooth was trimmed to complete the cut")
                if not final.is_volume or result.report.components != 1:
                    exceptions.append("the printable mesh did not pass closure and connectivity checks")
                result.review_required = bool(exceptions)
                result.auto_approved = not result.review_required
                if exceptions:
                    result.warnings.extend(f"Batch review required because {reason}." for reason in exceptions)
                else:
                    result.warnings.append("Batch automatically approved after validating the cut and printable mesh.")
            elif getattr(settings, "auto_approve_verified_cut", False) and not settings.engrave_name:
                uncertain = (missing_crowns is not None or not protect_possible_tooth or strong_repair or rescue
                             or hidden_fragments or trim_cache.hard_review or trim_cache.supported_crowns < 6
                             or bool(final.metadata.get("scan_openings_for_review")))
                report = result.report
                flagged = trim_cache.flagged_gum_vertices
                if (not uncertain and report.watertight and report.winding_consistent
                        and report.components == 1 and final.is_volume
                        and _verified_cut_clearance(trimmed, protected, flagged)):
                    from experiments.aligned_silhouette_base import verify_protected_surface

                    try:
                        if flagged is not None:
                            verify_protected_surface(flagged, final)
                    except ValueError:
                        result.review_required = True
                    else:
                        result.review_required = False
                        result.auto_approved = True
                        result.warnings = [note for note in result.warnings if not note.startswith("Review the gum margin")]
                        result.warnings.append("Automatically approved after checking cut clearance and the printable geometry.")
                elif uncertain or flagged is not None:
                    result.review_required = True
            self.progress("Model ready", 100)
            return result

        self.progress("Trimming scan", 55)
        if settings.automatic_trim:
            trimmed, trim_height = self.automatic_trim(oriented, settings)
        else:
            trim_height = self.choose_trim_height(oriented, settings)
            trimmed = self.trim(oriented, trim_height)
            trimmed = self.level_open_boundaries(trimmed, trim_height)
            manual_loops = _boundary_loops(trimmed)
            complete = sum(len(loop) for loop in manual_loops) == len(
                _boundary_edges(trimmed)
            )
            has_planar_base_loop = any(
                float(np.ptp(np.asarray(trimmed.vertices[loop])[:, 2])) < 1e-4
                for loop in manual_loops
            )
            if not manual_loops or not complete or not has_planar_base_loop:
                raise ModelBuildError(
                    "The Cut line still crosses a ragged outer scan edge. Rotate the model, "
                    "raise Cut line, or remove that edge with Brush/Lasso."
                )
        result.trim_height_mm = trim_height
        result.stages["Trimmed"] = trimmed
        trimmed = apply_smart_cleanup(trimmed)
        self.progress(
            "Building hollow shell" if settings.model_type == "Hollow" else "Building flat base",
            75,
        )
        base_height = settings.base_height_mm
        if settings.model_height_mm is not None:
            anatomy_height = float(np.max(np.asarray(trimmed.vertices)[:, 2]) - trim_height)
            base_height = settings.model_height_mm - anatomy_height
            if base_height < 1.0:
                base_height = 1.0
                actual_height = anatomy_height + base_height
                result.warnings.append(
                    f"Requested height was increased automatically to {actual_height:.1f} mm "
                    "so the base remains printable."
                )
            elif base_height > 30.0:
                base_height = 30.0
                actual_height = anatomy_height + base_height
                result.warnings.append(
                    f"Requested height was limited automatically to {actual_height:.1f} mm "
                    "to avoid an excessively tall base."
                )
        if settings.model_type == "Horseshoe":
            base_builder = self.add_horseshoe_base
        elif settings.model_type == "Hollow":
            base_builder = lambda mesh, height, base: self.add_hollow_base(
                mesh, height, base, settings.wall_thickness_mm
            )
        else:
            base_builder = self.add_full_base
        try:
            final = base_builder(trimmed, trim_height, base_height)
        except (ValueError, ModelBuildError) as error:
            raise ModelBuildError(str(error), diagnostic_mesh=trimmed) from error
        if settings.automatic_trim and not final.is_watertight:
            trimmed, trim_height = self.automatic_trim(
                oriented, settings, prune_flaps=False
            )
            result.trim_height_mm = trim_height
            result.stages["Trimmed"] = trimmed
            trimmed = apply_smart_cleanup(trimmed)
            base_height = settings.base_height_mm
            if settings.model_height_mm is not None:
                anatomy_height = float(
                    np.max(np.asarray(trimmed.vertices)[:, 2]) - trim_height
                )
                base_height = float(np.clip(
                    settings.model_height_mm - anatomy_height, 1.0, 30.0
                ))
            try:
                final = base_builder(trimmed, trim_height, base_height)
            except (ValueError, ModelBuildError) as error:
                raise ModelBuildError(str(error), diagnostic_mesh=trimmed) from error
        if settings.model_type == "Hollow":
            effective_wall = final.metadata.get(
                "hollow_effective_wall_thickness_mm"
            )
            if (
                effective_wall is not None
                and float(effective_wall) < settings.wall_thickness_mm - 1e-6
            ):
                result.warnings.append(
                    f"The {settings.wall_thickness_mm:.1f} mm wall split the inner cavity; "
                    f"a connected {float(effective_wall):.1f} mm wall was used instead."
                )
        rear_rotation = None
        if settings.engrave_name:
            from experiments.crown_cut_line_preview import face_front

            try:
                rear_rotation = face_front(trimmed)[:2, :2].T
            except ValueError:
                try:
                    rear_rotation = face_front(final)[:2, :2].T
                except ValueError:
                    result.review_required = True
                    result.warnings.append("Check the engraving position. The rear of the arch could not be located reliably.")
        scale = settings.model_scale_percent / 100.0
        if scale != 1.0:
            final.apply_scale(scale)
            if "engraving_wall" in final.metadata:
                final.metadata["engraving_wall"] = np.asarray(final.metadata["engraving_wall"]) * scale
        final.metadata["engraving_cut_height"] = trim_height * scale
        if rear_rotation is not None:
            final.metadata["engraving_rear_rotation"] = rear_rotation
        final = self._engrave_result(final, settings, result, rear_rotation=rear_rotation)
        result.stages["Printable model"] = final
        final.metadata["model_type"] = settings.model_type
        self.progress("Validating printable mesh", 92)
        result.report = MeshReport.from_mesh(final)
        if not result.report.watertight:
            result.warnings.append(
                f"The result has {result.report.boundary_edges} open boundary edges. "
                "Adjust the trim amount or repair the source scan."
            )
        if result.report.components != 1:
            result.warnings.append(f"The result contains {result.report.components} connected components.")
        self.progress("Model ready", 100)
        return result

    @staticmethod
    def export(mesh: trimesh.Trimesh, path: str | Path) -> None:
        destination = Path(path)
        if destination.suffix.lower() != ".stl":
            destination = destination.with_suffix(".stl")
        destination.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(destination, file_type="stl")
