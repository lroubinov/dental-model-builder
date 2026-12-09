import numpy as np
import trimesh
from shapely.geometry import box

from dental_model_builder.tooth_based import bridge_tooth_islands
from experiments.designed_base_preview import robust_union


def _strip(length=60.0, width=10.0, step=0.5):
    xs, ys = np.arange(0, length + step, step), np.arange(0, width + step, step)
    grid = np.array([(x, y, 0.0) for x in xs for y in ys])
    index = np.arange(len(grid)).reshape(len(xs), len(ys))
    faces = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            a, b, c, d = index[i, j], index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]
            faces += [(a, b, c), (a, c, d)]
    return trimesh.Trimesh(grid, faces, process=False)


def _field(scan, score, margin):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    a, b = scan.edges_unique.T
    length = np.linalg.norm(scan.vertices[a] - scan.vertices[b], axis=1)
    graph = coo_matrix((np.r_[length, length], (np.r_[a, b], np.r_[b, a])), shape=(len(scan.vertices),) * 2).tocsr()
    return dijkstra(graph, directed=False, indices=np.flatnonzero(score >= 0.5), min_only=True)


def test_missing_tooth_gap_is_bridged_and_keeps_one_piece():
    scan = _strip()
    x = scan.vertices[:, 0]
    score = ((x < 15) | (x > 45)).astype(float)  # two crowns with a missing tooth between them
    field = _field(scan, score, 4.5)
    kept_before = field <= 4.5
    adjacency = scan.edges_unique[kept_before[scan.edges_unique].all(axis=1)]
    assert trimesh.graph.connected_components(adjacency, nodes=np.flatnonzero(kept_before)).__len__() == 2

    bridged, count, path = bridge_tooth_islands(scan, score, field, 4.5)
    assert count == 1 and len(path)
    kept = bridged <= 4.5
    edges = scan.edges_unique[kept[scan.edges_unique].all(axis=1)]
    assert len(trimesh.graph.connected_components(edges, nodes=np.flatnonzero(kept))) == 1


def test_connected_arch_is_not_changed():
    scan = _strip()
    score = (scan.vertices[:, 0] < 40).astype(float)
    field = _field(scan, score, 4.5)
    same, count, path = bridge_tooth_islands(scan, score, field, 4.5)
    assert count == 0 and path is None and np.array_equal(same, field)


def test_robust_union_matches_plain_union():
    shapes = np.array([box(0, 0, 2, 2), box(1, 1, 3, 3)], dtype=object)
    assert robust_union(shapes, 0.01).area == 7.0
