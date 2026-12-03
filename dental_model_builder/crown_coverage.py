"""Find gaps in the recognized crown band that warrant a second look."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def supported_tooth_labels(labels):
    ids, counts = np.unique(labels[(labels >= 1) & (labels <= 32)], return_counts=True)
    return ids[counts >= 40]


def suspected_crown_mask(points, faces, labels):
    """Flag raised connected patches near the arch that lack tooth labels."""
    crown = (labels >= 1) & (labels <= 32)
    ids = supported_tooth_labels(labels)
    suspect = np.zeros(len(points), dtype=bool)
    if len(ids) < 6:
        return suspect
    centers = np.array([np.median(points[labels == tooth], axis=0) for tooth in ids])
    tops = np.array([np.quantile(points[labels == tooth, 2], 0.80) for tooth in ids])
    anchor = [np.median(centers[:, 0]), np.quantile(centers[:, 1], 0.8)]
    rel = centers[:, :2] - anchor
    order = np.argsort(np.arctan2(rel[:, 0], -rel[:, 1]))
    outside = ~crown & (cKDTree(points[crown]).query(points)[0] > 1.25)
    for left, right in zip(order[:-1], order[1:], strict=True):
        step = centers[right, :2] - centers[left, :2]
        width = np.linalg.norm(step)
        if not 7.5 <= width <= 19:
            continue
        delta = points[:, :2] - centers[left, :2]
        fraction = delta @ step / width**2
        planar = np.linalg.norm(delta - fraction[:, None] * step, axis=1)
        height = (1 - fraction) * tops[left] + fraction * tops[right]
        suspect |= outside & (fraction >= 0.2) & (fraction <= 0.8) & (planar <= 3.5) & (points[:, 2] > height - 2)

    for terminal, prev in ((order[0], order[1]), (order[-1], order[-2])):
        step = centers[terminal, :2] - centers[prev, :2]
        span = np.linalg.norm(step)
        if not 2 <= span <= 15 or step[1] < 1:
            continue
        unit = step / span
        delta = points[:, :2] - centers[terminal, :2]
        axial = delta @ unit
        end = np.quantile(axial[labels == ids[terminal]], 0.95)
        normal = np.linalg.norm(delta - axial[:, None] * unit, axis=1)
        suspect |= outside & (axial >= end + 1.5) & (axial <= end + 9) & (normal <= 3.5) & (
            points[:, 2] > tops[terminal] - 1.8
        )

    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges = edges[suspect[edges].all(axis=1)]
    if not len(edges):
        return np.zeros(len(points), dtype=bool)
    a, b = edges.T
    graph = coo_matrix((np.ones(len(edges), dtype=np.uint8), (a, b)), shape=(len(points), len(points))).tocsr()
    _, components = connected_components(graph, directed=False)
    sizes = np.bincount(components[suspect], minlength=graph.shape[0])
    return suspect & (sizes[components] >= 20)
