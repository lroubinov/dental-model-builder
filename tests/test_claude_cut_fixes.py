import numpy as np
import pytest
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


def _run_with_fold(monkeypatch, fold, *, succeeds_with, **options):
    """Run the cut attempts with a fold in the rim; the build passes only for the given repair."""
    from dental_model_builder import tooth_based
    from dental_model_builder.pipeline import DentalModelPipeline, ModelSettings
    from experiments.build_trimmed_scan_base import ProjectedSeamError

    scan = _strip()
    attempts = []

    def trim(source, settings, progress, *, local_seam_center, strong_seam_repair, trim_cache, **kwargs):
        attempts.append("strong" if strong_seam_repair else "plain" if local_seam_center is None else "local")
        trim_cache.supported_crowns = 12
        return scan, scan.copy(), np.array([[0., 0., 0.]]), []

    def build(trimmed, protected, settings, progress):
        if attempts[-1] != succeeds_with:
            raise ProjectedSeamError("The cut edge overlaps itself.", np.array(fold))
        return trimesh.creation.box(), []

    monkeypatch.setattr(tooth_based, "trim_by_teeth", trim)
    monkeypatch.setattr(tooth_based, "finish_tooth_model", build)
    result = DentalModelPipeline().run(
        scan, ModelSettings(gingival_margin_auto=True, smart_cleanup=False, **options),
        prepared_scan=(scan, scan), tooth_recognition=(object(), None, []),
    )
    return attempts, result


@pytest.mark.parametrize("options", [{"batch_review_exceptions_only": True}, {"auto_approve_verified_cut": True}])
def test_fold_against_a_tooth_uses_the_strong_repair_last_and_asks_for_review(monkeypatch, options):
    attempts, result = _run_with_fold(monkeypatch, [1., 0., 0.], succeeds_with="strong", **options)
    assert attempts == ["plain"] * 5 + ["strong"]
    assert result.review_required and not result.auto_approved
    assert any("Loose tissue beside a tooth" in warning for warning in result.warnings)


@pytest.mark.parametrize("kind", ["plain", "local"])
def test_strong_repair_is_not_used_when_an_existing_attempt_works(monkeypatch, kind):
    attempts, result = _run_with_fold(monkeypatch, [9., 0., 0.], succeeds_with=kind)
    assert attempts[-1] == kind and "strong" not in attempts
    assert not any("Loose tissue" in warning for warning in result.warnings)
