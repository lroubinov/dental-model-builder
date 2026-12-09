import json
from dental_model_builder import batch


def _run(root, name, items):
    folder = root / name
    folder.mkdir()
    for artifact in items:
        (folder / artifact).write_bytes(b"solid x")
    run = batch.BatchRun(folder, [batch.BatchItem(f"{name}-{a}", artifact=a, approved=True, notes=["n"]) for a in items], started_at=100.0, elapsed_seconds=5.0)
    run.items.append(batch.BatchItem(f"{name}-failed", error="cut failed"))
    run.save_report()
    return run


def test_merge_batches_keeps_status_and_files(tmp_path):
    first = _run(tmp_path, "DentalBatch_aaaaaaaaaaaaaaaa", ["a.stl"])
    second = _run(tmp_path, "DentalBatch_bbbbbbbbbbbbbbbb", ["b.stl"])
    merged = batch.merge_batches([first, second], tmp_path)
    assert len(merged.items) == 4
    assert [i.error for i in merged.items if i.error] == ["cut failed", "cut failed"]
    assert merged.elapsed_seconds == 10.0
    for item in merged.items:
        if item.artifact:
            assert (merged.folder / item.artifact).read_bytes() == b"solid x"
        assert item.origin_report
    reloaded = batch.BatchRun.from_report(merged.folder / "batch_report.json")
    assert [i.source for i in reloaded.items] == [i.source for i in merged.items]
    assert (first.folder / "a.stl").exists() and len(first.items) == 2


def test_merge_batches_needs_two_distinct_runs(tmp_path):
    run = _run(tmp_path, "DentalBatch_cccccccccccccccc", ["a.stl"])
    for runs in ([run], [run, run]):
        try:
            batch.merge_batches(runs, tmp_path)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")
