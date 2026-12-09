import json
from dental_model_builder import batch
from dental_model_builder.failure_cases import failure_reason, save_failure_case


def test_only_failures_are_kept_with_a_report(tmp_path):
    scan = tmp_path / "patient scan.stl"
    scan.write_bytes(b"solid x")
    run_folder = tmp_path / "run"
    run_folder.mkdir()
    (run_folder / "cut.stl").write_bytes(b"solid cut")
    ok = batch.BatchItem(str(scan), artifact="ready/x.stl")
    assert failure_reason(ok) is None and save_failure_case(ok, run_folder, root=tmp_path / "cases") is None
    assert not (tmp_path / "cases").exists()
    bad = batch.BatchItem(str(scan), error="Cut left two connected components", failure_preview="cut.stl",
                          failure_location_reason="near the opening", notes=["n1"])
    folder = save_failure_case(bad, run_folder, {"model_type": "Hollow", "wall": 4.0}, root=tmp_path / "cases")
    assert (folder / "source.stl").read_bytes() == b"solid x"
    assert (folder / "diagnostic_last_cut.stl").read_bytes() == b"solid cut"
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert report["failure"].startswith("Cut left") and report["source_scan"]["copied"] and len(report["source_scan"]["sha256"]) == 64
    assert "Cut left" in (folder / "report.txt").read_text(encoding="utf-8")


def test_engraving_failure_and_missing_source_are_still_recorded(tmp_path):
    item = batch.BatchItem(str(tmp_path / "gone.stl"), artifact="r/a.stl", review=True,
                           notes=["Name engraving could not be applied safely. The model has no engraving."])
    folder = save_failure_case(item, tmp_path, root=tmp_path / "cases")
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert report["source_scan"]["copied"] is False and "engraving" in report["failure"]


def test_manual_failures_follow_the_user_option(tmp_path):
    from dental_model_builder import failure_cases

    scan = tmp_path / "scan.stl"
    scan.write_bytes(b"solid x")
    try:
        failure_cases.set_auto_save(False)
        assert failure_cases.save_manual_failure(scan, "boom", root=tmp_path / "cases") is None
        failure_cases.set_auto_save(True)
        folder = failure_cases.save_manual_failure(scan, "boom", where="Build failed after: Trimming", root=tmp_path / "cases")
        assert folder is not None and "boom" in (folder / "report.txt").read_text(encoding="utf-8")
    finally:
        failure_cases.set_auto_save(True)
