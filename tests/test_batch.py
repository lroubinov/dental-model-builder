import json
import os
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace

import pytest
import trimesh

from dental_model_builder import batch
from dental_model_builder.pipeline import ModelBuildError, ModelSettings
from dental_model_builder.tooth_gpu_batch import GpuBatchWorker


def test_saved_batch_history_lists_usable_reports_by_last_update(tmp_path):
    reports = tmp_path / "Batch reports"
    reports.mkdir()

    def write_report(folder, rows, timestamp):
        folder.mkdir()
        report = folder / "batch_report.json"
        report.write_text(json.dumps(rows), encoding="utf-8")
        os.utime(report, (timestamp, timestamp))
        return report

    older = write_report(reports / "DentalBatch_old", [{"source": "old.stl", "error": "Failed"}], 100)
    newer = write_report(
        reports / "DentalBatch_new", [{"source": "new.stl", "artifact": "review/new.stl"}], 200,
    )
    external = write_report(tmp_path / "external", [{"source": "external.stl"}], 150)
    write_report(reports / "DentalBatch_empty", [], 300)
    write_report(reports / "DentalBatch_invalid", [{"source": "x.stl", "artifact": "../outside.stl"}], 400)
    write_report(reports / "DentalBatch_bad_json_shape", {}, 500)

    history = batch.saved_batches(reports, last_report=newer)
    assert [entry[0] for entry in history] == [newer, older]
    assert history[0][2].items[0].approved
    assert history[1][2].items[0].error == "Failed"
    assert [entry[0] for entry in batch.saved_batches(reports, last_report=external)] == [newer, external, older]


def test_batch_history_finds_legacy_neighbors_and_keeps_start_date_after_edit(tmp_path):
    current = tmp_path / "reports"
    legacy = tmp_path / "old output"
    current.mkdir()
    legacy.mkdir()
    report_paths = []
    for parent, date in ((legacy, 100), (legacy, 200), (current, 300)):
        folder = parent / f"DentalBatch_{date}"
        folder.mkdir()
        run = batch.BatchRun(folder, [batch.BatchItem(f"scan-{date}.stl")], started_at=date)
        batch.save_batch_summary(run)
        run.save_report()
        report_paths.append(folder / "batch_report.json")
    os.utime(report_paths[0], (999, 999))
    found = batch.saved_batches(current, recent_reports=[report_paths[1]])
    assert [path for path, _, _ in found] == report_paths[::-1]
    assert [date for _, date, _ in found] == [300, 200, 100]


def test_changed_export_folder_survives_reopen_and_receives_ready_stls(tmp_path):
    stage = tmp_path / "staging"
    stage.mkdir()
    destination = tmp_path / "exports"
    destination.mkdir()
    (stage / "ready.stl").write_bytes(b"prepared")
    run = batch.BatchRun(stage, [batch.BatchItem("scan.stl", artifact="ready.stl")])
    run.set_export_directory(destination)
    reopened = batch.BatchRun.from_report(stage / "batch_report.json")
    assert reopened.export_ready() == (1, [])
    assert (destination / "ready.stl").read_bytes() == b"prepared"


def test_delete_saved_batch_removes_staged_files_only(tmp_path):
    root = tmp_path / "DentalBatch_example"
    root.mkdir()
    exported = tmp_path / "published.stl"
    exported.write_bytes(b"external")
    scan = tmp_path / "scan.stl"
    scan.write_bytes(b"original")
    for group in ("ready", "review", "failed", "engraving-bases"):
        (root / group).mkdir()
        (root / group / "file.stl").write_bytes(b"staged")
    run = batch.BatchRun(root, [batch.BatchItem(
        str(scan), artifact="ready/file.stl", exported=str(exported),
        engraving_base="engraving-bases/file.stl", failure_preview="failed/file.stl",
    )], export_directory=tmp_path)
    batch.save_batch_summary(run)
    run.save_report()
    batch.delete_saved_batch(root / "batch_report.json")
    assert not root.exists()
    assert exported.read_bytes() == b"external" and scan.read_bytes() == b"original"


def test_delete_batch_refuses_a_folder_containing_an_original(tmp_path):
    root = tmp_path / "DentalBatch_keep"
    root.mkdir()
    scan = root / "source.stl"
    scan.write_bytes(b"original")
    batch.BatchRun(root, [batch.BatchItem(str(scan))]).save_report()
    with pytest.raises(ValueError, match="contains an original scan"):
        batch.delete_saved_batch(root / "batch_report.json")
    assert scan.is_file()


def test_pending_engraving_baseline_survives_reload_and_is_removed_after_approval(tmp_path):
    folder = tmp_path / "EngravingDraft_example"
    folder.mkdir()
    item = batch.BatchItem("scan.stl")
    run = batch.BatchRun(folder, [item])
    clean = trimesh.creation.box([3, 3, 3])
    engraved = trimesh.creation.box([2, 2, 2])
    engraved.metadata["engraved_name"] = True
    batch.stage_engraving_draft(run, item, engraved, clean)
    report = folder / "batch_report.json"

    reopened = batch.BatchRun.from_report(report)
    reloaded = reopened.items[0]
    assert reloaded.review and reloaded.engraving_geometry["engraved_name"]
    base = folder / reloaded.engraving_base
    assert trimesh.load_mesh(base).volume == clean.volume
    assert trimesh.load_mesh(folder / reloaded.artifact).volume == engraved.volume
    assert batch.saved_batches(tmp_path, drafts=True)[0][0] == report

    batch.stage_engraving_draft(reopened, reloaded, clean, clean)
    cancelled = folder / reloaded.artifact
    assert trimesh.load_mesh(cancelled).volume == clean.volume
    assert not base.exists()
    relative = reloaded.engraving_base
    reloaded.review = False
    reloaded.approved = True
    reloaded.engraving_base = None
    reopened.save_report()
    batch.discard_engraving_base(folder, relative)
    assert cancelled.is_file() and not (folder / relative).exists()
    assert not batch.saved_batches(tmp_path, drafts=True)


def test_batch_engraving_is_staged_with_a_clean_copy_until_approval(monkeypatch, tmp_path):
    source = tmp_path / "source.stl"
    clean = trimesh.creation.box([3, 3, 3])
    engraved = trimesh.creation.box([2, 2, 2])
    engraved.metadata["engraved_name"] = True
    clean.export(source)
    monkeypatch.setattr(batch.DentalModelPipeline, "run", lambda *_: SimpleNamespace(
        final_mesh=engraved, engraving_source=clean, report=SimpleNamespace(watertight=True, components=1),
        review_required=False, warnings=[],
    ))
    published = []
    run = batch.prepare_batch([source], tmp_path, ModelSettings(), lambda *_: None,
                              archive=lambda *_: published.append(True), staging_root=tmp_path)
    reloaded = batch.BatchRun.from_report(run.folder / "batch_report.json").items[0]
    assert reloaded.review and reloaded.error is None
    assert (run.folder / reloaded.engraving_base).is_file()
    assert reloaded.engraving_geometry["engraved_name"] and not published


def test_batch_restores_validated_automatic_approval(monkeypatch, tmp_path):
    source = tmp_path / "source.stl"
    mesh = trimesh.creation.box()
    mesh.export(source)
    monkeypatch.setattr(batch.DentalModelPipeline, "run", lambda *_: SimpleNamespace(
        final_mesh=mesh, report=SimpleNamespace(watertight=True, components=1),
        review_required=False, auto_approved=True, warnings=[],
    ))
    run = batch.prepare_batch([source], tmp_path, ModelSettings(auto_approve_verified_cut=True),
                              lambda *_: None, staging_root=tmp_path)
    restored = batch.BatchRun.from_report(run.folder / "batch_report.json").items[0]
    assert restored.approved and restored.auto_approved and not restored.review


def test_standing_option_uses_saved_watch_settings_and_flags_unattachable_models(monkeypatch, tmp_path):
    from shapely.geometry import Polygon
    from dental_model_builder.folder_watch import WatchQueue
    from dental_model_builder.pipeline import MeshReport, PipelineResult
    import numpy as np

    inbox = tmp_path / "inbox"
    inbox.mkdir()
    output = tmp_path / "exports"
    output.mkdir()
    queue = WatchQueue(tmp_path / "app")
    queue.configure(inbox, ModelSettings(standing_print=True, standing_tilt_deg=30.), output)
    root, persisted, destination = queue.configuration(with_destination=True)
    settings = ModelSettings(**persisted)
    assert settings.standing_print and settings.standing_tilt_deg == 30.
    footprint = Polygon([(-15, -2), (-8, -2), (-8, 19), (8, 19), (8, -2), (15, -2), (15, 28), (-15, 28)])
    arch = trimesh.creation.extrude_polygon(footprint, 10, engine="earcut")
    box = trimesh.creation.box([30, 30, 10])
    sources = [inbox / "arch.stl", inbox / "box.stl"]
    for source in sources:
        source.touch()
    meshes = dict(zip(sources, (arch, box), strict=True))
    monkeypatch.setattr(batch.DentalModelPipeline, "load", lambda _, path: meshes[path])

    def finish(_, mesh, _settings):
        mesh.metadata.update(model_type="Full Base", engraving_rear_rotation=-np.eye(2))
        return PipelineResult(stages={"Printable model": mesh}, report=MeshReport.from_mesh(mesh))

    monkeypatch.setattr(batch.DentalModelPipeline, "run", finish)
    run = batch.prepare_batch(sources, destination, settings, lambda *_: None, watch_root=root, staging_root=tmp_path)
    items = {Path(item.source).stem: item for item in run.items}
    ready = items["arch"]
    assert ready.artifact.endswith("_upright.stl") and ready.model_type == "Standing Full Base" and not ready.review
    upright = trimesh.load_mesh(run.folder / ready.artifact)
    assert upright.is_volume and upright.bounds[0, 2] == pytest.approx(0.)
    fallback = items["box"]
    assert fallback.review and fallback.error is None and fallback.artifact.endswith("_solid.stl")
    assert any("Standing base needs review" in note for note in fallback.notes)


@pytest.mark.parametrize("depth,success", [(0.3, True), (100.0, False)])
def test_batch_export_requires_requested_letters_in_stl(monkeypatch, tmp_path, depth, success):
    from PySide6.QtGui import QGuiApplication
    from dental_model_builder.pipeline import MeshReport, PipelineResult

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QGuiApplication.instance() or QGuiApplication([])
    source = tmp_path / "Rona_UpperJaw.stl"
    base = trimesh.creation.box([50, 36, 7])
    base.apply_translation([0, 0, 3.5])
    base.export(source)

    def build_from_finished_base(pipeline, _source_scan, settings):
        assert settings.engraving_text == "Rona"
        result = PipelineResult(trim_height_mm=6.7)
        final = pipeline._engrave_result(base.copy(), settings, result)
        result.stages["Printable model"] = final
        result.report = MeshReport.from_mesh(final)
        return result

    monkeypatch.setattr(batch.DentalModelPipeline, "run", build_from_finished_base)
    settings = ModelSettings(engrave_name=True, engraving_depth_mm=depth, batch_review_exceptions_only=True)
    run = batch.prepare_batch([source], tmp_path, settings, lambda *_: None, staging_root=tmp_path)
    item = run.items[0]
    assert item.error is None and item.review != success
    assert run.export_ready() == (int(success), [])
    if success:
        artifact = run.folder / item.artifact
        assert trimesh.load_mesh(artifact).volume < base.volume - 0.05
        assert Path(item.exported).read_bytes() == artifact.read_bytes()
    else:
        assert not item.approved and not item.exported
        assert any("engraving" in warning.lower() for warning in item.notes)


@pytest.mark.parametrize("review_required", (False, True))
def test_batch_exception_policy_keeps_concerns_and_approves_validated_engraving(
    monkeypatch, tmp_path, review_required,
):
    source = tmp_path / "source.stl"
    clean = trimesh.creation.box()
    clean.export(source)
    engraved = clean.copy()
    engraved.metadata["engraved_name"] = True
    concern = "Limited scan support at the gum margin."
    monkeypatch.setattr(batch.DentalModelPipeline, "run", lambda *_: SimpleNamespace(
        final_mesh=engraved, engraving_source=clean, report=SimpleNamespace(watertight=True, components=1),
        review_required=review_required, warnings=[concern],
    ))
    run = batch.prepare_batch([source], tmp_path, ModelSettings(batch_review_exceptions_only=True),
                              lambda *_: None, staging_root=tmp_path)
    restored = batch.BatchRun.from_report(run.folder / "batch_report.json").items[0]
    assert restored.review == review_required
    assert restored.approved == restored.auto_approved == (not review_required)
    assert bool(restored.engraving_base) == review_required
    assert concern in restored.notes and concern in run.report_text()


def test_shared_worker_keeps_process_alive_after_a_failed_scan(tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    args = json.loads(line)\n"
        "    reply = {'error': 'bad scan'} if 'bad' in args else {'ok': True}\n"
        "    print('DENTAL_RESULT ' + json.dumps(reply), flush=True)\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    command = [sys.executable, str(script)]
    worker = GpuBatchWorker(lambda: False)
    try:
        worker.predict([*command, "first"], env, timeout=10)
        process = worker.process
        with pytest.raises(ModelBuildError, match="bad scan"):
            worker.predict([*command, "bad"], env, timeout=10)
        worker.predict([*command, "second"], env, timeout=10)
        assert worker.process is process
    finally:
        worker.close()
    assert process.poll() is not None


def test_failed_build_is_browsable_with_saved_diagnostic_cut(monkeypatch, tmp_path):
    source = tmp_path / "scan.stl"
    cut = trimesh.creation.box()

    monkeypatch.setattr(batch.DentalModelPipeline, "load", lambda *_: cut)

    def fail(pipeline, *_):
        pipeline.progress("Recognizing teeth on CPU (44,999 triangles)", 40)
        pipeline.progress("Tooth recognition completed on CPU (44,999 triangles)", 48)
        pipeline.progress("Higher-detail GPU scan · Using saved tooth recognition (67,499 triangles)", 49)
        raise ModelBuildError("The projected seam crosses.", diagnostic_mesh=cut,
                              diagnostic_points=cut.vertices[:2], diagnostic_reason="6 mm — seam crosses")

    monkeypatch.setattr(batch.DentalModelPipeline, "run", fail)
    run = batch.prepare_batch([source], tmp_path, ModelSettings(), lambda *_: None, staging_root=tmp_path,
                              arrival_dates={str(source.resolve()): "2026-11-30"})
    item, = run.browsable_items
    assert item.error == "The projected seam crosses." and not run.prepared_items
    assert item.artifact is None and item.failure_preview
    assert item.arrival_date == "2026-11-30"
    assert (run.folder / item.failure_preview).is_file()
    assert item.failure_points == cut.vertices[:2].tolist() and item.failure_location_reason.startswith("6 mm")
    assert item.completed_recognition_triangles == [44999, 67499]
    assert json.loads((run.folder / "batch_report.json").read_text(encoding="utf-8"))[0]["recognition_triangles"] == [44999, 67499]
    assert "Tooth recognition triangles: 44,999 / 67,499" in run.report_text()


def test_legacy_gpu_count_requires_evidence_that_inference_completed():
    item = batch.BatchItem("scan.stl", steps=[{"stage": "Recognizing teeth on GPU (67,499 triangles)"}])
    assert item.completed_recognition_triangles == []
    item.steps.append({"stage": "Calculating the gingival margin"})
    assert item.completed_recognition_triangles == [67499]


def test_report_and_staging_are_separate_from_the_export_folder(monkeypatch, tmp_path):
    reports = tmp_path / "reports"
    destination = tmp_path / "exports"
    reports.mkdir()
    destination.mkdir()
    mesh = trimesh.creation.box()
    monkeypatch.setattr(batch.DentalModelPipeline, "load", lambda *_: mesh)
    monkeypatch.setattr(batch.DentalModelPipeline, "run", lambda *_: SimpleNamespace(
        final_mesh=mesh, report=SimpleNamespace(watertight=True, components=1),
        review_required=False, warnings=[],
    ))
    run = batch.prepare_batch([tmp_path / "scan.stl"], destination, ModelSettings(),
                              lambda *_: None, staging_root=reports)
    assert run.folder.parent == reports and not list(destination.iterdir())
    assert (run.folder / "batch_report.json").is_file() and (run.folder / "batch_report.txt").is_file()
    assert run.export_ready() == (1, [])
    assert [path.name for path in destination.iterdir()] == ["scan_solid.stl"]


def test_interrupted_batch_resumes_pending_sources_in_same_folder(monkeypatch, tmp_path):
    mesh = trimesh.creation.box()
    built = []
    def load(_pipeline, path):
        built.append(path.name)
        return mesh
    monkeypatch.setattr(batch.DentalModelPipeline, "load", load)
    monkeypatch.setattr(batch.DentalModelPipeline, "run", lambda *_: SimpleNamespace(
        final_mesh=mesh, report=SimpleNamespace(watertight=True, components=1),
        review_required=False, warnings=[],
    ))
    sources = [tmp_path / "one.stl", tmp_path / "two.stl"]
    run = batch.prepare_batch(sources, tmp_path, ModelSettings(), lambda *_: None,
                              staging_root=tmp_path, cancelled=lambda: bool(built))
    restored = batch.BatchRun.from_report(run.folder / "batch_report.json")
    assert restored.pending_sources == [str(sources[1])]
    assert restored.elapsed_seconds is None
    result = batch.prepare_batch(restored.pending_sources, tmp_path, ModelSettings(),
                                 lambda *_: None, resume=restored)
    assert result.folder == run.folder
    assert built == ["one.stl", "two.stl"]
    assert not result.pending_sources and len(result.prepared_items) == 2


def test_report_retention_expires_only_old_completed_reports(tmp_path):
    now = 1_800_000_000
    names = ("batch_report.txt", "batch_report.json", "batch_diagnostics.json", "batch_summary.json")

    def create_folder(name, days, elapsed):
        folder = tmp_path / name
        folder.mkdir()
        for file in names:
            payload = '{ "elapsed_seconds": ' + elapsed + " }" if file == "batch_summary.json" else "{}"
            (folder / file).write_text(payload, encoding="utf-8")
            age = now - days * 86400
            os.utime(folder / file, (age, age))
        (folder / "model.stl").write_bytes(b"model")
        return folder

    expired = create_folder("DentalBatch_expired", 15, "2")
    recent = create_folder("DentalBatch_recent", 14, "2")
    open_batch = create_folder("DentalBatch_open", 21, "null")
    reviewing = create_folder("DentalBatch_reviewing", 21, "2")
    updated = create_folder("DentalBatch_updated", 21, "2")
    os.utime(updated / "batch_diagnostics.json", (now, now))
    unrelated = create_folder("Build_other_report", 21, "2")

    assert batch.remove_old_batch_reports(tmp_path, keep=[reviewing], now=now) == len(names)
    assert [path.name for path in expired.iterdir()] == ["model.stl"]
    for folder in (recent, open_batch, reviewing, updated, unrelated):
        assert all((folder / file).is_file() for file in names)


def test_gpu_batch_overlaps_one_prefetch_and_preserves_review_order(monkeypatch, tmp_path):
    next_recognition_started = Event()
    first_model_building = Event()
    finish_first_recognition = []
    workers = []
    live_counts = []

    class Worker:
        def __init__(self, cancelled):
            self.closed = False
            workers.append(self)

        def close(self):
            self.closed = True

    class Pipeline:
        def __init__(self, progress=None):
            self.progress = progress or (lambda *_: None)

        def run(self, source, settings, *, prepared_scan, tooth_recognition):
            assert prepared_scan == source.stem
            assert tooth_recognition == source.name
            if source.stem == "first":
                first_model_building.set()
                assert next_recognition_started.wait(5)
            else:
                assert live_counts == [0, 1]
            return SimpleNamespace(
                final_mesh=trimesh.creation.box(), report=SimpleNamespace(watertight=True, components=1),
                review_required=source.stem == "first", warnings=[],
            )

        @staticmethod
        def export(mesh, path):
            mesh.export(path)

    def prepare(path, pipeline, settings, worker, cancelled):
        assert workers == [worker] and not worker.closed
        if path.stem == "first":
            finish_first_recognition.append(path)
        else:
            assert finish_first_recognition and first_model_building.wait(5)
            next_recognition_started.set()
        return path, path.stem, path.name

    monkeypatch.setattr(batch, "GpuBatchWorker", Worker)
    monkeypatch.setattr(batch, "DentalModelPipeline", Pipeline)
    monkeypatch.setattr(batch, "_prepare_gpu_scan", prepare)
    inputs = [tmp_path / name for name in ("first.stl", "second.stl")]
    result = batch.prepare_batch(
        inputs, tmp_path, ModelSettings(tooth_gpu=True, gingival_margin_auto=True), lambda *_: None,
        changed=lambda run: live_counts.append(len(run.items)),
        staging_root=tmp_path,
    )
    assert [Path(item.source) for item in result.items] == inputs
    assert [item.artifact for item in result.items] == ["review/first_solid.stl", "ready/second_solid.stl"]
    assert all(not item.error for item in result.items)
    assert live_counts == [0, 1, 2]
    assert result.elapsed_seconds is not None and all(item.steps for item in result.items)
    assert workers[0].closed

def test_batch_overview_separates_current_exceptions_from_parallel_work(tmp_path):
    ready = batch.BatchItem("a.stl", artifact="a.stl", approved=True, auto_approved=True, steps=[
        {"stage": "Recognizing teeth on GPU", "seconds": 2, "background": True},
        {"stage": "Retry · Recognizing teeth on CPU", "seconds": 1},
    ])
    failed = batch.BatchItem("b.stl", error="Projected seam folded", steps=[
        {"stage": "Building flat base from the gingival outline", "seconds": 4},
    ])
    run = batch.BatchRun(tmp_path, [ready, failed])
    overview = run.overview()
    assert overview["counts"] == {"Auto-approved": 1, "Failed": 1}
    assert overview["stage_seconds"] == {"Base": 4, "Recognition": 3}
    assert overview["exception_issues"] == {"crossing seam": 1}
    assert run.share_report()["overview"] == overview
    assert "Base: 4.0 s" in run.report_text()


def test_batch_navigation_includes_all_or_only_exceptions():
    from dental_model_builder.gui import MainWindow

    items = [batch.BatchItem("a", review=True), batch.BatchItem("b", approved=True),
             batch.BatchItem("c", error="failure"), batch.BatchItem("d", review=True)]
    state = SimpleNamespace(batch_exceptions=SimpleNamespace(isChecked=lambda: True), retry_batch_entry=None)
    target = MainWindow._batch_navigation_target
    assert target(state, items, 0, 1) is items[2]
    assert target(state, items, 2, -1) is items[0]
    state.retry_batch_entry = (None, items[2])
    assert target(state, items, 0, 1) is items[3]
    assert target(state, items, 3, 1) is None
    state.batch_exceptions.isChecked = lambda: False
    assert target(state, items, 0, 1) is items[1]


def test_export_ready_can_repeat_as_new_copies(tmp_path):
    stage = tmp_path / "staging"
    stage.mkdir()
    destination = tmp_path / "exports"
    destination.mkdir()
    (stage / "ready.stl").write_bytes(b"prepared")
    run = batch.BatchRun(stage, [batch.BatchItem("scan.stl", artifact="ready.stl")])
    run.set_export_directory(destination)
    assert run.export_ready() == (1, [])
    assert run.export_ready() == (0, [])
    assert run.export_ready(include_exported=True) == (1, [])
    assert len(list(destination.glob("*.stl"))) == 2
