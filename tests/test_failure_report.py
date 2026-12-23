import numpy as np
import pytest
import trimesh

from dental_model_builder import batch, failure_report
from dental_model_builder.help_texts import FAILURE_CAUSES


def _run(tmp_path):
    items = [batch.BatchItem("a.stl", error="Unexpected scan opening"), batch.BatchItem("b.stl", artifact="ready/b.stl"),
             batch.BatchItem("c.stl", error="Unexpected scan opening", failure_preview="failed/c.stl", failure_tooth=16)]
    return batch.BatchRun(tmp_path, items, started_at=1.8e9)


def test_only_open_failures_of_this_batch_are_listed(tmp_path):
    run = _run(tmp_path)
    assert [item.source for item in failure_report.open_failures(run)] == ["a.stl", "c.stl"]
    run.items[0].error = None  # rebuilt successfully
    assert [item.source for item in failure_report.open_failures(run)] == ["c.stl"]
    assert failure_report.open_failures(run, rebuilding=run.items[2]) == []


def test_case_folder_prefers_the_saved_copy(tmp_path):
    run = _run(tmp_path)
    assert failure_report.case_folder(run, run.items[0]) == tmp_path
    saved = tmp_path / "saved"
    saved.mkdir()
    run.items[0].diagnostics.append(f"Saved for diagnosis: {saved}")
    assert failure_report.case_folder(run, run.items[0]) == saved


@pytest.mark.parametrize("failure, cause", [
    ("Automatic cut attempts failed:\n• Auto — Unexpected scan opening (5 mm perimeter)\n• 5 mm — Projected seam cannot be "
     "repaired locally\n• 6 mm — Unexpected scan opening (9 mm perimeter)", "hole"),
    ("The trim left 2 components with 60.1 mm² separated from the main scan.", "fragment"),
    ("The cut edge overlaps itself when projected onto the base (3 mm² total overlap).", "fold"),
    ("The 3 mm Hollow cavity split into 2 openings at the base.", "cavity"),
    ("Something new", "other"),
])
def test_cause_is_explained_in_both_languages(failure, cause):
    report = {"failure": failure, "failure_tooth": 16, "source_scan": {"name": "a <b>.stl"}}
    assert failure_report.failure_cause(report) == cause
    for language in ("he", "en"):
        text = failure_report.report_html(report, language)
        assert FAILURE_CAUSES[language][cause][0] in text and "16" in text and "a &lt;b&gt;" in text


def test_every_cause_has_text_in_both_languages():
    names = {name for name, _ in failure_report.CAUSE_PATTERNS} | {"other"}
    assert set(FAILURE_CAUSES["he"]) == set(FAILURE_CAUSES["en"]) == names


def test_picture_marks_the_failure_and_is_optional(tmp_path):
    run = _run(tmp_path)
    item = run.items[2]
    item.failure_points = [[5, 5, 1]]
    report = failure_report.item_report(run, item)
    assert failure_report.failure_picture(tmp_path, report) is None
    (tmp_path / "failed").mkdir()
    trimesh.creation.box(extents=(20, 20, 2)).export(tmp_path / "failed" / "c.stl")
    picture = failure_report.failure_picture(tmp_path, report)
    red = np.argwhere((picture == (225, 20, 20)).all(axis=2))
    row, column = (red.min(axis=0) + red.max(axis=0)) / 2
    assert column > 310 and row < 310
    assert failure_report.failure_picture(tmp_path, {**report, "failure_points": []}) is None
    assert failure_report.failure_picture(tmp_path, failure_report.item_report(run, run.items[0])) is None


def test_single_build_report_uses_the_cut_in_memory(tmp_path):
    from types import SimpleNamespace

    failure = SimpleNamespace(diagnostic_mesh=trimesh.creation.box(extents=(20, 20, 2)), diagnostic_points=np.array([[5., 5., 1.]]),
                              diagnostic_tooth=37)
    report = failure_report.build_report(tmp_path / "a.stl", "Unexpected scan opening", failure)
    assert failure_report.case_title(report) == "a" and report["failure_tooth"] == 37
    assert failure_report.failure_picture(None, report) is not None
    assert failure_report.failure_picture(None, failure_report.build_report("a.stl", "Out of memory")) is None
