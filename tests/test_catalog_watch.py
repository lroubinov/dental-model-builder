import json
from pathlib import Path

import numpy as np
import trimesh

from dental_model_builder.batch import BatchItem, BatchRun
from dental_model_builder.catalog import Catalog, copy_legacy_catalog, data_root, filter_models, scan_details
from dental_model_builder.folder_watch import WatchQueue
from dental_model_builder.pipeline import ModelSettings
from dental_model_builder.stl_archive import RECORD, pack_stl, unpack_stl


def test_catalog_retains_exact_stl_and_derives_clinic_only_from_subfolders(tmp_path, monkeypatch):
    monkeypatch.setattr("dental_model_builder.catalog.file_arrival_date", lambda _: "2026-12-01")
    watched = tmp_path / "inbox"
    clinic = watched / "Clinic A"
    clinic.mkdir(parents=True)
    name = "שם מלא_20261111145705_UpperJaw.stl"
    assert scan_details(watched / name, watched) == ("שם מלא", "2026-11-11", "upper", None)
    assert scan_details(clinic / name, watched)[-1] == "Clinic A"
    source = clinic / name
    source.write_bytes(b"source")
    ready = tmp_path / "approved.stl"
    raw = bytearray(trimesh.creation.annulus(r_min=3, r_max=5, height=4).export(file_type="stl"))
    records = np.frombuffer(raw, RECORD, offset=84)
    records["attr"][0] = 1
    del records
    ready.write_bytes(raw)
    assert unpack_stl(pack_stl(raw)) == raw
    assert unpack_stl(pack_stl(b"solid text STL")) == b"solid text STL"
    catalog = Catalog(tmp_path / "library")
    item = BatchItem(str(source), artifact="approved.stl", model_type="Hollow")
    assert catalog.archive(item, ready, watched) == catalog.archive(item, ready, watched)
    model, = catalog.models()
    assert (model["patient"], model["jaw"], model["clinic"], model["scan_date"]) == (
        "שם מלא", "upper", "Clinic A", "2026-12-01",
    )
    target = tmp_path / "restored.stl"
    catalog.restore(model, target)
    assert target.read_bytes() == raw


def test_delete_catalog_model_keeps_shared_backup_until_last_reference(tmp_path):
    catalog = Catalog(tmp_path / "library")
    stl = tmp_path / "export.stl"
    trimesh.creation.box().export(stl)
    raw = stl.read_bytes()
    for name in ("first", "second"):
        item = BatchItem(str(tmp_path / f"{name}.stl"), engraving_geometry={"engraved_name": True})
        catalog.archive(item, stl)
    first, second = catalog.models()
    catalog.delete(first)
    assert catalog.models() == [second] and catalog.read_stl(second) == raw
    catalog.delete(second)
    assert catalog.models() == [] and not list((catalog.root / "archives").iterdir())
    assert stl.read_bytes() == raw
    catalog.archive(BatchItem(first["source"]), stl)
    assert catalog.models()[0]["engraving_geometry"] is None


def test_watch_queue_ignores_existing_stls_and_waits_for_stable_new_versions(tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "existing.stl").write_bytes(b"existing")
    queue = WatchQueue(tmp_path / "library")
    queue.configure(inbox, ModelSettings())
    first = queue.detect(set(), inbox)
    assert not queue.pending(inbox)
    new = inbox / "new.stl"
    new.write_bytes(b"copying")
    second = queue.detect(first, inbox)
    new.write_bytes(b"fully copied")
    third = queue.detect(second, inbox)
    assert not queue.pending(inbox)
    current = queue.detect(third, inbox)
    claimed = queue.take(inbox)
    assert list(claimed) == [str(new.resolve())]
    queue.recover()
    assert queue.take(inbox) == claimed
    queue.complete(next(iter(claimed.values())), "done")
    queue.detect(current, inbox)
    assert not queue.pending(inbox)


def test_watch_destination_edits_preserve_jobs_and_skip_exports(tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    queue = WatchQueue(tmp_path / "storage")
    old = inbox / "finished"
    queue.configure(inbox, ModelSettings(), old)
    source = inbox / "new.stl"
    source.write_bytes(b"scan")
    (old / "export.stl").write_bytes(b"output")
    previous = queue.detect(set(), inbox)
    destination = inbox / "new exports"
    queue.configure(inbox, ModelSettings(wall_thickness_mm=3), destination)
    (destination / "another.stl").write_bytes(b"export")
    reopened = WatchQueue(queue.storage)
    root, settings, saved = reopened.configuration(with_destination=True)
    assert root == inbox and saved == destination and settings["wall_thickness_mm"] == 3
    current = reopened.detect(previous, root)
    reopened.detect(current, root)
    assert list(reopened.take(root)) == [str(source)]


def test_watch_arrival_date_survives_an_unstable_copy_and_delayed_archiving(tmp_path, monkeypatch):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    storage = tmp_path / "library"
    queue = WatchQueue(storage)
    queue.configure(inbox, ModelSettings())
    day = "2026-11-30"
    monkeypatch.setattr("dental_model_builder.folder_watch.local_scan_date", lambda: day)
    source = inbox / "name_20260715_LowerJaw.stl"
    source.touch()
    first = queue.detect(set(), inbox)
    assert not queue.pending(inbox)

    day = "2026-12-01"
    source.write_bytes(b"finished writing after midnight")
    # A fresh watcher can still read the date from before the copy stabilised.
    queue = WatchQueue(storage)
    second = queue.detect(set(), inbox)
    assert first != second and not queue.pending(inbox)
    queue.detect(second, inbox)
    jobs = queue.take(inbox)
    dates = queue.job_arrival_dates(jobs)
    assert dates == {str(source.resolve()): "2026-11-30"}

    ready = tmp_path / "model.stl"
    trimesh.creation.box().export(ready)
    item = BatchItem(str(source), model_type="Full Base", arrival_date=dates[str(source.resolve())])
    source.unlink()
    catalog = Catalog(storage)
    catalog.archive(item, ready, inbox)
    assert catalog.models()[0]["scan_date"] == "2026-11-30"


def test_catalog_search_and_storage_copy_preserve_the_original(tmp_path, monkeypatch):
    old = tmp_path / "previous"
    local = tmp_path / "Local"
    monkeypatch.delenv("DENTAL_MODEL_DATA", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    new = data_root()
    assert new == local / "DentalModelBuilder"
    item = BatchItem(str(tmp_path / "גדי רון_20261111_UpperJaw.stl"), model_type="Full Base")
    item.engraving_geometry = {"engraving_molar_targets": [[1, 2, 3]]}
    stl = tmp_path / "model.stl"
    trimesh.creation.box().export(stl)
    identifier = Catalog(old).archive(item, stl)
    Catalog(old).update(identifier, "גדי רון", "2026-11-11", "upper", "מרפאת אביב")
    copy_legacy_catalog(new, legacy=old)
    restored, = filter_models(Catalog(new).models(), "רון אביב 2026", "upper")
    assert restored["id"] == identifier
    assert not filter_models(Catalog(new).models(), "רון", "lower")
    assert filter_models(Catalog(new).models(), "עליונה") == [restored]
    assert filter_models(Catalog(new).models(), "", clinic="מרפאת אביב") == [restored]
    assert not filter_models(Catalog(new).models(), "", clinic="")
    assert json.loads(restored["engraving_geometry"]) == item.engraving_geometry
    assert Catalog(new).read_stl(restored) == stl.read_bytes()
    target = tmp_path / "restored.stl"
    Catalog(new).restore(restored, target)
    assert target.read_bytes() == stl.read_bytes()
    assert (old / "catalog.sqlite3").is_file() and list((old / "archives").glob("*.dmb"))

def test_anonymous_diagnostics_omit_paths_names_dates_and_raw_failure_text(tmp_path):
    private_name = "Patient Example"
    item = BatchItem(
        str(Path("private") / private_name / "20261111_UpperJaw.stl"),
        error=f"{private_name}: projected seam crosses", model_type="Hollow",
        steps=[{"stage": f"{private_name} loaded", "seconds": 3},
               {"stage": "Trying 6 mm from saved tooth recognition", "seconds": 2}],
    )
    report = BatchRun(tmp_path, [item]).share_report()
    exported = json.dumps(report)
    assert private_name not in exported and "20261111" not in exported and ".stl" not in exported
    assert report["models"][0]["issues"] == ["crossing seam"]


def test_background_activity_is_reported_and_window_mode_is_remembered(tmp_path):
    import sqlite3
    import time as clock

    queue = WatchQueue(tmp_path / "storage")
    assert not queue.visible_mode()
    queue.set_visible_mode(True)
    assert queue.visible_mode()
    queue.set_visible_mode(False)
    assert not queue.visible_mode()
    with queue._connect() as db:
        db.execute("INSERT INTO jobs(root,path,size,mtime,state) VALUES('r','a.stl',1,1,'running')")
        db.execute("INSERT INTO jobs(root,path,size,mtime,state) VALUES('r','b.stl',1,2,'running')")
    start = clock.time() - 1
    queue.complete(1, "done", "report")
    queue.complete(2, "pending")
    rows = queue.activity_since(start)
    assert [(row["path"], row["state"]) for row in rows] == [("a.stl", "done")]
    assert queue.activity_since(clock.time() + 5) == []


def test_find_chitubox_prefers_pro_and_reports_missing(tmp_path):
    from dental_model_builder.slicer import find_chitubox, open_in_chitubox

    assert find_chitubox([str(tmp_path)]) is None
    (tmp_path / "CHITUBOX").mkdir()
    (tmp_path / "CHITUBOX" / "CHITUBOX.exe").write_bytes(b"")
    assert find_chitubox([str(tmp_path)]).name == "CHITUBOX.exe"
    (tmp_path / "CHITUBOX Pro").mkdir()
    (tmp_path / "CHITUBOX Pro" / "CHITUBOX Pro.exe").write_bytes(b"")
    assert find_chitubox([str(tmp_path)]).name == "CHITUBOX Pro.exe"
    import pytest
    with pytest.raises(OSError):
        open_in_chitubox([], executable=tmp_path / "CHITUBOX" / "CHITUBOX.exe")


def test_find_chitubox_prefers_pro_and_reports_missing(tmp_path):
    import pytest
    from dental_model_builder.slicer import find_chitubox, open_in_chitubox

    assert find_chitubox([str(tmp_path)]) is None
    (tmp_path / "CHITUBOX").mkdir()
    (tmp_path / "CHITUBOX" / "CHITUBOX.exe").write_bytes(b"")
    assert find_chitubox([str(tmp_path)]).name == "CHITUBOX.exe"
    (tmp_path / "CHITUBOX Pro").mkdir()
    (tmp_path / "CHITUBOX Pro" / "CHITUBOX Pro.exe").write_bytes(b"")
    assert find_chitubox([str(tmp_path)]).name == "CHITUBOX Pro.exe"
    with pytest.raises(OSError):
        open_in_chitubox([], executable=tmp_path / "CHITUBOX" / "CHITUBOX.exe")
