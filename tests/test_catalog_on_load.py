from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox, QPushButton, QTableWidget

from dental_model_builder import gui
from dental_model_builder.batch import BatchItem
from dental_model_builder.catalog import OPEN_DRAFT, SCAN, Catalog
from test_sculpt_gestures import OffscreenViewport


def write_scan(path, size=20.):
    """An open surface, like a raw scan."""
    mesh = trimesh.creation.box(extents=(size, size, 5)).subdivide()
    mesh.update_faces(mesh.triangles_center[:, 2] > -2.4)
    mesh.export(path)
    return path


def write_model(path, height=4.):
    trimesh.creation.box(extents=(10, 10, height)).export(path)
    return path


@pytest.fixture
def catalog(tmp_path):
    return Catalog(tmp_path / "library")


def test_scan_is_listed_once_and_readable_before_and_after_its_backup(catalog, tmp_path):
    source = write_scan(tmp_path / "Dana_20261111_UpperJaw.stl")
    raw = source.read_bytes()
    assert catalog.register_file(source) == catalog.register_file(source)
    model, = catalog.models()
    assert (model["patient"], model["jaw"], model["model_type"], model["packed_size"]) == ("Dana", "upper", SCAN, 0)
    assert catalog.read_stl(model) == raw
    assert catalog.pack_pending(lambda: True) == [] and not catalog.models()[0]["packed_size"]
    assert catalog.pack_pending() == []
    source.unlink()
    model, = catalog.models()
    assert model["packed_size"] and catalog.read_stl(model) == raw


def test_finished_model_replaces_the_scan_row_and_keeps_edited_details(catalog, tmp_path):
    source = write_scan(tmp_path / "Dana_UpperJaw.stl")
    identifier = catalog.register_file(source)
    catalog.pack_pending()
    catalog.update(identifier, "Dana Levi", "2026-12-01", "upper", "Clinic")
    ready = write_model(tmp_path / "ready.stl")
    assert catalog.archive(BatchItem(str(source), model_type="Full Base"), ready) == identifier
    model, = catalog.models()
    assert (model["patient"], model["clinic"], model["scan_date"], model["model_type"]) == (
        "Dana Levi", "Clinic", "2026-12-01", "Full Base")
    assert catalog.read_stl(model) == ready.read_bytes()
    assert [path.stem for path in (catalog.root / "archives").iterdir()] == [model["digest"]]
    assert source.is_file()
    # Loading the same scan again adds nothing. A later version of the model is still a row of its own.
    catalog.register_file(source)
    assert len(catalog.models()) == 1
    catalog.archive(BatchItem(str(source), model_type="Full Base"), write_model(tmp_path / "second.stl", 6))
    assert len(catalog.models()) == 2
    # A new scan saved under the same name is a new file.
    write_scan(source, 30.)
    catalog.register_file(source)
    assert [row["model_type"] for row in catalog.models()].count(SCAN) == 1


def test_scan_row_stays_when_the_original_file_is_gone(catalog, tmp_path):
    source = write_scan(tmp_path / "Dana_UpperJaw.stl")
    raw = source.read_bytes()
    catalog.register_file(source)
    catalog.pack_pending()
    source.unlink()
    catalog.archive(BatchItem(str(source), model_type="Full Base"), write_model(tmp_path / "ready.stl"))
    model, scan = catalog.models()
    assert (model["model_type"], scan["model_type"]) == ("Full Base", SCAN)
    assert catalog.read_stl(scan) == raw


def test_model_finished_while_its_scan_is_packed_leaves_no_stray_backup(catalog, tmp_path, monkeypatch):
    from dental_model_builder import stl_archive

    source = write_scan(tmp_path / "Dana_UpperJaw.stl")
    catalog.register_file(source)
    ready = write_model(tmp_path / "ready.stl")
    pack = stl_archive.pack_stl

    def interrupted(raw):
        monkeypatch.setattr(stl_archive, "pack_stl", pack)
        catalog.archive(BatchItem(str(source), model_type="Full Base"), ready)
        return pack(raw)

    monkeypatch.setattr(stl_archive, "pack_stl", interrupted)
    assert catalog.pack_pending() == []
    model, = catalog.models()
    assert [path.stem for path in (catalog.root / "archives").iterdir()] == [model["digest"]]


def test_scans_are_not_paired_until_both_models_are_built(catalog, tmp_path):
    upper = write_scan(tmp_path / "Dana_UpperJaw.stl")
    lower = write_scan(tmp_path / "Dana_LowerJaw.stl", 24.)
    ids = [catalog.register_file(path) for path in (upper, lower)]
    catalog.pair_unlinked_models()
    assert catalog.jaw_pairs() == []
    with pytest.raises(ValueError):
        catalog.save_jaw_pair(*ids)
    catalog.archive(BatchItem(str(upper), model_type="Full Base"), write_model(tmp_path / "u.stl"))
    assert catalog.jaw_pairs() == []
    catalog.archive(BatchItem(str(lower), model_type="Full Base"), write_model(tmp_path / "l.stl", 6))
    assert catalog.jaw_pairs() == [tuple(ids)]


def test_ready_model_is_listed_unless_it_is_a_copy_of_a_listed_model(catalog, tmp_path):
    source = write_model(tmp_path / "Dana_UPPER.stl")
    catalog.register_file(source, "Full Base")
    copy = tmp_path / "copy.stl"
    copy.write_bytes(source.read_bytes())
    catalog.register_file(copy, "Full Base")
    model, = catalog.models()
    assert model["model_type"] == "Full Base" and model["source"] == str(source.resolve())


@pytest.fixture
def window(tmp_path, monkeypatch, catalog):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    monkeypatch.setattr(gui, "Catalog", lambda: catalog)
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(str(tmp_path / "test.ini"), QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: None)
    window = gui.MainWindow()
    window.watch_timer.stop()
    yield window
    window.close()
    app.processEvents()


def settle(window):
    import time

    app = QApplication.instance()
    limit = time.time() + 30
    while window.busy or window.load_thread is not None:
        app.processEvents()
        assert time.time() < limit
        time.sleep(.005)
    window.archive_executor.submit(lambda: None).result(30)
    window.scan_backup_executor.submit(lambda: None).result(30)
    app.processEvents()


def test_loading_a_scan_lists_it_and_the_catalog_opens_it_as_a_scan(window, catalog, tmp_path):
    source = write_scan(tmp_path / "Dana_20261111_UpperJaw.stl")
    window.load_scan(str(source))
    settle(window)
    row, = catalog.models()
    assert row["model_type"] == SCAN and row["packed_size"]
    original = window.source_mesh.vertices.copy()
    source.unlink()  # the catalog copy is enough
    window._request_catalog_document(row)
    settle(window)
    assert window.current_stage_name == "Loaded scan" and window.result is None
    assert np.allclose(window.source_mesh.vertices, original)
    assert window.source_path == source and not window._opening_catalog_document
    assert not window._document_has_changes() and window.create_button.isEnabled()
    assert len(catalog.models()) == 1


def test_loading_ready_and_open_models_lists_them(window, catalog, tmp_path):
    ready = write_model(tmp_path / "Dana_UPPER.stl")
    window.load_scan(str(ready), prepared=True)
    settle(window)
    row, = catalog.models()
    assert row["model_type"] == "Full Base"
    window._request_catalog_document(row)
    settle(window)
    assert window.result is not None and len(catalog.models()) == 1
    opened = write_scan(tmp_path / "Avi_UPPER.stl")
    window.load_scan(str(opened), prepared=True)
    settle(window)
    row = catalog.models()[0]
    assert row["model_type"] == OPEN_DRAFT
    window._request_catalog_document(row)
    settle(window)
    assert window._has_open_printable_draft()
    assert window.result.final_mesh.metadata["model_type"] != OPEN_DRAFT


def test_batch_lists_every_scan_when_it_starts(window, catalog, tmp_path, monkeypatch):
    monkeypatch.setattr(gui.BatchWorker, "run", lambda self: self.failed.emit("stopped"))
    paths = [write_scan(tmp_path / f"{name}_UpperJaw.stl", size) for name, size in (("Dana", 20.), ("Avi", 24.))]
    window.start_batch(paths, destination=str(tmp_path / "out"))
    settle(window)
    assert {row["patient"] for row in catalog.models()} == {"Dana", "Avi"}
    assert {row["model_type"] for row in catalog.models()} == {SCAN}
    while window.batch_thread is not None:
        QApplication.instance().processEvents()


def test_catalog_window_shows_scans_but_does_not_offer_them_as_a_pair(window, catalog, tmp_path, monkeypatch):
    catalog.register_file(write_scan(tmp_path / "Dana_UpperJaw.stl"))
    seen = []

    def inspect(dialog):
        table = dialog.findChild(QTableWidget)
        pair = next((button for button in dialog.findChildren(QPushButton) if button.text() == window._t("פתח זוג לסתות…")), None)
        seen.append(SimpleNamespace(rows=table.rowCount(), pair=pair.isEnabled(),
                                    text=table.item(0, 5).text() if table.rowCount() else None))

    monkeypatch.setattr(QDialog, "exec", inspect)
    window._show_catalog()
    window._show_catalog(reference=True)
    assert seen[0].rows == 1 and not seen[0].pair and seen[0].text == window._t("Scan, not built yet")
    assert seen[1].rows == 0
