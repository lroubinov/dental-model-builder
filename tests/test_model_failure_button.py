from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QDialog, QListWidget, QMessageBox, QTextBrowser, QWidget

from dental_model_builder import batch, failure_cases, gui
from test_sculpt_gestures import OffscreenViewport


@pytest.fixture
def window(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(str(tmp_path / "test.ini"), QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    monkeypatch.setattr(failure_cases, "failure_cases_folder", lambda **_: tmp_path)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: None)
    window = gui.MainWindow()
    window.watch_timer.stop()
    window.shown = []

    def record(dialog):
        window.shown.append((dialog.findChild(QListWidget).count(), dialog.findChild(QTextBrowser).toPlainText()))

    monkeypatch.setattr(QDialog, "exec", record)
    yield window
    window.close()
    app.processEvents()


def test_model_window_explains_its_own_batch_failure(window, tmp_path):
    button = window.failure_reason_button
    assert button.isHidden()
    items = [batch.BatchItem("a.stl", error="Unexpected scan opening"), batch.BatchItem("b.stl", error="Projected seam folds")]
    run = batch.BatchRun(tmp_path, items)
    window._show_batch_failure((run, items[1]))
    assert not button.isHidden()
    button.click()
    count, text = window.shown[0]
    assert count == 1 and text.startswith("b") and "Projected seam folds" in text
    window.retry_batch_entry = run, items[1]
    window._update_batch_navigation()
    assert button.isHidden()  # being rebuilt
    window._on_rebuild_failed("The new failure")
    assert not button.isHidden()
    button.click()
    assert "The new failure" in window.shown[1][1]
    items[1].error = None
    window._update_batch_navigation()
    assert button.isHidden()


def test_model_window_explains_a_failed_single_build(window, tmp_path):
    window.source_path = tmp_path / "single.stl"
    window._remember_failure_geometry(SimpleNamespace(
        diagnostic_mesh=trimesh.creation.box(extents=(20, 20, 2)), diagnostic_points=np.array([[5., 5., 1.]]), diagnostic_tooth=37))
    window._on_failed("Unexpected scan opening")
    assert not window.failure_reason_button.isHidden()
    window.failure_reason_button.click()
    window._show_failure_report()  # the menu item shows the same failure when there is no Batch
    assert [count for count, _ in window.shown] == [1, 1]
    assert all(text.startswith("single") and "37" in text for _, text in window.shown)
    window.source_path = tmp_path / "other.stl"
    window._update_batch_navigation()
    assert window.failure_reason_button.isHidden()
