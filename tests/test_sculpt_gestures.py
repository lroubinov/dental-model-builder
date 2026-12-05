import time

import numpy as np
import pytest
import pyvista as pv
import trimesh
from PySide6.QtCore import QEvent, QPointF, QSettings, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QWidget

from pyvista import _vtk
from vtkmodules.vtkRenderingOpenGL2 import vtkGenericOpenGLRenderWindow

from dental_model_builder import gui


class OffscreenViewport:
    def __init__(self, parent):
        self.interactor = QWidget(parent)
        self.renderer_window = pv.Plotter(off_screen=True, window_size=(320, 320))
        # Mouse-event tests use CPU picking and inspect VTK actor data without drawing.
        self.interactor.resize(320, 320)
        self.renderer_window.suppress_rendering = True

    def __getattr__(self, name):
        return getattr(self.renderer_window, name)


@pytest.mark.parametrize('printable', [False, True])
@pytest.mark.parametrize('dyntopo', [False, True])
def test_mouse_strokes_commit(tmp_path, monkeypatch, printable, dyntopo):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    monkeypatch.setattr(gui.MainWindow, "_viewport_surface_points", lambda self, pixels: [None] * len(pixels))
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(str(tmp_path / "test.ini"), QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    window = gui.MainWindow()
    window.watch_timer.stop()
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=5)
    window.source_mesh = mesh
    window._initialize_manual_edit(mesh)
    if printable:
        window.result = gui.PipelineResult(stages={"Printable model": mesh}, report=gui.MeshReport.from_mesh(mesh))
    window._display_mesh(mesh, "Printable model" if printable else "Loaded scan")
    def current():
        return window.result.final_mesh if printable else window.source_mesh
    window.add_volume_button.click()
    window.brush_radius.setValue(2)
    window.plotter.renderer_window.camera_position = "xy"
    window.plotter.renderer_window.reset_camera()
    window.dyntopo.setChecked(dyntopo)
    rendered = []
    if dyntopo:
        mesh.metadata["engraving_tooth_columns"] = [[0, 0, 0]]
        window.color_model.blockSignals(True)
        window.color_model.setChecked(True)
        window.color_model.blockSignals(False)
        window._apply_model_color()
        display = window._display_dynamic_patch

        def record_patch(stroke):
            display(stroke)
            patch = window.plotter.renderer.actors["dyntopo_patch"]
            rendered.append(all(
                actor.mapper.dataset.GetPointData().GetNormals() is not None
                and actor.mapper.scalar_visibility and "Dental materials RGB" in actor.mapper.dataset.point_data
                for actor in (window.mesh_actor, patch)
            ))

        monkeypatch.setattr(window, "_display_dynamic_patch", record_patch)
    try:
        for mode, modifier in (("add", Qt.KeyboardModifier.ShiftModifier),
                               ("add", Qt.KeyboardModifier.ControlModifier),
                               ("add", Qt.KeyboardModifier.AltModifier),
                               ("simplify", Qt.KeyboardModifier.ShiftModifier),
                               ("simplify", Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.AltModifier),
                               ("simplify", Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.AltModifier)):
            window.smooth_mode.setCurrentIndex(window.smooth_mode.findData(mode))
            window.plotter.render()
            app.processEvents()
            previous = current()
            viewport = window.plotter.interactor
            pos = QPointF(viewport.width()/2, viewport.height()/2)
            left = Qt.MouseButton.LeftButton
            camera = np.asarray(window.plotter.camera.position)
            app.sendEvent(viewport, QMouseEvent(QEvent.Type.MouseButtonPress, pos, pos, left, left, modifier))
            if dyntopo and mode == "add" and modifier == Qt.KeyboardModifier.ShiftModifier:
                # Two turns arrive before Qt runs another timer tick.
                coords = [(0.09, 0), (0.09, 0.08), (0., 0.08), (0, 0)]
                for dx, dy in coords:
                    mouse = pos + QPointF(dx * viewport.width(), dy * viewport.height())
                    app.sendEvent(viewport, QMouseEvent(QEvent.Type.MouseMove, mouse, mouse,
                                                        Qt.MouseButton.NoButton, left, modifier))
                assert len(window.dynamic_path) == len(coords)
            app.sendEvent(viewport, QMouseEvent(QEvent.Type.MouseButtonRelease, pos, pos, left,
                                                Qt.MouseButton.NoButton, modifier))
            if dyntopo and mode == "add" and modifier == Qt.KeyboardModifier.ShiftModifier:
                assert len(window.dynamic_pending) == 4
            until = time.monotonic() + 15
            while (window.dynamic_job is not None or window.printable_edit_thread is not None) and time.monotonic() < until:
                app.processEvents()
                time.sleep(.002)
            assert current() is not previous, window.cleanup_status.text()
            if mode == "simplify" and modifier & Qt.KeyboardModifier.AltModifier:
                np.testing.assert_array_equal(current().faces, previous.faces)
                assert np.max(np.abs(current().vertices - previous.vertices)) > 0.001
                assert window.smooth_mode.currentData() == "simplify"
            np.testing.assert_allclose(window.plotter.camera.position, camera)
            if mode == "add" and modifier != Qt.KeyboardModifier.AltModifier:
                delta = current().bounds[1, 2] - previous.bounds[1, 2]
                assert delta > 0 if modifier == Qt.KeyboardModifier.ShiftModifier else delta < 0
        if dyntopo:
            assert rendered and all(rendered)
        if printable:
            # A duplicate triangle creates non-manifold edges but no open rim.
            window.smooth_mode.setCurrentIndex(window.smooth_mode.findData("add"))
            before = current()
            damaged = trimesh.Trimesh(before.vertices, np.vstack((before.faces, before.faces[:1])), process=False)
            report = gui.MeshReport.from_mesh(damaged)
            assert not report.watertight and report.boundary_edges == 0
            window._set_printable_version(damaged, report)
            assert window._printable_target() is None
            assert window.edit_tool == "smooth" and window.add_volume_button.isChecked()
            assert window.add_volume_button.isEnabled()
            window.add_volume_button.click()
            window.add_volume_button.click()
            assert window.edit_tool == "smooth" and window.add_volume_button.isChecked()
            assert "יותר משני משולשים" in window.progress_text.text()
    finally:
        # The edited models are synthetic fixtures, so discard them on close.
        monkeypatch.setattr(window, "_document_has_changes", lambda: False)
        window.close()
        window.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
