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
            window.simplify_mesh.setChecked(mode == "simplify")
            window.smooth_mode.setCurrentIndex(window.smooth_mode.findData("smooth" if mode == "simplify" else mode))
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
                assert window._sculpt_mode() == "simplify"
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
            assert "more than two triangles" in window.progress_text.text()
    finally:
        # The edited models are synthetic fixtures, so discard them on close.
        monkeypatch.setattr(window, "_document_has_changes", lambda: False)
        window.close()
        window.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_selection_dock_follows_marked_faces(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(str(tmp_path / "dock.ini"), QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    window = gui.MainWindow()
    window.watch_timer.stop()
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=5)
    window.source_mesh = mesh
    window._initialize_manual_edit(mesh)
    window._display_mesh(mesh, "Loaded scan")
    window.show()
    assert getattr(window, "_selection_dock", None) is None or not window._selection_dock.isVisible()
    window.pending_face_mask[:20] = True
    window._draw_selection_preview()
    dock = window._selection_dock
    assert dock.isVisible() and set(window._selection_buttons) == {"delete", "delete_fill", "fill", "spacer"}
    assert window._selection_count.text() == "20"
    window.pending_face_mask[:] = False
    window._draw_selection_preview()
    assert not dock.isVisible()
    window.close()


@pytest.mark.parametrize("printable", [False, True])
def test_fill_is_always_first_in_the_tools_strip_and_needs_no_marking(tmp_path, monkeypatch, printable):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    ini = str(tmp_path / "fill.ini")
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(ini, QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    window = gui.MainWindow()
    window.watch_timer.stop()
    # An icon order saved before Fill was in the strip, with the marking tools at the far end.
    keys = [b.property("tool_key") for _, b in window._tool_items() if b is not window.fill_hole_button]
    window.settings_store.setValue("tool_order", keys[::-1])
    window.close()

    window = gui.MainWindow()
    window.watch_timer.stop()
    window.resize(1100, 480)
    window.show()
    fill = window.fill_hole_button
    assert window._tool_buttons()[0][1] is fill
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=5)
    opened = trimesh.Trimesh(mesh.vertices, mesh.faces[4:], process=False)
    offered = []

    def run_dialog(dialog):
        offered.append(dialog.findChild(gui.QListWidget).count())
        return gui.QDialog.DialogCode.Rejected

    monkeypatch.setattr(gui.QDialog, "exec", run_dialog)
    for shown, openings in ((mesh, 0), (opened, 1)):
        window.source_mesh = shown
        window._initialize_manual_edit(shown)
        if printable:
            window.result = gui.PipelineResult(stages={"Printable model": shown}, report=gui.MeshReport.from_mesh(shown))
        window._display_mesh(shown, "Printable model" if printable else "Loaded scan")
        app.processEvents()
        assert not window.pending_face_mask.any()
        assert fill.isEnabled() and not fill.visibleRegion().isEmpty()
        offered.clear()
        fill.click()
        assert offered == [openings][:openings]
    window._set_busy(True)
    assert fill.isVisible() and not fill.isEnabled()
    window._set_busy(False)

    # Marking an area brings the panel with all its actions, also from behind another panel's tab.
    if printable:
        window._set_edit_tool("lasso")
    window._mark_faces(np.arange(3), "Lasso")
    assert all(button.isVisible() for button in window._selection_buttons.values())
    window._clear_pending_selection()
    assert not window._selection_dock.isVisible() and fill.isVisible()
    window.tabifyDockWidget(window.mesh_tools_strip, window._selection_dock)
    window.mesh_tools_strip.raise_()
    window._mark_faces(np.arange(3), "Lasso")
    app.processEvents()
    assert not window._selection_buttons["delete"].visibleRegion().isEmpty()
    window._clear_pending_selection()
    window.close()


def test_panel_snaps_to_edges_and_remembers_position(tmp_path, monkeypatch):
    from PySide6.QtCore import QPoint, QRect

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    ini = str(tmp_path / "panels.ini")
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(ini, QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    window = gui.MainWindow()
    window.watch_timer.stop()
    window.show()
    panel = window.reference_dock
    panel.show()
    viewport = QRect(window.plotter.interactor.mapToGlobal(QPoint()), window.plotter.interactor.size())
    panel.setProperty("side_attached", False)
    panel.move(viewport.left() + 10, viewport.bottom() - panel.frameGeometry().height() - 9)
    window._snap_panel_to_viewport_edges(panel)
    frame = panel.frameGeometry()
    assert frame.left() == viewport.left() and frame.bottom() == viewport.bottom()
    window._save_panel_position(panel)
    panel.move(viewport.center())
    panel.setProperty("side_attached", False)
    window._restore_panel_position(panel)
    assert panel.frameGeometry().topLeft() == frame.topLeft()
    window.close()


def test_add_tooth_is_available_on_opened_printable_stl_without_recognition(tmp_path, monkeypatch):
    from pathlib import Path

    from dental_model_builder.tooth_library import attach_crown, load_crown, position_crown

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(str(tmp_path / "tooth.ini"), QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    window = gui.MainWindow()
    window.watch_timer.stop()
    slab = trimesh.creation.box(extents=(40, 20, 12))
    slab.apply_translation([0, 0, 6])
    slab = slab.subdivide().subdivide()
    slab.metadata["model_type"] = "Full Base"
    window.pending_source_path = Path("opened_printable.stl")
    window._on_load_complete(slab, gui._model_preview(slab), gui.MeshReport.from_mesh(slab))
    window._update_edit_controls()
    assert window.current_stage_name == "Printable model"
    assert not slab.metadata.get("color_crown_cells") and not slab.metadata.get("engraving_tooth_columns")
    assert window.add_tooth_button.isEnabled()
    library = Path(__file__).resolve().parents[1] / "Tooth Library STL"
    paths = sorted(library.glob("*/*.stl"))
    if paths:
        crown = load_crown(paths[0])
        tooth = position_crown(crown, [[-6, 0, 12], [6, 0, 12], [0, 0, 11.5]], 1.0, (0, 0, 0), (0, 0, 0))
        attached = attach_crown(slab, tooth)
        assert attached.is_volume and attached.body_count == 1 and attached.metadata["attached_crowns"]
    window.close()


def test_main_panels_dock_to_any_edge_and_are_remembered(tmp_path, monkeypatch):
    from PySide6.QtCore import Qt as QtCore

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    ini = str(tmp_path / "docks.ini")
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(ini, QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    window = gui.MainWindow()
    window.watch_timer.stop()
    window.show()
    area = QtCore.DockWidgetArea
    assert window.dockWidgetArea(window.mesh_tools_strip) == area.RightDockWidgetArea
    assert window.dockWidgetArea(window._settings_dock) == area.LeftDockWidgetArea
    # Delete and Delete & fill are not permanent tools. Fill is.
    for button in (window.delete_only_button, window.apply_lasso_button):
        assert not window._tools_scroll.isAncestorOf(button)
    assert window._tools_scroll.isAncestorOf(window.fill_hole_button) and not window.fill_hole_button.isHidden()
    window.addDockWidget(area.TopDockWidgetArea, window.mesh_tools_strip)
    window.addDockWidget(area.RightDockWidgetArea, window._settings_dock)
    app.processEvents()
    assert window._tools_layout.direction() == gui.QBoxLayout.Direction.LeftToRight
    window.pending_face_mask = None
    window._update_selection_dock(False)
    window.close()
    reopened = gui.MainWindow()
    reopened.watch_timer.stop()
    assert reopened.dockWidgetArea(reopened.mesh_tools_strip) == area.TopDockWidgetArea
    assert reopened.dockWidgetArea(reopened._settings_dock) == area.RightDockWidgetArea
    reopened.close()


def test_model_browser_and_toolbars_dock_to_every_edge(tmp_path, monkeypatch):
    from PySide6.QtCore import Qt as QtCore

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(str(tmp_path / "all.ini"), QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    window = gui.MainWindow()
    window.watch_timer.stop()
    window.show()
    window.reference_dock.show()
    area = QtCore.DockWidgetArea
    for edge in (area.LeftDockWidgetArea, area.TopDockWidgetArea, area.BottomDockWidgetArea, area.RightDockWidgetArea):
        window.addDockWidget(edge, window.reference_dock)
        app.processEvents()
        assert window.dockWidgetArea(window.reference_dock) == edge
    # The workspace header is a fixed top bar, so the right-hand tools start beneath it.
    assert window.toolBarArea(window._header_bar) == QtCore.ToolBarArea.TopToolBarArea
    assert window.mesh_tools_strip.geometry().top() >= window._header_bar.geometry().bottom()
    window.close()


def test_add_tooth_on_closed_scan_opens_it_as_a_model_without_recognition(tmp_path, monkeypatch):
    from pathlib import Path
    from unittest.mock import Mock

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(str(tmp_path / "t2.ini"), QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    window = gui.MainWindow()
    window.watch_timer.stop()
    slab = trimesh.creation.box(extents=(40, 20, 12))
    slab.apply_translation([0, 0, 6])
    path = tmp_path / "finished.stl"
    slab.export(path)
    window.pending_source_path = path
    window._on_load_complete(slab, gui._model_preview(slab), None)  # a raw load: stage "Loaded scan"
    window.create_model = Mock()
    loaded = []
    monkeypatch.setattr(window, "load_scan", lambda p, **kw: loaded.append((p, kw)))
    monkeypatch.setattr(window, "_confirm_document_change", lambda action: action())
    assert window._loaded_scan_editable()
    assert window._printable_for_tool(lambda: None) is None
    window.create_model.assert_not_called()
    assert loaded and loaded[0][1] == {"prepared": True} and window._tool_after_load is not None
    window.close()


def test_document_overlay_color_button_and_batch_multi_delete_wiring(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(str(tmp_path / "o.ini"), QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    window = gui.MainWindow()
    window.watch_timer.stop()
    window.show()
    window.patient_label.setText("Test Patient")
    window.patient_label.setVisible(True)
    window.file_label.setText("scan.stl\n1,000 triangles")
    window._refresh_document_overlay()
    assert window.document_overlay.isVisible()
    assert "Test Patient" in window.document_overlay.text() and "scan.stl" in window.document_overlay.text()
    assert "triangles" not in window.document_overlay.text()
    window._toggle_document_overlay(False)
    assert not window.document_overlay.isVisible()
    assert window.color_model.parent() is not None and window.color_model.isCheckable()
    window.close()


def test_slider_spin_box_behaves_like_a_spin_box():
    app = QApplication.instance() or QApplication([])
    box = gui.SliderSpinBox()
    box.setRange(0, 100)
    box.setSingleStep(10)
    box.setValue(40)
    assert box.slider.value() == 40 and box.value() == 40
    seen = []
    box.valueChanged.connect(seen.append)
    box.slider.setValue(70)
    assert box.value() == 70 and seen == [70]
    box.setPrefix("Hardness ")
    box.setSuffix(" %")
    assert box.name_label.text() == "Hardness" and box.value_label.text() == "70%"


def test_drop_opens_a_mesh_file_and_help_about_exist(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from PySide6.QtCore import QMimeData, QUrl
    from PySide6.QtWidgets import QMenu

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(str(tmp_path / "d.ini"), QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    window = gui.MainWindow()
    window.watch_timer.stop()
    assert window.acceptDrops()
    scan = tmp_path / "scan.stl"
    scan.write_bytes(b"solid x")
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(scan))])
    event = Mock()
    event.mimeData.return_value = mime
    window.dragEnterEvent(event)
    event.acceptProposedAction.assert_called_once()
    other = QMimeData()
    other.setUrls([QUrl.fromLocalFile(str(tmp_path / "notes.txt"))])
    event2 = Mock()
    event2.mimeData.return_value = other
    window.dragEnterEvent(event2)
    event2.ignore.assert_called_once()
    titles = [action.text() for menu in window.menuBar().findChildren(QMenu) for action in menu.actions()]
    assert "Help…" in titles and "About…" in titles and "Export settings…" in titles
    window.close()


def test_tool_icons_can_be_reordered_and_the_order_is_remembered(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    ini = str(tmp_path / "order.ini")
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(ini, QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    window = gui.MainWindow()
    window.watch_timer.stop()
    keys = [b.property("tool_key") for _, b in window._tool_buttons()]
    assert len(keys) > 5
    window._apply_tool_order([keys[-1], *keys[:-1]])
    assert [b.property("tool_key") for _, b in window._tool_buttons()][0] == keys[-1]
    window._save_tool_order()
    window.close()
    again = gui.MainWindow()
    again.watch_timer.stop()
    assert [b.property("tool_key") for _, b in again._tool_buttons()][0] == keys[-1]
    again._reset_panel_layout()
    assert [b.property("tool_key") for _, b in again._tool_buttons()] == keys
    again.close()


def test_sculpt_modes_are_smooth_flatten_add_with_shrink_and_simplify_options(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(str(tmp_path / "m.ini"), QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    window = gui.MainWindow()
    window.watch_timer.stop()
    keys = [window.smooth_mode.itemData(i) for i in range(window.smooth_mode.count())]
    assert keys == ["smooth", "flatten", "add"] and window.smooth_mode.currentData() == "smooth"
    assert window._sculpt_mode() == "smooth"
    window.shrink_amount.setValue(40)
    assert window._sculpt_mode() == "shrink"
    window.simplify_mesh.setChecked(True)
    assert window._sculpt_mode() == "simplify" and window.dyntopo.isChecked()
    window.dyntopo.setChecked(False)
    assert not window.simplify_mesh.isChecked()
    assert all(window.smooth_mode.itemData(i, Qt.ItemDataRole.ToolTipRole) for i in range(3))
    assert "Undo" in window.undo_edit_button.toolTip() and len(window.reset_edit_button.toolTip()) > 30
    window.close()


def test_retainer_spacer_raises_the_marked_scan_area(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    monkeypatch.setattr(gui.QInputDialog, "getDouble", lambda *args, **kwargs: (0.3, True))
    window = gui.MainWindow()
    window.watch_timer.stop()
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=5)
    window.source_mesh = mesh
    window._initialize_manual_edit(mesh)
    window._display_mesh(mesh, "Loaded scan")
    centers = mesh.triangles_center
    window.pending_face_mask = np.zeros(len(mesh.faces), dtype=bool)
    window.pending_face_mask[centers[:, 2] > 3.6] = True
    before = window.source_mesh.vertices.copy()
    window._add_retainer_spacer()
    until = time.monotonic() + 20
    while (window.printable_edit_thread is not None or window.busy) and time.monotonic() < until:
        app.processEvents()
        time.sleep(.005)
    after = window.source_mesh.vertices
    grown = np.linalg.norm(after, axis=1) - np.linalg.norm(before, axis=1)
    assert grown.max() > 0.15, window.cleanup_status.text()
    assert (grown < -1e-6).sum() == 0
    monkeypatch.setattr(gui.MainWindow, "_confirm_document_change", lambda self, proceed, *args, **kwargs: proceed())
    window.close()


def test_tool_moved_across_a_divider_stays_there_after_restart(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    ini = str(tmp_path / "divider.ini")
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(ini, QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    window = gui.MainWindow()
    window.watch_timer.stop()
    undo = window.undo_edit_button
    layout = window._tools_layout
    divider_index = next(i for i, w in window._tool_items() if w.property("tool_key") == "|" and i < layout.indexOf(undo))
    layout.removeWidget(undo)
    layout.insertWidget(divider_index, undo, 0, Qt.AlignmentFlag.AlignHCenter)
    window._save_tool_order()
    expected = [w.property("tool_key") for _, w in window._tool_items()]
    window.close()
    again = gui.MainWindow()
    again.watch_timer.stop()
    assert [w.property("tool_key") for _, w in again._tool_items()] == expected
    again.close()


def test_retainer_spacer_works_on_a_built_model(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(str(tmp_path / "b.ini"), QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    monkeypatch.setattr(gui.QInputDialog, "getDouble", lambda *args, **kwargs: (0.3, True))
    window = gui.MainWindow()
    window.watch_timer.stop()
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=5)
    window.source_mesh = mesh
    window._initialize_manual_edit(mesh)
    window.result = gui.PipelineResult(stages={"Printable model": mesh}, report=gui.MeshReport.from_mesh(mesh))
    window._display_mesh(mesh, "Printable model")
    window.add_volume_button.click()
    centers = window.edit_vertices[window.edit_faces].mean(axis=1)
    window.pending_face_mask[centers[:, 2] > 3.6] = True
    before = np.linalg.norm(window.printable_edit_mesh.vertices, axis=1).max()
    window._add_retainer_spacer()
    until = time.monotonic() + 30
    while (window.printable_edit_thread is not None or window.busy) and time.monotonic() < until:
        app.processEvents()
        time.sleep(.005)
    after = np.linalg.norm(window.result.final_mesh.vertices, axis=1).max()
    assert after > before + 0.15, window.cleanup_status.text()
    monkeypatch.setattr(gui.MainWindow, "_confirm_document_change", lambda self, proceed, *a, **k: proceed())
    window.close()



@pytest.mark.parametrize("language", ["en", "he"])
def test_interface_text_follows_the_chosen_language(tmp_path, monkeypatch, language):
    import re
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QWidget

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    monkeypatch.setattr(gui.MainWindow, "_viewport_surface_points", lambda self, pixels: [None] * len(pixels))
    ini = str(tmp_path / "language.ini")
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(ini, QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    QSettings(ini, QSettings.Format.IniFormat).setValue("ui_language", language)
    window = gui.MainWindow()
    window.watch_timer.stop()
    texts = set()
    for widget in window.findChildren(QWidget):
        if hasattr(widget, "text"):
            texts.add(widget.text())
        texts.add(widget.toolTip())
    for action in window.findChildren(QAction):
        texts.update((action.text(), action.toolTip()))
    hebrew = lambda s: any("\u0590" <= c <= "\u05ff" for c in s)
    if language == "en":
        wrong = [s for s in texts if isinstance(s, str) and hebrew(s)]
    else:
        wrong = [s for s in texts if isinstance(s, str) and re.search("[A-Za-z]{4}", s) and not hebrew(s) and s != "header"]
    window.close()
    assert not wrong, wrong[:10]


def test_export_saves_a_model_without_a_catalog_patient_name(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(str(tmp_path / "e.ini"), QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    target = tmp_path / "out.stl"
    monkeypatch.setattr(gui.QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    monkeypatch.setattr(gui.QMessageBox, "information", lambda *a, **k: None)
    window = gui.MainWindow()
    window.watch_timer.stop()
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=5)
    mesh.metadata["model_type"] = "Full Base"
    mesh.metadata["jaw"] = "upper"
    window.source_mesh = mesh
    window.result = gui.PipelineResult(stages={"Printable model": mesh}, report=gui.MeshReport.from_mesh(mesh))
    window._display_mesh(mesh, "Printable model")
    window.export_stl()
    assert target.exists()
    monkeypatch.setattr(gui.MainWindow, "_confirm_document_change", lambda self, proceed, *a, **k: proceed())
    window.close()


def test_menu_export_marks_the_batch_model_as_exported(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(str(tmp_path / "b.ini"), QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    target = tmp_path / "out.stl"
    monkeypatch.setattr(gui.QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    monkeypatch.setattr(gui.QMessageBox, "information", lambda *a, **k: None)
    window = gui.MainWindow()
    window.watch_timer.stop()
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=5)
    mesh.metadata["model_type"] = "Full Base"
    mesh.metadata["jaw"] = "upper"
    window.source_mesh = mesh
    window.result = gui.PipelineResult(stages={"Printable model": mesh}, report=gui.MeshReport.from_mesh(mesh))
    window._display_mesh(mesh, "Printable model")
    saved = []
    run = SimpleNamespace(lock=threading.RLock(), save_report=lambda: saved.append(True), export_directory=tmp_path,
                          folder=tmp_path / "run", items=[])
    item = SimpleNamespace(exported=None, source=str(tmp_path / "scan.stl"), review=False, error=None, artifact="a.stl")
    run.items.append(item)
    run.browsable_items = run.items
    window.active_batch_review = (run, item)
    window.export_stl()
    assert item.exported == str(target)
    assert saved
    window.active_batch_review = None
    monkeypatch.setattr(gui.MainWindow, "_confirm_document_change", lambda self, proceed, *a, **k: proceed())
    window.close()


def test_attached_bar_stays_editable_and_listed_in_the_model_browser(tmp_path, monkeypatch):
    from shapely.geometry import Polygon
    from PySide6.QtWidgets import QComboBox, QDialogButtonBox, QLabel

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(str(tmp_path / "bar.ini"), QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    from dental_model_builder import print_support
    monkeypatch.setattr(print_support, "automatic_rear_anchors", lambda mesh, height: iter([[(-9, 0, 3.5), (9, 0, 3.5)]]))
    window = gui.MainWindow()
    window.watch_timer.stop()
    arch = Polygon([(-15, -2), (-8, -2), (-8, 19), (8, 19), (8, -2), (15, -2), (15, 28), (-15, 28)])
    base = trimesh.creation.extrude_polygon(arch, 10, engine="earcut")
    base.metadata["model_type"] = "Full Base"
    window.source_mesh = base
    window.result = gui.PipelineResult(stages={"Printable model": base}, report=gui.MeshReport.from_mesh(base))
    window._display_mesh(base, "Printable model")

    def wait():
        until = time.monotonic() + 60
        while (window.printable_edit_thread is not None or window.busy) and time.monotonic() < until:
            app.processEvents()
            time.sleep(.01)

    def press(text_part):
        box = window._support_dialog.findChildren(QDialogButtonBox)[0]
        next(b for b in box.buttons() if text_part in b.text()).click()

    window._open_print_support()
    window._support_dialog.findChildren(QComboBox)[0].setCurrentIndex(1)
    from PySide6.QtWidgets import QPushButton
    suggest = next(b for b in window._support_dialog.findChildren(QPushButton) if "tilt" in b.text().lower() or "הטיה" in b.text())
    assert any("mm²" in l.text() or "ממ״ר" in l.text() for l in window._support_dialog.findChildren(QLabel))
    suggest.click()
    assert any("Best tilt" in l.text() or "הזווית המיטבית" in l.text() for l in window._support_dialog.findChildren(QLabel)), [l.text() for l in window._support_dialog.findChildren(QLabel)]
    press("Apply")
    wait()
    barred = window.result.final_mesh
    assert barred is not base and str(barred.metadata.get("model_type")).startswith("Standing ")
    assert window._has_support_bar() and window.print_support_button.isEnabled()
    assert any("Print bar" in label.text() or "בר" in label.text()
               for label in window.reference_opacity_rows.findChildren(QLabel))

    window._open_print_support()
    assert window.result.final_mesh is base
    window._support_dialog.reject()
    assert window.result.final_mesh is barred and window._has_support_bar()

    window._open_print_support()
    press("Apply")
    wait()
    assert window._has_support_bar() and window.result.final_mesh is not barred
    assert window.printable_undo[-1][0] is barred

    window._remove_support_bar()
    assert window.result.final_mesh is base and not window._has_support_bar()
    monkeypatch.setattr(gui.MainWindow, "_confirm_document_change", lambda self, proceed, *a, **k: proceed())
    window.close()


def test_switching_the_language_while_running_translates_every_widget(tmp_path, monkeypatch):
    import re
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QComboBox, QMenu, QTabBar, QWidget

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)
    monkeypatch.setattr(gui, "QtInteractor", OffscreenViewport)
    ini = str(tmp_path / "switch.ini")
    monkeypatch.setattr(gui, "QSettings", lambda *args: QSettings(ini, QSettings.Format.IniFormat))
    monkeypatch.setattr(gui.MainWindow, "_expire_batch_reports", lambda self: None)
    QSettings(ini, QSettings.Format.IniFormat).setValue("ui_language", "en")
    window = gui.MainWindow()
    window.watch_timer.stop()
    hebrew = lambda s: bool(re.search("[\u0590-\u05ff]", s))
    proper = re.compile(r"\b(CHITUBOX|STL|GPU|Hollow|Horseshoe|Full Base|Batch|Folder Watch|Articulator|Brush|Lasso|Shift|Ctrl|Alt|Undo|Redo|Dental Model Builder)\b")

    def leftovers():
        found = set()

        def add(text):
            if isinstance(text, str) and re.search("[A-Za-z]{3,}", proper.sub("", text)) and not hebrew(text) and text != "header":
                found.add(text)

        for widget in [window, *window.findChildren(QWidget)]:
            add(widget.toolTip())
            if not isinstance(widget, QMenu):
                add(widget.windowTitle())
            if hasattr(widget, "text") and callable(widget.text):
                add(widget.text())
            if isinstance(widget, QComboBox):
                for index in range(widget.count()):
                    add(widget.itemText(index))
            if isinstance(widget, QTabBar):
                for index in range(widget.count()):
                    add(widget.tabText(index))
        for action in window.findChildren(QAction):
            add(action.text())
            add(action.toolTip())
        return sorted(found)

    window.ui_language = "he"
    window._apply_ui_language()
    assert not leftovers(), leftovers()[:12]
    window.ui_language = "en"
    window._apply_ui_language()
    assert not [s for s in (w.text() for w in window.findChildren(QWidget) if hasattr(w, "text") and callable(w.text))
                if isinstance(s, str) and hebrew(s)]
    window.close()
