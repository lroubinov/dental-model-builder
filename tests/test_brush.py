import numpy as np
import trimesh
from types import SimpleNamespace
from unittest.mock import Mock

from dental_model_builder.brush import brush_patch, triangle_neighbors, visible_face_ids


def test_visible_lasso_rejects_the_inner_surface_even_when_close_to_the_front():
    vertices = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0],
                         [-1, -1, -0.001], [1, -1, -0.001], [0, 1, -0.001]])
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    camera = np.array([0., 0., 10.])
    direction = np.array([0., 0., -1.])
    for parallel in (False, True):
        selected = visible_face_ids(vertices, faces, np.ones(2, dtype=bool), np.arange(2),
                                    camera, direction, parallel=parallel)
        assert selected.tolist() == [0]


def test_local_depth_lasso_includes_hidden_bracket_side_without_reaching_inner_wall():
    vertices = np.array([[-2., -2., 1.], [2., -2., 1.], [0., 2., 1.],
                         [0., -0.5, 0.2], [0., -1., -4.],
                         [-0.4, 0., 0.8], [0.4, 0., 0.8], [0., 0.5, 0.8]])
    faces = np.array([[0, 1, 2], [1, 0, 3], [1, 3, 4], [5, 6, 7]])
    active = np.ones(len(faces), dtype=bool)
    neighbors = triangle_neighbors(trimesh.Trimesh(vertices, faces, process=False))
    camera = np.array([0., 0., 10.])
    direction = np.array([0., 0., -1.])
    for parallel in (False, True):
        visible = visible_face_ids(vertices, faces, active, np.arange(4), camera, direction, parallel=parallel)
        local = visible_face_ids(vertices, faces, active, np.arange(4), camera, direction, parallel=parallel,
                                 local_depth=1., neighbors=neighbors)
        assert visible.tolist() == [0]
        assert local.tolist() == [0, 1]


def test_brush_can_mark_floor_and_adjoining_wall_for_delete_only():
    from dental_model_builder.gui import MainWindow
    from dental_model_builder.printable_edit import delete_printable_faces

    mesh = trimesh.creation.box()
    floor = mesh.vertices[mesh.faces, 2] == mesh.bounds[0, 2]
    picked = [np.flatnonzero(floor.all(axis=1))[0], np.flatnonzero(floor.sum(axis=1) == 2)[0]]
    window = SimpleNamespace(
        pending_face_mask=np.zeros(len(mesh.faces), dtype=bool),
        active_face_mask=np.ones(len(mesh.faces), dtype=bool),
        printable_editable_faces=~floor.any(axis=1), scan_edit_state={},
        _draw_selection_preview=Mock(), cleanup_status=Mock(), _has_open_printable_draft=lambda: False,
    )
    MainWindow._mark_faces(window, picked, "Brush")
    assert window.pending_face_mask.sum() == 2 and window.pending_face_mask[picked].all()
    draft = delete_printable_faces(mesh, np.flatnonzero(window.pending_face_mask))
    assert np.array_equal(draft.triangles, mesh.triangles[~window.pending_face_mask])


def test_brush_does_not_expand_by_triangle_radius_or_touch_another_surface():
    vertices = np.array([
        [-1, -1, 0], [1, -1, 0], [0, 1, 0], [3, 2, 0], [8, -1, 0],
        [-1, -1, -0.1], [1, -1, -0.1], [0, 1, -0.1],
    ])
    mesh = trimesh.Trimesh(vertices, [[0, 1, 2], [2, 1, 3], [1, 4, 3], [5, 6, 7]], process=False)
    center = np.array([0, 0, 0])
    neighbors = triangle_neighbors(mesh)
    assert brush_patch(center, np.array([0, 0, -1]), 1.0, mesh.triangles_center,
                       mesh.triangles, np.arange(len(mesh.faces)), neighbors, 0.6).tolist() == [0]


def test_sculpt_stroke_keeps_pointer_until_release_even_during_validation():
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent, QWheelEvent

    from dental_model_builder.gui import MainWindow

    window = SimpleNamespace(edit_tool="smooth", smooth_pointer_captured=False, busy=False,
                             scan_edit_state={}, _smooth_brush_event=Mock(return_value=False))
    left, no_button = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    shift, no_modifier = Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.NoModifier

    def route(kind, button, buttons, modifier):
        point = QPointF(20, 30)
        event = QMouseEvent(kind, point, point, button, buttons, modifier)
        return MainWindow._route_smooth_pointer(window, event)

    assert route(QEvent.Type.MouseButtonPress, left, left, shift)
    assert route(QEvent.Type.MouseMove, no_button, left, no_modifier)
    assert route(QEvent.Type.MouseButtonRelease, left, no_button, no_modifier)
    assert window._smooth_brush_event.call_count == 3
    assert not window.smooth_pointer_captured

    window.busy = True
    assert route(QEvent.Type.MouseButtonPress, left, left, shift)
    assert route(QEvent.Type.MouseMove, no_button, left, shift)
    assert route(QEvent.Type.MouseButtonRelease, left, no_button, no_modifier)
    assert window._smooth_brush_event.call_count == 3
    assert not route(QEvent.Type.MouseButtonPress, left, left, no_modifier)

    window.busy = False
    vtk_interactor = Mock()
    window.plotter = SimpleNamespace(iren=SimpleNamespace(interactor=vtk_interactor))
    assert route(QEvent.Type.MouseMove, no_button, left, shift)
    vtk_interactor.LeftButtonReleaseEvent.assert_called_once_with()
    assert route(QEvent.Type.MouseButtonRelease, left, no_button, no_modifier)

    assert route(QEvent.Type.MouseMove, no_button, no_button, shift)
    window.brush_radius = Mock()
    window.brush_radius.value.return_value = 3.0
    window.smooth_stroke_faces = None
    window.last_brush_point = None
    position = QPointF(20, 30)

    def wheel(modifier, angle=120, pixels=0):
        event = QWheelEvent(position, position, QPoint(0, pixels), QPoint(0, angle),
                            no_button, modifier, Qt.ScrollPhase.NoScrollPhase, False)
        return MainWindow._route_smooth_pointer(window, event)

    assert wheel(shift)
    window.brush_radius.setValue.assert_called_with(3.25)
    window.busy = True
    assert wheel(shift, angle=0, pixels=-10)
    window.brush_radius.setValue.assert_called_with(2.75)
    assert not wheel(no_modifier)


def test_surface_cursor_uses_active_cell_colors_with_the_vtk_2d_mapper():
    import pyvista as pv

    from dental_model_builder.gui import MainWindow

    geometry = pv.Line()
    geometry.cell_data["Cursor RGB"] = np.array([[73, 240, 250]], dtype=np.uint8)
    renderer = SimpleNamespace(actors={}, add_actor=Mock())
    window = SimpleNamespace(plotter=SimpleNamespace(renderer=renderer))
    MainWindow._draw_editor_overlay(window, "brush_cursor", geometry, "#49f0fa", 3, colors="Cursor RGB")
    mapper = renderer.add_actor.call_args.args[0].GetMapper()
    assert mapper.GetScalarMode() == 2  # VTK_SCALAR_MODE_USE_CELL_DATA
    assert mapper.GetInput().GetCellData().GetScalars().GetName() == "Cursor RGB"


def test_sculpt_uses_latest_queued_mouse_position():
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    from dental_model_builder.gui import MainWindow

    timer = Mock()
    timer.isActive.side_effect = [False, True, True]
    picker = Mock(return_value=np.array([3., 4., 5.]))
    window = SimpleNamespace(
        sculpt_pointer_timer=timer, sculpt_pointer_pending=None, smooth_stroke_faces=None,
        edit_tool="smooth", busy=False, brush_radius=Mock(value=lambda: 3.),
        last_brush_stroke_point=None, _event_to_display=lambda pos: (pos.x(), pos.y()),
        _pick_display_point=picker, _draw_brush_cursor=Mock(),
    )
    for x in (10, 20, 30):
        point = QPointF(x, 2)
        event = QMouseEvent(QEvent.Type.MouseMove, point, point, Qt.MouseButton.NoButton,
                            Qt.MouseButton.NoButton, Qt.KeyboardModifier.ShiftModifier)
        assert MainWindow._smooth_brush_event(window, event, True)
    picker.assert_not_called()
    timer.start.assert_called_once()
    MainWindow._draw_latest_sculpt_pointer(window)
    picker.assert_called_once_with((30., 2.))
    assert window.sculpt_pointer_pending is None


def test_loaded_scan_tools_reuse_existing_printable_or_queue_after_build():
    from dental_model_builder.gui import MainWindow

    mesh = trimesh.creation.box()
    action = Mock()
    stages = {"Printable model": mesh}
    window = SimpleNamespace(busy=False, result=SimpleNamespace(stages=stages), worker_thread=None,
                             source_path="current scan", _loaded_scan_editable=lambda: True)
    window._choose_stage = Mock()
    window._printable_target = lambda: stages.get("Printable model")
    window.create_model = Mock(side_effect=lambda: setattr(window, "worker_thread", object()))
    window.statusBar = Mock()

    assert MainWindow._printable_for_tool(window, action) is mesh
    window._choose_stage.assert_called_once_with("Printable model")
    window.create_model.assert_not_called()

    stages.clear()
    assert MainWindow._printable_for_tool(window, action) is None
    window.create_model.assert_called_once()
    assert window._tool_after_build == ("current scan", action)
