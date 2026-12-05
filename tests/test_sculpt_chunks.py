import numpy as np
import pyvista as pv
import pytest
from pyvista import _vtk
from vtkmodules.vtkRenderingOpenGL2 import vtkGenericOpenGLRenderWindow

from dental_model_builder.sculpt_chunks import SculptChunks, spatial_face_chunks


@pytest.fixture(autouse=True)
def external_render_context(monkeypatch):
    # These tests inspect scene data and CPU picking. A generic window
    # supplies geometry without starting a native WGL context.
    monkeypatch.setattr(_vtk, "vtkRenderWindow", vtkGenericOpenGLRenderWindow)


def test_chunk_display_updates_shared_vertices_and_normals():
    mesh = pv.Sphere(theta_resolution=20, phi_resolution=20)
    mesh.compute_normals(cell_normals=False, inplace=True)
    plotter = pv.Plotter(off_screen=True)
    actor = plotter.add_mesh(mesh, render=False)
    original = __import__('dental_model_builder.sculpt_chunks', fromlist=['spatial_face_chunks'])
    old = original.spatial_face_chunks
    original.spatial_face_chunks = lambda points, faces: old(points, faces, limit=100)
    chunks = None
    try:
        chunks = SculptChunks(plotter, mesh, actor)
        counts = np.bincount(chunks.vertex_ids, minlength=mesh.n_points)
        shared = int(np.flatnonzero(counts > 1)[0])
        mesh.points[shared] += (0.1, 0.2, 0.3)
        mesh.point_data['Normals'][shared] = (1, 0, 0)
        chunks.update([shared])
        for used, part, _ in chunks.parts:
            where = np.flatnonzero(used == shared)
            if len(where):
                np.testing.assert_allclose(part.points[where[0]], mesh.points[shared])
                np.testing.assert_allclose(part.point_data['Normals'][where[0]], (1, 0, 0))
        assert not actor.GetVisibility()
        actors = [part[2] for part in chunks.parts]
        next_surface = mesh.copy(deep=True)
        next_surface.points[shared] += (0.2, 0, 0)
        chunks.rebind(next_surface)
        assert actors == [part[2] for part in chunks.parts]
        for used, part, _ in chunks.parts:
            where = np.flatnonzero(used == shared)
            if len(where):
                np.testing.assert_allclose(part.points[where[0]], next_surface.points[shared])
    finally:
        original.spatial_face_chunks = old
        if chunks is not None:
            chunks.close()
        assert actor.GetVisibility()
        plotter.close()


def test_spatial_chunks_cover_each_face_once():
    mesh = pv.Sphere(theta_resolution=20, phi_resolution=20)
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    chunks = spatial_face_chunks(mesh.points, faces, limit=100)
    assert max(map(len, chunks)) <= 100
    np.testing.assert_array_equal(np.sort(np.concatenate(chunks)), np.arange(len(faces)))


def test_cursor_and_sculpt_on_visible_chunks_without_depth_buffer(monkeypatch):
    from types import SimpleNamespace
    import trimesh
    from vtkmodules.vtkRenderingCore import vtkCellPicker
    from dental_model_builder.gui import MainWindow
    from dental_model_builder.printable_edit import LiveSmoothBrush

    from dental_model_builder import sculpt_chunks

    monkeypatch.setattr(sculpt_chunks, "spatial_face_chunks",
                        lambda points, faces: spatial_face_chunks(points, faces, limit=1200))
    live = LiveSmoothBrush(trimesh.creation.icosphere(subdivisions=4, radius=10))
    p = pv.Plotter(off_screen=True, window_size=(320, 320))
    picker = None
    chunks = None
    w = None
    try:
        actor = p.add_mesh(live.surface, color="gray", show_scalar_bar=False, render=False)
        chunks = SculptChunks(p, live.surface, actor)
        p.camera_position = "xy"
        # VTK's CPU cell picker only needs the viewport and camera. Keep the
        # render window uninitialized so headless Windows needs no OpenGL context.
        p.renderer.reset_camera_clipping_range()
        picker = vtkCellPicker()
        picker.PickFromListOn()
        w = SimpleNamespace(mesh_actor=actor, plotter=p, live_smooth=live,
                            sculpt_chunks=chunks, brush_picker=picker, picker_target=None,
                            _viewport_surface_points=lambda pixels: [None] * len(pixels),
                            edit_tool="smooth", display_face_tree=None, smooth_stroke_faces=set(),
                            brush_radius=SimpleNamespace(value=lambda: 2.))
        w._draw_editor_overlay = lambda *args, **kw: MainWindow._draw_editor_overlay(w, *args, **kw)
        assert not list(p.scalar_bars.keys())
        for add in (True, False):
            hit = MainWindow._pick_display_point(w, np.array([160, 160]))
            assert hit is not None
            MainWindow._draw_brush_cursor(w, hit)
            assert p.renderer.actors["brush_cursor"].GetVisibility()
            centers = live.surface.points[live.faces].mean(axis=1)
            faces = np.flatnonzero(np.linalg.norm(centers-hit, axis=1) < 2)
            assert live.dab(faces, 1., 2., add=add, center=hit)
            chunks.update(live.faces[live.affected_faces].ravel())
    finally:
        if picker is not None:
            picker.InitializePickList()
            picker.RemoveAllLocators()
        if w is not None:
            del w._draw_editor_overlay
        if chunks is not None:
            chunks.close()
        p.close()
