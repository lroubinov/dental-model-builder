"""Axis handles for positioning a library crown in the model viewport."""

import numpy as np
import pyvista as pv
from scipy.spatial.transform import Rotation
from vtkmodules.vtkRenderingCore import vtkCellPicker, vtkRenderer


class CrownGizmo:
    def __init__(self, plotter, crown_actor, *, size_factor=.8, max_size=None):
        self.plotter = plotter
        self.crown_actor = crown_actor
        self.size_factor = size_factor
        self.max_size = max_size
        self.mode = "All"
        self.handles = {}
        self.drag = None
        self.highlighted = None
        self.overlay = vtkRenderer()
        self.overlay.SetLayer(plotter.render_window.GetNumberOfLayers())
        self.overlay.SetInteractive(False)
        self.overlay.SetActiveCamera(plotter.renderer.GetActiveCamera())
        self.overlay.SetViewport(plotter.renderer.GetViewport())
        plotter.render_window.SetNumberOfLayers(self.overlay.GetLayer() + 1)
        plotter.render_window.AddRenderer(self.overlay)
        self.picker = vtkCellPicker()
        self.picker.SetTolerance(0.007)
        self.picker.PickFromListOn()

    def hide(self):
        self.drag = None
        self.highlighted = None
        for actor in self.handles:
            self.overlay.RemoveActor(actor)
        self.handles.clear()
        self.picker.InitializePickList()

    def close(self):
        self.hide()
        window = self.plotter.render_window
        window.RemoveRenderer(self.overlay)
        if window.GetNumberOfLayers() == self.overlay.GetLayer() + 1:
            window.SetNumberOfLayers(self.overlay.GetLayer())

    def draw(self):
        self.hide()
        if self.mode == "Hidden":
            return
        bounds = np.asarray(self.crown_actor.GetBounds()).reshape(3, 2)
        origin = bounds.mean(axis=1)
        length = max(2., float(np.max(np.ptp(bounds, axis=1))) * self.size_factor)
        if self.max_size is not None:
            length = min(length, self.max_size)
        axes = np.eye(3)
        for index, (axis, color) in enumerate(zip(axes, ("#ff626d", "#56dc7e", "#66a8ff"), strict=True)):
            for kind in ("Move", "Rotate", "Scale"):
                if self.mode not in ("All", kind):
                    continue
                if kind == "Move":
                    for arrow in (axis, -axis):
                        handle = pv.Arrow(start=origin + arrow * length * 0.25, direction=arrow, scale=length * 0.65,
                                          shaft_radius=0.025, tip_radius=0.085)
                        self.add_handle(handle, kind, arrow, origin, length, color)
                elif kind == "Scale":
                    size = length * 0.17
                    for arrow in (axis, -axis):
                        center = origin + arrow * length * 1.2
                        handle = pv.Cube(center=center, x_length=size, y_length=size, z_length=size)
                        self.add_handle(handle, kind, arrow, origin, length, color)
                else:
                    angles = np.linspace(0., 2 * np.pi, 65)[:-1]
                    a, b = axes[(index + 1) % 3], axes[(index + 2) % 3]
                    ring = origin + length * 1.02 * (np.cos(angles[:, None]) * a + np.sin(angles[:, None]) * b)
                    handle = pv.lines_from_points(ring, close=True).tube(radius=length * 0.025)
                    self.add_handle(handle, kind, axis, origin, length, color)
        if self.mode in ("All", "Scale"):
            handle = pv.Sphere(center=origin, radius=length * 0.11, theta_resolution=16, phi_resolution=12)
            self.add_handle(handle, "Uniform scale", np.zeros(3), origin, length, "#f6f7f8")

    def add_handle(self, handle, kind, axis, origin, length, color):
        actor = pv.Actor(mapper=pv.DataSetMapper(dataset=handle))
        actor.prop.color = color
        actor.prop.lighting = False
        actor.SetUseBounds(False)
        self.overlay.AddActor(actor)
        self.picker.AddPickList(actor)
        self.handles[actor] = kind, axis, origin, length, color

    def project(self, point):
        renderer = self.plotter.renderer
        renderer.SetWorldPoint(*point, 1.)
        renderer.WorldToDisplay()
        return np.asarray(renderer.GetDisplayPoint()[:2])

    def begin(self, screen):
        actor = self.hit(screen)
        if actor is None:
            return False
        kind, axis, origin, length, _ = self.handles[actor]
        picked = np.asarray(self.picker.GetPickPosition())
        if kind == "Uniform scale":
            screen_direction = np.array([1., 1.]) * 70 / length
        else:
            direction = axis if kind != "Rotate" else np.cross(axis, picked - origin)
            screen_direction = (self.project(picked + direction * 0.1) - self.project(picked)) * 10
            if np.linalg.norm(screen_direction) < 1.0:
                view_sign = np.sign(axis @ np.asarray(self.plotter.camera.direction))
                screen_direction = np.array([0., float(view_sign or 1.) * 70 / length])
        self.drag = kind, axis, origin, length, screen, screen_direction, self.crown_actor.user_matrix.copy()
        return True

    def hit(self, screen):
        if self.handles and self.picker.Pick(*screen, 0., self.overlay):
            return self.picker.GetActor()
        return None

    def hover(self, screen):
        actor = self.hit(screen) if screen is not None else None
        if actor is self.highlighted:
            return
        if self.highlighted is not None:
            self.highlighted.prop.color = self.handles[self.highlighted][-1]
        self.highlighted = actor
        if actor is not None:
            actor.prop.color = "#fff2a6"
        self.plotter.render()

    def move(self, screen):
        kind, axis, origin, length, start, direction, previous = self.drag
        delta = (screen - start) @ direction / (direction @ direction)
        transform = np.eye(4)
        if kind == "Move":
            transform[:3, 3] = axis * delta
        else:
            if kind == "Rotate":
                transform[:3, :3] = Rotation.from_rotvec(axis * delta).as_matrix()
            else:
                factor = np.exp(np.clip(delta / length, -1.4, 1.4))
                transform[:3, :3] += (factor - 1) * (np.eye(3) if kind == "Uniform scale" else np.outer(axis, axis))
            transform[:3, 3] = origin - transform[:3, :3] @ origin
        self.crown_actor.user_matrix = transform @ previous
        self.plotter.render()
