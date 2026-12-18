"""Small camera navigation cube for the model viewport."""

from itertools import product

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QMenu
from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkFiltersSources import vtkPlaneSource
from vtkmodules.vtkRenderingCore import vtkPolyDataMapper2D, vtkRenderer, vtkTexture, vtkTexturedActor2D


_vertices = np.asarray(list(product((-1., 1.), repeat=3)))
_faces = (
    ("LEFT", (-1, 0, 0), (0, 1, 3, 2), "#bec4c7"),
    ("RIGHT", (1, 0, 0), (4, 6, 7, 5), "#b3babf"),
    ("FRONT", (0, -1, 0), (0, 4, 5, 1), "#d4d8db"),
    ("BACK", (0, 1, 0), (2, 3, 7, 6), "#c2c8cc"),
    ("BOTTOM", (0, 0, -1), (0, 2, 6, 4), "#a2abb1"),
    ("TOP", (0, 0, 1), (1, 5, 7, 3), "#e9ecee"),
)
_home = QRectF(3, 2, 22, 22)
_menu = QRectF(91, 86, 22, 20)
_left_turn = QRectF(21, 101, 32, 23)
_right_turn = QRectF(63, 101, 32, 23)
_width, _height, _padding = 116, 126, 12


class ViewCube(QObject):
    overlay_bottom = _padding + _height

    def __init__(self, plotter, home):
        super().__init__(plotter.interactor)
        self.plotter = plotter
        self.frame = np.eye(3)
        self.home = home
        self._viewport = plotter.interactor
        self._hover = None
        self._press = None
        self._dragged = False
        self._camera = plotter.camera
        self._window = plotter.render_window
        self._layer = vtkRenderer()
        self._layer.SetLayer(self._window.GetNumberOfLayers())
        self._layer.SetInteractive(False)
        self._layer.SetPreserveColorBuffer(True)
        self._window.SetNumberOfLayers(self._layer.GetLayer() + 1)
        self._window.AddRenderer(self._layer)
        self._plane = vtkPlaneSource()
        mapper = vtkPolyDataMapper2D()
        mapper.SetInputConnection(self._plane.GetOutputPort())
        self._texture = vtkTexture()
        self._texture.InterpolateOn()
        self._actor = vtkTexturedActor2D()
        self._actor.SetMapper(mapper)
        self._actor.SetTexture(self._texture)
        self._actor.PickableOff()
        self._layer.AddViewProp(self._actor)
        self._signature = None
        self._observer = self._window.AddObserver("StartEvent", self._draw_overlay)
        self._viewport.installEventFilter(self)

    def detach(self):
        if self._observer is not None:
            self._viewport.removeEventFilter(self)
            self._window.RemoveObserver(self._observer)
            self._window.RemoveRenderer(self._layer)
            self._observer = None

    def _draw_overlay(self, _window, _event):
        width, height = self._window.GetSize()
        sx = width / max(self._viewport.width(), 1)
        sy = height / max(self._viewport.height(), 1)
        if sx <= 0 or sy <= 0:
            return
        w, h = max(1, round(_width * sx)), max(1, round(_height * sy))
        self._actor.SetPosition(width - w - round(_padding * sx), height - h - round(_padding * sy))
        signature = tuple(self._camera.direction), tuple(self._camera.up), self._hover, w, h, tuple(self.frame.ravel())
        if signature == self._signature:
            return
        self._signature = signature
        image = QImage(w, h, QImage.Format.Format_RGBA8888)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.scale(w / _width, h / _height)
        self._paint(painter)
        painter.end()
        rgba = np.frombuffer(image.constBits(), np.uint8).reshape(h, image.bytesPerLine())[:, :4*w]
        data = vtkImageData()
        data.SetDimensions(w, h, 1)
        data.GetPointData().SetScalars(numpy_to_vtk(rgba[::-1].reshape(-1, 4), deep=True))
        self._texture.SetInputData(data)
        self._plane.SetOrigin(0, 0, 0)
        self._plane.SetPoint1(w, 0, 0)
        self._plane.SetPoint2(0, h, 0)

    def _projection(self):
        outward = -self.frame.T @ np.asarray(self._camera.direction)
        right = np.cross(self.frame.T @ self._camera.up, outward)
        right /= max(np.linalg.norm(right), 1e-12)
        up = np.cross(outward, right)
        screen = np.column_stack((_vertices @ right, -_vertices @ up)) * 26 + [59, 52]
        faces = []
        for title, axis, corners, color in _faces:
            facing = np.dot(axis, outward)
            if facing > 1e-5:
                xy = screen[list(corners)]
                poly = QPolygonF([QPointF(*point) for point in xy])
                faces.append((title, axis, corners, color, poly, xy.mean(axis=0), facing))
        return screen, faces

    def _target(self, point):
        if _home.contains(point):
            return "Home", None
        if _menu.contains(point):
            return "Views", None
        if _left_turn.contains(point):
            return "Half turn left", None
        if _right_turn.contains(point):
            return "Half turn right", None
        screen, faces = self._projection()
        visible_ids = sorted({index for face in faces for index in face[2]})
        if visible_ids:
            d = np.linalg.norm(screen[visible_ids] - [point.x(), point.y()], axis=1)
            if d.min() < 5.:
                return "Corner view", tuple(_vertices[visible_ids[int(d.argmin())]])
        edges = set()
        for _, _, corners, *_ in faces:
            for pair in zip(corners, (*corners[1:], corners[0]), strict=True):
                edges.add(tuple(sorted(pair)))
        hit = np.array([point.x(), point.y()])
        for first, last in sorted(edges):
            start, stop = screen[[first, last]]
            line = stop - start
            fraction = np.dot(hit - start, line) / max(1e-12, np.dot(line, line))
            if 0.05 < fraction < 0.95 and np.linalg.norm(hit - (start + fraction * line)) < 3:
                # The edge belongs to two cube faces even in a head-on view,
                # where the second face has no projected area.
                return "Edge view", (_vertices[first] + _vertices[last]) / 2
        for title, axis, _, _, poly, _, _ in faces:
            if poly.containsPoint(point, Qt.FillRule.OddEvenFill):
                return title, axis
        return None

    def _paint(self, painter):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        screen, faces = self._projection()
        for title, axis, corners, color, poly, center, facing in faces:
            hovered = self._hover == title
            painter.setPen(QPen(QColor("#88939b"), 0.85))
            painter.setBrush(QColor("#b4cdf1" if hovered else color))
            painter.drawPolygon(poly)
            if facing > 0.20:
                painter.save()
                clip = QPainterPath()
                clip.addPolygon(poly)
                painter.setClipPath(clip)
                painter.translate(*center)
                if axis[2] == 0:
                    along = screen[corners[1]] - screen[corners[0]]
                    if _vertices[corners[1], 2] != _vertices[corners[0], 2]:
                        along = screen[corners[3]] - screen[corners[0]]
                    if along[0] < 0:
                        along = -along
                    painter.rotate(float(np.degrees(np.arctan2(along[1], along[0]))))
                font = QFont("Arial")
                font.setPixelSize(8 if facing < 0.52 else 9)
                font.setBold(True)
                painter.setFont(font)
                painter.setPen(QColor("#232a31"))
                painter.drawText(QRectF(-25, -7, 50, 14), Qt.AlignmentFlag.AlignCenter, title)
                painter.restore()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#cce0ff" if self._hover == "Home" else "#ccd2d7"))
        painter.drawPolygon(QPolygonF([
            QPointF(7, 13), QPointF(14, 6), QPointF(21, 13), QPointF(19, 13), QPointF(19, 19),
            QPointF(15, 19), QPointF(15, 15), QPointF(13, 15), QPointF(13, 19), QPointF(9, 19), QPointF(9, 13),
        ]))
        painter.setBrush(QColor("#cce0ff" if self._hover == "Views" else "#ccd2d7"))
        painter.drawPolygon(QPolygonF([QPointF(96, 93), QPointF(108, 93), QPointF(102, 100)]))
        font = QFont("Segoe UI Symbol")
        font.setPixelSize(19)
        painter.setFont(font)
        for box, label, name in ((_left_turn, "↶", "Half turn left"), (_right_turn, "↷", "Half turn right")):
            painter.setPen(QColor("#cce0ff" if self._hover == name else "#dde4e9"))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, label)

    def eventFilter(self, watched, event):
        kind = event.type()
        if kind == QEvent.Type.Leave and self._hover is not None:
            self._hover = None
            self.plotter.render()
        if kind not in {QEvent.Type.MouseMove, QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease,
                        QEvent.Type.MouseButtonDblClick}:
            return False
        point = event.position() - QPointF(self._viewport.width() - _padding - _width, _padding)
        target = self._target(point) if QRectF(0, 0, _width, _height).contains(point) else None
        if kind == QEvent.Type.MouseMove:
            if self._press is not None:
                delta = point - self._press
                if self._dragged or abs(delta.x()) + abs(delta.y()) > 4:
                    self._camera.Azimuth(-0.60 * delta.x())
                    self._camera.Elevation(0.60 * delta.y())
                    self._camera.OrthogonalizeViewUp()
                    self._press = point
                    self._dragged = True
                    self.plotter.renderer.reset_camera_clipping_range()
                    self.plotter.render()
                return True
            previous, self._hover = self._hover, target[0] if target else None
            if self._hover != previous:
                self.plotter.render()
            return target is not None and event.buttons() == Qt.MouseButton.NoButton
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        if kind != QEvent.Type.MouseButtonRelease:
            if target is None:
                return False
            self._press = point
            self._dragged = False
            return True
        if self._press is None:
            return False
        dragged, self._press = self._dragged, None
        self._dragged = False
        if not dragged and target:
            self._activate(target, event.globalPosition().toPoint())
        return True

    def _look(self, axis):
        axis = np.asarray(axis, dtype=float)
        axis /= np.linalg.norm(axis)
        focus = np.asarray(self._camera.focal_point)
        distance = max(1.0, float(np.linalg.norm(np.asarray(self._camera.position) - focus)))
        up = [0., 1., 0.] if abs(axis[2]) > 0.99 else [0., 0., 1.]
        self.plotter.camera_position = [focus + distance * (self.frame @ axis), focus, self.frame @ up]
        self.plotter.render()

    def _turn(self, degrees):
        self._camera.Azimuth(degrees)
        self.plotter.renderer.reset_camera_clipping_range()
        self.plotter.render()

    def _activate(self, target, position):
        title, axis = target
        if title == "Home":
            self.home()
        elif title in {"Half turn left", "Half turn right"}:
            self._turn(-180 if title.endswith("left") else 180)
        elif title == "Views":
            menu = QMenu(self._viewport)
            for label, vector, *_ in _faces:
                menu.addAction(label.title(), lambda checked=False, v=vector: self._look(v))
            menu.addSeparator()
            for label, degrees in (("45° left", -45), ("45° right", 45), ("180° turn", 180)):
                menu.addAction(label, lambda checked=False, angle=degrees: self._turn(angle))
            menu.exec(position)
            menu.deleteLater()
        elif axis is not None:
            axis = np.asarray(axis, dtype=float)
            # Repeating an aligned face, edge or corner selects its opposite.
            if np.dot(-np.asarray(self._camera.direction), self.frame @ axis / np.linalg.norm(axis)) > 1.0 - 1e-6:
                axis = -axis
            self._look(axis)
