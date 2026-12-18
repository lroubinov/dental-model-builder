"""Patient and file name drawn inside the 3D view, top left, as a texture in its own overlay layer.

Like the view cube it lives in the render pipeline, so it survives every redraw (a child widget over
the OpenGL surface got clipped and garbled while sculpting). Qt paints the text, so Hebrew names
keep their right-to-left shaping.
"""
import numpy as np
from PySide6.QtCore import QObject, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPainterPath, QPen
from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkFiltersSources import vtkPlaneSource
from vtkmodules.vtkRenderingCore import vtkPolyDataMapper2D, vtkRenderer, vtkTexture, vtkTexturedActor2D

PADDING = 12


class DocumentOverlay(QObject):
    def __init__(self, plotter):
        super().__init__(plotter.interactor)
        self.plotter = plotter
        self._viewport = plotter.interactor
        self._window = plotter.render_window
        self._lines = []
        self._visible = True
        self._signature = None
        self._font = QFont("Segoe UI", 12)
        self._font.setWeight(QFont.Weight.Bold)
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
        self._actor.SetVisibility(False)
        self._layer.AddViewProp(self._actor)
        self._observer = self._window.AddObserver("StartEvent", self._draw)

    def detach(self):
        if self._observer is not None:
            self._window.RemoveObserver(self._observer)
            self._window.RemoveRenderer(self._layer)
            self._observer = None

    # A small QLabel-like surface keeps the window code simple.
    def text(self):
        return "\n".join(self._lines)

    def setText(self, text):
        self._lines = [line for line in text.split("\n") if line]
        self._request_render()

    def setVisible(self, visible):
        self._visible = bool(visible)
        self._request_render()

    def isVisible(self):
        return self._visible and bool(self._lines)

    def _request_render(self):
        self._signature = None
        try:
            self.plotter.render()
        except Exception:
            pass

    def _draw(self, _window, _event):
        show = self.isVisible()
        self._actor.SetVisibility(show)
        if not show:
            return
        width, height = self._window.GetSize()
        sx = width / max(self._viewport.width(), 1)
        sy = height / max(self._viewport.height(), 1)
        if sx <= 0 or sy <= 0:
            return
        metrics = QFontMetrics(self._font)
        logical_w = max(metrics.horizontalAdvance(line) for line in self._lines) + 14
        logical_h = metrics.height() * len(self._lines) + 10
        w, h = max(1, round(logical_w * sx)), max(1, round(logical_h * sy))
        self._actor.SetPosition(round(PADDING * sx), height - h - round(PADDING * sy))
        signature = (tuple(self._lines), w, h)
        if signature == self._signature:
            return
        self._signature = signature
        image = QImage(w, h, QImage.Format.Format_RGBA8888)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(w / logical_w, h / logical_h)
        for index, line in enumerate(self._lines):
            path = QPainterPath()
            path.addText(7, 5 + metrics.ascent() + index * metrics.height(), self._font, line)
            painter.setPen(QPen(QColor(0, 0, 0, 230), 3.2, Qt.PenStyle.SolidLine,
                                Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#9fe3ff") if index == 0 else QColor("#ffffff"))
            painter.drawPath(path)
        painter.end()
        rgba = np.frombuffer(image.constBits(), np.uint8).reshape(h, image.bytesPerLine())[:, :4 * w]
        data = vtkImageData()
        data.SetDimensions(w, h, 1)
        data.GetPointData().SetScalars(numpy_to_vtk(rgba[::-1].reshape(-1, 4), deep=True))
        self._texture.SetInputData(data)
        self._plane.SetOrigin(0, 0, 0)
        self._plane.SetPoint1(w, 0, 0)
        self._plane.SetPoint2(0, h, 0)
