"""Read-only viewing of original jaw and bite STL files in their shared frame."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyvista as pv
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout,
)
from pyvistaqt import QtInteractor
import trimesh

from .view_cube import ViewCube


def load_scan_for_comparison(path):
    mesh = trimesh.load_mesh(path, file_type="stl", process=False)
    if mesh.is_empty or not np.isfinite(mesh.vertices).all():
        raise ValueError("The STL contains no usable scan geometry.")
    # Weld only equal coordinates for shading. Leave the scanner's frame intact.
    mesh.merge_vertices(digits_vertex=8)
    return mesh


class OcclusionView(QDialog):
    def __init__(self, parent, directory):
        super().__init__(parent)
        self.setWindowTitle("Occlusion preview / תצוגת סגר")
        self.resize(1050, 760)
        self._directory = directory
        self._pool = ThreadPoolExecutor(max_workers=2)
        self._jobs = {}
        self._model_actors = {}
        self._roles = (
            ("upper", "לסת עליונה", "#ebd9c1", 100),
            ("lower", "לסת תחתונה", "#81bcc8", 100),
            ("bite", "רישום נשיכה (רשות)", "#dcaa54", 35),
        )
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self._controls = {}
        for role, title, tint, opacity in self._roles:
            row = QHBoxLayout()
            pick = QPushButton("בחר STL…")
            pick.clicked.connect(lambda checked=False, key=role: self._choose(key))
            name = QLabel("לא נבחר קובץ")
            name.setTextFormat(Qt.TextFormat.PlainText)
            visible = QCheckBox("הצג")
            visible.setChecked(True)
            visible.setEnabled(False)
            visible.toggled.connect(lambda _on, key=role: self._appearance(key))
            strength = QSlider(Qt.Orientation.Horizontal)
            strength.setRange(10, 100)
            strength.setValue(opacity)
            strength.setMaximumWidth(130)
            strength.setToolTip("אטימות הלסת או רישום הנשיכה")
            strength.setEnabled(False)
            strength.valueChanged.connect(lambda _v, key=role: self._appearance(key))
            for widget in (pick, name, visible, strength):
                row.addWidget(widget, 1 if widget is name else 0)
            form.addRow(title, row)
            self._controls[role] = pick, name, visible, strength, tint

        self.status = QLabel("בחר את שתי הסריקות המקוריות מאותו ייצוא. כל קובץ מוצג לפי הקואורדינטות שלו.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.plotter = QtInteractor(self)
        self.plotter.set_background("#2b3035", top="#495157")
        self.plotter.interactor.setMouseTracking(True)
        self.plotter.enable_anti_aliasing("fxaa")
        layout.addWidget(self.plotter.interactor, 1)
        self.cube = ViewCube(self.plotter, self._home_camera)
        self.timer = QTimer(self)
        self.timer.setInterval(80)
        self.timer.timeout.connect(self._collect)
        self.finished.connect(self._finish)

    def _choose(self, role):
        filename, _ = QFileDialog.getOpenFileName(self, "Open original scan STL", self._directory, "STL (*.stl)")
        if filename:
            self.load(role, filename)

    def load(self, role, filename):
        self._directory = str(Path(filename).parent)
        pick, name, *_ = self._controls[role]
        pick.setEnabled(False)
        name.setText(f"טוען {Path(filename).name}…")
        self._jobs[role] = filename, self._pool.submit(load_scan_for_comparison, filename)
        self.timer.start()

    def _home_camera(self):
        if self._model_actors:
            self.plotter.view_vector((0.7, -1.5, 0.2), viewup=(0, 0, 1), render=False)
            self.plotter.reset_camera()

    def _collect(self):
        for role, (filename, job) in list(self._jobs.items()):
            if not job.done():
                continue
            self._jobs.pop(role)
            pick, name, visible, strength, tint = self._controls[role]
            pick.setEnabled(True)
            try:
                mesh = job.result()
            except Exception as error:
                name.setText(f"שגיאה בפתיחה: {error}")
                continue
            poly = pv.PolyData(mesh.vertices, pv.CellArray.from_regular_cells(mesh.faces))
            poly = poly.compute_normals(split_vertices=False, consistent_normals=False)
            actor = self.plotter.add_mesh(poly, name=role, color=tint, opacity=strength.value() / 100,
                                          pickable=False, reset_camera=False, render=False)
            self._model_actors[role] = actor
            actor.SetVisibility(visible.isChecked())
            name.setText(Path(filename).name)
            visible.setEnabled(True)
            strength.setEnabled(True)
            self._home_camera()
        if {"upper", "lower"} <= self._model_actors.keys():
            self.status.setText("שתי הלסתות מוצגות במיקום שבקבצים. רישום נשיכה, אם נטען, מוצג כשכבת ייחוס.")
        if not self._jobs:
            self.timer.stop()

    def _appearance(self, role):
        actor = self._model_actors.get(role)
        if actor is not None:
            _, _, visible, strength, _ = self._controls[role]
            actor.SetVisibility(visible.isChecked())
            actor.GetProperty().SetOpacity(strength.value() / 100)
            self.plotter.render()

    def _finish(self):
        self.timer.stop()
        self._pool.shutdown(wait=False, cancel_futures=True)
        self.cube.detach()
        self.plotter.close()
        self.deleteLater()
