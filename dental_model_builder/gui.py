"""PySide6 desktop interface with an embedded PyVista mesh preview."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import faulthandler
import json
import os
import sys
import sqlite3
import time
from dataclasses import asdict, replace
from io import BytesIO
from itertools import product
import logging
from pathlib import Path
import re
from functools import reduce
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np
import pyvista as pv
import trimesh
from PySide6.QtCore import QEvent, QProcess, QItemSelectionModel, QLibraryInfo, QLockFile, QObject, QPoint, QPointF, QRect, QSettings, QSize, QSignalBlocker, QThread, QTimer, QTranslator, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QAction, QBrush, QCloseEvent, QColor, QDesktopServices, QFont, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QColorDialog,
    QDialog,
    QDialogButtonBox,
    QTextBrowser,
    QGraphicsDropShadowEffect,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFontComboBox,
    QFormLayout,
    QFrame,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QAbstractItemView,
    QInputDialog,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QBoxLayout,
    QToolBar,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor
from scipy.spatial import cKDTree
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkFloatArray
from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator
from vtkmodules.vtkRenderingCore import vtkActor2D, vtkCellPicker, vtkCoordinate, vtkPolyDataMapper2D

from .pipeline import (
    DEFAULT_TOOTH_FACE_LIMIT, MAX_GPU_TOOTH_FACE_LIMIT, DentalModelPipeline, MeshReport, ModelBuildError,
    ModelSettings, PipelineResult,
)
from .batch import (
    BatchItem, BatchRun, StageTimes, copy_unique, legacy_reports_folder, prepare_batch, remove_old_batch_reports, reports_folder, saved_batches,
    delete_saved_batch, discard_engraving_base, merge_batches, save_batch_summary, save_engraving_base, save_failure_preview,
    stage_engraving_draft,
)
from .brush import brush_patch, lasso_surface_locator, triangle_neighbors, visible_face_ids
from . import failure_cases, mesh_formats
from .catalog import OPEN_DRAFT, SCAN, UNFINISHED, Catalog, copy_legacy_catalog, data_root, filter_models, legacy_data_root, repair_isolated_stl_edge, scan_details, validate_final_stl
from .diagnostics import format_recognition_triangles, recognition_triangle_count, recognition_triangle_counts
from .engraving import (engrave_name, engraving_geometry, freehand_preview, hits_tooth_columns,
                        infer_engraving_geometry, automatic_engraving_plan, engraving_contact_patch)
from .gpu_detect import GpuStatus, detect_gpu, gpu_failure
from .folder_watch import WatchQueue, launch_background, remove_background_startup, start_background, startup_registered
from .tool_icons import mesh_tool_button
from .text_overlay import DocumentOverlay
from .view_cube import ViewCube
from .ui_language import label as localized_label
from .ui_language import set_language as _set_interface_language
from . import click_feedback, help_texts, ui_localize

ui_localize.install()


APP_STYLE = """
QMainWindow { background: #f4f7fa; }
QLabel, QCheckBox { color: #17324d; }
QFrame#controlCard { background: white; border: 1px solid #dce4ec; border-radius: 10px; }
QLabel#title { font-size: 22px; font-weight: 700; color: #17324d; }
QLabel#subtitle { color: #63788d; }
QLabel#section { font-size: 13px; font-weight: 700; color: #24445f; margin-top: 8px; }
QPushButton { min-height: 34px; border-radius: 6px; padding: 0 14px; background: #eaf1f5; color: #17324d; border: 1px solid #aebfcb; font-weight: 600; }
QPushButton:hover { background: #d7e8ee; }
QPushButton:checked { background: #147f8a; color: white; border-color: #0f6c75; }
QPushButton#primary { background: #147f8a; color: white; font-weight: 700; border: none; }
QPushButton#primary:hover { background: #0f6c75; }
QPushButton#failure_reason { background: #a42626; color: white; font-weight: 700; border: none; }
QPushButton#failure_reason:hover { background: #862020; }
QPushButton#secondary { background: #eaf1f5; color: #24445f; border: 1px solid #cbd9e3; }
QPushButton:disabled { background: #e2e7eb; color: #98a6b2; }
QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit { min-height: 28px; border: 1px solid #9fb2c1; border-radius: 5px; padding: 0 7px; background: white; color: #17324d; selection-background-color: #147f8a; selection-color: white; }
QComboBox QAbstractItemView { background: white; color: #17324d; selection-background-color: #d7eef0; selection-color: #17324d; }
QProgressBar { border: none; border-radius: 4px; background: #dce4ec; height: 8px; text-align: center; }
QProgressBar::chunk { background: #18a1ac; border-radius: 4px; }
QMessageBox { background-color: #f4f7fa; color: #17324d; }
QMessageBox QLabel { background-color: transparent; color: #17324d; min-width: 360px; }
QMessageBox QPushButton { background-color: #eaf1f5; color: #17324d; border: 1px solid #9fb2c1; }
QMessageBox QPushButton:hover { background-color: #d7e8ee; }
QFrame#workspace_header, QFrame#edit_toolbar { background: #f1f5f7; border-bottom: 1px solid #cbd9e3; }
QFrame#edit_toolbar QPushButton { min-height: 30px; padding: 0 9px; }
QScrollArea#edit_tools_scroll { border: none; }
QToolButton#mesh_tool { min-width: 31px; min-height: 31px; border: 1px solid transparent; border-radius: 3px; }
QToolButton#mesh_tool:hover { background: #4a5159; border-color: #686f78; }
QToolButton#mesh_tool:checked { background: #1f8a96; border: 1px solid #7dd8e2; }
QFrame#mesh_tool_strip { background: #33383e; }
QFrame#edit_toolbar QLabel#section { margin-top: 2px; }
QLabel#workspace_patient { font-weight: 700; font-size: 14px; }
QToolButton#category { background: #e8f0f3; color: #17324d; font-weight: 700; border-radius: 4px; text-align: left; padding: 6px 8px; }
QToolButton#category:hover { background: #d7e8ee; }
QToolButton#category:checked { background: #d7e9eb; }
"""

GRAY_STYLE = """
QWidget { color: #e4e8e9; }
QMainWindow, QDialog, QFrame#controlCard, QScrollArea, QWidget#settings_body { background: #33373b; }
QFrame#controlCard, QFrame#workspace_header, QFrame#edit_toolbar { border-color: #50565b; }
QFrame#workspace_header, QFrame#edit_toolbar, QMenuBar, QMenu, QStatusBar { background: #2d3134; color: #e4e8e9; }
QMenuBar::item:selected, QMenu::item:selected { background: #466367; }
QLabel, QCheckBox, QLabel#title, QLabel#section { color: #e4e8e9; }
QLabel#subtitle { color: #c4cdd1; }
QPushButton, QPushButton#secondary, QMessageBox QPushButton { background: #424a50; color: #edf0f1; border-color: #626b72; }
QPushButton:hover, QMessageBox QPushButton:hover { background: #515d64; }
QPushButton:checked, QPushButton#primary { background: #176c75; color: #fff; }
QPushButton#failure_reason { background: #a42626; color: #fff; }
QPushButton:disabled, QComboBox:disabled, QDoubleSpinBox:disabled, QSpinBox:disabled { background: #3a4146; color: #a9b1b5; }
QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit, QComboBox QAbstractItemView, QTableWidget, QTextEdit, QPlainTextEdit {
    background: #282d30; color: #e4e8e9; border-color: #626b72; selection-background-color: #3b6870; selection-color: white;
}
QHeaderView::section, QToolButton#category { background: #42494e; color: #e4e8e9; }
QToolButton#category:hover, QToolButton#category:checked { background: #3f5c60; }
QScrollBar:vertical { background: #33373b; width: 9px; margin: 0; }
QScrollBar::handle:vertical { background: #69747b; min-height: 26px; border-radius: 4px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QProgressBar { background: #4c555b; }
QMessageBox { background: #33373b; color: #edf0f1; }
QMessageBox QLabel { color: #edf0f1; }
QToolTip { background: #33373b; color: #edf0f1; border: 1px solid #626b72; }
"""


def _to_polydata(
    mesh: trimesh.Trimesh,
    face_limit: int = 80_000,
    preserve_topology: bool = False,
    clean_points: bool = True,
    consistent_normals: bool = True,
) -> pv.PolyData:
    faces = pv.CellArray.from_regular_cells(np.asarray(mesh.faces))
    surface = pv.PolyData(np.asarray(mesh.vertices), faces)
    if clean_points:
        surface = surface.clean().triangulate()
    if surface.n_cells > face_limit:
        reduction = 1.0 - (face_limit / surface.n_cells)
        try:
            surface = surface.decimate_pro(
                reduction,
                preserve_topology=preserve_topology,
                boundary_vertex_deletion=False,
            )
        except (pv.core.errors.NotAllTrianglesError, ValueError):
            # A malformed or mixed-cell preview must never hide a successfully
            # created/exportable model. Retriangulate once, then show the full
            # surface if VTK still cannot decimate it.
            surface = surface.extract_surface().triangulate().clean()
            try:
                surface = surface.decimate_pro(
                    reduction,
                    preserve_topology=preserve_topology,
                    boundary_vertex_deletion=False,
                )
            except (pv.core.errors.NotAllTrianglesError, ValueError):
                pass
    return surface.compute_normals(
        cell_normals=True,
        point_normals=True,
        consistent_normals=consistent_normals,
        auto_orient_normals=False,
        split_vertices=False,
        inplace=False,
    )


def _model_preview(mesh: trimesh.Trimesh) -> pv.PolyData:
    # Keep the original triangles for typical scans. Retain one continuous
    # surface so both sides of the Hollow seam share the same point normals.
    return _to_polydata(mesh, face_limit=1_000_000, clean_points=False, consistent_normals=False)


class LassoOverlay(QWidget):
    """Transparent 2D overlay which makes the pending Lasso area obvious."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.points: list[QPointF] = []
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.hide()

    def set_points(self, points: list[np.ndarray]) -> None:
        self.points = [QPointF(float(point[0]), float(point[1])) for point in points]
        self.setVisible(bool(self.points))
        self.raise_()
        self.update()

    def clear(self) -> None:
        self.points.clear()
        self.hide()
        self.update()

    def paintEvent(self, _event) -> None:
        if not self.points:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(QColor(255, 92, 0, 255), 3.0))
        if len(self.points) >= 3:
            painter.setBrush(QBrush(QColor(239, 51, 64, 75)))
            painter.drawPolygon(QPolygonF(self.points))
        elif len(self.points) == 2:
            painter.drawLine(self.points[0], self.points[1])
        painter.setBrush(QBrush(QColor(255, 122, 0, 255)))
        for point in self.points:
            painter.drawEllipse(point, 5.0, 5.0)


class ScrollSafeDoubleSpinBox(QDoubleSpinBox):
    def wheelEvent(self, event):
        event.ignore()


class ScrollSafeSpinBox(QSpinBox):
    def wheelEvent(self, event):
        event.ignore()


class SliderSpinBox(QWidget):
    """A Lightroom-style row: name, horizontal slider, value. It offers the QSpinBox calls the panel uses."""

    valueChanged = Signal(int)

    def __init__(self):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self._prefix = self._suffix = ""
        self.name_label = QLabel()
        self.name_label.setFixedWidth(84)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setFixedWidth(130)
        self.slider.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.value_label = QLabel()
        self.value_label.setFixedWidth(40)
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.name_label)
        row.addWidget(self.slider)
        row.addWidget(self.value_label)
        self.slider.valueChanged.connect(self._changed)

    def _changed(self, value):
        self.value_label.setText(f"{value}{self._suffix.strip()}")
        self.valueChanged.emit(value)

    def value(self):
        return self.slider.value()

    def setValue(self, value):
        self.slider.setValue(int(value))
        self.value_label.setText(f"{self.slider.value()}{self._suffix.strip()}")

    def setRange(self, low, high):
        self.slider.setRange(low, high)

    def setSingleStep(self, step):
        self.slider.setSingleStep(step)
        self.slider.setPageStep(step)

    def setPrefix(self, text):
        self._prefix = text
        self.name_label.setText(text.strip())

    def prefix(self):
        return self._prefix

    def setSuffix(self, text):
        self._suffix = text
        self.value_label.setText(f"{self.slider.value()}{text.strip()}")

    def setToolTip(self, text):
        super().setToolTip(text)
        for widget in (self.name_label, self.slider, self.value_label):
            widget.setToolTip(text)


class FloatingPanelHandle(QLabel):
    def __init__(self, panel):
        super().__init__(f"⠿  {panel.windowTitle()}", panel)
        self.panel = panel
        self.offset = None
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self.setContentsMargins(8, 4, 8, 4)

    def add_collapse_button(self, callback):
        self.collapse = QToolButton(self)
        self.collapse.setText("▸")
        self.collapse.setToolTip(self.panel.parentWidget()._t("Collapse to toolbar"))
        self.collapse.setFixedSize(24, 22)
        self.collapse.clicked.connect(callback)
        self.setMinimumHeight(25)
        self.setContentsMargins(8, 4, 30, 4)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "collapse"):
            self.collapse.move(self.width() - self.collapse.width() - 3,
                               (self.height() - self.collapse.height()) // 2)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.start = event.globalPosition().toPoint()
            self.offset = event.position().toPoint()
            event.accept()

    def mouseMoveEvent(self, event):
        if self.offset is None or not event.buttons() & Qt.MouseButton.LeftButton:
            return
        cursor = event.globalPosition().toPoint()
        if (cursor - self.start).manhattanLength() < QApplication.startDragDistance():
            return
        if self.panel.property("side_attached"):
            self.panel.setProperty("side_attached", False)
            self.panel.parentWidget()._schedule_side_panels()
        self.panel.move(cursor - self.offset)
        event.accept()

    def mouseReleaseEvent(self, event):
        cursor = event.globalPosition().toPoint()
        if self.offset is not None and (cursor - self.start).manhattanLength() >= QApplication.startDragDistance():
            window = self.panel.parentWidget()
            viewport, strip_on_right, edge = window._viewport_edge()
            panel_bounds = self.panel.frameGeometry()
            facing_edge = panel_bounds.right() if strip_on_right else panel_bounds.left()
            if (abs(facing_edge - edge) <= 28
                    and viewport.top() <= cursor.y() <= viewport.bottom()):
                self.panel.setProperty("side_attached", True)
                window._schedule_side_panels()
            else:
                window._snap_panel_to_viewport_edges(self.panel)
            window._save_panel_position(self.panel)
        self.offset = None
        event.accept()


class LoadWorker(QObject):
    progress = Signal(str, int)
    complete = Signal(object, object, object)
    failed = Signal(str)

    def __init__(self, path: str, *, prepared=False, diagnostic=False, catalog_entry=None, model_type=None,
                 engraving_base=None, allow_open=False):
        super().__init__()
        self.path = path
        self.prepared = prepared
        self.diagnostic = diagnostic
        self.catalog_entry = catalog_entry
        self.model_type = model_type
        self.engraving_base = engraving_base
        self.allow_open = allow_open
        self.batch_edit_draft = False
        self.raw_scan = False

    @Slot()
    def run(self) -> None:
        try:
            pipeline = DentalModelPipeline()
            self.progress.emit("Loading STL", 10)
            if self.diagnostic:
                mesh = trimesh.load_mesh(self.path, file_type="stl")
                if mesh.is_empty:
                    raise ValueError("This item has no usable diagnostic geometry.")
                self.complete.emit(mesh, _to_polydata(mesh, clean_points=False), None)
                return
            if self.prepared:
                if self.catalog_entry is None:
                    mesh = trimesh.load_mesh(self.path, file_type="stl")
                    model_type = self.model_type
                    if model_type is None and re.search(r"_upright(?:_repaired)?(?:_\d+)?$", Path(self.path).stem):
                        model_type = "Standing model"
                else:
                    catalog, entry = self.catalog_entry
                    self.progress.emit("Reading catalog backup", 20)
                    mesh = trimesh.load_mesh(BytesIO(catalog.read_stl(entry)), file_type="stl")
                    model_type = None if entry["model_type"] == OPEN_DRAFT else entry["model_type"]
                    if entry.get("engraving_geometry"):
                        mesh.metadata.update(json.loads(entry["engraving_geometry"]))
                    mesh.metadata["catalog_filename"] = entry["filename"]
                    mesh.metadata["catalog_patient"] = entry["patient"]
                    mesh.metadata["catalog_model_id"] = entry["id"]
                    mesh.metadata.update(catalog_jaw=entry["jaw"], pair_source=entry["source"],
                                     catalog_model_id=entry["id"], catalog_patient=entry["patient"],
                                     model_type=entry["model_type"])
                self.progress.emit("Checking prepared model", 55)
                report = MeshReport.from_mesh(mesh)
                if not mesh.is_volume or report.components != 1:
                    if not (self.batch_edit_draft or (self.allow_open and report.faces > 0)):
                        raise ValueError("The printable STL must be one closed volume.")
                    mesh.metadata["printable_open_draft"] = True
                from experiments.approved_base_hollow import HollowOpeningError, verify_exported_opening

                if not mesh.metadata.get("printable_open_draft") and (model_type is None or model_type == "Hollow"):
                    try:
                        verify_exported_opening(mesh)
                    except HollowOpeningError:
                        if model_type == "Hollow":
                            if not self.allow_open:
                                raise
                            mesh.metadata["printable_open_draft"] = True
                        else:
                            model_type = "Full Base"
                    else:
                        model_type = "Hollow"
                mesh.metadata["model_type"] = model_type
                if self.engraving_base is not None:
                    try:
                        mesh.metadata["draft_clean_mesh"] = validate_final_stl(self.engraving_base, model_type)
                    except (OSError, ValueError) as error:
                        mesh.metadata["draft_baseline_warning"] = f"Could not load the temporary unengraved model: {error}"
                self.progress.emit("Preparing preview", 82)
                self.complete.emit(mesh, _model_preview(mesh), report)
                return
            if self.catalog_entry is None:
                loaded = pipeline.load(self.path)
            else:
                catalog, entry = self.catalog_entry
                with TemporaryDirectory() as folder:
                    stored = Path(folder) / "scan.stl"
                    stored.write_bytes(catalog.read_stl(entry))
                    loaded = pipeline.load(stored)
            if self.raw_scan:
                self.complete.emit(loaded, _model_preview(loaded), None)
                return
            self.progress.emit("Cleaning scan", 35)
            cleaned = pipeline.clean(loaded, ModelSettings())
            self.progress.emit("Orienting scan", 65)
            mesh = pipeline.orient(cleaned)
            self.progress.emit("Preparing preview", 82)
            preview = _model_preview(mesh)
            self.complete.emit(mesh, preview, None)
        except Exception as exc:
            self.failed.emit(str(exc))

class BuildWorker(QObject):
    progress = Signal(str, int)
    process_preview = Signal(str, object, object)
    complete = Signal(object)
    failed = Signal(str)
    diagnostics = Signal(object, object)
    failure_geometry = Signal(object)

    def __init__(self, mesh: trimesh.Trimesh, settings: ModelSettings, *, show_previews: bool = False,
                 rebuild_folder: Path | None = None, source_name: str = "", reuse_recognition=None):
        super().__init__()
        self.mesh = mesh
        self.settings = settings
        self.show_previews = show_previews
        self.rebuild_folder = rebuild_folder
        self.source_name = source_name
        self.reuse_recognition = reuse_recognition
        self.saved_recognition = None
        self.previous_cut = None
        self.attached_crowns = ()
        self.manual_edit_pair = None
        self.prepare_cut_mesh = None

    @Slot()
    def run(self) -> None:
        timer = StageTimes()

        def progress(message, percent):
            timer.mark(message)
            self.progress.emit(message, percent)

        try:
            pipeline = DentalModelPipeline(
                progress,
                process_preview=self.process_preview.emit if self.show_previews else None,
            )
            options = {}
            if self.saved_recognition is not None:
                options["tooth_recognition"] = self.saved_recognition
            if self.previous_cut is not None:
                options["previous_cut"] = self.previous_cut
            if self.reuse_recognition is not None:
                from .tooth_based import reuse_recognition_after_face_deletion

                original, mask, recognition_settings = self.reuse_recognition
                options["tooth_recognition"] = reuse_recognition_after_face_deletion(
                    original, self.mesh, mask, recognition_settings, progress,
                )
            result = pipeline.run(self.mesh, self.settings, **options)
            if self.prepare_cut_mesh is not None:
                result.unedited_printable = result.final_mesh
                result.stages["Printable model"] = self.prepare_cut_mesh
                result.report = MeshReport.from_mesh(self.prepare_cut_mesh)
                result.engraving_source = None
            elif self.manual_edit_pair is not None:
                from .printable_edit import carry_printable_edits

                progress("Reapplying manual mesh edits to the new cut", 96)
                result.unedited_printable = result.final_mesh
                try:
                    final = carry_printable_edits(*self.manual_edit_pair, result.final_mesh)
                except (ValueError, RuntimeError) as error:
                    raise ValueError(f"The new cut could not preserve the manual edits. The current model was kept. {error}") from error
                result.stages["Printable model"] = final
                result.report = MeshReport.from_mesh(final)
                result.auto_approved = False
                # The clean engraving copy predates the reapplied surface edits.
                result.engraving_source = None
            elif self.attached_crowns:
                from .tooth_library import restore_crowns

                progress("Restoring attached library teeth", 96)
                try:
                    final = restore_crowns(result.final_mesh, self.attached_crowns)
                    if result.engraving_source is not None:
                        result.engraving_source = restore_crowns(result.engraving_source, self.attached_crowns)
                except (ValueError, RuntimeError) as error:
                    raise ValueError(f"The new cut could not reconnect an attached tooth. The existing model was kept. {error}") from error
                result.stages["Printable model"] = final
                result.report = MeshReport.from_mesh(final)
            result.build_settings = self.settings
            if self.rebuild_folder is not None:
                if self.settings.batch_review_exceptions_only and result.auto_approved:
                    # A model that failed before is always checked by a person.
                    result.review_required, result.auto_approved = True, False
                    result.warnings = [note for note in result.warnings if not note.startswith("Batch automatically approved")]
                if self.settings.standing_print:
                    from .print_support import apply_standing_to_result

                    progress("Building standing print base", 96)
                    apply_standing_to_result(result, self.settings, self.settings.engraving_text or scan_details(self.source_name)[0])
                progress("Saving validated repaired STL", 97)
                result = result, self._stage_rebuilt_stl(result)
        except Exception as exc:
            timer.mark(None)
            self.failure_geometry.emit(exc)
            self.diagnostics.emit(timer, str(exc))
            self.failed.emit(str(exc))
        else:
            timer.mark(None)
            self.diagnostics.emit(timer, None)
            self.complete.emit(result)

    def _stage_rebuilt_stl(self, result):
        if result.engraving_source is not None:
            result.review_required = True
        model_type = result.final_mesh.metadata.get("model_type") or self.settings.model_type
        suffix = {"Hollow": "hollow", "Full Base": "solid", "Horseshoe": "horseshoe"}.get(
            model_type.removeprefix("Standing "), "printable",
        )
        if model_type.startswith("Standing "):
            suffix += "_upright"
        subfolder = self.rebuild_folder / ("review" if result.review_required else "ready")
        subfolder.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=self.rebuild_folder) as folder:
            draft = Path(folder) / f"{self.source_name}_{suffix}_repaired.stl"
            DentalModelPipeline.export(result.final_mesh, draft)
            validate_final_stl(draft, model_type)
            clean = save_engraving_base(self.rebuild_folder, result.engraving_source) if result.engraving_source is not None else None
            try:
                return copy_unique(draft, subfolder), model_type, clean
            except OSError:
                discard_engraving_base(self.rebuild_folder, clean)
                raise


class PrintableEditWorker(QObject):
    complete = Signal(object, object, object)
    failed = Signal(str, object)

    def __init__(self, mesh, selected, smooth, *, smooth_strength=0.5, brush_radius=3.0, engraving=None,
                 smoothed_vertices=None, operation=None, shrink_smooth=False, original_report=None,
                 scan_fixed_vertices=None, checked_live=False):
        super().__init__()
        self.mesh = mesh
        self.selected = selected
        self.smooth = smooth
        self.smooth_strength = smooth_strength
        self.brush_radius = brush_radius
        self.engraving = engraving
        self.smoothed_vertices = smoothed_vertices
        self.operation = operation
        self.shrink_smooth = shrink_smooth
        self.original_report = original_report
        self.scan_fixed_vertices = scan_fixed_vertices
        self.checked_live = checked_live

    @Slot()
    def run(self):
        from .printable_edit import (
            closure_preview, delete_and_fill_scan, delete_printable_faces, edit_printable,
            edit_scan_surface, fill_selected_openings, remove_printable_islands,
        )

        preview_failure = {} if not self.smooth and self.engraving is None else None
        token = closure_preview.set(preview_failure)
        try:
            hollow = self.mesh.metadata.get("model_type") == "Hollow"
            if self.operation in {"scan_detail_flood", "detail_flood"}:
                from .dynamic_sculpt import detail_flood
                mesh = detail_flood(self.mesh, *self.selected)
                if self.operation == "scan_detail_flood":
                    self.complete.emit(mesh, None, None)
                    return
            elif self.operation and self.operation.startswith("scan_"):
                if self.operation == "scan_dyntopo":
                    mesh = self.selected.mesh
                elif self.operation == "scan_delete_fill":
                    mesh = delete_and_fill_scan(self.mesh, self.selected)
                elif self.operation in {"scan_fill_hole", "scan_flat_fill_hole"}:
                    mesh = fill_selected_openings(self.mesh, self.selected, flat=self.operation == "scan_flat_fill_hole")
                elif self.operation == "scan_remove_islands":
                    mesh = remove_printable_islands(self.mesh)
                else:
                    mesh = edit_scan_surface(self.mesh, self.selected, smoothed_vertices=self.smoothed_vertices,
                                             fixed_vertices=self.scan_fixed_vertices, checked_live=self.checked_live)
                self.complete.emit(mesh, None, None)
                return
            elif self.operation == "dyntopo":
                mesh = self.selected.mesh
            elif self.engraving is not None:
                mesh = engrave_name(self.mesh, hollow=hollow, **self.engraving)
            elif self.operation == "add_tooth":
                from .tooth_library import attach_crown

                crown, clean = self.selected
                mesh = attach_crown(self.mesh, crown)
                self.updated_clean_base = attach_crown(clean, crown) if clean is not None else None
            elif self.operation == "replace_tooth":
                from .tooth_library import attach_repositioned_crown, remove_crown

                index, gum, crown, clean = self.selected
                mesh = attach_repositioned_crown(gum, crown, index)
                if clean is not None:
                    self.updated_clean_base = attach_repositioned_crown(remove_crown(clean, index), crown, index)
            elif self.operation == "remove_tooth":
                from .tooth_library import remove_crown

                index, clean = self.selected
                mesh = remove_crown(self.mesh, index)
                self.updated_clean_base = remove_crown(clean, index) if clean is not None else None
            elif self.operation in {"rear_support", "upright_support"}:
                from .print_support import add_print_support

                anchors, options, clean = self.selected
                mesh = add_print_support(self.mesh, anchors, **options)
                if clean is not None and self.operation == "rear_support":
                    self.updated_clean_base = add_print_support(clean, anchors, **options)
            elif self.operation == "delete_only":
                mesh = delete_printable_faces(self.mesh, self.selected)
            elif self.operation == "remove_islands":
                mesh = remove_printable_islands(self.mesh)
            elif self.operation in {"fill_hole", "flat_fill_hole"}:
                mesh = fill_selected_openings(
                    self.mesh, self.selected, hollow=hollow, flat=self.operation == "flat_fill_hole",
                )
            else:
                mesh = edit_printable(
                    self.mesh, self.selected, smooth=self.smooth, hollow=hollow,
                    smooth_strength=self.smooth_strength, brush_radius=self.brush_radius,
                    smoothed_vertices=self.smoothed_vertices, shrink_smooth=self.shrink_smooth,
                    add_volume=self.operation == "add_volume",
                    preserve_stroke=self.smoothed_vertices is not None,
                    checked_live=self.checked_live,
                    interactive=self.original_report is not None,
                )
            keep_preview = (
                self.smoothed_vertices is not None and len(mesh.vertices) == len(self.smoothed_vertices)
                and len(mesh.faces) == len(self.mesh.faces) and not mesh.metadata.get("sculpt_limited_vertices")
            )
            preview = None if keep_preview else _model_preview(mesh)
            if mesh.metadata.get("sculpt_export_validation_pending") and self.original_report is not None:
                report = replace(self.original_report, volume_mm3=None, bounds_mm=tuple(map(float, mesh.extents)))
            else:
                report = MeshReport.from_mesh(mesh)
            self.complete.emit(mesh, report, preview)
        except Exception as exc:
            self.failed.emit(str(exc), preview_failure)
        finally:
            closure_preview.reset(token)


class BatchWorker(QObject):
    progress = Signal(str, int)
    complete = Signal(object)
    failed = Signal(str)
    changed = Signal(object)

    def __init__(self, paths, destination, settings, *, catalog=None, watch_root=None, watch_jobs=None, resume=None):
        super().__init__()
        self.paths = paths
        self.destination = destination
        self.settings = settings
        self.catalog = catalog
        self.watch_root = watch_root
        self.watch_jobs = dict(watch_jobs or {})
        self.resume = resume

    def _changed(self, run):
        if self.watch_jobs and run.items:
            item = run.items[-1]
            job = self.watch_jobs.get(item.source)
            if job is not None:
                WatchQueue(self.catalog.root).complete(job, "failed" if item.error else "done", str(run.folder))
                self.watch_jobs.pop(item.source)
        self.changed.emit(run)

    @Slot()
    def run(self):
        cancelled = QThread.currentThread().isInterruptionRequested
        try:
            arrival_dates = WatchQueue(self.catalog.root).job_arrival_dates(self.watch_jobs) if self.watch_jobs else None
            result = prepare_batch(
                self.paths, self.destination, self.settings, self.progress.emit,
                cancelled=cancelled,
                changed=self._changed,
                archive=(lambda item, path: self.catalog.archive(item, path, self.watch_root, verified=True)) if self.catalog else None,
                watch_root=self.watch_root,
                arrival_dates=arrival_dates,
                resume=self.resume,
            )
        except Exception as exc:
            self.failed.emit(str(exc))
        else:
            if self.catalog is not None:
                try:
                    self.catalog.pair_batch_models(result.items)
                except (OSError, ValueError, sqlite3.Error):
                    logging.getLogger(__name__).exception("Could not save Batch jaw pairs")
            self.complete.emit(result)
        finally:
            for job in self.watch_jobs.values():
                WatchQueue(self.catalog.root).complete(job, "paused" if cancelled() else "pending")


class MainWindow(QMainWindow):
    dynamic_dab_finished = Signal(object, object)
    gpu_status_ready = Signal(object)
    archive_finished = Signal(object, object, object)
    SCAN_TOOL_FIELDS = (
        "edit_vertices", "edit_faces", "edit_face_centers", "display_face_centers", "display_vertices",
        "edit_face_radii", "max_face_radius", "display_face_tree", "active_face_mask", "pending_face_mask", "edit_undo", "edit_redo",
        "edit_face_neighbors",
    )

    def __init__(self):
        super().__init__()
        self.setWindowTitle('Dental Model Builder')
        self.resize(1280, 800)
        self.settings_store = QSettings("OpenDentalTools", "DentalModelBuilder")
        self.ui_language = self.settings_store.value("ui_language", "en", type=str)
        _set_interface_language(self.ui_language)
        self._language_labels = []
        self.source_path: Path | None = None
        self.source_mesh: trimesh.Trimesh | None = None
        self.result: PipelineResult | None = None
        self.worker_thread: QThread | None = None
        self.worker: BuildWorker | None = None
        self._tool_after_build = None
        self._tool_after_load = None
        self.batch_thread: QThread | None = None
        self.batch_worker: BatchWorker | None = None
        self.batch_result: BatchRun | None = None
        self._catalog_pair_ids = None
        self._catalog_pair_meshes = {}
        self._saved_pair_signature = None
        self._pair_revision = self._saved_pair_revision = 0
        self._saved_document_mesh = None
        self._layer_undo = []
        self._layer_redo = []
        self._layer_revision = self._saved_layer_revision = None
        self._opening_catalog_document = False
        self.batch_completed = False
        self.batch_size = 0
        self.catalog = Catalog()
        self.archive_executor = ThreadPoolExecutor(max_workers=1)
        self.scan_backup_executor = ThreadPoolExecutor(max_workers=1)
        self._closing = False
        self.pending_batch_archives = {}
        self.archive_finished.connect(self._archive_completed)
        self.watch_queue = WatchQueue(self.catalog.root)
        self.current_watch_root = None
        self.watch_paused = False
        self.last_build_diagnostics = None
        self.engraving_names = {}
        self.engraving_sources = {}
        self.support_records = {}
        self._pending_support = None
        self.manual_engraving_placement = None
        self.recognition_counts = []
        self.pending_batch_review: tuple[BatchRun, BatchItem] | None = None
        self.loading_review_source = False
        self.build_after_source_load = False
        self.active_batch_review: tuple[BatchRun, BatchItem] | None = None
        self.failed_cut_mesh = None
        self.failed_source_dirty = False
        self.retry_batch_entry = None
        self.retry_steps = []
        self.retry_drafts = {}
        self.latest_failure_geometry = None
        self.last_build_failure = None  # (source, report) of the last failed build outside Batch
        self.staged_review_mesh = None
        self.printable_baseline = None
        self.printable_undo = []
        self.printable_redo = []
        self.scan_edit_state = None
        self.printable_edit_mesh = None
        self.printable_edit_thread = None
        self.printable_edit_worker = None
        self.printable_edit_timing = None
        self.printable_editable_faces = None
        self.busy = False
        self.load_thread: QThread | None = None
        self.load_worker: LoadWorker | None = None
        self.pending_source_path: Path | None = None
        self.preview_cache: dict[int, pv.PolyData] = {}
        self.process_preview_views: dict[str, tuple[pv.PolyData, pv.PolyData | None]] = {}
        self.original_scan_mesh: trimesh.Trimesh | None = None
        self.edit_vertices: np.ndarray | None = None
        self.edit_faces: np.ndarray | None = None
        self.edit_face_centers: np.ndarray | None = None
        self.display_face_centers: np.ndarray | None = None
        self.display_vertices: np.ndarray | None = None
        self.max_face_radius = 0.0
        self.edit_face_radii: np.ndarray | None = None
        self.display_face_tree = None
        self.edit_face_neighbors = None
        self.active_face_mask: np.ndarray | None = None
        self.pending_face_mask: np.ndarray | None = None
        self.edit_undo: list[np.ndarray] = []
        self.edit_redo: list[np.ndarray] = []
        self.edit_tool: str | None = None
        self.last_brush_point: np.ndarray | None = None
        self.last_brush_stroke_point: np.ndarray | None = None
        self.smooth_stroke_faces: set[int] | None = None
        self.smooth_pointer_captured = False
        self.brush_stroke_button = None
        self.sculpt_modifiers = Qt.KeyboardModifier.NoModifier
        self.dynamic_stroke = None
        self.dynamic_job = None
        self.dynamic_pending = []
        self.dynamic_dab_seconds = .03
        self.dynamic_job_started = 0.
        self.dynamic_job_count = 0
        self.dynamic_path = []
        self.dynamic_releasing = False
        self.dynamic_render_revision = None
        self.dynamic_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dyntopo")
        self.dynamic_dab_finished.connect(self._dynamic_dab_ready, Qt.ConnectionType.QueuedConnection)
        self.sculpt_chunks = None
        self.live_smooth = None
        self.smooth_original_display = None
        self.smooth_stroke_changed = False
        self.shrink_flow_faces = None
        self.shrink_flow_timer = QTimer(self)
        self.shrink_flow_timer.setInterval(100)
        self.shrink_flow_timer.timeout.connect(self._repeat_shrink_dab)
        self.sculpt_pointer_timer = QTimer(self)
        self.sculpt_pointer_timer.setSingleShot(True)
        self.sculpt_pointer_timer.setInterval(20)
        self.sculpt_pointer_timer.timeout.connect(self._draw_latest_sculpt_pointer)
        self.sculpt_pointer_pending = None
        self.last_brush_event_time = 0.0
        self.lasso_points: list[np.ndarray] = []
        self.lasso_screen_points: list[np.ndarray] = []
        self.current_preview_mesh: trimesh.Trimesh | None = None
        self.mesh_actor = None
        self.brush_picker = vtkCellPicker()
        self.brush_picker.SetTolerance(0.005)
        self.brush_picker.PickFromListOn()
        self.picker_target = None
        self.lasso_locator = None
        self.current_stage_name = ""
        self._build_ui()
        self.setAcceptDrops(True)
        self._init_tool_reorder()
        self._apply_tool_tooltips()
        self._init_tool_shortcuts()
        self._apply_ui_language()
        self._restore_settings()
        if self.settings_store.contains("workspace_background"):
            self._set_workspace_theme(self.gray_theme_action.isChecked())
        self._expire_batch_reports()
        recent_report = self.settings_store.value("last_batch_report", "", type=str)
        if recent_report:
            self._load_saved_batch(Path(recent_report), show=False)
        self.watch_timer = QTimer(self)
        self.watch_timer.timeout.connect(self._poll_watch_queue)
        self.watch_timer.start(3000)
        self.report_retention_timer = QTimer(self)
        self.report_retention_timer.timeout.connect(self._expire_batch_reports)
        self.report_retention_timer.start(24 * 60 * 60 * 1000)

    def _expire_batch_reports(self):
        protected = []
        if self.batch_result is not None:
            protected.append(self.batch_result.folder)
        if self.active_batch_review is not None:
            protected.append(self.active_batch_review[0].folder)
        if self.retry_batch_entry is not None:
            protected.append(self.retry_batch_entry[0].folder)
        days = self.settings_store.value("batch_report_retention_days", 14, type=int)
        if days <= 0:
            return
        for root in {reports_folder(create=False), legacy_reports_folder()}:
            try:
                remove_old_batch_reports(root, keep=protected, retention_days=days)
            except OSError as error:
                logging.getLogger(__name__).warning("Could not check Batch report retention in %s: %s", root, error)

    def _choose_batch_report_retention(self):
        days, accepted = QInputDialog.getInt(
            self, self._t("Batch report retention / שמירת דוחות Batch"),
            self._t("Delete completed reports after how many days? (0 = keep forever) / מחיקת דוחות לאחר כמה ימים? (0 = ללא מחיקה)"),
            self.settings_store.value("batch_report_retention_days", 14, type=int), 0, 3650,
        )
        if accepted:
            self.settings_store.setValue("batch_report_retention_days", days)
            self._expire_batch_reports()

    UPDATE_PROJECT = "lroubinov/dental-model-builder"
    UPDATE_ASSET = "DentalModelBuilder-Setup.exe"

    def _check_for_app_update(self, silent=False):
        """Ask GitHub for the latest release. `silent` is the automatic check: it only speaks up for a new version."""
        from urllib.request import Request, urlopen

        from . import __version__

        if getattr(self, "_update_check_timer", None) is not None:
            if not silent:
                self._update_check_silent = False
            return

        def fetch_release():
            request = Request(
                f"https://api.github.com/repos/{self.UPDATE_PROJECT}/releases/latest",
                headers={"User-Agent": "DentalModelBuilder", "Accept": "application/vnd.github+json"},
            )
            with urlopen(request, timeout=15) as response:
                return json.load(response)

        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="update-check")
        future = pool.submit(fetch_release)
        pool.shutdown(wait=False)
        timer = QTimer(self)
        self._update_check_timer = timer
        self._update_check_silent = silent

        def finished():
            if not future.done():
                return
            timer.stop()
            timer.deleteLater()
            self._update_check_timer = None
            silent = self._update_check_silent
            try:
                release = future.result()
                tag = release.get("tag_name", "")
                version = tuple(map(int, tag.removeprefix("v").split(".")))
                installed = tuple(map(int, __version__.split(".")))
                asset = next((a for a in release.get("assets", []) if a.get("name") == self.UPDATE_ASSET), None)
                if len(version) != 3:
                    raise ValueError("GitHub returned an invalid release version.")
                if version > installed and not (asset and asset.get("browser_download_url")):
                    raise ValueError("The latest release has no Windows installer.")
            except (OSError, ValueError, TypeError, AttributeError) as error:
                if not silent:
                    self._offer_update_page(
                        self._t("Could not check for updates."), str(error),
                        f"https://github.com/{self.UPDATE_PROJECT}/releases",
                    )
            else:
                if version <= installed:
                    if not silent:
                        QMessageBox.information(self, "עדכונים", f"הגרסה המותקנת עדכנית ({__version__}).")
                else:
                    self._offer_update(tag, asset.get("browser_download_url", ""), asset.get("size"))
        timer.timeout.connect(finished)
        timer.start(100)

    def _offer_update_page(self, message, details, page):
        box = QMessageBox(self)
        box.setWindowTitle(self._t("Updates"))
        box.setText(message)
        box.setInformativeText(details)
        open_page = box.addButton(self._t("Open the download page"), QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()
        if box.clickedButton() is open_page:
            QDesktopServices.openUrl(QUrl(page))

    def _offer_update(self, tag, download_url, size):
        page = f"https://github.com/{self.UPDATE_PROJECT}/releases/tag/{tag}"
        box = QMessageBox(self)
        box.setWindowTitle(self._t("עדכונים"))
        box.setText(self._t(f"זמינה גרסה {tag}. לפתוח את דף ההורדה?"))
        install = box.addButton(self._t("Download and install"), QMessageBox.ButtonRole.AcceptRole)
        open_page = box.addButton(self._t("Open the download page"), QMessageBox.ButtonRole.ActionRole)
        box.addButton(self._t("Later"), QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is open_page:
            QDesktopServices.openUrl(QUrl(page))
        elif box.clickedButton() is install:
            self._download_and_run_installer(download_url, page, size)

    def _download_and_run_installer(self, url, page, size):
        """Download the installer from this project's GitHub release, then start it on the user's confirmation."""
        from PySide6.QtNetwork import QNetworkAccessManager, QNetworkRequest

        prefix = f"https://github.com/{self.UPDATE_PROJECT}/releases/download/"
        if not url.startswith(prefix):
            QDesktopServices.openUrl(QUrl(page))
            return
        if getattr(self, "_update_download", None) is not None:
            return
        if not hasattr(self, "_update_network"):
            self._update_network = QNetworkAccessManager(self)
        request = QNetworkRequest(QUrl(url))
        request.setRawHeader(b"User-Agent", b"DentalModelBuilder")
        request.setTransferTimeout(60000)
        request.setAttribute(QNetworkRequest.Attribute.RedirectPolicyAttribute,
                             QNetworkRequest.RedirectPolicy.NoLessSafeRedirectPolicy)
        reply = self._update_network.get(request)
        self._update_download = reply
        self.statusBar().showMessage(self._t("Downloading the update…"))

        def done():
            try:
                if reply.error():
                    raise OSError(reply.errorString())
                data = bytes(reply.readAll())
                if not data.startswith(b"MZ") or (isinstance(size, int) and len(data) != size):
                    raise OSError(self._t("The downloaded installer is incomplete or invalid."))
                target = Path(mkdtemp(prefix="DentalModelBuilder-update-")) / self.UPDATE_ASSET
                target.write_bytes(data)
            except OSError as error:
                self._offer_update_page(self._t("The update could not be downloaded."), str(error), page)
                return
            finally:
                self._update_download = None
                self.statusBar().clearMessage()
                reply.deleteLater()
            if QMessageBox.question(self, self._t("עדכונים"), self._t(
                    "The installer was downloaded. Close the application and run it now?")) == QMessageBox.StandardButton.Yes:
                started, _pid = QProcess.startDetached(str(target), [])
                if started:
                    self.close()
                else:
                    self._offer_update_page(self._t("Could not start the installer."), str(target), page)

        reply.finished.connect(done)

    def _auto_update_check(self):
        """Once a day, quietly look for a new version unless the user switched automatic updates off."""
        if not self.settings_store.value("auto_update", True, type=bool):
            return
        now = time.time()
        if now - self.settings_store.value("last_update_check", 0.0, type=float) < 86400:
            return
        self.settings_store.setValue("last_update_check", now)
        self._check_for_app_update(silent=True)

    def _set_auto_update(self, enabled):
        self.settings_store.setValue("auto_update", bool(enabled))

    def _build_ui(self) -> None:
        open_action = QAction("Open scan…", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.open_stl)
        open_printable_action = QAction("Open printable for editing…", self)
        open_printable_action.triggered.connect(self.open_printable_stl)
        export_action = QAction("Export…", self)
        export_action.setShortcut("Ctrl+E")
        export_action.triggered.connect(self.export_stl)
        file_menu = self.menuBar().addMenu("File")
        file_menu.addAction("Occlusion preview / תצוגת סגר…", self._open_occlusion_preview)
        file_menu.addActions([open_action, open_printable_action, export_action])
        file_menu.addAction("Save last build diagnostics…", self._save_build_diagnostics)
        file_menu.addAction("Resume engraving draft…", self._open_engraving_draft)
        save_document = file_menu.addAction("Save / שמור", self._save_current_document)
        save_document.setShortcut("Ctrl+S")
        file_menu.addAction("פתח תיקיית אבחון קריסות", self._open_crash_logs)
        batch_menu = self.menuBar().addMenu("Batch")
        self.batch_files_action = batch_menu.addAction("Prepare files…", self.open_batch_files)
        self.batch_folder_action = batch_menu.addAction("Prepare folder…", self.open_batch_folder)
        self.batch_results_action = batch_menu.addAction("Batch results…", self.show_batch_results)
        self.batch_results_action.setEnabled(False)
        self.batch_stop_action = batch_menu.addAction("Stop after current file", self.stop_batch)
        self.batch_stop_action.setEnabled(False)
        self.batch_open_action = batch_menu.addAction("Recent Batches…", self._open_saved_batch)
        watch_menu = self.menuBar().addMenu("Folder watch")
        watch_menu.addAction("Watch settings… / הגדרות מעקב", self._configure_watch)
        watch_menu.addAction("Watch status…", self._show_watch_status)
        watch_menu.addAction("Resume paused files", self._resume_watch)
        watch_menu.addAction("Stop folder watch", self._disable_watch)
        self.menuBar().addAction("Catalog…", self._show_catalog)
        self.failure_report_action = self.menuBar().addAction("Failure report…", lambda: self._show_failure_report())
        file_menu.addAction("שמור מודל כמקרה בדיקה מקומי…", self._save_regression_case)
        view_menu = self.menuBar().addMenu("View")
        settings_menu = self.menuBar().addMenu("Settings")
        settings_menu.addAction("Language…", self._choose_ui_language)
        self.auto_update_action = settings_menu.addAction("Check for updates automatically")
        self.auto_update_action.setCheckable(True)
        self.auto_update_action.setChecked(self.settings_store.value("auto_update", True, type=bool))
        self.auto_update_action.toggled.connect(self._set_auto_update)
        settings_menu.addAction(self._t("Batch report retention / שמירת דוחות Batch"), self._choose_batch_report_retention)
        self.save_failures_action = settings_menu.addAction("Save failed models for diagnosis / שמירת תקלות לתיעוד")
        self.save_failures_action.setCheckable(True)
        self.save_failures_action.setChecked(self.settings_store.value("save_failure_cases", True, type=bool))
        failure_cases.set_auto_save(self.save_failures_action.isChecked())
        self.save_failures_action.toggled.connect(self._set_save_failures)
        settings_menu.addAction("Open failure cases folder / תיקיית מקרי כשל", self._open_failure_cases_folder)
        settings_menu.addAction("Export settings… / הגדרות ייצוא (שם קובץ, Slicer)", self._show_export_settings)
        help_menu = self.menuBar().addMenu("Help")
        help_menu.addAction("Help…", self._show_help)
        help_menu.addAction("Check for updates…", lambda: self._check_for_app_update())
        help_menu.addAction("About…", self._show_about)
        overlay_action = view_menu.addAction("Show patient and file name / הצג שם מטופל וקובץ")
        overlay_action.setCheckable(True)
        overlay_action.setChecked(self.settings_store.value("show_document_overlay", True, type=bool))
        overlay_action.toggled.connect(self._toggle_document_overlay)
        self.gray_theme_action = view_menu.addAction("Gray workspace / ערכת צבעים אפורה")
        background = settings_menu.addAction("Viewport background / צבע רקע לתצוגה")
        background.triggered.connect(self._choose_workspace_background)
        self.gray_theme_action.setCheckable(True)
        self.gray_theme_action.toggled.connect(self._set_workspace_theme)
        self.reference_grid_action = view_menu.addAction("Reference grid / קווי רשת")
        self.reference_grid_action.setCheckable(True)
        self.reference_grid_action.setChecked(True)
        self.reference_grid_action.toggled.connect(self._toggle_reference_grid)

        panel = QFrame()
        self._left_panel = panel
        panel.setObjectName("controlCard")
        panel.setMinimumWidth(310)
        panel.setMaximumWidth(390)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(7)

        self.open_button = QPushButton("Open dental scan")
        self.open_button.setObjectName("secondary")
        self.open_button.clicked.connect(self.open_stl)
        self.open_printable_button = QPushButton("Open printable / פתח מודל מוכן")
        self.open_printable_button.clicked.connect(self.open_printable_stl)
        self.file_label = QLabel("No scan loaded")
        self.file_label.setWordWrap(True)
        self.file_label.setObjectName("subtitle")
        self.file_label.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.open_button)
        layout.addWidget(self.open_printable_button)
        self.live_batch = QPushButton("Batch results")
        self.live_batch.clicked.connect(self.show_batch_results)
        self.live_batch.hide()
        layout.addWidget(self.live_batch)

        self.batch_navigation = QWidget()
        batch_row = QHBoxLayout(self.batch_navigation)
        batch_row.setContentsMargins(0, 0, 0, 0)
        self.batch_previous_button = QPushButton("◀")
        self.batch_previous_button.setToolTip("הקודם")
        self.batch_previous_button.setMaximumWidth(48)
        self.batch_previous_button.clicked.connect(lambda: self._step_batch_model(-1))
        self.batch_next_button = QPushButton("▶")
        self.batch_next_button.setToolTip("הבא")
        self.batch_next_button.setMaximumWidth(48)
        self.batch_next_button.clicked.connect(lambda: self._step_batch_model(1))
        self.batch_position = QLabel()
        self.batch_position.setAlignment(Qt.AlignmentFlag.AlignCenter)
        batch_row.addWidget(self.batch_previous_button)
        batch_row.addWidget(self.batch_position, 1)
        batch_row.addWidget(self.batch_next_button)
        self.batch_exceptions = QPushButton("חריגים")
        self.batch_exceptions.setCheckable(True)
        self.batch_exceptions.setToolTip("כשהכפתור כבוי אפשר לעבור על כל המודלים")
        self.batch_exceptions.clicked.connect(self._toggle_batch_exceptions)
        batch_row.addWidget(self.batch_exceptions)
        self.batch_navigation.hide()
        layout.addWidget(self.batch_navigation)

        panel_scroll = QScrollArea()
        panel_scroll.setWidgetResizable(True)
        panel_scroll.setFrameShape(QFrame.Shape.NoFrame)
        panel_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.settings_scroll = panel_scroll
        sections = QWidget()
        sections.setObjectName("settings_body")
        section_layout = QVBoxLayout(sections)
        section_layout.setContentsMargins(0, 0, 3, 0)
        section_layout.setSpacing(5)
        self.settings_sections = {}
        model_form = self._add_settings_section(section_layout, "model",
                                                "Model and base / מודל ובסיס", expanded=True)
        cut_form = self._add_settings_section(section_layout, "cut", "Cut and cleanup / חיתוך וניקוי")
        tooth_form = self._add_settings_section(section_layout, "teeth", "Tooth recognition / זיהוי שיניים")
        engraving_form = self._add_settings_section(section_layout, "engraving", "Name engraving / חריטת שם")
        check_form = self._add_settings_section(section_layout, "report", "Model Check / בדיקת מודל")
        section_layout.addStretch(1)
        panel_scroll.setWidget(sections)
        layout.addWidget(panel_scroll, 1)
        self.model_type = QComboBox()
        for name in ("Full Base", "Horseshoe", "Hollow"):
            self.model_type.addItem(name, name)
        self._refresh_model_type_help()
        self.engrave_patient_name = QCheckBox("Engrave when building / חריטה בעת היצירה")
        self.engrave_patient_name.setToolTip("משלב את חריטת השם ביצירת המודל, גם ב־Batch.")
        self.engraving_name = QLineEdit()
        self.engraving_name.setPlaceholderText("Auto from STL filename")
        self.engraving_name.textEdited.connect(self._remember_engraving_name)
        self.engraving_height = ScrollSafeDoubleSpinBox()
        self.engraving_height.setRange(1.05, 100.0)
        self.engraving_height.setValue(1.80)
        self.engraving_height.setSingleStep(0.05)
        self.engraving_height.setSuffix(" mm")
        self.engraving_height.setToolTip("שינוי הגובה בוחר מידה מדויקת במ״מ. אפשר להפעיל שוב Auto fit כדי לאפשר הקטנה.")
        self.engraving_depth = ScrollSafeDoubleSpinBox()
        self.engraving_depth.setRange(0.01, sys.float_info.max)
        self.engraving_depth.setValue(0.30)
        self.engraving_depth.setSingleStep(0.05)
        self.engraving_depth.setSuffix(" mm")
        self.engraving_depth.setToolTip("עומק החריטה במ״מ. בהחלה נבדק אם יש מספיק חומר במיקום שנבחר.")
        self.engraving_raised = QCheckBox("Raised letters / אותיות מוגבהות")
        self.engraving_raised.setToolTip(
            "האותיות בולטות מעל המשטח בגובה שנקבע בשדה העומק, במקום להיחרט פנימה. "
            "דורש בחירת מקום עם Pick engraving spot. מתאים כשהדופן דקה מדי לחריטה.")
        self.engraving_font = QFontComboBox()
        self.engraving_font.setCurrentFont(QFont("Arial"))
        self.engraving_forward = ScrollSafeDoubleSpinBox()
        self.engraving_forward.setRange(0, 25)
        self.engraving_forward.setValue(6)
        self.engraving_forward.setSingleStep(0.5)
        self.engraving_forward.setSuffix(" mm")
        self.engraving_auto_molar = QCheckBox("Auto first molar / ליד הטוחנת הראשונה")
        self.engraving_auto_molar.setChecked(True)
        self.engraving_auto_molar.toggled.connect(self._engraving_position_mode_changed)
        self.engraving_gap = ScrollSafeDoubleSpinBox()
        self.engraving_gap.setRange(-sys.float_info.max, 5.0)
        self.engraving_gap.setValue(0.15)
        self.engraving_gap.setSingleStep(0.10)
        self.engraving_gap.setSuffix(" mm")
        self.engraving_gap.setToolTip("מינוס ממקם את הקצה העליון של הכיתוב מעל קו החניכיים. פלוס ממקם אותו מתחת לקו.")
        self.engraving_autofit = QCheckBox("Auto fit long names / התאם שם ארוך")
        self.engraving_autofit.setChecked(True)
        self.engraving_side = QComboBox()
        for caption, side in (("Both sides / שני הצדדים", "both"), ("Left / שמאל", "left"), ("Right / ימין", "right")):
            self.engraving_side.addItem(caption, side)
        self.live_engraving = QCheckBox("Live engraving preview / תצוגת חריטה חיה")
        self.live_engraving.setToolTip("מציג את הכיתוב על המודל. לחץ Apply engraving כדי לחרוט את הגאומטריה.")
        self.pick_engraving_position = QPushButton("Pick engraving spot / מקם על המודל")
        self.pick_engraving_position.setCheckable(True)
        self.pick_engraving_position.toggled.connect(self._pick_engraving_toggled)
        self.pick_engraving_position.setEnabled(False)
        self.drag_engraving = QPushButton("גרור חריטה על הדופן")
        self.drag_engraving.setCheckable(True)
        self.drag_engraving.setEnabled(False)
        self.drag_engraving.clicked.connect(self._start_engraving_drag)
        self._dragging_engraving = False
        self._tooth_pick = None
        self._support_dialog = None
        self._occlusion_view = None
        self._support_picker = None
        self._tooth_editor = None
        self._crown_gizmo = None
        self.reset_engraving_position = QPushButton("Auto placement / חזור למיקום אוטומטי")
        self.reset_engraving_position.clicked.connect(self._reset_engraving_placement)
        self.reset_engraving_position.hide()
        self.apply_engraving_button = QPushButton("Apply engraving / החל חריטה")
        self.apply_engraving_button.clicked.connect(self._apply_engraving)
        self.apply_engraving_button.setEnabled(False)
        self.remove_engraving_button = QPushButton("Remove engraving / בטל חריטה")
        self.remove_engraving_button.clicked.connect(self._remove_engraving)
        self.remove_engraving_button.setEnabled(False)
        self.engraving_preview_status = QLabel()
        self.engraving_preview_status.setWordWrap(True)
        self.engraving_preview_status.hide()
        self.model_type.currentIndexChanged.connect(self._model_type_changed)
        self.model_scale = ScrollSafeDoubleSpinBox()
        self.model_scale.setRange(50.0, 150.0)
        self.model_scale.setValue(100.0)
        self.model_scale.setSuffix(" %")
        self.model_scale.setSingleStep(1.0)
        self.model_scale.setToolTip("אחוז קנה המידה של המודל כולו. גובה אותיות החריטה מוגדר במ״מ בשדה הנפרד.")
        self.model_height = ScrollSafeDoubleSpinBox()
        self.model_height.setRange(0.0, 60.0)
        self.model_height.setValue(0.0)
        self.model_height.setSpecialValueText("Auto")
        self.model_height.setSuffix(" mm")
        self.model_height.setSingleStep(0.5)
        self.model_height.valueChanged.connect(self._refresh_cut_line)
        self.rotation_x = QSlider(Qt.Orientation.Horizontal)
        self.rotation_x.setRange(-45, 45)
        self.rotation_x.setValue(0)
        self.rotation_x_value = QLabel("0°")
        self.rotation_x.valueChanged.connect(self._rotation_live_changed)
        self.rotation_y = QSlider(Qt.Orientation.Horizontal)
        self.rotation_y.setRange(-45, 45)
        self.rotation_y.setValue(0)
        self.rotation_y_value = QLabel("0°")
        self.rotation_y.valueChanged.connect(self._rotation_live_changed)
        self.base_height = ScrollSafeDoubleSpinBox()
        self.base_height.setRange(1.0, 30.0)
        self.base_height.setValue(3.0)
        self.base_height.setSuffix(" mm")
        self.base_height.setSingleStep(0.5)
        self.base_height.valueChanged.connect(self._refresh_cut_line)
        self.wall_thickness = ScrollSafeDoubleSpinBox()
        self.wall_thickness.setRange(0.8, 10.0)
        self.wall_thickness.setValue(4.0)
        self.wall_thickness.setSuffix(" mm")
        self.wall_thickness.setEnabled(False)
        self.wall_thickness.setToolTip(
            self._t('Full Base is solid, so it has no wall thickness. This setting will be enabled for Hollow models.')
        )
        self.standing_batch = QCheckBox("Batch: standing print / הדפסה בעמידה")
        self.standing_foot_engraving = QCheckBox("Engrave standing foot / חריטה על הרגלית")
        self.standing_foot_engraving.setToolTip("חורט על הדופן הגלויה של הרגלית. שם המטופל נלקח משם הקובץ.")
        self.standing_tilt = ScrollSafeDoubleSpinBox()
        self.standing_tilt.setRange(0, 45)
        self.standing_tilt.setValue(12)
        self.standing_tilt.setSuffix("°")
        self.standing_foot_depth = ScrollSafeDoubleSpinBox()
        self.standing_foot_depth.setRange(4, 24)
        self.standing_foot_depth.setValue(10)
        self.standing_foot_depth.setSuffix(" mm")
        self.standing_bar_height = ScrollSafeDoubleSpinBox()
        self.standing_bar_height.setRange(1, 15)
        self.standing_bar_height.setValue(4)
        self.standing_bar_height.setSuffix(" mm")
        self.standing_bar_thickness = ScrollSafeDoubleSpinBox()
        self.standing_bar_thickness.setRange(1.5, 15)
        self.standing_bar_thickness.setValue(4)
        self.standing_bar_thickness.setSuffix(" mm")
        self.auto_trim = QCheckBox("Automatic trim / חיתוך אוטומטי")
        self.auto_trim.setChecked(True)
        self.auto_trim.toggled.connect(self._trim_mode_changed)
        self.tooth_trim = QCheckBox("Tooth-based trim / חיתוך לפי שיניים")
        self.tooth_trim.setChecked(True)
        self.tooth_trim.toggled.connect(self._trim_mode_changed)
        self.gingival_margin = ScrollSafeDoubleSpinBox()
        self.gingival_margin.setRange(4.5, 6.0)
        self.gingival_margin.setValue(5.0)
        self.gingival_margin.setSuffix(" mm")
        self.gingival_margin.setSingleStep(0.5)
        self.gingival_margin.setToolTip("מרחק מגבול השן לאורך משטח החניכיים.")
        self.auto_gingival_margin = QCheckBox("Auto gingival margin / מרווח חניכיים אוטומטי")
        self.auto_gingival_margin.setChecked(True)
        self.auto_gingival_margin.setToolTip("בוחר מרווח מקומי של 4.5–6 מ״מ ומסמן אזורים שדורשים בדיקה.")
        self.auto_gingival_margin.toggled.connect(self._trim_mode_changed)
        self.auto_approve_verified_cut = QCheckBox("Auto-approve verified cut / אישור אוטומטי לחיתוך שנבדק")
        self.auto_approve_verified_cut.setToolTip(
            "מאשר מודל שנבדק ושפת החיתוך רחוקה מהשיניים ומאזורים שסומנו לבדיקה."
        )
        self.batch_review_exceptions_only = QCheckBox("Batch: review exceptions only / רק חריגים לבדיקה")
        self.batch_review_exceptions_only.setToolTip(
            "מאשר אוטומטית מודלים שעברו אימות. חששות רגילים נרשמים בדוח של כל מודל."
        )
        self.tooth_gpu = QCheckBox("Use GPU for tooth recognition")
        self.tooth_gpu.setToolTip("כשמסומן, זיהוי השיניים וניסיונות הזיהוי החוזרים רצים על ה־GPU.")
        self.tooth_gpu.toggled.connect(self._trim_mode_changed)
        self.tooth_device_auto = QCheckBox("Choose GPU or CPU automatically")
        self.tooth_device_auto.setToolTip(
            "At startup the app checks the graphics card and uses it for tooth recognition only if it works. "
            "Otherwise recognition runs on the CPU."
        )
        self.tooth_device_auto.setChecked(True)
        self.tooth_device_auto.toggled.connect(self._tooth_device_auto_changed)
        self.tooth_device_label = QLabel("Not checked yet")
        self.tooth_device_label.setWordWrap(True)
        self.gpu_status = None
        self.gpu_status_ready.connect(self._on_gpu_status)
        self.tooth_gpu_face_limit = ScrollSafeSpinBox()
        self.tooth_gpu_face_limit.setRange(DEFAULT_TOOTH_FACE_LIMIT, MAX_GPU_TOOTH_FACE_LIMIT)
        self.tooth_gpu_face_limit.setValue(DEFAULT_TOOTH_FACE_LIMIT)
        self.tooth_gpu_face_limit.setSingleStep(7_500)
        self.tooth_gpu_face_limit.setGroupSeparatorShown(True)
        self.tooth_gpu_face_limit.setToolTip(
            "יעד מספר המשולשים לזיהוי הראשוני של שיניים ב־GPU, גם ב־Batch. "
            "ערך גבוה שומר יותר פרטים ועלול להאריך את הזיהוי. "
            "אם מזוהה שן אפשרית שלא סומנה, התוכנה יכולה לנסות עד 120,000 משולשים."
        )
        self.allow_thinner_wall = QCheckBox("Allow 3 mm Hollow fallback")
        self.allow_thinner_wall.setToolTip("אם בעובי המבוקש לא מתקבל פתח רציף, נסה דופן 3 מ״מ.")
        self.smart_cleanup = QCheckBox("Smart cleanup / ניקוי חכם")
        self.smart_cleanup.setChecked(True)
        self.smart_cleanup.setToolTip(
            "מזהה את קשת השיניים ומסיר כנפי סריקה מרוחקות לפני החיתוך. "
            "פועל בנפרד מ-Automatic trim וגם עם גובה חיתוך ידני."
        )
        self.trim_amount = ScrollSafeDoubleSpinBox()
        self.trim_amount.setRange(0.0, 35.0)
        self.trim_amount.setValue(15.0)
        self.trim_amount.setSuffix(" %")
        self.trim_amount.setSingleStep(1.0)
        self.trim_amount.setToolTip(
            "פעיל כאשר Automatic trim מסומן. התוכנה בוחרת קו אופקי נקי; אחוז גבוה מסיר יותר מהחלק התחתון."
        )
        self.trim_slider = QSlider(Qt.Orientation.Horizontal)
        self.trim_slider.setRange(0, 35)
        self.trim_slider.setValue(15)
        self.trim_amount.valueChanged.connect(self._trim_spin_changed)
        self.trim_slider.valueChanged.connect(self._trim_slider_changed)
        self.cut_height = ScrollSafeDoubleSpinBox()
        self.cut_height.setRange(0.0, 50.0)
        self.cut_height.setValue(4.0)
        self.cut_height.setSuffix(" mm")
        self.cut_height.setSingleStep(0.5)
        self.cut_height.setToolTip(
            "פעיל כאשר Automatic trim כבוי. הערך הוא גובה הקו הכתום במ״מ מעל הנקודה הנמוכה ביותר בסריקה."
        )
        self.cut_height.setEnabled(False)
        self.cut_height.valueChanged.connect(self._refresh_cut_line)
        model_form.addRow("Model type / סוג", self.model_type)
        model_form.addRow("Model scale / קנה מידה", self.model_scale)
        model_form.addRow("Model height / גובה כולל", self.model_height)
        model_form.addRow("Base height / גובה בסיס", self.base_height)
        model_form.addRow("Hollow wall / עובי דופן", self.wall_thickness)
        model_form.addRow(self.allow_thinner_wall)
        model_form.addRow(self.standing_batch)
        model_form.addRow(self.standing_foot_engraving)
        model_form.addRow("Standing tilt / הטיה מהאנך", self.standing_tilt)
        model_form.addRow("Standing foot depth / עומק רגלית", self.standing_foot_depth)
        model_form.addRow("Rear bar height / גובה בר אחורי", self.standing_bar_height)
        model_form.addRow("Rear bar thickness / עובי בר אחורי", self.standing_bar_thickness)
        preview_standing = QPushButton("Preview standing base / הצג תצוגה מקדימה של הרגלית")
        model_form.addRow(preview_standing)
        preview_standing.clicked.connect(self._preview_standing_from_sidebar)
        self.standing_batch.clicked.connect(self._standing_option_clicked)
        self.standing_foot_engraving.clicked.connect(self._standing_option_clicked)
        engraving_form.addRow(self.engrave_patient_name)
        engraving_form.addRow("Patient name / שם המטופל", self.engraving_name)
        engraving_form.addRow("Letter height / גובה הטקסט", self.engraving_height)
        engraving_form.addRow(self.engraving_auto_molar)
        engraving_form.addRow("Forward / קדימה", self.engraving_forward)
        engraving_form.addRow("Gum line offset / מרחק מקו החניכיים", self.engraving_gap)
        engraving_form.addRow(self.live_engraving)
        engraving_form.addRow(self.apply_engraving_button)
        engraving_form.addRow(self.remove_engraving_button)
        engraving_form.addRow(self.engraving_preview_status)
        engraving_form.addRow(self.pick_engraving_position)
        engraving_form.addRow(self.drag_engraving)
        engraving_form.addRow(self.reset_engraving_position)
        engraving_form.addRow("Sides / צדדים", self.engraving_side)
        engraving_form.addRow(self.engraving_autofit)
        engraving_form.addRow("Depth / עומק", self.engraving_depth)
        engraving_form.addRow(self.engraving_raised)
        engraving_form.addRow("Font / גופן", self.engraving_font)
        rotation_x_row = QWidget()
        rotation_x_layout = QHBoxLayout(rotation_x_row)
        rotation_x_layout.setContentsMargins(0, 0, 0, 0)
        rotation_x_layout.addWidget(self.rotation_x, 1)
        rotation_x_layout.addWidget(self.rotation_x_value)
        rotation_y_row = QWidget()
        rotation_y_layout = QHBoxLayout(rotation_y_row)
        rotation_y_layout.setContentsMargins(0, 0, 0, 0)
        rotation_y_layout.addWidget(self.rotation_y, 1)
        rotation_y_layout.addWidget(self.rotation_y_value)
        cut_form.addRow("Rotation X / הטיה קדימה–אחורה", rotation_x_row)
        cut_form.addRow("Rotation Y / הטיה ימינה–שמאלה", rotation_y_row)
        cut_form.addRow(self.tooth_trim)
        cut_form.addRow(self.auto_gingival_margin)
        cut_form.addRow(self.auto_approve_verified_cut)
        cut_form.addRow(self.batch_review_exceptions_only)
        cut_form.addRow("Gingival margin / מרווח חניכיים", self.gingival_margin)
        self.edit_margin_button = QPushButton("גרור נקודה בקו החיתוך")
        self.edit_margin_button.setCheckable(True)
        self.edit_margin_button.setEnabled(False)
        self.edit_margin_button.setToolTip("גרור את הקו הצהוב עם Shift. לחץ החל תיקונים מקומיים כדי לבנות מחדש.")
        self.edit_margin_button.clicked.connect(self._start_margin_drag)
        self.margin_drag = None
        self.pending_margin_edits = []
        self.pending_tooth_edits = []
        self.pending_cut_strokes = []
        self.cut_stroke = None
        cut_form.addRow(self.edit_margin_button)
        self.draw_cut_button = QPushButton("צייר קו חיתוך מקומי")
        self.draw_cut_button.setCheckable(True)
        self.draw_cut_button.clicked.connect(self._start_cut_drawing)
        cut_form.addRow(self.draw_cut_button)
        self.edit_tooth_button = QPushButton("תיקון סימון שיניים")
        self.edit_tooth_button.setCheckable(True)
        self.edit_tooth_button.clicked.connect(self._start_tooth_marking)
        cut_form.addRow(self.edit_tooth_button)
        self.apply_local_edits = QPushButton("החל תיקונים מקומיים")
        self.apply_local_edits.setEnabled(False)
        self.apply_local_edits.clicked.connect(self._apply_local_cut_edits)
        self.cancel_local_edits = QPushButton("בטל סימונים ממתינים")
        self.cancel_local_edits.setEnabled(False)
        self.cancel_local_edits.clicked.connect(self._clear_local_cut_edits)
        cut_form.addRow(self.apply_local_edits, self.cancel_local_edits)
        self.prepare_batch_cut = QPushButton("טען שלבי חיתוך מהסריקה")
        self.prepare_batch_cut.clicked.connect(self._prepare_batch_cut_edit)
        cut_form.addRow(self.prepare_batch_cut)
        cut_form.addRow(self.auto_trim)
        cut_form.addRow("Trim amount / כמות חיתוך", self.trim_amount)
        cut_form.addRow("Cut height / גובה חיתוך ידני", self.cut_height)
        cut_form.addRow(self.smart_cleanup)
        tooth_form.addRow(self.tooth_device_auto)
        tooth_form.addRow(self.tooth_gpu)
        tooth_form.addRow("Device in use / מעבד בשימוש", self.tooth_device_label)
        tooth_form.addRow("GPU triangles / משולשים", self.tooth_gpu_face_limit)
        self.recognition_triangle_label = QLabel()
        self.recognition_triangle_label.setWordWrap(True)
        self.recognition_triangle_label.setToolTip(
            "מספר המשולשים ששימשו בזיהוי שהושלם. כמה מספרים מציינים זיהויים בגדלים שונים, כולל ניסיונות חוזרים."
        )
        self._show_recognition_counts([])
        tooth_form.addRow("Tooth recognition used / זיהוי שבוצע", self.recognition_triangle_label)
        self.reuse_tooth_recognition = QCheckBox("Reuse saved tooth recognition / השתמש בזיהוי הקיים")
        self.reuse_tooth_recognition.setToolTip(
            "בונה מחדש מהזיהוי השמור של הסריקה המקורית, גם אם עדיין פתוח שלב Last completed cut. "
            "מתאים גם אחרי מחיקה ידנית שלא נגעה בשיניים."
        )
        tooth_form.addRow(self.reuse_tooth_recognition)
        self._trim_mode_changed(True)
        self.brush_radius = ScrollSafeDoubleSpinBox()
        self.brush_radius.setRange(0.5, 15.0)
        self.brush_radius.setValue(3.0)
        self.brush_radius.setSuffix(" mm")
        self.brush_radius.setMaximumWidth(100)
        self.brush_button = mesh_tool_button("Brush", "brush")
        self.brush_button.setToolTip("סימון במברשת")
        self.brush_button.setCheckable(True)
        self.brush_button.clicked.connect(
            lambda checked: self._set_edit_tool("brush" if checked else None)
        )
        self.trace_button = mesh_tool_button("Trace retainer", "trace")
        self.trace_button.setToolTip("מעקב אחר חוט קיבוע: לחץ נקודה על החוט ואז נקודות נוספות לאורכו. הכלי מסמן באדום את הרצועה בין הנקודות.")
        self.trace_button.setCheckable(True)
        self.trace_button.clicked.connect(self._toggle_trace_retainer)
        self._trace_armed = False
        self._trace_last = None
        self._trace_press = None
        self.lasso_button = mesh_tool_button("Lasso", "lasso")
        self.lasso_button.setToolTip("סימון אזור לפי נקודות")
        self.lasso_button.setCheckable(True)
        self.lasso_button.clicked.connect(
            lambda checked: self._set_edit_tool("lasso" if checked else None)
        )
        self.apply_lasso_button = mesh_tool_button("Delete & fill", "cut_fill")
        self.apply_lasso_button.setToolTip("מחק את האזור המסומן ומלא את הפתח שנוצר")
        self.apply_lasso_button.clicked.connect(self._delete_marked_faces)
        self.delete_only_button = mesh_tool_button("Delete only", "cut")
        self.delete_only_button.setToolTip("מוחק רק את המשולשים שסומנו, בלי למלא את הפתח.")
        self.delete_only_button.clicked.connect(lambda: self._delete_marked_faces(delete_only=True))
        self.fill_hole_button = mesh_tool_button("Find & fill hole", "hole")
        self.fill_hole_button.setToolTip("מאתר פתחים ברשת ומדגיש את הפתח שתבחר לסגור.")
        self.fill_hole_button.clicked.connect(self._find_and_fill_hole)
        self.retainer_spacer_button = mesh_tool_button("Retainer spacer", "spacer")
        self.retainer_spacer_button.clicked.connect(self._add_retainer_spacer)
        self.remove_islands_button = mesh_tool_button("Remove islands", "islands")
        self.remove_islands_button.setToolTip("הסר חלקים מנותקים ושמור את הרשת הראשית")
        self.remove_islands_button.clicked.connect(self._remove_printable_islands)
        self.find_brackets_button = mesh_tool_button("Find similar brackets", "bracket")
        self.find_brackets_button.setToolTip("סמן ברקט אחד עם Brush או Lasso ואז חפש ברקטים דומים.")
        self.find_brackets_button.clicked.connect(self._find_similar_brackets)
        self.smooth_selection_button = mesh_tool_button("Smooth brush", "smooth")
        self.smooth_selection_button.setToolTip(self._t('Smooth the brushed surface.'))
        self.smooth_selection_button.setCheckable(True)
        self.smooth_selection_button.clicked.connect(self._start_smooth_tool)
        self.smooth_selection_button.setEnabled(False)
        self.smooth_strength = SliderSpinBox()
        self.smooth_strength.setRange(10, 100)
        self.smooth_strength.setSingleStep(10)
        self.smooth_strength.setValue(70)
        self.smooth_strength.setPrefix("Strength ")
        self.smooth_strength.setSuffix(" %")
        self.smooth_strength.setToolTip("עוצמת ההחלקה בכל לחיצה או גרירה.")
        self.smooth_strength.hide()
        self.smooth_mode = QComboBox()
        for label, key, help_text in (
            ("Smooth · החלקה", "smooth",
             "Smooth: softens bumps, pins and rough spots and keeps the overall shape. Raise Shrink to also pull a bump inward. / "
             "החלקה: מרככת בליטות, סיכות וגבשושיות ושומרת על הצורה. הגדלת Shrink מושכת גם את הבליטה פנימה."),
            ("Flatten · השטחה", "flatten",
             "Flatten: levels the area toward one plane taken from its surroundings, for walls and bases. / "
             "השטחה: מיישרת את האזור למישור אחד לפי הסביבה, לדפנות ולבסיס."),
            ("Draw / Add · הוספת נפח", "add",
             "Add: builds up material along the average surface direction. Ctrl removes material. / "
             "הוספת נפח: מוסיפה חומר בכיוון המשטח. עם Ctrl מסירה חומר."),
        ):
            self.smooth_mode.addItem(label, key)
            self.smooth_mode.setItemData(self.smooth_mode.count() - 1, help_text, Qt.ItemDataRole.ToolTipRole)
        self.shrink_amount = SliderSpinBox()
        self.shrink_amount.setRange(0, 100)
        self.shrink_amount.setSingleStep(10)
        self.shrink_amount.setValue(0)
        self.shrink_amount.setPrefix("Shrink ")
        self.shrink_amount.setSuffix(" %")
        self.shrink_amount.setToolTip(
            "Shrink: besides smoothing, pull the bump inward so the volume gets smaller. 0 = smoothing only. / "
            "כיווץ: מעבר להחלקה, מושך את הבליטה פנימה כך שהנפח קטן. 0 = החלקה בלבד.")
        self.shrink_amount.hide()
        self.simplify_mesh = QCheckBox("Simplify")
        self.simplify_mesh.setToolTip(
            "Simplify: reduces the number of triangles under the brush without changing the shape. Works with Dyntopo. / "
            "פישוט: מצמצם את מספר המשולשים מתחת למברשת בלי לשנות צורה. פועל עם Dyntopo.")
        self.simplify_mesh.toggled.connect(self._sculpt_mode_changed)
        self.dyntopo = QCheckBox("Dyntopo")
        self.dynamic_detail = ScrollSafeDoubleSpinBox()
        self.dynamic_detail.setRange(0.10, 2.0)
        self.dynamic_detail.setSingleStep(0.05)
        self.dynamic_detail.setValue(0.30)
        self.dynamic_detail.setSuffix(" mm")
        self.dynamic_detail.setToolTip(self._t('Dyntopo target edge length'))
        self.dyntopo.toggled.connect(self._update_sculpt_buttons)
        self.dyntopo.toggled.connect(lambda on: None if on else self.simplify_mesh.setChecked(False))
        self.dyntopo.setToolTip("Shift + drag to sculpt with local topology changes")
        self.add_volume_button = mesh_tool_button("Add", "add")
        self.add_volume_button.setToolTip("הוסף נפח בכיוון המשטח הממוצע. החזק Shift ולחץ או גרור.")
        self.add_volume_button.setCheckable(True)
        self.add_volume_button.clicked.connect(self._enable_volume_brush)
        self.smooth_mode.currentIndexChanged.connect(self._sculpt_mode_changed)
        self.shift_hint_sculpt = "Shift + drag: sculpt   ·   Alt: smooth   ·   Ctrl: subtract   ·   Shift + wheel: radius"
        self.smooth_mode.setToolTip("במצב השטחה החזק Shift ולחיצה שמאלית או גרור כדי ליישר את האזור לפי הדופן סביבו.")
        self.smooth_mode.hide()
        self.cancel_selection_button = mesh_tool_button("Clear selection", "clear")
        self.cancel_selection_button.clicked.connect(self._cancel_manual_selection)
        self.undo_edit_button = mesh_tool_button("Undo", "undo")
        self.undo_edit_button.clicked.connect(self._undo_manual_edit)
        self.redo_edit_button = mesh_tool_button("Redo", "redo")
        self.redo_edit_button.clicked.connect(self._redo_manual_edit)
        for label, key, handler in (
            ("Undo mesh edit", "Ctrl+Z", self._undo_manual_edit),
            ("Redo mesh edit", "Ctrl+Y", self._redo_manual_edit),
        ):
            action = QAction(label, self)
            action.setShortcut(key)
            action.triggered.connect(handler)
            self.addAction(action)
        self.reset_edit_button = mesh_tool_button("Reset", "reset")
        self.reset_edit_button.clicked.connect(self._reset_manual_edit)
        self.cleanup_status = QLabel("")
        self.cleanup_status.setWordWrap(True)
        self.cleanup_status.setContentsMargins(12, 3, 12, 3)
        self.shift_hint = QLabel("יש להחזיק SHIFT בזמן הסימון")
        self.shift_hint.setObjectName("section")
        self.shift_hint.hide()
        self.create_button = QPushButton("Create printable model")
        self.create_button.setObjectName("primary")
        self.create_button.setEnabled(False)
        self.create_button.clicked.connect(self.create_model)
        self.export_button = QPushButton("Export")
        self.export_button.setToolTip("Export printable model (Ctrl+E) / ייצוא מודל מוכן להדפסה")
        self.export_button.setObjectName("secondary")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export_stl)
        layout.addWidget(self.create_button)
        export_row = QHBoxLayout()
        export_row.setSpacing(6)
        export_row.addWidget(self.export_button, 1)
        self.export_ready_button = QPushButton("All ready")
        self.export_ready_button.setObjectName("secondary")
        self.export_ready_button.setToolTip(
            "Export every model of the open Batch that is ready (not flagged, no error), using the export naming template. / "
            "מייצא את כל המודלים המוכנים ב־Batch הפתוח, לפי תבנית השם.")
        self.export_ready_button.clicked.connect(self._export_ready_models)
        self.export_ready_button.hide()
        export_row.addWidget(self.export_ready_button, 1)
        self.open_slicer = QCheckBox(self._t("Slicer"))
        self.open_slicer.setToolTip(self._t(
            "After exporting all ready models, open them in your slicer (chosen in Export settings). "
            "Printing is never started automatically."))
        self.open_slicer.setChecked(self.settings_store.value("open_in_slicer", False, type=bool))
        self.open_slicer.toggled.connect(lambda on: self.settings_store.setValue("open_in_slicer", on))
        export_row.addWidget(self.open_slicer)
        layout.addLayout(export_row)
        self.approve_cut_button = QPushButton("Approve automatic cut / אשר חיתוך אוטומטי")
        self.approve_cut_button.clicked.connect(self._approve_automatic_cut)
        self.approve_cut_button.hide()
        layout.addWidget(self.approve_cut_button)
        self.save_batch_edits = QPushButton("Save Batch draft / שמור עריכות")
        self.save_batch_edits.clicked.connect(self._save_active_batch_edit)
        self.save_batch_edits.hide()
        layout.addWidget(self.save_batch_edits)

        section = QLabel("PROCESSING STAGE")
        section.setObjectName("section")
        layout.addWidget(section)
        self.show_process_preview = QCheckBox("Show processing previews / הצג שלבי עיבוד")
        self.show_process_preview.setChecked(True)
        self.show_process_preview.setToolTip("מציג את זיהוי השיניים ואת קו החיתוך בזמן העיבוד.")
        layout.addWidget(self.show_process_preview)
        self.stage_combo = QComboBox()
        self.stage_combo.setEnabled(False)
        self.stage_combo.currentIndexChanged.connect(self._on_stage_index_changed)
        layout.addWidget(self.stage_combo)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)
        self.progress.hide()
        self.progress_text = QLabel("")
        self.progress_text.setObjectName("subtitle")
        layout.addWidget(self.progress)
        layout.addWidget(self.progress_text)
        self.failure_reason_button = QPushButton("Why did the build fail?")
        self.failure_reason_button.setObjectName("failure_reason")
        self.failure_reason_button.clicked.connect(self._show_model_failure)
        self.failure_reason_button.hide()
        layout.addWidget(self.failure_reason_button)

        self.report_label = QLabel("Create a model to run printability checks.")
        self.report_label.setWordWrap(True)
        self.report_label.setObjectName("subtitle")
        self.report_label.setTextFormat(Qt.TextFormat.PlainText)
        self.report_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        check_form.addRow(self.report_label)
        self.inspect_open_edges = QPushButton("הצג פתחים במודל")
        self.inspect_open_edges.clicked.connect(self._find_and_fill_hole)
        self.inspect_open_edges.hide()
        check_form.addRow(self.inspect_open_edges)

        preview = QWidget()
        preview_layout = QVBoxLayout(preview)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        workspace_header = QFrame()
        workspace_header.setObjectName("workspace_header")
        workspace_header.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        header_row = QHBoxLayout(workspace_header)
        header_row.setContentsMargins(8, 0, 0, 0)
        self.color_model = mesh_tool_button("Color Model", "color")
        self.color_model.setCheckable(True)
        self.color_model.setEnabled(False)
        self.color_model.setToolTip("הדמיית חניכיים ושיניים בגוון A2 לפי זיהוי השיניים")
        self.color_model.toggled.connect(self._toggle_model_color)
        self._color_job = None
        self._color_timer = QTimer(self)
        self._color_timer.setInterval(150)
        self._color_timer.timeout.connect(self._finish_model_color)
        workspace_info = QVBoxLayout()
        header_row.addLayout(workspace_info, 1)
        workspace_info.setContentsMargins(12, 6, 16, 6)
        workspace_info.setSpacing(2)
        self.patient_label = QLabel()
        self.patient_label.setObjectName("workspace_patient")
        self.patient_label.setTextFormat(Qt.TextFormat.PlainText)
        self.patient_label.setWordWrap(True)
        self.unsaved_label = QLabel("UNSAVED")
        self.unsaved_label.setStyleSheet("color: #ff696e; font-weight: 700;")
        self.unsaved_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.unsaved_label.ensurePolished()
        width = max(self.unsaved_label.fontMetrics().horizontalAdvance(localized_label("UNSAVED", language))
                    for language in ("en", "he"))
        self.unsaved_label.setFixedWidth(width + 12)
        badge_policy = QSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        badge_policy.setRetainSizeWhenHidden(True)
        self.unsaved_label.setSizePolicy(badge_policy)
        self.unsaved_label.hide()
        for label in (self.patient_label, self.file_label):
            label.setAlignment(Qt.AlignmentFlag.AlignRight)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        workspace_info.addWidget(self.patient_label)
        file_row = QHBoxLayout()
        file_row.addWidget(self.file_label, 1)
        file_row.addWidget(self.unsaved_label)
        workspace_info.addLayout(file_row)
        self.patient_label.hide()
        workspace_header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._document_info_holder = QWidget(self)  # never shown: the labels only hold the text for the overlay
        self._document_info_holder.hide()
        for widget in (self.patient_label, self.file_label, self.unsaved_label):
            widget.setParent(self._document_info_holder)
        workspace_header.setFixedHeight(6)
        self._header_bar = QToolBar("header", self)
        self._header_bar.setObjectName("workspace_header_bar")
        self._header_bar.setMovable(False)
        self._header_bar.setFloatable(False)
        self._header_bar.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        self._header_bar.setStyleSheet("QToolBar { border: 0; padding: 0; margin: 0; spacing: 0; }")
        self._header_bar.addWidget(workspace_header)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self._header_bar)
        edit_toolbar = QFrame()
        edit_toolbar.setObjectName("mesh_tool_strip")
        tools_layout = QVBoxLayout(edit_toolbar)
        tools_layout.setContentsMargins(2, 5, 2, 4)
        tools_layout.setSpacing(2)
        tools_scroll = QScrollArea()
        tools_scroll.setObjectName("edit_tools_scroll")
        tools_scroll.setWidgetResizable(True)
        tools_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        tools_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        tools_scroll.setFixedWidth(42)
        tools_scroll.setWidget(edit_toolbar)

        def tools(*widgets):
            for widget in widgets:
                tools_layout.addWidget(widget, 0, Qt.AlignmentFlag.AlignHCenter)

        self.tool_options = QFrame()
        self.tool_options.setObjectName("edit_toolbar")
        option_row = QHBoxLayout()
        option_layout = QVBoxLayout(self.tool_options)
        option_layout.setContentsMargins(0, 0, 0, 0)
        option_layout.addLayout(option_row)
        option_row.setContentsMargins(9, 3, 9, 3)
        self.radius_label = QLabel("Radius / רדיוס")
        option_row.addWidget(self.radius_label)
        option_row.addWidget(self.brush_radius)
        self.tool_options.hide()
        preview_layout.addWidget(self.tool_options)
        self.tooth_placement_strip = QFrame()
        self.tooth_placement_strip.setObjectName("controlCard")
        placement_layout = QHBoxLayout(self.tooth_placement_strip)
        self.tooth_placement_hint = QLabel()
        self.tooth_placement_hint.setWordWrap(True)
        placement_layout.addWidget(self.tooth_placement_hint, 1)
        self.tooth_placement_back = QPushButton("Back / חזרה")
        self.tooth_placement_back.clicked.connect(self._back_tooth_anchor)
        placement_layout.addWidget(self.tooth_placement_back)
        self.tooth_placement_cancel = QPushButton("Cancel / ביטול")
        self.tooth_placement_cancel.clicked.connect(self._cancel_tooth_placement)
        placement_layout.addWidget(self.tooth_placement_cancel)
        self.tooth_placement_strip.hide()
        preview_layout.addWidget(self.tooth_placement_strip)
        # Fill is always here and comes first, so a short window or a saved icon order cannot push it out of view.
        tools(self.fill_hole_button, self.brush_button, self.lasso_button, self.trace_button, self.cancel_selection_button)
        self.lasso_depth_mode = QComboBox()
        self.lasso_depth_mode.addItem("Local depth", "local")
        self.lasso_depth_mode.addItem("Visible only", "visible")
        self.lasso_depth_mode.addItem("Through model", "through")
        self.lasso_depth_mode.setToolTip("Local depth includes connected sides of the selected surface.")
        self.lasso_depth_mode.hide()
        option_row.addWidget(self.lasso_depth_mode)
        self.lasso_depth = QDoubleSpinBox()
        self.lasso_depth.setRange(0.25, 6)
        self.lasso_depth.setSingleStep(0.25)
        self.lasso_depth.setValue(2)
        self.lasso_depth.setSuffix(" mm")
        self.lasso_depth.setToolTip("Maximum distance behind the first visible surface.")
        self.lasso_depth.hide()
        option_row.addWidget(self.lasso_depth)
        self.lasso_depth_mode.currentIndexChanged.connect(self._update_lasso_depth_controls)
        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        tools_layout.addWidget(divider)
        tools(self.smooth_selection_button, self.add_volume_button)
        option_row.addWidget(self.smooth_mode)
        self.sculpt_settings = QWidget()
        sculpt_row = QHBoxLayout(self.sculpt_settings)
        option_layout.addWidget(self.sculpt_settings)
        self.sculpt_settings.hide()
        self.draw_direction = QComboBox()
        self.draw_direction.addItems(["Add", "Subtract"])
        sculpt_row.addWidget(self.draw_direction)
        self.auto_smooth = SliderSpinBox()
        self.hardness = SliderSpinBox()
        self.ignore_smooth_crossings = QCheckBox(self._t("Keep Smooth despite crossings / שמור החלקה גם בהצטלבות"))
        self.ignore_smooth_crossings.setToolTip(self._t(
            "Keep temporary Smooth strokes without the final crossing check. / שמירת החלקה זמנית ללא בדיקת הצטלבויות בסיום."
        ))
        for control, label in ((self.auto_smooth, "Auto Smooth"), (self.hardness, "Hardness")):
            control.setRange(0, 100)
            control.setPrefix(label + " ")
            control.setSuffix("%")
            sculpt_row.addWidget(control)
        self.auto_smooth.setValue(25)
        sculpt_row.addWidget(self.ignore_smooth_crossings)
        sculpt_row.addWidget(self.dyntopo)
        sculpt_row.addWidget(self.simplify_mesh)
        self.refine_method = QComboBox()
        for name, value in (("Subdivide Collapse", "both"), ("Subdivide Edges", "subdivide"), ("Collapse Edges", "collapse")):
            self.refine_method.addItem(name, value)
        self.refine_method.setToolTip(self._t('Refine Method'))
        sculpt_row.addWidget(self.refine_method)
        self.detailing = QComboBox()
        for name in ("Constant", "Relative", "Brush", "Manual"):
            self.detailing.addItem(name + " Detail", name.lower())
        sculpt_row.addWidget(self.detailing)
        self.detailing.currentIndexChanged.connect(self._detail_mode_changed)
        self.flood_detail = QPushButton("Detail Flood Fill")
        self.flood_detail.clicked.connect(self._apply_detail_flood)
        sculpt_row.addWidget(self.flood_detail)
        sculpt_row.addStretch()
        sculpt_row.insertWidget(sculpt_row.count()-2, self.dynamic_detail)
        self.dyntopo.hide()
        self.dynamic_detail.hide()
        option_row.addWidget(self.smooth_strength)
        option_row.addWidget(self.shrink_amount)
        self.shift_hint.setWordWrap(True)
        option_row.addWidget(self.shift_hint, 1)
        self.trace_done_button = QPushButton("סיום וצעד הבא: Retainer spacer")
        self.trace_done_button.setToolTip("מסיים את סימון החוט וממשיך להוספת הנפח. אפשר גם ללחוץ Enter או קליק ימני.")
        self.trace_done_button.clicked.connect(self._finish_trace)
        self.trace_done_button.hide()
        option_row.addWidget(self.trace_done_button)
        option_row.addStretch()
        # Delete, Delete & fill and Fill have their own panel while an area is marked.
        tools(self.remove_islands_button)
        self.add_tooth_button = mesh_tool_button("Add tooth", "tooth_add")
        self.add_tooth_button.clicked.connect(self._start_tooth_insert)
        self.remove_tooth_button = mesh_tool_button("Remove added tooth", "tooth_remove")
        self.remove_tooth_button.clicked.connect(self._remove_added_tooth)
        tools(self.find_brackets_button, self.add_tooth_button, self.remove_tooth_button)
        self.print_support_button = mesh_tool_button("Print supports…", "support")
        self.print_support_button.clicked.connect(self._open_print_support)
        self.export_settings_button = mesh_tool_button("Export settings", "settings")
        self.export_settings_button.setToolTip(self._t("Export settings: file naming / הגדרות ייצוא: שם קובץ"))
        self.export_settings_button.clicked.connect(self._show_export_settings)
        tools(self.print_support_button, self.color_model, self.export_settings_button)
        self.reference_models = {}
        self._model_layer_ranks = {None: 0}
        self.reference_export_meshes = {}
        self._jaw_edit_states = {}
        self._hidden_crown_previews = {}
        self.articulator_key = None
        self.jaw_opacity = {None: 1.}
        self.hidden_jaws = set()
        self.active_reference = None
        self._model_position_key = None
        self.reference_serial = 0
        reference_add = mesh_tool_button("הוסף מודל נוסף", "arch_add")
        reference_add.clicked.connect(self._add_reference_stl)
        self.reference_rotate = mesh_tool_button("מקם מודל", "model_move")
        self.reference_rotate.clicked.connect(self._rotate_reference_stl)
        self.reference_rotate.setEnabled(False)
        tools(reference_add)
        self.reference_panel = QWidget()
        self.reference_panel_layout = QVBoxLayout(self.reference_panel)
        reference_tools = QHBoxLayout()
        reference_tools.setSpacing(5)
        reference_tools.addWidget(self.reference_rotate)
        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.VLine)
        reference_tools.addWidget(divider)
        self.reference_panel_layout.addLayout(reference_tools)
        self.reference_reopen = mesh_tool_button("מודלים נוספים", "layers")
        self.reference_reopen.clicked.connect(self._show_models_panel)
        self.reference_reopen.setCheckable(True)
        self.tooth_reopen = mesh_tool_button("מיקום שן", "tooth_rotate")
        self.tooth_reopen.clicked.connect(self._show_tooth_panel)
        self.tooth_reopen.hide()
        tools(self.reference_reopen, self.tooth_reopen)
        self.reference_opacity_rows = QWidget()
        self.reference_layer_scroll = QScrollArea(self.reference_panel)
        self.reference_layer_scroll.setWidgetResizable(True)
        self.reference_layer_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.reference_layer_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.reference_layer_scroll.setWidget(self.reference_opacity_rows)
        self.reference_layer_scroll.setMinimumHeight(140)
        self.reference_layer_scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.reference_panel_layout.addWidget(self.reference_layer_scroll)
        contacts = mesh_tool_button("מפת מגעים", "arch_contacts")
        contacts.clicked.connect(self._show_reference_contacts)
        opening = mesh_tool_button("הדמיית פתיחת לסת", "arch_open")
        opening.clicked.connect(self._open_reference_jaw)
        reference_tools.addWidget(contacts)
        reference_tools.addWidget(opening)
        connector = mesh_tool_button("הוסף Articulator", "arch_pair")
        connector.clicked.connect(self._add_articulator)
        reference_tools.addWidget(connector)
        engrave_connector_button = mesh_tool_button("חרוט על הארטיקולטור", "text")
        engrave_connector_button.clicked.connect(self._engrave_reference_connector)
        reference_tools.addWidget(engrave_connector_button)
        reference_tools.addStretch(1)
        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setFixedWidth(30)
        tools(divider, self.undo_edit_button, self.redo_edit_button, self.reset_edit_button)
        tools_layout.addStretch(1)
        self.plotter = QtInteractor(preview)
        self.plotter.interactor.setMouseTracking(True)
        self.plotter.interactor.installEventFilter(self)
        self.plotter.set_background("#cbd5dc", top="#f7f9fa")
        self.plotter.renderer.SetTwoSidedLighting(True)
        self._set_preview_lights()
        self.plotter.add_axes(line_width=2, color="#314b5c")
        self.plotter.enable_anti_aliasing("fxaa")
        self.articulator_hint = QLabel()
        self.articulator_hint.setWordWrap(True)
        self.articulator_hint.setStyleSheet("background: #354b57; color: white; padding: 8px; font-weight: 600;")
        self.articulator_hint.hide()
        preview_layout.addWidget(self.articulator_hint)
        viewport_row = QHBoxLayout()
        viewport_row.setContentsMargins(0, 0, 0, 0)
        viewport_row.setSpacing(0)
        viewport_row.addWidget(self.plotter.interactor, 1)
        self._tools_scroll = tools_scroll
        self._tools_layout = tools_layout
        self.mesh_tools_strip = QDockWidget("⠿", self)
        self.mesh_tools_strip.setObjectName("mesh_tools_dock")
        self.mesh_tools_strip.setWidget(tools_scroll)
        self.mesh_tools_strip.setToolTip(self._t("Mesh tools / כלי עריכה"))
        preview_layout.addLayout(viewport_row, 1)
        self.view_cube = ViewCube(self.plotter, self._home_camera)
        # Patient and file name sit inside the work window, top left, like the camera controls.
        self.document_overlay = DocumentOverlay(self.plotter)
        self._document_overlay_text = None
        self._document_overlay_timer = QTimer(self)
        self._document_overlay_timer.setInterval(300)
        self._document_overlay_timer.timeout.connect(self._refresh_document_overlay)
        self._document_overlay_timer.start()
        self.cleanup_status.setWordWrap(True)
        self.cleanup_status.setContentsMargins(10, 4, 10, 4)
        preview_layout.addWidget(self.cleanup_status)
        self.engraving_preview_timer = QTimer(self)
        self.engraving_preview_timer.setSingleShot(True)
        self.engraving_preview_timer.setInterval(25)
        self._engraving_plan_cache = None
        self._engraving_preview_work = None
        self._engraving_preview_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="engraving-preview")
        self._bracket_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bracket-preview")
        self._bracket_job = None
        self._bracket_dialog = None
        self._engraving_locator_cache = None
        self.engraving_preview_timer.timeout.connect(self._refresh_engraving_preview)
        self.live_engraving.toggled.connect(self._schedule_engraving_preview)
        self.engraving_height.valueChanged.connect(self._engraving_height_changed)
        self.engraving_font.currentFontChanged.connect(self._schedule_engraving_preview)
        self.engraving_name.textChanged.connect(self._schedule_engraving_preview)
        self.engraving_forward.valueChanged.connect(self._schedule_engraving_preview)
        self.engraving_gap.valueChanged.connect(self._schedule_engraving_preview)
        self.engraving_depth.valueChanged.connect(self._schedule_engraving_preview)
        self.engraving_side.currentIndexChanged.connect(self._schedule_engraving_preview)
        self.engraving_autofit.toggled.connect(self._schedule_engraving_preview)

        self.setCentralWidget(preview)
        self._settings_dock = QDockWidget(self._t("Settings / הגדרות"), self)
        self._settings_dock.setObjectName("settings_dock")
        self._settings_dock.setWidget(panel)
        self._settings_dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)
        self._register_dock(self._settings_dock, Qt.DockWidgetArea.LeftDockWidgetArea)
        self.resizeDocks([self._settings_dock], [330], Qt.Orientation.Horizontal)
        self._register_dock(self.mesh_tools_strip, Qt.DockWidgetArea.RightDockWidgetArea, on_area=self._tools_dock_area_changed)
        view_menu.addAction(self._settings_dock.toggleViewAction())
        view_menu.addAction("Reset panel layout / איפוס מיקום החלוניות", self._reset_panel_layout)
        tools_action = view_menu.addAction("Mesh tools / כלי עריכה")
        tools_action.setCheckable(True)
        tools_action.setChecked(self.settings_store.value("mesh_tools_visible", True, type=bool))
        self.mesh_tools_strip.setVisible(tools_action.isChecked())
        tools_action.toggled.connect(self.mesh_tools_strip.setVisible)
        tools_action.toggled.connect(self._schedule_side_panels)
        self.reference_dock = QDockWidget(self._t('Model Browser'), self)
        self.reference_dock.setObjectName("reference_models_dock")
        self.reference_dock.setWidget(self.reference_panel)
        self._models_panel_collapsed = False
        self.reference_dock.setMinimumWidth(300)
        self.reference_dock.setMaximumWidth(460)
        grip = QLabel("⋯", self.reference_dock)  # a slim drag handle instead of a title bar
        grip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        grip.setFixedHeight(10)
        grip.setCursor(Qt.CursorShape.SizeAllCursor)
        grip.setToolTip(self._t("Model Browser"))
        self.reference_dock.setTitleBarWidget(grip)
        self.reference_dock.setProperty("side_attached", False)
        self.reference_dock.installEventFilter(self)
        self.reference_dock.topLevelChanged.connect(lambda floating: self._fit_floating_dock(self.reference_dock, floating))
        self.reference_dock.visibilityChanged.connect(
            lambda visible: self.reference_reopen.setChecked(self.reference_dock.isVisible()))
        fresh = not self.settings_store.contains("docks/reference_models_dock/area")
        self._register_dock(self.reference_dock, Qt.DockWidgetArea.RightDockWidgetArea)
        if fresh and self.dockWidgetArea(self.mesh_tools_strip) == Qt.DockWidgetArea.RightDockWidgetArea:
            # Tools stay in their own narrow column at the far right, with the Model Browser beside them.
            self.splitDockWidget(self.reference_dock, self.mesh_tools_strip, Qt.Orientation.Horizontal)
            self.resizeDocks([self.mesh_tools_strip], [46], Qt.Orientation.Horizontal)
        self.reference_panel.setStyleSheet("""
            QWidget#referenceRows { background-color: #272b30; }
            QFrame#modelLayer { background-color: #30353b; border-radius: 5px; }
            QFrame#modelLayer[selected="true"] { background-color: #3a4651; }
            QLabel#layerBadge { background-color: #22272c; border-radius: 4px; font-weight: 600; color: #ecf2f7; }
            QLabel#layerName { color: #edf1f5; }
            QLabel#layerOpacity { color: #d6dce1; }
            QFrame#modelLayer QToolButton#mesh_tool {
                min-width: 24px; min-height: 24px; max-width: 24px; max-height: 24px;
            }
        """)
        self.reference_dock.hide()
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Open an STL scan to begin")
        self._collect_language_labels(panel)

    def _t(self, text):
        return localized_label(text, self.ui_language)

    def _show_help(self):
        dialog = QDialog(self)
        dialog.setWindowTitle(self._t("Help"))
        dialog.resize(640, 640)
        layout = QVBoxLayout(dialog)
        view = QTextBrowser()
        view.setOpenExternalLinks(False)
        view.setHtml(help_texts.HELP[self.ui_language if self.ui_language in help_texts.HELP else "en"])
        layout.addWidget(view)
        close = QPushButton(self._t("Close"))
        close.clicked.connect(dialog.accept)
        layout.addWidget(close, 0, Qt.AlignmentFlag.AlignRight)
        dialog.exec()

    def _show_about(self):
        from . import __version__
        from .splash import StartupSplash

        dialog = QDialog(self)
        dialog.setWindowTitle(self._t("About Dental Model Builder"))
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(0, 0, 0, 12)
        splash = StartupSplash(__version__)
        art = QLabel()
        art.setPixmap(splash.art_pixmap(width=720))
        layout.addWidget(art)
        text = QLabel(help_texts.ABOUT["he" if self.ui_language == "he" else "en"] + self._t(f"\n\nVersion {__version__}  ·  Created by Rubinov Lior"))
        if self.ui_language == "he":
            text.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        text.setWordWrap(True)
        text.setContentsMargins(24, 8, 24, 0)
        layout.addWidget(text)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        splash.deleteLater()
        dialog.exec()

    TOOL_HELP = {
        "Brush": "Brush: paint to select an area (hold Shift). Edit tools then act on the selection. / מברשת: צביעת אזור לבחירה (עם Shift). הכלים פועלים על הבחירה.",
        "Lasso": "Lasso: draw an outline to select an area (hold Shift). / לאסו: ציור קו סביב אזור לבחירה (עם Shift).",
        "Clear selection": "Clear selection: removes the current selection without changing the model. / ניקוי בחירה: מבטל את הסימון בלי לשנות את המודל.",
        "Undo": "Undo: cancels the last edit (Ctrl+Z). / ביטול הפעולה האחרונה (Ctrl+Z).",
        "Redo": "Redo: restores the edit you just undid (Ctrl+Y). / שחזור הפעולה שבוטלה (Ctrl+Y).",
        "Reset": "Reset: returns the model to the state before your manual edits. / איפוס: מחזיר את המודל למצב שלפני העריכות הידניות.",
        "Smooth brush": "Smooth: shrink or soften bumps under the brush (hold Shift and drag). Mode, Strength and Shrink are in the bar above. / החלקה: ריכוך בליטות מתחת למברשת (Shift וגרירה).",
        "Add": "Add: build up material under the brush (hold Shift and drag, Ctrl removes). / הוספת נפח: בונה חומר מתחת למברשת (Shift וגרירה, Ctrl מסיר).",
        "Add tooth": "Add tooth: choose a library tooth, mark its place on the model and attach it. / הוספת שן: בחירת שן מהספרייה, סימון מקום וחיבור למודל.",
        "Remove added tooth": "Remove added tooth: deletes a tooth you added and restores the surface under it. / הסרת שן שנוספה והחזרת המשטח שמתחתיה.",
        "Print supports…": "Print supports: adds a bar or foot so the model stands for printing. / תמיכות הדפסה: מוסיף בר או רגלית להדפסה במצב עומד.",
        "Color Model": "Color Model: previews gums and teeth in natural colors. Display only, it does not change the file. / צביעת מודל: תצוגה צבעונית של חניכיים ושיניים, בלי לשנות את הקובץ.",
        "Export settings": "Export settings: file naming template for exports. / הגדרות ייצוא: תבנית שם הקובץ.",
        "Delete & fill": "Delete & fill: removes the selected area and closes the opening. / מחיקה ומילוי: מסיר את האזור ומסגור את הפתח.",
        "Delete only": "Delete only: removes the selected triangles and leaves the opening. / מחיקה בלבד: מסיר את האזור ומשאיר פתח.",
        "Find & fill hole": "Find & fill hole: finds holes in the mesh and closes the one you choose. / איתור ומילוי חור.",
        "Remove islands": "Remove islands: deletes small disconnected pieces and keeps the main mesh. / הסרת איים: מוחק חלקים קטנים מנותקים.",
        "Find similar brackets": "Find similar brackets: mark one bracket, then find the others like it. / חיפוש ברקטים דומים לברקט שסומן.",
        "הוסף מודל נוסף": "Add another model (for example the opposite jaw) as a layer. / הוספת מודל נוסף כשכבה, למשל הלסת הנגדית.",
        "מקם מודל": "Move and rotate the active model layer. / הזזה וסיבוב של שכבת המודל הפעילה.",
        "מודלים נוספים": "Show or hide the Model Browser panel. / הצגת או הסתרת חלון רשימת המודלים.",
        "מיקום שן": "Show the tooth placement panel. / הצגת חלונית מיקום השן.",
        "מפת מגעים": "Contact map: colors where the two jaws touch or are close. / מפת מגעים: צבע לפי קרבה בין שתי הלסתות.",
        "הדמיית פתיחת לסת": "Jaw opening: simulates opening the bite on the articulator. / פתיחת לסת: הדמיית פתיחת הסגר.",
        "הוסף Articulator": "Add an articulator connecting the two jaws. / חיבור הלסתות באמצעות ארטיקולטור.",
        "חרוט על הארטיקולטור": "Engrave text on the articulator connector. / חריטת טקסט על מחבר הארטיקולטור.",
    }

    def _apply_tool_tooltips(self):
        """Every icon button explains itself on hover. Existing longer tips are kept."""
        found = {id(b): b for b in self.findChildren(QToolButton)}
        found.update({id(v): v for v in vars(self).values() if isinstance(v, QToolButton)})
        for button in found.values():
            key = button.text()
            help_text = self.TOOL_HELP.get(key)
            if help_text and (not button.toolTip() or button.toolTip() == key or len(button.toolTip()) < 45):
                button.setToolTip(help_text)

    # --- reorderable tool icons -------------------------------------------------------------
    def _tool_buttons(self):
        layout = self._tools_layout
        return [(i, layout.itemAt(i).widget()) for i in range(layout.count())
                if isinstance(layout.itemAt(i).widget(), QToolButton)]

    TOOL_SHORTCUTS = {
        "brush_button": "B", "lasso_button": "L", "smooth_selection_button": "S", "add_volume_button": "A",
        "fill_hole_button": "F", "trace_button": "T", "delete_only_button": "Delete", "retainer_spacer_button": "R",
        "cancel_selection_button": "Escape",
    }

    def _init_tool_shortcuts(self):
        """One key per tool. Override a key by saving it under shortcuts/<button name> in the settings."""
        from PySide6.QtGui import QKeySequence, QShortcut

        self._tool_shortcuts = {}
        for name, default in self.TOOL_SHORTCUTS.items():
            button = getattr(self, name, None)
            key = str(self.settings_store.value(f"shortcuts/{name}", default) or "")
            if button is None or not key:
                continue
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(lambda b=button: b.isEnabled() and b.click())
            self._tool_shortcuts[name] = shortcut
            tip = button.toolTip() or button.text()
            button.setToolTip(f"{tip}  [{QKeySequence(key).toString()}]")
        for finish_key in ("Return", "Enter"):
            QShortcut(QKeySequence(finish_key), self, activated=self._finish_trace)

    def _tool_items(self):
        """Buttons and divider lines, in layout order, with their layout indexes."""
        layout = self._tools_layout
        return [(i, layout.itemAt(i).widget()) for i in range(layout.count())
                if isinstance(layout.itemAt(i).widget(), (QToolButton, QFrame))]

    def _init_tool_reorder(self):
        self._tool_drag = None
        for _, divider in self._tool_items():
            if isinstance(divider, QFrame):
                divider.setProperty("tool_key", "|")
        for _, button in self._tool_buttons():
            button.setProperty("tool_key", button.toolTip() or button.text())
            button.installEventFilter(self)
        self._default_tool_order = [b.property("tool_key") for _, b in self._tool_items()]
        saved = self.settings_store.value("tool_order")
        if isinstance(saved, str):
            saved = [saved]
        if saved:
            self._apply_tool_order(list(saved))

    def _apply_tool_order(self, keys):
        """Re-seat the tool buttons in the slots they already occupy; dividers and spacers stay put."""
        layout = self._tools_layout
        slots = self._tool_items()
        widgets = [w for _, w in slots]
        defaults = [w.property("tool_key") for w in widgets]
        saved = [k for k in keys if k in defaults or k == "|"]
        if "|" not in keys:  # an order saved before dividers were recorded: keep the dividers where they are
            buttons = [k for k in saved if k != "|"]
            buttons += [k for k in defaults if k != "|" and k not in buttons]
            saved = [k if k == "|" else buttons.pop(0) for k in defaults]
        order = []
        for key in saved:
            if key in order and key != "|":
                continue
            order.append(key)
        for n, key in enumerate(defaults):  # tools added after the order was saved keep their default neighbor
            if key != "|" and key not in order:
                before = next((k for k in reversed(defaults[:n]) if k in order and k != "|"), None)
                order.insert(order.index(before) + 1 if before else 0, key)
        dividers = [w for w in widgets if w.property("tool_key") == "|"]
        by_key = {w.property("tool_key"): w for w in widgets if w.property("tool_key") != "|"}
        sequence = []
        for key in order:
            widget = dividers.pop(0) if key == "|" and dividers else by_key.get(key)
            if widget is not None and widget not in sequence:
                sequence.append(widget)
        sequence += [w for w in widgets if w not in sequence]
        for widget in widgets:
            layout.removeWidget(widget)
        for (index, _), widget in zip(slots, sequence):
            layout.insertWidget(index, widget, 0, Qt.AlignmentFlag.AlignHCenter)

    def _save_tool_order(self):
        self.settings_store.setValue("tool_order", [b.property("tool_key") for _, b in self._tool_items()])

    def _tool_drag_event(self, button, event):
        kind = event.type()
        if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            self._tool_drag = [button, event.globalPosition().toPoint(), False]
        elif kind == QEvent.Type.MouseMove and self._tool_drag and self._tool_drag[0] is button:
            state = self._tool_drag
            here = event.globalPosition().toPoint()
            if not state[2] and (here - state[1]).manhattanLength() < 12:
                return False
            state[2] = True
            layout = self._tools_layout
            container = layout.parentWidget()
            local = container.mapFromGlobal(here)
            vertical = layout.direction() in (QBoxLayout.Direction.TopToBottom, QBoxLayout.Direction.BottomToTop)
            for index, other in self._tool_buttons():
                if other is button or not other.isVisible():
                    continue
                span = other.geometry()
                if (span.top() <= local.y() <= span.bottom()) if vertical else (span.left() <= local.x() <= span.right()):
                    current = layout.indexOf(button)
                    layout.removeWidget(button)
                    layout.insertWidget(index, button, 0, Qt.AlignmentFlag.AlignHCenter)
                    del current
                    break
            return True
        elif kind == QEvent.Type.MouseButtonRelease and self._tool_drag and self._tool_drag[0] is button:
            moved = self._tool_drag[2]
            self._tool_drag = None
            if moved:
                self._save_tool_order()
                return True  # a drag must not also click the tool
        return False

    def _refresh_document_overlay(self):
        show = self.settings_store.value("show_document_overlay", True, type=bool)
        patient = self.patient_label.text().strip() if not self.patient_label.isHidden() else ""
        name = self.file_label.text().split("\n")[0].strip()
        if name == self._t("No scan loaded"):
            name = ""
        unsaved = bool(name) and self._document_has_changes()
        if patient and patient.lower() in name.lower().replace("_", " "):
            patient = ""
        text = "\n".join(part for part in (patient, name, "UNSAVED" if unsaved else "") if part) if show else ""
        if text == self._document_overlay_text:
            return
        self._document_overlay_text = text
        self.document_overlay.setText(text)

    def _toggle_document_overlay(self, enabled):
        self.settings_store.setValue("show_document_overlay", bool(enabled))
        self._document_overlay_text = None
        self._refresh_document_overlay()

    def _fit_floating_dock(self, dock, floating):
        """A panel pulled out of its edge should keep a size that fits its content, not the full column."""
        if not floating:
            return

        def fit():
            hint = dock.sizeHint()
            dock.resize(min(max(hint.width(), 300), 460), min(max(hint.height(), 260), 520))

        QTimer.singleShot(0, dock, fit)

    def _set_save_failures(self, enabled):
        failure_cases.set_auto_save(enabled)
        self.settings_store.setValue("save_failure_cases", bool(enabled))

    def _keep_manual_failure(self, error, where):
        """Save a failure from a single manual build, load or edit to the failure-cases folder."""
        if self.batch_thread is not None or self.source_path is None:
            return
        folder = failure_cases.save_manual_failure(self.source_path, error, where=where)
        if folder is not None:
            self.statusBar().showMessage(self._t("The failure was saved for diagnosis.") + f" {folder.name}", 8000)

    def _model_failure(self):
        """The open failure of the model on screen as (run, item, report), or None."""
        if self.active_batch_review is not None:
            run, item = self.active_batch_review
            return (run, item, None) if item.error and not self._rebuilding_current() else None
        if self.last_build_failure is not None and not self.busy:
            source, report = self.last_build_failure
            if source == self.source_path:
                return None, None, report
        return None

    def _show_model_failure(self):
        failure = self._model_failure()
        if failure is not None:
            run, item, report = failure
            self._show_failure_report(run, only=item, report=report)

    def _show_failure_report(self, run=None, selected=None, *, only=None, report=None):
        """Explain the failures that are still open in the current Batch, or only the model on screen.

        Repaired models are not listed. A report is given for a single build outside Batch.
        """
        from . import failure_report

        if run is None:
            run = self.batch_result or (self.active_batch_review[0] if self.active_batch_review else None)
        rebuilding = self.retry_batch_entry[1] if self.retry_batch_entry is not None else None
        items = [only] if only is not None else failure_report.open_failures(run, rebuilding) if run is not None else []
        if report is None and not items and self.active_batch_review is None and self._model_failure() is not None:
            report = self._model_failure()[2]
        if report is not None:
            items = []
        elif not items:
            QMessageBox.information(self, self._t("Failure report"), self._t("There are no open failures in the current Batch."))
            return
        cases = [(failure_report.case_folder(run, item), failure_report.item_report(run, item)) for item in items] or [
            (failure_cases.failure_cases_folder(), report)]
        dialog = QDialog(self)
        dialog.setWindowTitle(self._t("Failure report"))
        dialog.resize(980, 760)
        if self.ui_language == "he":
            dialog.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        layout = QVBoxLayout(dialog)
        splitter = QSplitter()
        choices = QListWidget()
        for _, report in cases:
            choices.addItem(failure_report.case_title(report))
        view = QTextBrowser()
        view.setOpenLinks(False)
        splitter.addWidget(choices)
        splitter.addWidget(view)
        splitter.setSizes([300, 680])
        choices.setVisible(len(cases) > 1)
        layout.addWidget(splitter, 1)
        documents = {}

        def show(row):
            if row < 0:
                return
            if row not in documents:
                case = cases[row][1]
                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                try:
                    picture = failure_report.failure_picture(run.folder if run is not None else None, case)
                except Exception:  # the explanation is useful even when the saved mesh cannot be drawn
                    logging.getLogger(__name__).exception("Could not draw the failure location")
                    picture = None
                finally:
                    QApplication.restoreOverrideCursor()
                image = None if picture is None else failure_report.picture_to_image(picture)
                documents[row] = failure_report.report_document(case, self.ui_language, image)
            view.setDocument(documents[row])

        def save():
            row = choices.currentRow()
            if row not in documents:
                return
            name = f"{failure_report.case_title(cases[row][1])} - {self._t('Failure report')}.pdf"
            path, _ = QFileDialog.getSaveFileName(dialog, self._t("Save report as PDF"), str(Path.home() / "Documents" / name),
                                                  "PDF (*.pdf)")
            if not path:
                return
            try:
                saved = failure_report.save_report_pdf(documents[row], Path(path).with_suffix(".pdf"))
            except OSError as error:
                QMessageBox.warning(dialog, self._t("Failure report"), str(error))
                return
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(saved)))

        buttons = QHBoxLayout()
        save_button = QPushButton(self._t("Save report as PDF"))
        save_button.clicked.connect(save)
        folder_button = QPushButton(self._t("Open case folder"))
        folder_button.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(cases[max(choices.currentRow(), 0)][0]))))
        close = QPushButton(self._t("Close"))
        close.clicked.connect(dialog.accept)
        for button in (save_button, folder_button):
            buttons.addWidget(button)
        buttons.addStretch(1)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        choices.currentRowChanged.connect(show)
        choices.setCurrentRow(next((row for row, item in enumerate(items) if item is selected), 0))
        dialog.exec()

    @Slot()
    def _open_failure_cases_folder(self):
        from .failure_cases import failure_cases_folder

        QDesktopServices.openUrl(QUrl.fromLocalFile(str(failure_cases_folder())))

    @staticmethod
    def _source_text(widget):
        """The text a widget was given, before any translation."""
        return widget.property("_i18n_text") or widget.text()

    def _collect_language_labels(self, panel):
        dynamic = (self.batch_position, self.live_batch, self.progress_text, self.recognition_triangle_label,
                   self.engraving_preview_status, self.report_label, self.file_label)
        for widget_type in (QPushButton, QToolButton, QCheckBox, QLabel):
            for widget in panel.findChildren(widget_type):
                if widget not in dynamic and widget.text():
                    self._language_labels.append((widget, self._source_text(widget)))
        for action in self.menuBar().actions():
            self._language_labels.append((action, self._source_text(action)))
            if action.menu() is not None:
                self._language_labels.extend((child, self._source_text(child)) for child in action.menu().actions())
        self._language_labels.extend((widget, self._source_text(widget)) for widget in (
            self.color_model, self.shift_hint, self.tooth_placement_back, self.tooth_placement_cancel,
        ))
        for scope in (self.mesh_tools_strip, self.reference_panel):
            for button in scope.findChildren(QToolButton):
                if button.text() and button.objectName() == "mesh_tool":
                    self._language_labels.append((button, self._source_text(button)))
        self._engraving_side_names = [self.engraving_side.itemText(i) for i in range(self.engraving_side.count())]

    MODEL_TYPE_HELP = {
        "Full Base": "Full Base – a full, closed base with no cavity.",
        "Horseshoe": "Horseshoe – a horseshoe-shaped base that follows the dental arch with an open center. "
                     "It is cut with a planar cut.",
        "Hollow": "Hollow – a shell with a configurable wall thickness and an inner cavity open from below. "
                  "The wall thickness is set in the Wall thickness field.",
    }

    def _refresh_model_type_help(self):
        helps = {name: self._t(text) for name, text in self.MODEL_TYPE_HELP.items()}
        for position in range(self.model_type.count()):
            self.model_type.setItemData(position, helps[self.model_type.itemData(position)], Qt.ItemDataRole.ToolTipRole)
        self.model_type.setToolTip("\n".join(helps.values()))

    def _apply_ui_language(self):
        app = QApplication.instance()
        if previous := getattr(self, "_qt_language_translator", None):
            app.removeTranslator(previous)
            previous.deleteLater()
        self._qt_language_translator = translator = QTranslator(self)
        if self.ui_language == "he":
            folder = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
            if translator.load("qtbase_he", folder):
                app.installTranslator(translator)
        _set_interface_language(self.ui_language)
        self.setWindowTitle(self._t("Dental Model Builder"))
        ui_localize.retranslate(self)
        self._refresh_model_type_help()
        self._left_panel.setLayoutDirection(
            Qt.LayoutDirection.RightToLeft if self.ui_language == "he" else Qt.LayoutDirection.LeftToRight,
        )
        for widget, source in self._language_labels:
            widget.setText(self._t(source))
            if isinstance(widget, QToolButton) and widget.objectName() == "mesh_tool":
                widget.setToolTip(self.TOOL_HELP.get(source) or self._t(source))
                widget.setAccessibleName(self._t(source))
        for widget, sources in ((self.model_type, [self.model_type.itemData(i) for i in range(self.model_type.count())]),
                                (self.engraving_side, self._engraving_side_names),
                                (self.stage_combo, [self.stage_combo.itemData(i) for i in range(self.stage_combo.count())])):
            blocked = widget.blockSignals(True)
            for index, source in enumerate(sources):
                if source:
                    widget.setItemText(index, self._t(source))
            widget.blockSignals(blocked)
        self.model_height.setSpecialValueText(self._t("Auto"))
        for widget, source in ((self.report_label, "Create a model to run printability checks."),
                               (self.file_label, "No scan loaded")):
            if widget.text() in (source, localized_label(source, "he")):
                widget.setText(self._t(source))
        self.reference_dock.setWindowTitle(self._t("Model Browser"))
        self._set_busy(self.busy)
        self._refresh_tooth_placement_hint()
        self._refresh_reference_panel()
        self._schedule_side_panels()

    @Slot()
    def _choose_ui_language(self):
        choices = ("English", "עברית")
        choice, accepted = QInputDialog.getItem(self, self._t("Language…"), self._t('English'),
                                                choices, int(self.ui_language == "he"), False)
        if accepted:
            self.ui_language = "he" if choice == "עברית" else "en"
            self.settings_store.setValue("ui_language", self.ui_language)
            self._apply_ui_language()

    def _add_stage_item(self, name):
        self.stage_combo.addItem(self._t(name), name)

    def _choose_stage(self, name):
        index = self.stage_combo.findData(name)
        if index >= 0:
            self.stage_combo.setCurrentIndex(index)

    @Slot(int)
    def _on_stage_index_changed(self, _index):
        name = self.stage_combo.currentData()
        if name is not None:
            self.show_stage(name)

    @Slot()
    def _home_camera(self):
        if self.mesh_actor is not None:
            frame = self.view_cube.frame
            self.plotter.view_vector(frame @ (1., -1.4, 0.7), viewup=frame[:, 2], render=False)
            self.plotter.reset_camera()

    def _pair_view_bounds(self):
        mesh = self.current_preview_mesh
        if mesh is None or self.mesh_actor is None:
            return None
        main_jaw = self._export_jaw_name(mesh, self.source_path)
        catalog_pair = getattr(self, "_displayed_catalog_pair", None)
        if catalog_pair and mesh.metadata.get("catalog_model_id") == catalog_pair[0]:
            main_jaw = "upper" if catalog_pair[2] else "lower"
        opposite = {"upper": "lower", "lower": "upper"}.get(main_jaw)
        if opposite is None:
            return None
        actors = self.plotter.renderer.actors
        partners = [key for key, model in self.reference_export_meshes.items()
                    if key != self.articulator_key and key in actors
                    and model.metadata.get("catalog_jaw") == opposite]
        partner = catalog_pair[1] if catalog_pair and catalog_pair[1] in partners else None
        if partner is None and len(partners) == 1:
            partner = partners[0]
        if partner is None:
            return None
        other = actors[partner]
        upper, lower = (self.mesh_actor, other) if main_jaw == "upper" else (other, self.mesh_actor)
        lower_linear = np.asarray(lower.user_matrix[:3, :3], dtype=float)
        up = np.linalg.solve(lower_linear.T, (0., 0., 1.))
        up /= np.linalg.norm(up)
        if up @ (np.asarray(upper.GetCenter()) - np.asarray(lower.GetCenter())) < 0:
            up *= -1
        back = lower_linear[:, 1] - up * (up @ lower_linear[:, 1])
        back /= np.linalg.norm(back)
        frame = np.column_stack((np.cross(back, up), back, up))
        projected = []
        for actor in (upper, lower):
            matrix = actor.user_matrix
            bounds = np.asarray(actor.mapper.dataset.bounds).reshape(3, 2)
            corners = np.asarray(list(product(*bounds)))
            local = corners @ (matrix[:3, :3].T @ frame) + matrix[:3, 3] @ frame
            projected.append((local.min(axis=0), local.max(axis=0)))
        bounds = np.vstack((np.minimum(projected[0][0], projected[1][0]),
                            np.maximum(projected[0][1], projected[1][1])))
        bounds[0, 2] = projected[1][0][2]
        return frame, bounds

    def _refresh_pair_view(self, *, added=False):
        previous = self.view_cube.frame
        mesh = self.current_preview_mesh
        self._redraw_reference_grid(mesh.bounds if mesh is not None else None)
        if (added and self._pair_view_bounds() is not None) or not np.allclose(previous, self.view_cube.frame):
            self._home_camera()

    @Slot()
    def _open_occlusion_preview(self, pair=None):
        from .occlusion_view import OcclusionView

        if self._occlusion_view is not None:
            self._occlusion_view.raise_()
            self._occlusion_view.activateWindow()
            if pair:
                self._load_occlusion_pair(pair)
            return
        directory = str(self.source_path.parent) if self.source_path is not None else ""
        self._occlusion_view = OcclusionView(self, directory)
        self._occlusion_view.finished.connect(lambda _result: setattr(self, "_occlusion_view", None))
        self._occlusion_view.show()
        if pair:
            self._load_occlusion_pair(pair)

    def _load_occlusion_pair(self, pair):
        upper_id, lower_id = (pair[role].get("id") for role in ("upper", "lower"))
        pose = self.catalog.jaw_pair_pose(upper_id, lower_id) if upper_id and lower_id else None
        for role, model in pair.items():
            source = model["source"]
            if pose is None and source and Path(source).is_file():
                self._occlusion_view.load(role, source)
            else:
                self._occlusion_view.load(role, model["filename"],
                                          backup=lambda entry=model: self.catalog.read_stl(entry),
                                          matrix=pose if role == "lower" else None)

    def _open_batch_bite(self):
        run = self.active_batch_review[0] if self.active_batch_review else self.batch_result
        if run is None:
            self.statusBar().showMessage("אין Batch פתוח.", 5000)
            return
        pair = {}
        for jaw, title in (("upper", "לסת עליונה"), ("lower", "לסת תחתונה")):
            sources = list(dict.fromkeys(item.source for item in run.items
                                         if Path(item.source).is_file()
                                         and (scan_details(item.source)[2] == jaw
                                              or Path(item.source).stem.casefold().endswith(f"{jaw}jaw"))))
            if not sources:
                QMessageBox.information(self, "תצוגת סגר", f"סריקת המקור של {title} אינה זמינה ב־Batch.")
                return
            selected = sources[0]
            if len(sources) > 1:
                selected, accepted = QInputDialog.getItem(self, "תצוגת סגר", title, sources, editable=False)
                if not accepted:
                    return
            pair[jaw] = {"source": selected}
        self._show_source_pair([model["source"] for model in pair.values()])

    def _show_source_pair(self, sources):
        from .occlusion_view import load_scan_for_comparison

        try:
            surfaces = [(source, _model_preview(load_scan_for_comparison(source))) for source in sources]
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.warning(self, "תצוגת סגר", str(error))
            return
        transform_dialog = getattr(self, "_reference_transform_dialog", None)
        if transform_dialog is not None:
            transform_dialog.reject()
        for source, surface in surfaces:
            self._store_reference_surface(f"מקור · {Path(source).name}", surface, np.eye(4))
        self._set_jaw_visible(None, False)
        self._refresh_reference_panel()
        self.plotter.reset_camera()
        self.plotter.render()

    def _edit_reference_jaw(self, key):
        if self.busy or self.current_stage_name != "Printable model" or self.result is None:
            self.statusBar().showMessage("עבור למודל ההדפסה לפני החלפת הלסת הפעילה.", 6000)
            return
        if self.pending_margin_edits or self.pending_tooth_edits or self.pending_cut_strokes:
            self.statusBar().showMessage("החל את התיקונים המקומיים לפני החלפת הלסת הפעילה.", 6000)
            return
        partner = self.reference_export_meshes[key]
        main = self.result.final_mesh
        if partner.metadata.get("catalog_jaw") not in {"upper", "lower"} or not partner.is_volume:
            self.statusBar().showMessage("לעריכה נדרש מודל הדפסה סגור המזוהה כלסת עליונה או תחתונה.", 6000)
            return
        for name in ("_reference_opening_dialog", "_reference_transform_dialog"):
            if dialog := getattr(self, name, None):
                dialog.reject()
        if self._export_jaw_name(main, self.source_path) == partner.metadata.get("catalog_jaw"):
            self.statusBar().showMessage("בחר את הלסת הנגדית.", 5000)
            return
        main_role = self._export_jaw_name(main, self.source_path)
        if main_role in {"upper", "lower"}:
            main.metadata["catalog_jaw"] = main_role
        if self.source_path is not None:
            main.metadata["pair_source"] = str(self.source_path)
        states = self._jaw_edit_states
        states[id(main)] = (self.result, self.source_path, self.source_mesh, self.active_batch_review, self.staged_review_mesh,
                            self.printable_baseline, self._printable_reset_baseline,
                            self.printable_undo[:], self.printable_redo[:], self.engraving_sources.copy())
        state = states.pop(id(partner), None)
        self._displayed_catalog_pair = None
        title, _, pose = self.reference_models[key]
        inverse = np.linalg.inv(pose)
        camera = self.plotter.camera_position
        scale = self.plotter.camera.parallel_scale
        camera_position, camera_focus = trimesh.transform_points([camera[0], camera[1]], inverse)
        camera_up = inverse[:3, :3] @ camera[2]
        for reference, (label, surface, matrix) in tuple(self.reference_models.items()):
            self.reference_models[reference] = label, surface, inverse @ matrix
        name = main.metadata.get("catalog_filename") or (self.source_path.name if self.source_path else "STL")
        self.reference_models[key] = name, _model_preview(main), inverse
        self.reference_export_meshes[key] = main
        self._model_layer_ranks[None], self._model_layer_ranks[key] = (
            self._model_layer_ranks[key], self._model_layer_ranks[None]
        )
        self.jaw_opacity[None], self.jaw_opacity[key] = self.jaw_opacity.get(key, 1.), self.jaw_opacity.get(None, 1.)
        main_hidden = None in self.hidden_jaws
        partner_hidden = key in self.hidden_jaws
        if partner_hidden:
            self.hidden_jaws.add(None)
        else:
            self.hidden_jaws.discard(None)
        if main_hidden:
            self.hidden_jaws.add(key)
        else:
            self.hidden_jaws.discard(key)
        if state is None:
            source = partner.metadata.get("pair_source") or title.split(" · ", 1)[-1]
            self.source_path = Path(source)
            self.source_mesh = None
            self.active_batch_review = self.staged_review_mesh = None
            self._on_complete(PipelineResult(stages={"Printable model": partner},
                                            report=MeshReport.from_mesh(partner), warnings=[]), archive=False)
        else:
            (result, self.source_path, self.source_mesh, self.active_batch_review, self.staged_review_mesh,
             baseline, reset, undo, redo, sources) = state
            self._on_complete(result, archive=False)
            self.printable_baseline, self._printable_reset_baseline = baseline, reset
            self.printable_undo[:], self.printable_redo[:] = undo, redo
            self.engraving_sources.update(sources)
            self._choose_stage("Printable model")
        self._load_engraving_name(partner.metadata.get("catalog_patient"))
        self.file_label.setText(f"{self.source_path.name}\n{len(partner.faces):,} triangles")
        self._update_edit_controls()
        self._model_position_key = None
        self._redraw_reference_grid(partner.bounds)
        self.plotter.camera_position = (camera_position, camera_focus, camera_up / np.linalg.norm(camera_up))
        self.plotter.camera.parallel_scale = scale
        self.plotter.renderer.reset_camera_clipping_range()
        self._refresh_reference_panel()
        self.plotter.render()

    def _select_model_for_position(self, key):
        if getattr(self, "_reference_transform_dialog", None) is not None:
            self._reference_transform_dialog.reject()
        self._model_position_key = key
        self._refresh_reference_panel()

    def _select_reference_for_edit(self, key):
        self._select_model_for_position(key)
        added = self.reference_export_meshes.get(key)
        if self.result is None or added is None:
            return
        main_role = self._export_jaw_name(self.result.final_mesh, self.source_path)
        if added.metadata.get("catalog_jaw") == {"upper": "lower", "lower": "upper"}.get(main_role) and main_role:
            self._edit_reference_jaw(key)

    def _hide_models_panel(self):
        self._models_panel_collapsed = True
        self.reference_dock.hide()
        self._schedule_side_panels()

    def _show_models_panel(self):
        if self.reference_dock.isVisible():
            self._hide_models_panel()
            return
        self._models_panel_collapsed = False
        self._refresh_reference_panel()
        if self.current_preview_mesh is not None:
            self.reference_dock.show()
            self.reference_dock.raise_()
            self._schedule_side_panels()

    def _show_tooth_panel(self):
        if self._tooth_editor is not None and getattr(self, "_tooth_placement_dock", None) is not None:
            self._tooth_placement_dock.show()
            self._tooth_placement_dock.raise_()
            self.tooth_reopen.hide()
            self._schedule_side_panels()

    def moveEvent(self, event):
        super().moveEvent(event)
        self._schedule_side_panels()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._schedule_side_panels()

    def _schedule_side_panels(self, *_args):
        if getattr(self, "reference_dock", None) is not None:
            QTimer.singleShot(0, self, self._align_side_panels)

    DOCK_AREAS = (Qt.DockWidgetArea.LeftDockWidgetArea, Qt.DockWidgetArea.RightDockWidgetArea,
                  Qt.DockWidgetArea.TopDockWidgetArea, Qt.DockWidgetArea.BottomDockWidgetArea)

    def _register_dock(self, dock, default_area, *, on_area=None):
        """Make a panel dock to any edge (or float), and remember where it was left, as Photoshop does."""
        if dock.allowedAreas() == Qt.DockWidgetArea.NoDockWidgetArea or dock.allowedAreas() == Qt.DockWidgetArea.AllDockWidgetAreas:
            dock.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable | QDockWidget.DockWidgetFeature.DockWidgetFloatable
                         | (QDockWidget.DockWidgetFeature.DockWidgetClosable if dock.objectName() != "mesh_tools_dock" else QDockWidget.DockWidgetFeature(0)))
        store = self.settings_store
        name = dock.objectName()
        area = default_area
        try:
            saved = int(store.value(f"docks/{name}/area", int(default_area.value)))
            candidate = Qt.DockWidgetArea(saved)
            if candidate in self.DOCK_AREAS and candidate & dock.allowedAreas():
                area = candidate
        except (TypeError, ValueError):
            pass
        self.addDockWidget(area, dock)
        if on_area is not None:
            on_area(area)
            dock.dockLocationChanged.connect(on_area)
        if str(store.value(f"docks/{name}/floating", False)).lower() in {"true", "1"}:
            geometry = store.value(f"docks/{name}/geometry")
            dock.setFloating(True)
            if geometry is not None:
                dock.restoreGeometry(geometry)
        dock.dockLocationChanged.connect(lambda *_a, d=dock: QTimer.singleShot(0, d, lambda: self._save_dock(d)))
        dock.topLevelChanged.connect(lambda *_a, d=dock: QTimer.singleShot(0, d, lambda: self._save_dock(d)))
        self._registered_docks = getattr(self, "_registered_docks", [])
        self._registered_docks.append(dock)

    def _save_dock(self, dock):
        store = self.settings_store
        name = dock.objectName()
        area = self.dockWidgetArea(dock)
        if area in self.DOCK_AREAS:
            store.setValue(f"docks/{name}/area", int(area.value))
        store.setValue(f"docks/{name}/floating", dock.isFloating())
        if dock.isFloating():
            store.setValue(f"docks/{name}/geometry", dock.saveGeometry())

    def _reset_panel_layout(self):
        self.settings_store.remove("docks")
        self.settings_store.remove("tool_order")
        self._apply_tool_order(self._default_tool_order)
        for dock, area in ((self._settings_dock, Qt.DockWidgetArea.LeftDockWidgetArea),
                           (self.mesh_tools_strip, Qt.DockWidgetArea.RightDockWidgetArea),
                           (self.reference_dock, Qt.DockWidgetArea.RightDockWidgetArea),
                           (getattr(self, "_selection_dock", None), Qt.DockWidgetArea.RightDockWidgetArea)):
            if dock is None:
                continue
            dock.setFloating(False)
            self.addDockWidget(area, dock)
            dock.show()
        self._update_selection_dock()
        self.resizeDocks([self._settings_dock], [330], Qt.Orientation.Horizontal)

    def _tools_dock_area_changed(self, area):
        """Lay the tool buttons in a column on the sides and in a row along the top or bottom."""
        horizontal = area in (Qt.DockWidgetArea.TopDockWidgetArea, Qt.DockWidgetArea.BottomDockWidgetArea)
        scroll = self._tools_scroll
        self._tools_layout.setDirection(QBoxLayout.Direction.LeftToRight if horizontal else QBoxLayout.Direction.TopToBottom)
        if horizontal:
            scroll.setMinimumWidth(0)
            scroll.setMaximumWidth(16777215)
            scroll.setFixedHeight(42)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        else:
            scroll.setMinimumHeight(0)
            scroll.setMaximumHeight(16777215)
            scroll.setFixedWidth(42)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    SNAP_DISTANCE = 28

    def _snap_panel_to_viewport_edges(self, panel):
        """Move a floating panel flush against the nearest viewport edge on each axis, within 28 px."""
        viewport = QRect(self.plotter.interactor.mapToGlobal(QPoint()), self.plotter.interactor.size())
        frame = panel.frameGeometry()
        x, y = frame.x(), frame.y()
        if abs(frame.left() - viewport.left()) <= self.SNAP_DISTANCE:
            x = viewport.left()
        elif abs(frame.right() - viewport.right()) <= self.SNAP_DISTANCE:
            x = viewport.right() - frame.width() + 1
        if abs(frame.top() - viewport.top()) <= self.SNAP_DISTANCE:
            y = viewport.top()
        elif abs(frame.bottom() - viewport.bottom()) <= self.SNAP_DISTANCE:
            y = viewport.bottom() - frame.height() + 1
        panel.move(x, y)

    def _save_panel_position(self, panel):
        """Remember a panel as attached, or as an offset from the viewport corner nearest to it."""
        name = panel.objectName()
        if not name:
            return
        viewport = QRect(self.plotter.interactor.mapToGlobal(QPoint()), self.plotter.interactor.size())
        frame = panel.frameGeometry()
        from_right = frame.center().x() > viewport.center().x()
        from_bottom = frame.center().y() > viewport.center().y()
        store = self.settings_store
        store.setValue(f"panels/{name}/attached", bool(panel.property("side_attached")))
        store.setValue(f"panels/{name}/from_right", from_right)
        store.setValue(f"panels/{name}/from_bottom", from_bottom)
        store.setValue(f"panels/{name}/dx", (viewport.right() - frame.right()) if from_right
                       else frame.left() - viewport.left())
        store.setValue(f"panels/{name}/dy", (viewport.bottom() - frame.bottom()) if from_bottom
                       else frame.top() - viewport.top())

    def _restore_panel_position(self, panel):
        name = panel.objectName()
        store = self.settings_store
        if not name or not store.contains(f"panels/{name}/dx"):
            return
        if str(store.value(f"panels/{name}/attached", True)).lower() in {"true", "1"}:
            return
        viewport = QRect(self.plotter.interactor.mapToGlobal(QPoint()), self.plotter.interactor.size())
        from_right = str(store.value(f"panels/{name}/from_right")).lower() in {"true", "1"}
        from_bottom = str(store.value(f"panels/{name}/from_bottom")).lower() in {"true", "1"}
        dx, dy = int(store.value(f"panels/{name}/dx", 0)), int(store.value(f"panels/{name}/dy", 0))
        frame = panel.frameGeometry()
        x = viewport.right() - dx - frame.width() + 1 if from_right else viewport.left() + dx
        y = viewport.bottom() - dy - frame.height() + 1 if from_bottom else viewport.top() + dy
        available = self.screen().availableGeometry()
        panel.setProperty("side_attached", False)
        panel.move(max(available.left(), min(x, available.right() - frame.width())),
                   max(available.top(), min(y, available.bottom() - frame.height())))

    def _restore_panel_when_shown(self, watched, event):
        if event.type() == QEvent.Type.Close and watched is getattr(self, "reference_dock", None):
            self._models_panel_collapsed = True  # the user closed it; the toolbar button brings it back
        elif (event.type() == QEvent.Type.Close and watched is getattr(self, "_tooth_placement_dock", None)
              and self._tooth_editor is not None):
            self.tooth_reopen.show()

    def _viewport_edge(self):
        viewport = self.plotter.interactor
        bounds = QRect(viewport.mapToGlobal(QPoint()), viewport.size())
        strip = self.mesh_tools_strip
        if strip.isVisible() and not strip.isFloating() and self.dockWidgetArea(strip) == Qt.DockWidgetArea.LeftDockWidgetArea:
            return bounds, False, bounds.left()
        return bounds, True, bounds.right() + 1

    def _align_side_panels(self):
        if not self.isVisible():
            return
        viewport, on_right, edge = self._viewport_edge()
        available = self.screen().availableGeometry()
        safe_top = max(available.top(), viewport.top() + self.view_cube.overlay_bottom + 8)
        bottom = min(viewport.bottom(), available.bottom())
        left = max(available.left(), viewport.left())
        right = min(available.right(), viewport.right())
        top = safe_top
        inner_edge = edge
        for panel in (self.reference_dock, getattr(self, "_tooth_placement_dock", None)):
            if panel is None or not panel.isVisible() or not panel.property("side_attached"):
                continue
            fits_below = top + panel.height() - 1 <= bottom
            anchor = edge if fits_below else inner_edge
            x = anchor - panel.width() - 6 if on_right else anchor + 6
            panel.move(max(left, min(x, right - panel.width() + 1)), top if fits_below else safe_top)
            inner_edge = panel.x() if on_right else panel.x() + panel.width()
            top = panel.y() + panel.height() + 6

    def _place_side_panel(self, dialog):
        dialog.adjustSize()
        viewport, on_right, edge = self._viewport_edge()
        available = self.screen().availableGeometry()
        left = max(available.left(), viewport.left())
        right = min(available.right(), viewport.right())
        x = edge - dialog.width() - 8 if on_right else edge + 8
        top = max(available.top(), viewport.top() + self.view_cube.overlay_bottom + 8)
        dialog.move(max(left, min(x, right - dialog.width() + 1)), top)

    def _visibility_button(self, selected, callback):
        button = mesh_tool_button(self._t('Toggle visibility'), "eye_open")
        hidden_icon = mesh_tool_button("", "eye_closed").icon()
        visible_icon = button.icon()
        button.setCheckable(True)
        button.setChecked(selected)
        button.setIcon(visible_icon if selected else hidden_icon)
        button.toggled.connect(lambda checked: button.setIcon(visible_icon if checked else hidden_icon))
        button.toggled.connect(callback)
        return button

    def _model_layer_role(self, key):
        mesh = self.current_preview_mesh if key is None else self.reference_export_meshes.get(key)
        source = self.source_path if key is None else self.reference_models[key][0]
        return self._export_jaw_name(mesh, source) if mesh is not None else None

    def _layer_card(self, label, title, selected):
        card = QFrame()
        card.setObjectName("modelLayer")
        card.setProperty("selected", selected)
        content = QVBoxLayout(card)
        content.setContentsMargins(5, 4, 5, 4)
        content.setSpacing(2)
        row = QHBoxLayout()
        row.setSpacing(5)
        content.addLayout(row)
        badge = QLabel(label)
        badge.setObjectName("layerBadge")
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setFixedSize(31, 26)
        name = QLabel()
        name.setObjectName("layerName")
        name.setTextFormat(Qt.TextFormat.PlainText)
        name.setText(name.fontMetrics().elidedText(title, Qt.TextElideMode.ElideMiddle, 140))
        name.setToolTip(title)
        return card, content, row, badge, name

    def _refresh_reference_panel(self):
        replacement = QWidget()
        replacement.setObjectName("referenceRows")
        layers = QVBoxLayout(replacement)
        layers.setContentsMargins(4, 4, 4, 4)
        layers.setSpacing(4)
        entries = []
        if self.current_preview_mesh is not None:
            title = self.current_preview_mesh.metadata.get("catalog_filename") or (
                self.source_path.name if self.source_path else self._t("Active jaw")
            )
            entries.append((None, title, self._model_layer_role(None)))
        for key, (title, _, _) in self.reference_models.items():
            if key == self.articulator_key and len(self._connector_parts()) == 2:
                upper_index = self._connector_upper_index()
                entries.extend((f"connector_half_{i}", f"Articulator · {label}", None)
                               for i, label in ((upper_index, "U"), (1 - upper_index, "L")))
            else:
                entries.append((key, title.split(" · ", 1)[-1], self._model_layer_role(key)))
        def layer_rank(entry):
            key = entry[0]
            if key is not None and key.startswith("connector_half_"):
                key = self.articulator_key
            return self._model_layer_ranks.get(key, 0)

        entries.sort(key=layer_rank)
        for key, title, role in entries:
            connector_half = bool(key and key.startswith("connector_half_"))
            position_key = self.articulator_key if connector_half else key
            label = "A-" + title[-1] if connector_half else (
                role[0].upper() if role else "●" if key is None else key.rsplit("_", 1)[-1]
            )
            card, content, row, badge, name = self._layer_card(label, title, position_key == self._model_position_key)
            visible = self._visibility_button(key not in self.hidden_jaws,
                                              lambda checked, model=key: self._set_jaw_visible(model, checked))
            visible.toggled.connect(self._mark_catalog_pair_changed)
            row.addWidget(visible)
            row.addWidget(badge)
            row.addWidget(name, 1)
            edit = mesh_tool_button(self._t("Choose model to edit and position"), "edit")
            edit.setCheckable(True)
            edit.setChecked(position_key == self._model_position_key)
            select = (self._select_model_for_position if key is None or connector_half or key == self.articulator_key
                      else self._select_reference_for_edit)
            edit.clicked.connect(lambda _checked=False, model=position_key, callback=select: callback(model))
            row.addWidget(edit)
            remove = mesh_tool_button(self._t("Remove from workspace"), "trash")
            remove.clicked.connect(lambda _checked=False, model=position_key: self._remove_reference_stl(key=model))
            row.addWidget(remove)
            opacity = QSlider(Qt.Orientation.Horizontal)
            opacity.setStyleSheet("""
                QSlider::groove:horizontal { height: 3px; background: #525b65; }
                QSlider::sub-page:horizontal { background: #d06c71; border-radius: 2px; }
                QSlider::handle:horizontal { background: #ef9699; width: 9px; margin: -3px 0; border-radius: 4px; }
            """)
            opacity.setRange(0, 100)
            opacity.setValue(round(self.jaw_opacity.get(key, 1.) * 100))
            opacity.setToolTip(self._t("Opacity"))
            percentage = QLabel(f"{opacity.value()}%")
            percentage.setObjectName("layerOpacity")
            percentage.setFixedWidth(34)
            percentage.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            opacity.valueChanged.connect(lambda value, label=percentage: label.setText(f"{value}%"))
            opacity.valueChanged.connect(lambda value, model=key: self._set_jaw_opacity(model, value / 100))
            opacity.valueChanged.connect(self._mark_catalog_pair_changed)
            opacity_row = QHBoxLayout()
            opacity_row.setContentsMargins(61, 0, 3, 0)
            opacity_row.addWidget(opacity, 1)
            opacity_row.addWidget(percentage)
            content.addLayout(opacity_row)
            layers.addWidget(card)
        for key, _, role in entries:
            mesh = self.current_preview_mesh if key is None else self.reference_export_meshes.get(key)
            if mesh is None:
                continue
            saved = self._hidden_crown_previews.get(key)
            hidden = saved[2] if saved and saved[0] is mesh else ()
            for index, overlap in enumerate(mesh.metadata.get("crown_overlaps", ())):
                if not overlap:
                    continue
                tooth_name = f"שן {index + 1}" if self.ui_language == "he" else f"Tooth {index + 1}"
                card, _, row, badge, name = self._layer_card(role[0].upper() if role else "●", tooth_name, False)
                row.addWidget(self._visibility_button(
                    index not in hidden,
                    lambda checked, jaw=key, tooth=index: self._set_added_crown_visible(jaw, tooth, checked),
                ))
                row.addWidget(badge)
                row.addWidget(name, 1)
                edit = mesh_tool_button(self._t("Edit tooth placement, size and rotation"), "edit")
                edit.clicked.connect(lambda _checked=False, jaw=key, tooth=index: self._edit_added_crown(jaw, tooth))
                row.addWidget(edit)
                remove = mesh_tool_button(self._t("Remove added tooth"), "trash")
                remove.clicked.connect(lambda _checked=False, jaw=key, tooth=index: self._remove_crown_layer(jaw, tooth))
                row.addWidget(remove)
                layers.addWidget(card)
        if self._has_support_bar():
            bar_title = self._t("Print bar / בר להדפסה")
            card, _, row, badge, name = self._layer_card("B", bar_title, False)
            row.addWidget(badge)
            row.addWidget(name, 1)
            edit = mesh_tool_button(self._t("Edit or move the bar"), "edit")
            edit.clicked.connect(lambda _checked=False: self._open_print_support())
            row.addWidget(edit)
            remove = mesh_tool_button(self._t("Remove the bar"), "trash")
            remove.clicked.connect(lambda _checked=False: self._remove_support_bar())
            row.addWidget(remove)
            layers.addWidget(card)
        layers.addStretch(1)
        scrollbar = self.reference_layer_scroll.verticalScrollBar()
        scroll_position = scrollbar.value()
        previous = self.reference_layer_scroll.takeWidget()
        self.reference_layer_scroll.setWidget(replacement)
        previous.deleteLater()
        self.reference_opacity_rows = replacement
        scrollbar.setValue(scroll_position)
        has_crowns = bool(self.current_preview_mesh is not None
                          and self.current_preview_mesh.metadata.get("attached_crowns"))
        has_crowns = has_crowns or self._has_support_bar()
        has_layers = bool(self.reference_models or has_crowns)
        self.reference_reopen.setEnabled(has_layers or self.current_preview_mesh is not None)
        if has_layers and not self._models_panel_collapsed and not self.reference_dock.isVisible():
            self.reference_dock.show()
            self._schedule_side_panels()
        elif not self.reference_models and not has_crowns:
            self.reference_dock.hide()

    def _set_added_crown_visible(self, key, index, visible):
        from .tooth_library import remove_crown

        mesh = self.current_preview_mesh if key is None else self.reference_export_meshes.get(key)
        actor = self.mesh_actor if key is None else self.plotter.renderer.actors.get(key)
        if getattr(self, "_reference_task", None) is not None or self.busy or mesh is None or actor is None:
            self._refresh_reference_panel()
            return
        if key is None and self.edit_tool is not None:
            self._set_edit_tool(None)
        saved = self._hidden_crown_previews.get(key)
        original, hidden = (saved[1], set(saved[2])) if saved and saved[0] is mesh else (actor.mapper.dataset, set())
        if visible:
            hidden.discard(index)
        else:
            hidden.add(index)
        if not hidden:
            actor.mapper.dataset = original
            self._hidden_crown_previews.pop(key, None)
            self.plotter.render()
            return

        def work():
            return _model_preview(reduce(remove_crown, sorted(hidden, reverse=True), mesh))

        def show(surface):
            current = self.mesh_actor if key is None else self.plotter.renderer.actors.get(key)
            if current is actor and (key is not None or
                                     (self.current_preview_mesh is mesh and self.edit_tool is None)):
                actor.mapper.dataset = surface
                self._hidden_crown_previews[key] = mesh, original, hidden
                self.plotter.render()
            self._refresh_reference_panel()

        self._refresh_reference_panel()
        self._run_reference_task("מכין תצוגה ללא השן…", work, show)

    def _set_jaw_visible(self, key, visible):
        self.plotter.remove_actor("jaw_contacts", render=False)
        if visible:
            self.hidden_jaws.discard(key)
        else:
            self.hidden_jaws.add(key)
        actor = self.mesh_actor if key is None else self.plotter.renderer.actors.get(key)
        if actor is not None:
            actor.SetVisibility(visible)
            self.plotter.render()

    def _set_jaw_opacity(self, key, value):
        self.jaw_opacity[key] = value
        actor = self.mesh_actor if key is None else self.plotter.renderer.actors.get(key)
        if actor is not None:
            actor.prop.opacity = value
            self.plotter.render()

    def _show_reference_contacts(self):
        overlay = self.plotter.renderer.actors.get("jaw_contacts")
        if overlay is not None:
            overlay.SetVisibility(not overlay.GetVisibility())
            self.plotter.render()
            return
        if not self._select_reference(exclude=self.articulator_key):
            return
        other = next((key for key in self.reference_models
                      if key not in (self.active_reference, self.articulator_key) and key not in self.hidden_jaws), None)
        fixed = (self.mesh_actor if None not in self.hidden_jaws
                 else self.plotter.renderer.actors.get(other))
        moving = self.plotter.renderer.actors.get(self.active_reference)
        if fixed is None or moving is None or self.active_reference in self.hidden_jaws:
            QMessageBox.information(self.reference_dock, "מפת קרבה", "הצג שתי לסתות כדי למפות קרבה.")
            return
        points = fixed.mapper.dataset.points
        first = trimesh.transform_points(points[::max(1, (len(points) + 29999) // 30000)], fixed.user_matrix)
        target = moving.mapper.dataset
        local = trimesh.transform_points(first, np.linalg.inv(moving.user_matrix))
        _, nearest = target.find_closest_cell(local, return_closest_point=True)
        nearest = trimesh.transform_points(nearest, moving.user_matrix)
        distance = np.linalg.norm(nearest - first, axis=1)
        close = distance <= .35
        if not close.any():
            QMessageBox.information(self.reference_dock, "מפת קרבה",
                                    "לא נמצאו נקודות במרחק של עד 0.35 מ״מ בין המודלים המוצגים.")
            return
        colors = np.array([[255, 65, 53], [245, 191, 46], [65, 145, 255]], dtype=np.uint8)
        cloud = pv.PolyData(first[close])
        cloud["Proximity"] = colors[np.digitize(distance[close], [.10, .22])]
        self.plotter.add_mesh(cloud, name="jaw_contacts", scalars="Proximity", rgb=True,
                              point_size=7, render_points_as_spheres=True, pickable=False, reset_camera=False)
        self.statusBar().showMessage("קרבת משטחים: אדום עד 0.10, צהוב עד 0.22, כחול עד 0.35 מ״מ.", 8000)

    def _open_reference_jaw(self):
        existing = getattr(self, "_reference_opening_dialog", None)
        if existing is not None:
            existing.raise_()
            return
        if not self._select_reference(exclude=self.articulator_key):
            return
        reference_key = self.active_reference
        partner = self.plotter.renderer.actors.get(reference_key)
        mesh = self.current_preview_mesh
        added = self.reference_export_meshes.get(reference_key)
        main_moves = (mesh is not None and added is not None
                      and self._export_jaw_name(mesh, self.source_path) == "lower"
                      and added.metadata.get("catalog_jaw") == "upper")
        actor = self.mesh_actor if main_moves else partner
        fixed_actor = partner if main_moves else self.mesh_actor
        if actor is None:
            return
        self.plotter.remove_actor("jaw_contacts", render=False)
        original = actor.user_matrix.copy()
        bounds = np.asarray(actor.GetBounds()).reshape(3, 2)
        pivot = bounds.mean(axis=1)
        hinge = None
        moving_half = None
        connector_pose = None
        if self.articulator_key in self.reference_models:
            from .articulator import connector_hinge

            connector = self.reference_export_meshes[self.articulator_key]
            connector_pose = self.reference_models[self.articulator_key][2]
            pivot, hinge = connector_hinge(connector, connector_pose)
            halves = self._connector_parts()
            if len(halves) == 2:
                world = trimesh.transform_points([part.center_mass for part, _ in halves], connector_pose)
                moving_index = int(np.argmin(np.linalg.norm(world - actor.GetCenter(), axis=1)))
                moving_half = self.plotter.renderer.actors.get(f"connector_half_{moving_index}")
        key = self.active_reference
        from hashlib import sha256

        filename = self.reference_models[key][0].split(" · ", 1)[-1]
        setting = "reference_hinge/" + sha256(filename.encode("utf-8")).hexdigest()
        saved = self.settings_store.value(setting, [], type=list)
        if hinge is None and len(saved) == 4:
            pivot = np.asarray(saved[:3], dtype=float)
        dialog = QDialog(self)
        dialog.setWindowTitle(self._t('Jaw opening preview'))
        form = QFormLayout(dialog)
        axis = QComboBox(dialog)
        axis.addItems(["X", "Y", "Z"])
        if hinge is not None:
            axis.clear()
            axis.addItem("ציר המחבר")
        elif len(saved) == 4:
            axis.setCurrentIndex(int(saved[3]))
        form.addRow("ציר סיבוב", axis)
        for coordinate, label in enumerate("XYZ"):
            field = ScrollSafeDoubleSpinBox(dialog)
            field.setRange(-1000, 1000)
            field.setValue(pivot[coordinate])
            field.valueChanged.connect(lambda value, index=coordinate: set_pivot(index, value))
            form.addRow(f"מרכז ציר {label} (מ״מ)", field)
        opening = QSlider(Qt.Orientation.Horizontal, dialog)
        opening.setRange(0, 35)
        form.addRow("זווית פתיחה", opening)

        def update():
            current = self.mesh_actor if main_moves else self.plotter.renderer.actors.get(key)
            if current is None:
                return
            rotation_axis = hinge if hinge is not None else np.eye(3)[axis.currentIndex()]
            moving_center = bounds.mean(axis=1)
            fixed_center = np.asarray(fixed_actor.GetCenter()) if fixed_actor is not None else pivot
            direction = -1. if np.dot(np.cross(rotation_axis, moving_center - pivot),
                                      moving_center - fixed_center) < 0. else 1.
            transform = trimesh.transformations.rotation_matrix(
                direction * np.radians(opening.value()), rotation_axis, point=pivot)
            current.user_matrix = transform @ original
            if moving_half is not None:
                moving_half.user_matrix = transform @ connector_pose
            if hinge is not None:
                self.plotter.add_points(np.asarray([pivot]), name="articulator_hinge_pivot",
                                        color="#ff4658", point_size=13, render_points_as_spheres=True,
                                        pickable=False, reset_camera=False, render=False)
            self.plotter.render()

        def set_pivot(index, value):
            pivot[index] = value
            update()

        axis.currentIndexChanged.connect(update)
        opening.valueChanged.connect(update)
        def finish():
            self._reference_opening_dialog = None
            self.plotter.remove_actor("articulator_hinge_pivot", render=False)
            if moving_half is not None:
                moving_half.user_matrix = connector_pose
            if hinge is None:
                self.settings_store.setValue(setting, [*map(float, pivot), axis.currentIndex()])
            current = self.mesh_actor if main_moves else self.plotter.renderer.actors.get(key)
            if current is not None:
                current.user_matrix = original
            self.plotter.render()

        self._reference_opening_dialog = dialog
        dialog.finished.connect(finish)
        dialog.finished.connect(dialog.deleteLater)
        dialog.move(self.reference_dock.mapToGlobal(QPoint()) - QPoint(dialog.sizeHint().width() + 8, 0))
        dialog.show()
        if hinge is not None:
            update()

    def _add_reference_stl(self):
        from .occlusion_view import load_scan_for_comparison, source_to_printable

        if not any(key != self.articulator_key for key in self.reference_models) and self._add_catalog_partner():
            return
        choices = ["Batch", "קטלוג", "חיפוש במחשב"]
        source, accepted = QInputDialog.getItem(self, self._t('Add reference model'), self._t('Choose source'), choices, editable=False)
        if not accepted:
            return
        matrix = np.eye(4)
        try:
            if source == choices[0]:
                picked = self._choose_batch_reference()
                if picked is None:
                    return
                path, original, scale, main_item, added_item = picked
                if self.source_path is None or not self.source_path.is_file() or self.current_preview_mesh is None:
                    raise ValueError("נדרשים מודל ראשי פתוח וסריקת המקור שלו כדי לשחזר את המנח.")
                if original.resolve() == self.source_path.resolve():
                    raise ValueError("בחר סריקה שונה מהמודל הראשי.")
                added = load_scan_for_comparison(path)
                added_frame = source_to_printable(load_scan_for_comparison(original), added, scale)
                if self.current_stage_name == "Loaded scan":
                    main_frame = self.mesh_actor.user_matrix
                elif self.current_stage_name == "Printable model":
                    main_frame = source_to_printable(load_scan_for_comparison(self.source_path),
                                                     self.current_preview_mesh, scale)
                else:
                    raise ValueError("עבור למודל ההדפסה או לסריקה המקורית לפני הוספת הלסת.")
                matrix = main_frame @ np.linalg.inv(added_frame)
                if (self.current_stage_name == "Printable model" and main_item is not None
                        and main_item.catalog_id and added_item.catalog_id):
                    main_jaw, added_jaw = (scan_details(item.source)[2] for item in (main_item, added_item))
                    if {main_jaw, added_jaw} == {"upper", "lower"}:
                        upper, lower = (main_item, added_item) if main_jaw == "upper" else (added_item, main_item)
                        pose = matrix if main_jaw == "upper" else np.linalg.inv(matrix)
                        try:
                            self.catalog.save_jaw_pair(upper.catalog_id, lower.catalog_id, pose.tolist())
                        except (OSError, ValueError, sqlite3.Error):
                            logging.getLogger(__name__).exception("Could not save jaw pair pose")
            elif source == choices[1]:
                model = self._show_catalog(reference=True)
                path = BytesIO(self.catalog.read_stl(model)) if model else None
            else:
                path, _ = QFileDialog.getOpenFileName(self, self._t('Add reference model'), "", mesh_formats.IMPORT_FILTER)
                path = self._convert_import(path) if path else None
            if not path:
                return
            mesh = added if source == choices[0] else load_scan_for_comparison(path)
            surface = _model_preview(mesh)
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.warning(self, self._t('Add reference STL'), str(error))
            return
        transform_dialog = getattr(self, "_reference_transform_dialog", None)
        if transform_dialog is not None:
            transform_dialog.reject()
        filename = model["filename"] if source == choices[1] else Path(path).name
        if source == choices[2] and self.current_stage_name == "Loaded scan" and self.mesh_actor is not None:
            matrix = self.mesh_actor.user_matrix.copy()
        mesh.metadata["pair_source"] = str(model["source"] if source == choices[1] else original if source == choices[0] else path)
        mesh.metadata["catalog_jaw"] = (
            model["jaw"] if source == choices[1] else self._export_jaw_name(
                mesh, original if source == choices[0] else path
            )
        )
        if source == choices[1]:
            mesh.metadata.update(catalog_model_id=model["id"], model_type=model["model_type"])
        elif source == choices[0] and added_item.catalog_id:
            mesh.metadata.update(catalog_model_id=added_item.catalog_id, model_type=added_item.model_type)
        if source == choices[2]:
            self._register_loaded_files([path], None if mesh.is_volume and mesh.body_count == 1 else SCAN)
        self._store_reference_surface(filename, surface, matrix, mesh=mesh)
        self._mark_catalog_pair_changed()
        self._refresh_pair_view(added=True)
        self._refresh_reference_panel()
        if self.current_preview_mesh is None:
            self.plotter.reset_camera()
        self.plotter.render()

    def _add_catalog_partner(self, requested_pair=None):
        from .occlusion_view import load_scan_for_comparison, source_to_printable

        mesh = self.current_preview_mesh
        model_id = mesh.metadata.get("catalog_model_id") if mesh is not None else None
        if model_id is None:
            return False
        try:
            pair = requested_pair or next((pair for pair in self.catalog.jaw_pairs() if model_id in pair), None)
            if pair is None:
                return False
            upper, lower = pair
            partner_id = lower if model_id == upper else upper
            partner = next((row for row in self.catalog.models() if row["id"] == partner_id), None)
            if partner is None:
                return False
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
            QMessageBox.warning(self, "הוספת הלסת המקושרת", str(error))
            return True
        source_path = self.source_path

        def load_partner():
            added = load_scan_for_comparison(BytesIO(self.catalog.read_stl(partner)))
            added.metadata.update(catalog_jaw=partner["jaw"], pair_source=partner["source"],
                                  catalog_model_id=partner["id"], catalog_patient=partner["patient"],
                                  model_type=partner["model_type"])
            if partner.get("engraving_geometry"):
                added.metadata.update(json.loads(partner["engraving_geometry"]))
            pose = self.catalog.jaw_pair_pose(upper, lower)
            matrix = np.eye(4)
            aligned = False
            if pose is not None:
                matrix = np.asarray(pose, dtype=float)
                if model_id == lower:
                    matrix = np.linalg.inv(matrix)
                aligned = True
            elif source_path and source_path.is_file() and partner["source"] and Path(partner["source"]).is_file():
                try:
                    main_frame = source_to_printable(load_scan_for_comparison(source_path), mesh)
                    partner_frame = source_to_printable(load_scan_for_comparison(partner["source"]), added)
                    matrix = main_frame @ np.linalg.inv(partner_frame)
                    aligned = True
                except (OSError, ValueError, RuntimeError, np.linalg.LinAlgError):
                    logging.getLogger(__name__).info("Could not recover catalog jaw pose", exc_info=True)
            workspace = self.catalog.jaw_pair_workspace(upper, lower)
            connector = None
            if workspace and workspace[1] is not None:
                settings, raw, base = workspace
                part = load_scan_for_comparison(BytesIO(raw))
                part.metadata["connector_engraved"] = settings.get("connector_engraved", False)
                part.metadata["connector_engraving_options"] = settings.get("connector_engraving_options", {})
                if base is not None:
                    part.metadata["connector_engraving_base"] = load_scan_for_comparison(BytesIO(base))
                connector_pose = np.asarray(settings["connector_pose"], dtype=float)
                if model_id == lower:
                    connector_pose = matrix @ connector_pose
                connector = part, _model_preview(part), connector_pose
            return added, _model_preview(added), matrix, aligned, workspace, connector

        def show_partner(result):
            if self.current_preview_mesh is not mesh:
                return
            added, surface, matrix, aligned, workspace, connector = result
            transform_dialog = getattr(self, "_reference_transform_dialog", None)
            if transform_dialog is not None:
                transform_dialog.reject()
            self._store_reference_surface(partner["filename"], surface, matrix, mesh=added)
            key = self.active_reference
            if aligned:
                self._displayed_catalog_pair = model_id, key, model_id == upper
            if workspace:
                settings = workspace[0]
                for jaw, target in (("upper", None if model_id == upper else key),
                                    ("lower", None if model_id == lower else key)):
                    self._set_jaw_visible(target, jaw not in settings.get("hidden", ()))
                    self._set_jaw_opacity(target, settings.get("opacity", {}).get(jaw, 1.))
            if connector:
                part, preview, transform = connector
                self._store_reference_surface("Articulator", preview, transform, mesh=part)
                self.articulator_key = self.active_reference
                self._draw_connector_halves()
                for index, (visible, opacity) in enumerate(settings.get("connector_halves", ())):
                    self._set_jaw_visible(f"connector_half_{index}", visible)
                    self._set_jaw_opacity(f"connector_half_{index}", opacity)
                self.active_reference = key
            self._refresh_reference_panel()
            self._refresh_pair_view(added=True)
            self.plotter.render()
            self._catalog_pair_ids = upper, lower
            self._catalog_pair_meshes = {partner_id: added}
            main_dirty = bool(self.printable_undo) and mesh is not self._saved_document_mesh
            if not main_dirty:
                self._catalog_pair_meshes[model_id] = mesh
            self._saved_pair_revision = 0
            self._pair_revision = int(main_dirty)
            self._saved_pair_signature = None if main_dirty else self._pair_signature()
            self._update_unsaved_indicator()
            if not aligned:
                self.statusBar().showMessage("הלסת המקושרת נטענה מהגיבוי. המנח היחסי לא אומת.", 9000)

        self._run_reference_task("טוען וממקם את הלסת השנייה…", load_partner, show_partner)
        return True

    def _run_reference_task(self, label, work, complete):
        if getattr(self, "_reference_task", None) is not None:
            return
        progress = QProgressBar(self)
        progress.setRange(0, 0)
        progress.setFixedWidth(120)
        progress.setToolTip(label)
        self.statusBar().addPermanentWidget(progress)
        self.statusBar().showMessage(label)
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(work)
        timer = QTimer(self)
        self._reference_task = timer

        def poll():
            if not future.done():
                return
            timer.stop()
            timer.deleteLater()
            self._reference_task = None
            pool.shutdown(wait=False)
            self.statusBar().removeWidget(progress)
            progress.deleteLater()
            self.statusBar().clearMessage()
            try:
                complete(future.result())
            except Exception as error:
                logging.getLogger(__name__).exception("Workspace task failed")
                QMessageBox.warning(self, label, str(error))

        timer.timeout.connect(poll)
        timer.start(60)

    def _open_crash_logs(self):
        folder = data_root() / "diagnostics"
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _open_catalog_pair_in_workspace(self, pair):
        self._request_catalog_document(pair["upper"], (pair["upper"]["id"], pair["lower"]["id"]))

    def _request_catalog_document(self, model, pair=None):
        if self.busy or getattr(self, "_reference_task", None) is not None:
            self.statusBar().showMessage(self._t('Wait for the current operation to finish before opening a document.'), 5000)
            return

        def open_document():
            self._opening_catalog_document = True
            self._pending_workspace_pair = pair
            self.load_scan(model["source"], prepared=model["model_type"] != SCAN, catalog_entry=(self.catalog, model))

        self._confirm_document_change(open_document, self._t("Open document from catalog"))

    def _update_unsaved_indicator(self):
        if hasattr(self, "unsaved_label"):
            self.unsaved_label.setText(self._t("UNSAVED"))
            self.unsaved_label.setVisible(self._document_has_changes())

    def _document_has_changes(self):
        if self._layer_revision is not self._saved_layer_revision:
            return True
        if self.pending_margin_edits or self.pending_tooth_edits or self.pending_cut_strokes:
            return True
        if self._catalog_pair_ids is not None and self._saved_pair_signature is not None:
            return self._pair_signature() != self._saved_pair_signature
        if self._catalog_pair_ids or self._pair_save_target() is not None:
            return self._pair_revision != self._saved_pair_revision or (
                self._catalog_pair_ids is None and bool(self.printable_undo)
            )
        if self.active_batch_review is not None:
            return self._has_unsaved_batch_edit()
        if self.current_stage_name == "Loaded scan":
            return bool(self.failed_source_dirty or (self.edit_undo and self.source_mesh is not self._saved_document_mesh))
        baseline = self.printable_baseline[0] if self.printable_baseline else None
        return bool(self.result is not None and (self.printable_undo or
                    (self._saved_document_mesh is not None and self._saved_document_mesh is not baseline))
                    and self.result.final_mesh is not self._saved_document_mesh)

    def _confirm_document_change(self, proceed, title="Open document"):
        if not self._document_has_changes():
            proceed()
            return
        answer = QMessageBox.question(
            self, self._t(title), self._t('Save the current document before switching?'),
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if answer == QMessageBox.StandardButton.Save:
            self._save_current_document(on_saved=proceed)
        elif answer == QMessageBox.StandardButton.Discard:
            proceed()

    @Slot()
    def _save_current_document(self, *, on_saved=None):
        if self.busy or getattr(self, "_reference_task", None) is not None:
            self.statusBar().showMessage(self._t('Wait for the current operation to finish before saving.'), 5000)
            return
        if self._tooth_editor is not None:
            self._show_tooth_panel()
            self.statusBar().showMessage(self._t('Accept or cancel the tooth edit before saving.'), 6500)
            return
        if dialog := getattr(self, "_reference_transform_dialog", None):
            dialog.accept()
        if self._catalog_pair_ids is not None or self._pair_save_target() is not None:
            self._save_reference_workspace(on_saved=on_saved)
            return
        if self.active_batch_review is not None:
            if self._save_active_batch_edit():
                self._saved_layer_revision = self._layer_revision
                self._update_unsaved_indicator()
                self.statusBar().showMessage("SAVED · טיוטת Batch נשמרה.", 7000)
                if on_saved is not None:
                    on_saved()
            return
        scan = self.source_mesh if self.current_stage_name == "Loaded scan" else None
        mesh = scan if scan is not None else self.result.final_mesh if self.result else None
        if mesh is None:
            return
        suggested = (self.source_path.with_name(self.source_path.stem + "_edited.stl")
                     if self.source_path else Path("model.stl"))
        target, _ = QFileDialog.getSaveFileName(self, self._t('Save document'), str(suggested), "STL (*.stl)")
        if not target:
            return
        try:
            if scan is not None and self.active_face_mask is not None:
                vertices, faces, active = self._scan_geometry()
                data = trimesh.Trimesh(vertices, faces[active], process=False).export(file_type="stl")
            else:
                data = mesh.export(file_type="stl")
                if scan is None:
                    validate_final_stl(BytesIO(data), mesh.metadata.get("model_type"))
            Path(target).write_bytes(data)
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.warning(self, self._t('Save document'), str(error))
            return
        self._saved_document_mesh = mesh
        self._saved_layer_revision = self._layer_revision
        self._update_unsaved_indicator()
        self.statusBar().showMessage("SAVED · המסמך נשמר.", 7000)
        if on_saved is not None:
            on_saved()

    def _clear_workspace_references(self):
        self._layer_undo.clear()
        self._layer_redo.clear()
        self._layer_revision = self._saved_layer_revision = None
        self._catalog_pair_ids = None
        self._catalog_pair_meshes.clear()
        self._saved_pair_signature = None
        self._pair_revision = self._saved_pair_revision = 0
        self._displayed_catalog_pair = None
        for dialog_name in ("_reference_transform_dialog", "_reference_opening_dialog", "_connector_engraving_dialog"):
            dialog = getattr(self, dialog_name, None)
            if dialog is not None:
                dialog.reject()
        self._articulator_placement = None
        self.articulator_hint.hide()
        for key in self.reference_models:
            self.plotter.remove_actor(key, render=False)
            self.jaw_opacity.pop(key, None)
        self._remove_connector_halves()
        self.reference_models.clear()
        self._model_layer_ranks = {None: 0}
        self.reference_export_meshes.clear()
        self._jaw_edit_states.clear()
        self._hidden_crown_previews.clear()
        self.hidden_jaws.clear()
        self.articulator_key = self.active_reference = None
        self._model_position_key = None
        self.view_cube.frame = np.eye(3)
        self._set_jaw_visible(None, True)
        self.reference_rotate.setEnabled(False)
        self._refresh_reference_panel()

    def _add_catalog_references(self, entries):
        from .occlusion_view import load_scan_for_comparison, source_to_printable

        current = self.current_preview_mesh

        def load():
            meshes = [load_scan_for_comparison(BytesIO(self.catalog.read_stl(entry))) for entry in entries]
            for entry, mesh in zip(entries, meshes, strict=True):
                mesh.metadata.update(catalog_jaw=entry["jaw"], pair_source=entry["source"],
                                     catalog_model_id=entry["id"], catalog_patient=entry["patient"],
                                     model_type=entry["model_type"])
                if entry.get("engraving_geometry"):
                    mesh.metadata.update(json.loads(entry["engraving_geometry"]))
            matrices = [np.eye(4) for _ in entries]
            aligned = len(entries) == 1
            if len(entries) == 2:
                upper, lower = entries
                pose = self.catalog.jaw_pair_pose(upper["id"], lower["id"])
                if pose is None and all(entry["source"] and Path(entry["source"]).is_file() for entry in entries):
                    try:
                        upper_frame, lower_frame = (
                            source_to_printable(load_scan_for_comparison(entry["source"]), mesh)
                            for entry, mesh in zip(entries, meshes, strict=True)
                        )
                        pose = upper_frame @ np.linalg.inv(lower_frame)
                    except (OSError, ValueError, RuntimeError, np.linalg.LinAlgError):
                        logging.getLogger(__name__).info("Could not align the added catalog pair", exc_info=True)
                if pose is not None:
                    matrices[1] = np.asarray(pose, dtype=float)
                    aligned = True
            return [(mesh, _model_preview(mesh), matrix) for mesh, matrix in zip(meshes, matrices, strict=True)], aligned

        def show(result):
            if self.current_preview_mesh is not current:
                return
            models, aligned = result
            for entry, (mesh, surface, matrix) in zip(entries, models, strict=True):
                self._store_reference_surface(entry["filename"], surface, matrix, mesh=mesh)
            self._refresh_pair_view(added=True)
            self._refresh_reference_panel()
            self.plotter.render()
            if not aligned:
                self.statusBar().showMessage("שתי הלסתות נוספו. המנח היחסי שלהן לא אומת.", 9000)

        self._run_reference_task("טוען מודלים מהקטלוג…", load, show)

    def _store_reference_surface(self, filename, surface, matrix, *, mesh=None):
        self.reference_serial += 1
        self.active_reference = f"reference_stl_{self.reference_serial}"
        self._model_layer_ranks[self.active_reference] = self.reference_serial
        self.reference_models[self.active_reference] = (f"{self.reference_serial} · {filename}", surface, matrix)
        if mesh is not None:
            self.reference_export_meshes[self.active_reference] = mesh
        self.reference_rotate.setEnabled(True)
        self._draw_reference_stl()

    def _add_articulator(self):
        from .occlusion_view import load_scan_for_comparison

        if self.current_stage_name != "Printable model" or not any(
                key != self.articulator_key for key in self.reference_export_meshes):
            self.statusBar().showMessage("פתח שני מודלים להדפסה לפני הוספת המחבר.", 7000)
            return
        if self.articulator_key in self.reference_models:
            self.statusBar().showMessage("המחבר כבר מוצג. אפשר למקם אותו עם הגיזמו.", 6000)
            return
        if not self._select_reference(exclude=self.articulator_key):
            return
        partner_key = self.active_reference
        path = Path(__file__).resolve().parents[1] / "Articulator.stl"
        if not path.is_file():
            chosen, _ = QFileDialog.getOpenFileName(self, "בחר Articulator STL", "", "STL (*.stl)")
            if not chosen:
                return
            path = Path(chosen)

        def load():
            mesh = load_scan_for_comparison(path)
            return mesh, _model_preview(mesh)

        def show(result):
            mesh, surface = result
            self._articulator_placement = (self.current_preview_mesh, path.name, mesh, surface, [], partner_key)
            self.plotter.remove_actor("articulator_anchors", render=False)
            self.articulator_hint.setText("Articulator 1/2 · From behind: Shift+click the left end of the main jaw base.")
            self.articulator_hint.show()

        self._run_reference_task("טוען את המחבר…", load, show)

    def _place_articulator(self, position):
        from .articulator import connector_placement

        target, name, mesh, surface, anchors, partner_key = self._articulator_placement
        if target is not self.current_preview_mesh:
            self._articulator_placement = None
            self.articulator_hint.hide()
            self.statusBar().clearMessage()
            return
        from vtkmodules.vtkRenderingCore import vtkCellPicker

        picker = vtkCellPicker()
        picker.PickFromListOn()
        actors = [self.mesh_actor]
        actors = [actor for actor in actors if actor is not None]
        for actor in actors:
            picker.AddPickList(actor)
        pickable = [actor.GetPickable() for actor in actors]
        try:
            for actor in actors:
                actor.PickableOn()
            hit = picker.Pick(*self._event_to_display(position), 0., self.plotter.renderer)
        finally:
            for actor, enabled in zip(actors, pickable, strict=True):
                actor.SetPickable(enabled)
        if not hit:
            return
        point = np.asarray(picker.GetPickPosition())
        self.plotter.add_points(np.asarray([*anchors, point]), name="articulator_anchors", color="#ff5260",
                                point_size=14, render_points_as_spheres=True, pickable=False,
                                reset_camera=False)
        if not anchors:
            anchors.append(point)
            self.articulator_hint.setText("Articulator 2/2 · Shift+click the right end of the same base. Choose a point at a similar height.")
            return
        partner = self.plotter.renderer.actors.get(partner_key)
        if partner is None:
            self._articulator_placement = None
            self.articulator_hint.hide()
            self.plotter.remove_actor("articulator_anchors")
            return
        centers = [self.mesh_actor.GetCenter(), partner.GetCenter()]
        pair_view = self._pair_view_bounds()
        up = pair_view[0][:, 2] if pair_view is not None else self.view_cube.frame[:, 2]
        jaw_vertices = [trimesh.transform_points(actor.mapper.dataset.points, actor.user_matrix)
                        for actor in (self.mesh_actor, partner)]
        try:
            matrix = connector_placement(mesh, [anchors[0], point], centers, jaw_vertices=jaw_vertices, up=up)
        except ValueError as error:
            self.articulator_hint.setText(str(error))
            return
        self._articulator_placement = None
        self.articulator_hint.hide()
        self.plotter.remove_actor("articulator_anchors", render=False)
        dialog = getattr(self, "_reference_transform_dialog", None)
        if dialog is not None:
            dialog.reject()
        self._store_reference_surface(name, surface, matrix, mesh=mesh)
        self.articulator_key = self.active_reference
        self._draw_connector_halves()
        self._refresh_reference_panel()
        self._mark_catalog_pair_changed()
        self._rotate_reference_stl(key=self.articulator_key)
        self.statusBar().showMessage("כוון את המחבר עם הגיזמו עד שכל חצי חופף ללסת שלו.", 9000)

    def _mark_catalog_pair_changed(self, *_args):
        if self._catalog_pair_ids is not None or self._pair_save_target() is not None:
            self._pair_revision += 1
        self._update_unsaved_indicator()

    def _pair_save_target(self):
        if self.result is None or self.result.final_mesh is None:
            return None
        main = self.result.final_mesh
        role = self._export_jaw_name(main, self.source_path)
        opposite = {"upper": "lower", "lower": "upper"}.get(role)
        if opposite is None:
            return None
        partner_id = None if self._catalog_pair_ids is None else self._catalog_pair_ids[role == "upper"]
        matches = [key for key, mesh in self.reference_export_meshes.items()
                   if self._export_jaw_name(mesh, mesh.metadata.get("pair_source")) == opposite]
        linked = [key for key in matches if partner_id is not None
                  and self.reference_export_meshes[key].metadata.get("catalog_model_id") == partner_id]
        candidates = linked or matches
        return (role, opposite, candidates[0]) if len(candidates) == 1 else None

    def _pair_signature(self):
        target = self._pair_save_target()
        if target is None:
            return None
        role, _, key = target
        partner_to_main = self.reference_models[key][2]
        main_to_upper = np.eye(4) if role == "upper" else np.linalg.inv(partner_to_main)
        lower_to_upper = partner_to_main if role == "upper" else main_to_upper
        actors = (None, key) if role == "upper" else (key, None)
        main = self.result.final_mesh
        partner = self.reference_export_meshes[key]
        upper, lower = (main, partner) if role == "upper" else (partner, main)
        def display_signature(actor_key):
            return self.jaw_opacity.get(actor_key, 1.), actor_key not in self.hidden_jaws

        connector = self.reference_export_meshes.get(self.articulator_key)
        connector_signature = None
        if connector is not None:
            pose = main_to_upper @ self.reference_models[self.articulator_key][2]
            connector_signature = (id(connector), tuple(np.round(pose, 8).ravel()),
                                   display_signature("connector_half_0"), display_signature("connector_half_1"))
        return (id(upper), id(lower), tuple(np.round(lower_to_upper, 8).ravel()),
                *(display_signature(key) for key in actors), connector_signature)

    def _save_reference_workspace(self, *, on_saved=None):
        if self.busy or getattr(self, "_reference_task", None) is not None:
            self.statusBar().showMessage(self._t('Wait for the current operation to finish before saving.'), 5000)
            return
        target = self._pair_save_target()
        if target is None:
            QMessageBox.warning(self, self._t('Save pair'), self._t('Both upper and lower printable jaws must be loaded to save the pair.'))
            return
        role, opposite, key = target
        main = self.result.final_mesh
        partner = self.reference_export_meshes[key]
        pose = self.reference_models[key][2].copy()
        upper_pose = np.eye(4) if role == "upper" else np.linalg.inv(pose)
        connector = self.reference_export_meshes.get(self.articulator_key)
        settings = {"opacity": {role: self.jaw_opacity.get(None, 1.), opposite: self.jaw_opacity.get(key, 1.)},
                    "hidden": [jaw for jaw, item in ((role, None), (opposite, key)) if item in self.hidden_jaws]}
        if connector is not None:
            settings["connector_pose"] = (upper_pose @ self.reference_models[self.articulator_key][2]).tolist()
            settings["connector_engraved"] = bool(connector.metadata.get("connector_engraved"))
            settings["connector_engraving_options"] = connector.metadata.get("connector_engraving_options", {})
            settings["connector_halves"] = [
                (f"connector_half_{i}" not in self.hidden_jaws, self.jaw_opacity.get(f"connector_half_{i}", 1.))
                for i in range(2)
            ]

        revision = self._pair_revision
        layer_revision = self._layer_revision
        signature = self._pair_signature()
        previous = self._catalog_pair_meshes.copy()
        ids = dict(zip(("upper", "lower"), self._catalog_pair_ids, strict=True)) if self._catalog_pair_ids else {}
        items = ((role, main, self.source_path), (opposite, partner, partner.metadata.get("pair_source")))
        batch_item = self.active_batch_review[1] if self.active_batch_review is not None else None
        if batch_item is not None and batch_item.catalog_id:
            ids.setdefault(role, batch_item.catalog_id)
        for jaw, mesh, _ in items:
            if model_id := mesh.metadata.get("catalog_model_id"):
                ids.setdefault(jaw, model_id)
        patient = self._export_patient_name(main)

        def save():
            updates = []
            with TemporaryDirectory() as folder:
                for jaw, mesh, source in items:
                    model_id = ids.get(jaw)
                    if model_id is not None and previous.get(model_id) is mesh:
                        continue
                    data = mesh.export(file_type="stl")
                    model_type = mesh.metadata.get("model_type")
                    geometry = engraving_geometry(mesh)
                    if model_id is None:
                        if not source:
                            raise ValueError("חסר מקור לאחת הלסתות. פתח אותה מהקטלוג או מקובץ STL.")
                        file = Path(folder) / f"{patient}_{jaw.upper()}.stl"
                        file.write_bytes(data)
                        item = BatchItem(str(source), model_type=model_type, engraving_geometry=geometry)
                        ids[jaw] = self.catalog.archive(item, file, jaw_override=jaw)
                    else:
                        updates.append((model_id, data, model_type, geometry))
            base = connector.metadata.get("connector_engraving_base") if connector is not None else None
            workspace = (settings, connector.export(file_type="stl") if connector is not None else None,
                         base.export(file_type="stl") if base is not None else None)
            self.catalog.update_pair_workspace(ids["upper"], ids["lower"],
                                               (pose if role == "upper" else upper_pose).tolist(), workspace, updates)
            return ids

        def saved(identifiers):
            self._catalog_pair_ids = identifiers["upper"], identifiers["lower"]
            self._catalog_pair_meshes = {identifiers[jaw]: mesh for jaw, mesh, _ in items}
            for jaw, mesh, _ in items:
                mesh.metadata.update(catalog_model_id=identifiers[jaw], catalog_jaw=jaw)
            self._saved_pair_revision = revision
            self._saved_pair_signature = signature
            self._saved_document_mesh = main
            self._saved_layer_revision = layer_revision
            self._update_unsaved_indicator()
            self.statusBar().showMessage("SAVED · הזוג נשמר בקטלוג.", 7000)
            if on_saved is not None and not self._document_has_changes():
                on_saved()

        self._run_reference_task("שומר שינויים בזוג…", save, saved)

    def _engrave_reference_connector(self):
        from .articulator import engrave_connector

        key = self.articulator_key
        if key not in self.reference_export_meshes:
            self.statusBar().showMessage(self._t('Add the articulator before engraving a name.'), 6000)
            return
        if existing := getattr(self, "_connector_engraving_dialog", None):
            existing.raise_()
            return
        mesh = self.reference_export_meshes[key]
        if getattr(self, "_reference_opening_dialog", None) is not None:
            self._reference_opening_dialog.reject()
        self._connector_engraving_dialog = dialog = QDialog(self)
        dialog.setWindowTitle(self._t('Articulator engraving'))
        form = QFormLayout(dialog)
        name = QLineEdit()
        height, depth = (QDoubleSpinBox(dialog) for _ in range(2))
        for field, limits in ((height, (1.05, 100.)), (depth, (.01, 10.))):
            field.setRange(*limits)
            field.setSuffix(" mm")
        font = QFontComboBox()
        autofit = QCheckBox()
        half = QComboBox()
        half.addItems([self._t("Upper"), self._t("Lower")])
        for label, field in (("טקסט", name), ("גובה", height), ("עומק", depth),
                             ("גופן", font), ("התאמה לדופן", autofit), ("חצי המחבר", half)):
            form.addRow(label, field)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        preview_btn = buttons.addButton(self._t('Preview'), QDialogButtonBox.ButtonRole.ActionRole)
        apply_btn = buttons.addButton(self._t('Apply'), QDialogButtonBox.ButtonRole.ActionRole)
        remove_btn = buttons.addButton(self._t('Remove engraving from this half'), QDialogButtonBox.ButtonRole.ActionRole)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        base = mesh.metadata.get("connector_engraving_base", mesh)
        states = mesh.metadata.get("connector_engraving_options", {})
        preview = None

        def selected_index():
            upper = self._connector_upper_index()
            return upper if half.currentIndex() == 0 else 1 - upper

        def set_fields():
            state = states.get(str(selected_index()), {})
            name.setText(state.get("text", self._engraving_text()))
            height.setValue(state.get("text_height", self.engraving_height.value()))
            depth.setValue(state.get("depth", self.engraving_depth.value()))
            font.setCurrentFont(QFont(state.get("font", self.engraving_font.currentFont().family())))
            autofit.setChecked(state.get("autofit", True))
            remove_btn.setEnabled(base is not mesh)

        def restore_preview():
            if self.reference_export_meshes.get(key) is mesh:
                self._draw_reference_stl()
                for index, (_, surface) in enumerate(self._connector_parts()):
                    actor = self.plotter.renderer.actors.get(f"connector_half_{index}")
                    if actor is not None:
                        actor.mapper.dataset = surface
                self.plotter.render()

        def choose_half():
            restore_preview()
            set_fields()

        def process(*, apply=False, remove=False):
            nonlocal preview
            if self.reference_export_meshes.get(key) is not mesh or getattr(self, "_reference_task", None) is not None:
                return
            index = selected_index()
            text = "" if remove else name.text().strip()
            if not text and not remove:
                return
            options = dict(text_height=height.value(), depth=depth.value(), font=font.currentFont().family(),
                           autofit=autofit.isChecked())
            signature = index, text, options

            def work():
                edited = engrave_connector(mesh, text, base=base, upper_half=index == 0, **options)
                updated = dict(states)
                if text:
                    updated[str(index)] = dict(options, text=text)
                else:
                    updated.pop(str(index), None)
                engraved = bool(updated) or abs(float(edited.volume - base.volume)) > 1e-6
                edited.metadata["connector_engraved"] = engraved
                edited.metadata["connector_engraving_options"] = updated
                if engraved:
                    edited.metadata["connector_engraving_base"] = base
                parts = sorted(edited.split(only_watertight=False), key=lambda part: part.center_mass[2], reverse=True)
                return edited, _model_preview(edited), [_model_preview(part) for part in parts]

            def show(result):
                nonlocal preview
                if self._connector_engraving_dialog is not dialog or self.reference_export_meshes.get(key) is not mesh:
                    return
                edited, surface, halves = result
                if apply:
                    label, _, matrix = self.reference_models[key]
                    self.reference_export_meshes[key] = edited
                    self.reference_models[key] = label, surface, matrix
                    for actor_key in (key, "connector_half_0", "connector_half_1"):
                        self.plotter.remove_actor(actor_key, render=False)
                    self._draw_reference_stl()
                    self._mark_catalog_pair_changed()
                    dialog.accept()
                elif selected_index() == index:
                    preview = signature, result
                    for i, part in enumerate(halves):
                        actor = self.plotter.renderer.actors.get(f"connector_half_{i}")
                        if actor is not None:
                            actor.mapper.dataset = part
                            if i == index:
                                actor.VisibilityOn()
                self.plotter.render()

            if preview and preview[0] == signature:
                show(preview[1])
            else:
                self._run_reference_task("מכין חריטה על המחבר…", work, show)

        def finish():
            self._connector_engraving_dialog = None
            restore_preview()

        half.currentIndexChanged.connect(choose_half)
        preview_btn.clicked.connect(lambda: process())
        apply_btn.clicked.connect(lambda: process(apply=True))
        remove_btn.clicked.connect(lambda: process(apply=True, remove=True))
        dialog.finished.connect(finish)
        dialog.finished.connect(dialog.deleteLater)
        set_fields()
        self._place_side_panel(dialog)
        dialog.show()

    def _export_reference_pair(self, *, common_frame, with_articulator):
        from .articulator import export_pair_geometry

        if self.current_stage_name != "Printable model" or self.result is None:
            QMessageBox.information(self, self._t('Export pair'), "פתח מודל להדפסה לפני ייצוא זוג.")
            return
        if not self._select_reference(exclude=self.articulator_key):
            return
        partner = self.reference_export_meshes.get(self.active_reference)
        if partner is None:
            QMessageBox.information(self, self._t('Export pair'), "טען את הלסת השנייה כמודל להדפסה.")
            return
        main = self.result.final_mesh.copy()
        main_jaw = self._export_jaw_name(main, self.source_path)
        partner_jaw = partner.metadata.get("catalog_jaw")
        if main_jaw is None and partner_jaw in ("upper", "lower"):
            main_jaw = "lower" if partner_jaw == "upper" else "upper"
        if main_jaw is None:
            role, accepted = QInputDialog.getItem(self, self._t('Export pair'), "סוג הלסת הראשית", ["UPPER", "LOWER"], editable=False)
            if not accepted:
                return
            main_jaw = role.lower()
        opposite = "lower" if main_jaw == "upper" else "upper"
        folder = QFileDialog.getExistingDirectory(self, self._t('Choose export folder for the pair'))
        if not folder:
            return
        patient = self._export_patient_name(main)
        suffix = "_ARTICULATE" if with_articulator else ""
        outputs = [Path(folder) / f"{patient}_{role.upper()}{suffix}.stl" for role in (main_jaw, opposite)]
        if any(path.exists() for path in outputs):
            QMessageBox.warning(self, self._t('Export pair'), "קובצי היעד כבר קיימים. בחר שם זוג אחר.")
            return
        second = partner.copy()
        partner_pose = self.reference_models[self.active_reference][2]
        if common_frame or with_articulator:
            second.apply_transform(partner_pose)
        connector = None
        if with_articulator:
            connector = self.reference_export_meshes[self.articulator_key].copy()
            connector_pose = self.reference_models[self.articulator_key][2].copy()

        def write_pair(data):
            for path, content in zip(outputs, data, strict=True):
                with path.open("xb") as stream:
                    stream.write(content)
            self.statusBar().showMessage("שני קובצי הלסתות נשמרו.", 7000)

        output_transform = np.linalg.inv(partner_pose) if with_articulator and not common_frame else None

        def build_export():
            part = connector
            if part is not None:
                part.apply_transform(connector_pose)
            return export_pair_geometry(main, second, part, partner_output_transform=output_transform)

        self._run_reference_task("בודק ומכין את הזוג להדפסה…",
                                 build_export, write_pair)

    def _export_file_stem(self, patient, jaw, model_type="", date=None, source=""):
        from .export_naming import render_name

        template = self.settings_store.value("export_name_template", "{patient}_{jaw}", type=str)
        return render_name(template, patient=patient, jaw=jaw, date=date, model_type=model_type, source=source)

    def _batch_export_stem(self, item):
        patient, date, jaw, _ = scan_details(item.source)
        patient = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", patient).strip(" .") or "model"
        return self._export_file_stem(patient, jaw, getattr(item, "model_type", ""), date, item.source)

    def _show_export_settings(self):
        from .export_naming import DEFAULT_TEMPLATE, render_name

        dialog = QDialog(self)
        dialog.setWindowTitle(self._t("Export settings"))
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(self._t(
            "File name template for exported models. Tokens: {patient} {date} {jaw} {type} {source}")))
        field = QLineEdit(self.settings_store.value("export_name_template", DEFAULT_TEMPLATE, type=str))
        layout.addWidget(field)
        preview = QLabel()
        layout.addWidget(preview)

        def refresh():
            preview.setText(self._t("Example: ") + render_name(
                field.text(), patient="Cohen Dana", jaw="upper", date="2026-12-09", model_type="Hollow") + ".stl")

        field.textChanged.connect(refresh)
        refresh()
        reset = QPushButton(self._t("Reset to default"))
        reset.clicked.connect(lambda: field.setText(DEFAULT_TEMPLATE))
        layout.addWidget(reset, 0, Qt.AlignmentFlag.AlignLeft)
        from .slicer import installed_slicers

        layout.addWidget(QLabel(self._t("Slicer to open exported models in (the Slicer checkbox next to All ready):")))
        slicer_box = QComboBox()
        slicer_box.addItem(self._t("Automatic (first installed)"), "")
        for label, exe in installed_slicers():
            slicer_box.addItem(f"{label}", str(exe))
        saved = self.settings_store.value("slicer_path", "", type=str)
        if saved and slicer_box.findData(saved) < 0:
            slicer_box.addItem(Path(saved).stem, saved)
        slicer_box.setCurrentIndex(max(0, slicer_box.findData(saved)))
        browse = QPushButton(self._t("Browse for a slicer…"))

        def choose_slicer():
            chosen, _ = QFileDialog.getOpenFileName(dialog, self._t("Choose the slicer program"), "", "Programs (*.exe)")
            if chosen:
                if slicer_box.findData(chosen) < 0:
                    slicer_box.addItem(Path(chosen).stem, chosen)
                slicer_box.setCurrentIndex(slicer_box.findData(chosen))

        browse.clicked.connect(choose_slicer)
        row = QHBoxLayout()
        row.addWidget(slicer_box, 1)
        row.addWidget(browse)
        layout.addLayout(row)
        auto_export = QCheckBox(self._t("After a Batch or Folder Watch run, export the models that need no review automatically"))
        auto_export.setToolTip(self._t("Uses the export folder and file naming above. With the Slicer checkbox on, "
                                       "the slicer opens too, but only while the window is visible."))
        auto_export.setChecked(self.settings_store.value("auto_export_after_batch", False, type=bool))
        layout.addWidget(auto_export)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.settings_store.setValue("auto_export_after_batch", auto_export.isChecked())
            self.settings_store.setValue("export_name_template", field.text().strip() or DEFAULT_TEMPLATE)
            self.settings_store.setValue("slicer_path", slicer_box.currentData() or "")

    def _export_patient_name(self, mesh):
        patient = mesh.metadata.get("catalog_patient") or (scan_details(self.source_path)[0] if self.source_path else "")
        return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", patient).strip(" .") or "model"

    def _export_jaw_name(self, mesh, source):
        jaw = mesh.metadata.get("catalog_jaw")
        if jaw or not source:
            return jaw
        jaw = scan_details(source)[2]
        if jaw is not None:
            return jaw
        # Printable exports can use "_UPPER" or "_LOWER" instead of "upperjaw".
        match = re.search(r"[_ -](upper|lower)(?:[_ -](?:articulate|edited|hollow|printable))*$",
                          Path(source).stem, re.IGNORECASE)
        return match[1].lower() if match else None

    def _choose_batch_reference(self):
        run = self.active_batch_review[0] if self.active_batch_review else self.batch_result
        if run is None:
            self.statusBar().showMessage("אין Batch פתוח.", 5000)
            return None
        scale = float((run.settings or {}).get("model_scale_percent", 100.)) / 100.
        main = next((item for item in run.items if self.source_path == Path(item.source)), None)
        paths = {f"{index + 1} · {Path(item.source).name}": (run.folder / item.artifact, Path(item.source), scale, main, item)
                 for index, item in enumerate(run.items)
                 if item.artifact and (run.folder / item.artifact).is_file() and Path(item.source).is_file()}
        if not paths:
            self.statusBar().showMessage("אין סריקות מקור זמינות בהרצה הזו.", 5000)
            return None
        label, accepted = QInputDialog.getItem(self, self._t('Batch'), "בחר מודל", list(paths), editable=False)
        return paths[label] if accepted else None

    def _rotate_reference_stl(self, *, key=None):
        if self.busy or self.mesh_actor is None:
            return
        if self._tooth_editor is not None:
            self._show_tooth_panel()
            return
        if getattr(self, "_reference_transform_dialog", None) is not None:
            self._reference_transform_dialog.raise_()
            return
        target = self._model_position_key if key is None else key
        if target is None and (self.current_stage_name != "Printable model" or not self.reference_models):
            self.statusBar().showMessage(self._t('Select a printable model before positioning it in a pair.'), 5000)
            return
        if target is not None and target not in self.reference_models:
            return
        if dialog := getattr(self, "_reference_opening_dialog", None):
            dialog.reject()
        self._set_edit_tool(None)
        self._model_position_key = target
        self._position_editor_target = target
        actor = self._position_actor()
        if actor is None:
            return
        self._refresh_reference_panel()
        dialog = QDialog(self)
        dialog.setWindowTitle("מיקום מודל")
        form = QFormLayout(dialog)
        original = actor.user_matrix.copy()
        mode = QComboBox()
        for option in ("All", "Move", "Rotate", "Scale"):
            mode.addItem(self._t(option), option)
        form.addRow(self._t('Gizmo'), mode)
        flip_row = QHBoxLayout()
        for axis, label in enumerate(("X", "Y")):
            button = QPushButton(f"Flip {label} 180°")
            button.clicked.connect(lambda _checked=False, coordinate=axis: self._flip_position_model(coordinate))
            flip_row.addWidget(button)
        form.addRow(flip_row)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)

        def finish(result):
            self._reference_transform_dialog = None
            self._close_reference_gizmo()
            if result != QDialog.DialogCode.Accepted:
                self._apply_position_matrix(original)
            elif not np.allclose(actor.user_matrix, original):
                if target is None:
                    self._rebase_primary_position(original, actor.user_matrix)
                self._mark_catalog_pair_changed()
                self._refresh_pair_view()
            self.plotter.render()

        self._reference_transform_dialog = dialog
        self._reference_gizmo_mode = mode
        mode.currentTextChanged.connect(self._show_reference_gizmo)
        dialog.finished.connect(finish)
        dialog.finished.connect(dialog.deleteLater)
        self._show_reference_gizmo()
        self._place_side_panel(dialog)
        dialog.show()

    def _position_actor(self):
        target = self._position_editor_target
        return self.mesh_actor if target is None else self.plotter.renderer.actors.get(target)

    def _close_reference_gizmo(self):
        gizmo = getattr(self, "_reference_gizmo", None)
        if gizmo is not None:
            gizmo.close()
            self._reference_gizmo = None

    def _show_reference_gizmo(self):
        from .crown_gizmo import CrownGizmo

        self._close_reference_gizmo()
        actor = self._position_actor()
        if actor is not None and getattr(self, "_reference_transform_dialog", None) is not None:
            self._reference_gizmo = CrownGizmo(self.plotter, actor, size_factor=.24, max_size=15.)
            self._reference_gizmo.mode = self._reference_gizmo_mode.currentData()
            self._reference_gizmo.draw()
            self.plotter.render()

    def _flip_position_model(self, axis):
        actor = self._position_actor()
        if actor is None:
            return
        center = np.asarray(actor.GetBounds()).reshape(3, 2).mean(axis=1)
        flip = trimesh.transformations.rotation_matrix(np.pi, np.eye(3)[axis], point=center)
        self._apply_position_matrix(flip @ actor.user_matrix)
        self._show_reference_gizmo()

    def _apply_position_matrix(self, matrix):
        key = self._position_editor_target
        if key is None:
            self.plotter.remove_actor("jaw_contacts", render=False)
            self.mesh_actor.user_matrix = matrix
        elif key in self.reference_models:
            self._set_reference_matrix(matrix, key=key)

    def _rebase_primary_position(self, original, edited):
        # Return the editable mesh to its print coordinates while preserving the new relative pose.
        shift = original @ np.linalg.inv(edited)
        for key, (_, _, active) in tuple(self.reference_models.items()):
            self._set_reference_matrix(shift @ active, key=key)
        self.mesh_actor.user_matrix = original
        if self.reference_models:
            position, focus, up = self.plotter.camera_position
            position, focus = trimesh.transform_points([position, focus], shift)
            self.plotter.camera_position = (position, focus, shift[:3, :3] @ up)

    def _set_reference_matrix(self, matrix, *, key=None):
        key = self.active_reference if key is None else key
        self.plotter.remove_actor("jaw_contacts", render=False)
        name, surface, _ = self.reference_models[key]
        self.reference_models[key] = (name, surface, matrix)
        actor = self.plotter.renderer.actors.get(key)
        if actor is not None:
            actor.user_matrix = matrix
        if key == self.articulator_key:
            self._draw_connector_halves()

    def _remove_connector_halves(self):
        for index in (0, 1):
            key = f"connector_half_{index}"
            self.plotter.remove_actor(key, render=False)
            self.hidden_jaws.discard(key)
            self.jaw_opacity.pop(key, None)

    def _connector_parts(self):
        mesh = self.reference_export_meshes.get(self.articulator_key)
        if mesh is None:
            return ()
        cached = getattr(self, "_connector_parts_cache", None)
        if cached is None or cached[0] is not mesh:
            parts = sorted(mesh.split(only_watertight=False), key=lambda part: part.center_mass[2], reverse=True)
            cached = self._connector_parts_cache = mesh, [(part, _model_preview(part)) for part in parts]
        return cached[1]

    def _connector_upper_index(self):
        parts = self._connector_parts()
        if len(parts) != 2:
            return 0
        pose = self.reference_models[self.articulator_key][2]
        centers = trimesh.transform_points([part.center_mass for part, _ in parts], pose)
        pair = self._pair_view_bounds()
        up = pair[0][:, 2] if pair is not None else np.array([0., 0., 1.])
        return int(np.argmax(centers @ up))

    def _draw_connector_halves(self):
        parts = self._connector_parts()
        if len(parts) != 2:
            return
        matrix = self.reference_models[self.articulator_key][2]
        master = self.plotter.renderer.actors.get(self.articulator_key)
        master.VisibilityOff()
        for index, (_, surface) in enumerate(parts):
            key = f"connector_half_{index}"
            actor = self.plotter.renderer.actors.get(key)
            if actor is None:
                actor = self.plotter.add_mesh(surface, name=key, color=master.prop.color, pickable=False,
                                              reset_camera=False, render=False)
            actor.user_matrix = matrix
            actor.SetVisibility(key not in self.hidden_jaws)
            actor.prop.opacity = self.jaw_opacity.get(key, 1.)

    def _draw_reference_stl(self):
        colors = ("#f1ae67", "#78c6a2", "#8db5ff", "#db9acb")
        for index, (key, (_, surface, matrix)) in enumerate(self.reference_models.items()):
            if key not in self.plotter.renderer.actors:
                actor = self.plotter.add_mesh(surface, name=key, color=colors[index % len(colors)],
                                              opacity=self.jaw_opacity.get(key, 1.), pickable=False, reset_camera=False, render=False)
                actor.user_matrix = matrix
                actor.SetVisibility(key not in self.hidden_jaws)
        self._draw_connector_halves()
        if getattr(self, "_reference_transform_dialog", None) is not None:
            self._show_reference_gizmo()
        self._apply_reference_colors()

    def _select_reference(self, *, exclude=None):
        choices = {name: key for key, (name, _, _) in self.reference_models.items() if key != exclude}
        if not choices:
            return False
        if len(choices) == 1:
            self.active_reference = next(iter(choices.values()))
            return True
        labels = list(choices)
        current = next((index for index, label in enumerate(labels)
                        if choices[label] == self.active_reference), 0)
        label, accepted = QInputDialog.getItem(self, self._t('Model Browser'), "בחר מודל", labels, current, False)
        if accepted:
            self.active_reference = choices[label]
        return accepted

    def _remove_reference_stl(self, *, key):
        if self.busy or getattr(self, "_reference_task", None) is not None:
            return
        answer = QMessageBox.question(
            self, self._t("Remove model"),
            self._t("Remove this model from the current workspace? You can restore it with Undo.")
            if key is not None else self._t("Remove the active model from the current workspace?"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if key is None:
            target = self._pair_save_target()
            if target is None:
                self._confirm_document_change(self._clear_open_model, "סגירת המודל")
                return
            partner_key = target[2]

            def remove_primary():
                original = self.current_preview_mesh
                self._edit_reference_jaw(partner_key)
                if self.current_preview_mesh is not original:
                    self._delete_reference_layer(partner_key)

            self._confirm_document_change(remove_primary, "הסרת לסת מהמסמך")
        elif key in self.reference_models:
            target = self._pair_save_target()
            if target and key == target[2]:
                self._confirm_document_change(lambda: self._delete_reference_layer(key), "הסרת לסת מהמסמך")
            else:
                self._delete_reference_layer(key)

    def _clear_open_model(self):
        self._leave_printable_tools()
        self._clear_workspace_references()
        self.result = self.source_mesh = self.original_scan_mesh = self.source_path = None
        self._saved_document_mesh = None
        self.current_preview_mesh = self.mesh_actor = None
        self.current_stage_name = ""
        self.active_batch_review = None
        self.printable_undo.clear()
        self.printable_redo.clear()
        self.process_preview_views.clear()
        self.preview_cache.clear()
        self.stage_combo.clear()
        self.file_label.setText(self._t('No scan loaded'))
        self.plotter.clear()
        self._update_edit_controls()
        self._update_batch_navigation()
        self._refresh_reference_panel()
        self.plotter.render()

    def _layer_history_mesh(self):
        return self.result.final_mesh if self.result is not None else self.source_mesh

    def _layer_history_matches(self, history):
        return bool(history and history[-1][0] is self._layer_history_mesh())

    def _reference_layer_state(self):
        return (
            self.reference_models.copy(), self.reference_export_meshes.copy(), self.articulator_key,
            self.jaw_opacity.copy(), self.hidden_jaws.copy(), self.active_reference, self._model_position_key,
            self._catalog_pair_ids, self._catalog_pair_meshes.copy(), self._pair_revision, self._layer_revision,
            self._model_layer_ranks.copy(),
        )

    def _delete_reference_layer(self, key):
        state = self._reference_layer_state()
        base = self._layer_history_mesh()
        self._layer_revision = object()
        self._layer_undo.append((base, state))
        self._layer_undo = self._layer_undo[-20:]
        self._layer_redo.clear()
        self._remove_reference_layer(key)
        self._update_edit_controls()

    def _restore_reference_layers(self, source, destination):
        if not self._layer_history_matches(source):
            return False
        base, state = source.pop()
        destination.append((base, self._reference_layer_state()))
        for field in ("_reference_transform_dialog", "_reference_opening_dialog", "_connector_engraving_dialog"):
            if dialog := getattr(self, field, None):
                dialog.reject()
        for key in (*self.reference_models, "connector_half_0", "connector_half_1", "jaw_contacts"):
            self.plotter.remove_actor(key, render=False)
        (self.reference_models, self.reference_export_meshes, self.articulator_key,
         self.jaw_opacity, self.hidden_jaws, self.active_reference, self._model_position_key,
         self._catalog_pair_ids, self._catalog_pair_meshes, self._pair_revision, self._layer_revision,
         self._model_layer_ranks) = state
        for key in tuple(self._hidden_crown_previews):
            mesh, surface, _ = self._hidden_crown_previews.pop(key)
            if key is None and mesh is self.current_preview_mesh and self.mesh_actor is not None:
                self.mesh_actor.mapper.dataset = surface
        self._set_jaw_visible(None, None not in self.hidden_jaws)
        self._set_jaw_opacity(None, self.jaw_opacity.get(None, 1.))
        self._draw_reference_stl()
        self.reference_rotate.setEnabled(bool(self.reference_models))
        self._refresh_pair_view()
        self._refresh_reference_panel()
        self._update_edit_controls()
        self.plotter.render()
        return True

    def _remove_reference_layer(self, key):
        self.plotter.remove_actor("jaw_contacts", render=False)
        for field in ("_reference_transform_dialog", "_reference_opening_dialog", "_connector_engraving_dialog"):
            if dialog := getattr(self, field, None):
                dialog.reject()
        if self._model_position_key == key:
            self._model_position_key = None
        was_partner = self._pair_save_target()
        self.reference_models.pop(key)
        self._model_layer_ranks.pop(key, None)
        self.reference_export_meshes.pop(key, None)
        self._hidden_crown_previews.pop(key, None)
        if key == self.articulator_key:
            self.articulator_key = None
            self._remove_connector_halves()
            self._mark_catalog_pair_changed()
        if was_partner and key == was_partner[2]:
            if self.articulator_key in self.reference_models:
                self._remove_reference_layer(self.articulator_key)
            self._catalog_pair_ids = None
            self._catalog_pair_meshes.clear()
            self._pair_revision = self._saved_pair_revision = 0
        self.jaw_opacity.pop(key, None)
        self.hidden_jaws.discard(key)
        self.plotter.remove_actor(key, render=False)
        self.active_reference = next(iter(self.reference_models), None)
        self.reference_rotate.setEnabled(bool(self.reference_models))
        if not self.reference_models:
            self._set_jaw_visible(None, True)
        self._refresh_pair_view()
        self._refresh_reference_panel()
        self.plotter.render()

    def _remove_crown_layer(self, key, index):
        if key is not None:
            selected = self.reference_export_meshes.get(key)
            self._edit_reference_jaw(key)
            if self.current_preview_mesh is not selected:
                return
        self._remove_added_tooth(preselected=index)

    def _add_settings_section(self, section_layout, key, title, *, expanded=False):
        header = QToolButton()
        header.setObjectName("category")
        header.setText(title)
        header.setCheckable(True)
        header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        body = QWidget()
        form = QFormLayout(body)
        form.setContentsMargins(8, 6, 8, 8)
        form.setVerticalSpacing(5)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.settings_sections[key] = header

        def set_expanded(checked):
            if checked:
                for other in self.settings_sections.values():
                    if other is not header:
                        other.setChecked(False)
            header.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)
            body.setVisible(checked)
            if checked:
                QTimer.singleShot(0, self, lambda: self.settings_scroll.ensureWidgetVisible(header, 0, 8)
                                  if header.isChecked() else None)

        section_layout.addWidget(header)
        section_layout.addWidget(body)
        header.toggled.connect(set_expanded)
        header.setChecked(expanded)
        set_expanded(expanded)
        return form

    def _choose_workspace_background(self):
        current = self.settings_store.value("workspace_background", "", type=str)
        dialog = QColorDialog(QColor(current or "#303538"), self)
        dialog.setOption(QColorDialog.ColorDialogOption.DontUseNativeDialog)
        dialog.setWindowTitle(self._t('Choose background color'))
        reset = QPushButton(self._t('Default'), dialog)
        dialog.layout().addWidget(reset)
        reset.clicked.connect(lambda: (self.settings_store.remove("workspace_background"), dialog.reject(),
                                       self._set_workspace_theme(self.gray_theme_action.isChecked())))
        if dialog.exec():
            self.settings_store.setValue("workspace_background", dialog.selectedColor().name())
            self._set_workspace_theme(self.gray_theme_action.isChecked())

    def _set_workspace_theme(self, gray):
        QApplication.instance().setStyleSheet(APP_STYLE + (GRAY_STYLE if gray else "") + click_feedback.STYLE)
        bottom, top = ("#303538", "#52575c") if gray else ("#cbd5dc", "#f7f9fa")
        custom = self.settings_store.value("workspace_background", "", type=str)
        self.plotter.set_background(custom or bottom, top=None if custom else top)
        if self.current_stage_name in self.process_preview_views:
            self._draw_process_caption()
        self._update_batch_navigation()
        self._toggle_reference_grid()
        if self.live_engraving.isChecked():
            self._schedule_engraving_preview()

    def _toggle_reference_grid(self, *_args):
        scene = self.current_preview_mesh
        if scene is None and self.current_stage_name in self.process_preview_views:
            scene = self.process_preview_views[self.current_stage_name][0]
        self._redraw_reference_grid(scene.bounds if scene is not None else None)
        self.plotter.render()

    def _redraw_reference_grid(self, bounds):
        self.plotter.remove_actor("reference_grid", render=False)
        pair_view = self._pair_view_bounds()
        if pair_view is None:
            self.view_cube.frame = np.eye(3)
        else:
            self.view_cube.frame, bounds = pair_view
        if bounds is None or not self.reference_grid_action.isChecked():
            return
        bounds = np.asarray(bounds)
        if bounds.shape == (6,):
            bounds = bounds.reshape(3, 2).T
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
            return
        span = float(np.max(bounds[1, :2] - bounds[0, :2]))
        spacing = 5 if span <= 45 else 10
        intervals = min(40, max(6, int(np.ceil(span * 1.5 / spacing))))
        center = bounds.mean(axis=0)
        center[2] = bounds[0, 2] - max(0.2, span * 0.008)
        grid = pv.Plane(center=center, i_size=intervals * spacing, j_size=intervals * spacing,
                        i_resolution=intervals, j_resolution=intervals)
        grid.points = grid.points @ self.view_cube.frame.T
        actor = self.plotter.add_mesh(
            grid, name="reference_grid", style="wireframe", color="#9ba6ad",
            opacity=0.22 if self.gray_theme_action.isChecked() else 0.28,
            line_width=1, lighting=False, pickable=False, reset_camera=False, render=False,
        )
        actor.SetUseBounds(False)

    def _restore_settings(self) -> None:
        self.gray_theme_action.setChecked(self.settings_store.value("gray_workspace", True, type=bool))
        self.reference_grid_action.setChecked(self.settings_store.value("reference_grid", True, type=bool))
        saved_model_type = str(self.settings_store.value("model_type", "Full Base"))
        saved_model_index = self.model_type.findData(saved_model_type)
        self.model_type.setCurrentIndex(max(0, saved_model_index))
        self.engrave_patient_name.setChecked(self.settings_store.value("engrave_patient_name", False, type=bool))
        saved_letter_height = self.settings_store.value("engraving_height", 1.80, type=float)
        self.engraving_height.setValue(saved_letter_height if saved_letter_height >= 1.05 else 1.80)
        self.engraving_depth.setValue(self.settings_store.value("engraving_depth", 0.30, type=float))
        self.engraving_raised.setChecked(self.settings_store.value("engraving_raised", False, type=bool))
        self.engraving_font.setCurrentFont(QFont(self.settings_store.value("engraving_font", "Arial", type=str)))
        self.engraving_forward.setValue(self.settings_store.value("engraving_forward_mm", 6.0, type=float))
        self.engraving_auto_molar.setChecked(self.settings_store.value("engraving_auto_molar", True, type=bool))
        self._engraving_position_mode_changed()
        self.engraving_gap.setValue(self.settings_store.value("engraving_gum_gap_mm", 0.15, type=float))
        self.engraving_autofit.setChecked(self.settings_store.value("engraving_autofit", True, type=bool))
        self.engraving_side.setCurrentIndex(max(0, self.engraving_side.findData(self.settings_store.value("engraving_side", "both"))))
        self.base_height.setValue(float(self.settings_store.value("base_height", 3.0)))
        self.standing_batch.setChecked(self.settings_store.value("standing_print", False, type=bool))
        self.standing_foot_engraving.setChecked(self.settings_store.value("standing_engrave_foot", False, type=bool))
        for key, widget, default in (
            ("standing_tilt_deg", self.standing_tilt, 12.0), ("standing_foot_depth_mm", self.standing_foot_depth, 10.0),
            ("standing_bar_height_mm", self.standing_bar_height, 4.0),
            ("standing_bar_thickness_mm", self.standing_bar_thickness, 4.0),
        ):
            widget.setValue(self.settings_store.value(key, default, type=float))
        self.model_scale.setValue(float(self.settings_store.value("model_scale", 100.0)))
        self.model_height.setValue(float(self.settings_store.value("model_height", 0.0)))
        self.trim_amount.setValue(float(self.settings_store.value("trim_percentile_v2", 15.0)))
        self.cut_height.setValue(float(self.settings_store.value("cut_height", 4.0)))
        self.wall_thickness.setValue(
            float(self.settings_store.value("wall_thickness", 4.0))
        )
        self.smart_cleanup.setChecked(
            str(self.settings_store.value("smart_cleanup", "true")).lower() == "true"
        )
        self.tooth_trim.setChecked(self.settings_store.value("tooth_trim", True, type=bool))
        self.gingival_margin.setValue(self.settings_store.value("gingival_margin", 5.0, type=float))
        self.auto_gingival_margin.setChecked(self.settings_store.value("auto_gingival_margin", True, type=bool))
        self.auto_approve_verified_cut.setChecked(self.settings_store.value("auto_approve_verified_cut", False, type=bool))
        self.batch_review_exceptions_only.setChecked(
            self.settings_store.value("batch_review_exceptions_only", True, type=bool)
        )
        self.tooth_gpu.setChecked(self.settings_store.value("tooth_gpu", False, type=bool))
        self.tooth_device_auto.setChecked(self.settings_store.value("tooth_device_auto", True, type=bool))
        if (saved := GpuStatus.from_json(self.settings_store.value("gpu_status", "", type=str))) is not None:
            self._on_gpu_status(saved, remember=False)
        self.tooth_gpu_face_limit.setValue(self.settings_store.value(
            "tooth_gpu_face_limit", DEFAULT_TOOTH_FACE_LIMIT, type=int,
        ))
        self.allow_thinner_wall.setChecked(self.settings_store.value("allow_thinner_wall", False, type=bool))
        self.show_process_preview.setChecked(self.settings_store.value("show_process_preview", True, type=bool))

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._tooth_editor is not None:
            self._tooth_editor.reject()
        if self._color_job is not None and not self._color_job[1].done():
            self.statusBar().showMessage("מזהה שיניים לתצוגת הצבע. ניתן לסגור בסיום הזיהוי.")
            event.ignore()
            return
        if self.worker_thread is not None:
            self.statusBar().showMessage(self._t('Wait for the current model build to finish.'))
            event.ignore()
            return
        if self.dynamic_job is not None or self.printable_edit_thread is not None or (
            self.load_thread is not None and self.load_thread.isRunning()
        ):
            event.ignore()
            return
        if self.batch_thread is not None:
            self.stop_batch()
            event.ignore()
            return
        if getattr(self, "_reference_task", None) is not None:
            event.ignore()
            self.statusBar().showMessage(self._t('Wait for the current operation to finish before closing.'), 5000)
            return
        if not getattr(self, "_closing_saved_document", False) and self._document_has_changes():
            event.ignore()
            def close_document():
                self._closing_saved_document = True
                QTimer.singleShot(0, self.close)
            self._confirm_document_change(close_document, "סגירת מסמך")
            return
        if self._bracket_dialog is not None:
            self._bracket_dialog.reject()
        if self._support_dialog is not None:
            self._support_dialog.reject()
        if self._occlusion_view is not None:
            self._occlusion_view.close()
        self.settings_store.setValue("model_type", self.model_type.currentData())
        self.settings_store.setValue("gray_workspace", self.gray_theme_action.isChecked())
        self.settings_store.setValue("reference_grid", self.reference_grid_action.isChecked())
        self.settings_store.setValue("engrave_patient_name", self.engrave_patient_name.isChecked())
        self.settings_store.setValue("engraving_height", self.engraving_height.value())
        self.settings_store.setValue("engraving_depth", self.engraving_depth.value())
        self.settings_store.setValue("engraving_raised", self.engraving_raised.isChecked())
        self.settings_store.setValue("engraving_font", self.engraving_font.currentFont().family())
        self.settings_store.setValue("engraving_forward_mm", self.engraving_forward.value())
        self.settings_store.setValue("engraving_auto_molar", self.engraving_auto_molar.isChecked())
        self.settings_store.setValue("engraving_gum_gap_mm", self.engraving_gap.value())
        self.settings_store.setValue("engraving_autofit", self.engraving_autofit.isChecked())
        self.settings_store.setValue("engraving_side", self.engraving_side.currentData())
        self.settings_store.setValue("base_height", self.base_height.value())
        self.settings_store.setValue("standing_print", self.standing_batch.isChecked())
        self.settings_store.setValue("standing_engrave_foot", self.standing_foot_engraving.isChecked())
        self.settings_store.setValue("standing_tilt_deg", self.standing_tilt.value())
        self.settings_store.setValue("standing_foot_depth_mm", self.standing_foot_depth.value())
        self.settings_store.setValue("standing_bar_height_mm", self.standing_bar_height.value())
        self.settings_store.setValue("standing_bar_thickness_mm", self.standing_bar_thickness.value())
        self.settings_store.setValue("model_scale", self.model_scale.value())
        self.settings_store.setValue("model_height", self.model_height.value())
        self.settings_store.setValue("trim_percentile_v2", self.trim_amount.value())
        self.settings_store.setValue("cut_height", self.cut_height.value())
        self.settings_store.setValue(
            "wall_thickness", self.wall_thickness.value()
        )
        self.settings_store.setValue("smart_cleanup", self.smart_cleanup.isChecked())
        self.settings_store.setValue("tooth_trim", self.tooth_trim.isChecked())
        self.settings_store.setValue("gingival_margin", self.gingival_margin.value())
        self.settings_store.setValue("auto_gingival_margin", self.auto_gingival_margin.isChecked())
        self.settings_store.setValue("auto_approve_verified_cut", self.auto_approve_verified_cut.isChecked())
        self.settings_store.setValue("batch_review_exceptions_only", self.batch_review_exceptions_only.isChecked())
        self.settings_store.setValue("tooth_gpu", self.tooth_gpu.isChecked())
        self.settings_store.setValue("tooth_device_auto", self.tooth_device_auto.isChecked())
        self.settings_store.setValue("tooth_gpu_face_limit", self.tooth_gpu_face_limit.value())
        self.settings_store.setValue("allow_thinner_wall", self.allow_thinner_wall.isChecked())
        self.settings_store.setValue("show_process_preview", self.show_process_preview.isChecked())
        self.settings_store.setValue("mesh_tools_visible", not self.mesh_tools_strip.isHidden())
        for dock in list(getattr(self, "_registered_docks", [])):
            try:
                self._save_dock(dock)
            except RuntimeError:  # the panel was already deleted
                pass
        self.watch_timer.stop()
        self.report_retention_timer.stop()
        self.engraving_preview_timer.stop()
        self._engraving_preview_pool.shutdown(wait=True, cancel_futures=True)
        self._bracket_job = None
        self._bracket_pool.shutdown(wait=False, cancel_futures=True)
        self.dynamic_pool.shutdown(wait=True, cancel_futures=True)
        self._closing = True
        self.scan_backup_executor.shutdown(wait=False, cancel_futures=True)
        self.archive_executor.shutdown(wait=False)
        self.view_cube.detach()
        self.document_overlay.detach()
        self.plotter.close()
        super().closeEvent(event)

    @Slot(int)
    def _model_type_changed(self, _index: int) -> None:
        hollow = self.model_type.currentData() == "Hollow"
        self.wall_thickness.setEnabled(hollow)
        self.base_height.setEnabled(True)
        self.model_height.setEnabled(True)
        self.wall_thickness.setToolTip(
            "עובי אחיד בין המשטח החיצוני למשטח הפנימי של Hollow."
            if hollow
            else "Wall thickness משפיע רק על מודל Hollow."
        )
        self._trim_mode_changed(self.auto_trim.isChecked())

    def _tooth_trim_active(self) -> bool:
        return self.tooth_trim.isChecked() and self.model_type.currentData() != "Horseshoe"

    @Slot(bool)
    def _trim_mode_changed(self, _enabled: bool) -> None:
        tooth_based = self._tooth_trim_active()
        automatic = self.auto_trim.isChecked()
        self.tooth_trim.setEnabled(self.model_type.currentData() != "Horseshoe")
        self.auto_gingival_margin.setEnabled(tooth_based)
        self.auto_approve_verified_cut.setEnabled(tooth_based)
        self.gingival_margin.setEnabled(tooth_based and not self.auto_gingival_margin.isChecked())
        self.tooth_device_auto.setEnabled(tooth_based)
        self.tooth_gpu.setEnabled(tooth_based and not self.tooth_device_auto.isChecked())
        self.tooth_gpu_face_limit.setEnabled(tooth_based and self.tooth_gpu.isChecked())
        self.allow_thinner_wall.setEnabled(tooth_based and self.model_type.currentData() == "Hollow")
        self.auto_trim.setEnabled(not tooth_based)
        self.trim_amount.setEnabled(automatic and not tooth_based)
        self.cut_height.setEnabled(not automatic and not tooth_based)
        self.trim_slider.setEnabled(automatic and not tooth_based)
        self._update_reuse_recognition_control()
        self._refresh_cut_line()

    def _trim_spin_changed(self, value: float) -> None:
        self.trim_slider.blockSignals(True)
        self.trim_slider.setValue(round(value))
        self.trim_slider.blockSignals(False)
        self._refresh_cut_line()

    def _trim_slider_changed(self, value: int) -> None:
        self.trim_amount.setValue(float(value))

    def _rotation_transform(self) -> np.ndarray:
        if self.edit_vertices is None or self.scan_edit_state is not None:
            return np.eye(4)
        center = self.edit_vertices.mean(axis=0)
        rotate_x = trimesh.transformations.rotation_matrix(
            np.radians(self.rotation_x.value()), [1, 0, 0], center
        )
        rotate_y = trimesh.transformations.rotation_matrix(
            np.radians(self.rotation_y.value()), [0, 1, 0], center
        )
        return rotate_y @ rotate_x

    @Slot(int)
    def _rotation_live_changed(self, _value: int) -> None:
        self.rotation_x_value.setText(f"{self.rotation_x.value()}°")
        self.rotation_y_value.setText(f"{self.rotation_y.value()}°")
        if self.edit_vertices is None or self.current_stage_name == "Printable model":
            return
        transform = self._rotation_transform()
        self.display_vertices = trimesh.transform_points(self.edit_vertices, transform)
        if self.edit_face_centers is not None:
            self.display_face_centers = trimesh.transform_points(
                self.edit_face_centers, transform
            )
            self.display_face_tree = cKDTree(self.display_face_centers)
        if self.current_stage_name != "Loaded scan" and self.source_mesh is not None:
            self._display_mesh(self.source_mesh, "Loaded scan")
            return
        if self.mesh_actor is not None:
            self.mesh_actor.user_matrix = transform
        self._draw_selection_preview()
        self._show_failure_markers()
        self._refresh_cut_line()
        self.plotter.render()
        self.cleanup_status.setText(
            f"הטיה חיה: X={self.rotation_x.value()}°, Y={self.rotation_y.value()}°."
        )

    def _initialize_manual_edit(self, mesh: trimesh.Trimesh, *, preserve_reuse=False) -> None:
        if not preserve_reuse:
            self.reuse_tooth_recognition.setChecked(False)
        self.original_scan_mesh = mesh.copy()
        self._initialize_selection_mesh(mesh)
        self._original_scan_vertices = self.edit_vertices
        self.cleanup_status.setText("הסריקה מוכנה. בחר Brush או Lasso לניקוי ידני.")

    def _initialize_selection_mesh(self, mesh: trimesh.Trimesh) -> None:
        self.lasso_locator = None
        self.edit_vertices = np.asarray(mesh.vertices).copy()
        self.edit_faces = np.asarray(mesh.faces).copy()
        # Triangle centres, radii and the spatial tree are needed only by
        # Brush/Lasso. Defer their full-mesh cost until a tool is first used.
        self.edit_face_centers = None
        self.display_face_centers = None
        self.display_vertices = self.edit_vertices.copy()
        self.edit_face_radii = None
        self.display_face_tree = None
        self.edit_face_neighbors = None
        self.active_face_mask = np.ones(len(self.edit_faces), dtype=bool)
        self.pending_face_mask = np.zeros(len(self.edit_faces), dtype=bool)
        self.edit_undo = []
        self.edit_redo = []
        self.lasso_points.clear()
        self.lasso_screen_points.clear()

    def _printable_target(self, *, include_draft=False):
        if self.current_stage_name == "Printable model" and self.result is not None:
            mesh = self.result.final_mesh
            if mesh is not None and (include_draft or (
                self.result.report is not None and not self._has_open_printable_draft()
            )):
                return mesh
        return None

    def _loaded_scan_editable(self):
        return self.current_stage_name == "Loaded scan" and self.source_mesh is not None and self.scan_edit_state is None

    def _source_edit_mesh(self):
        return trimesh.Trimesh(self.edit_vertices, self.edit_faces[self.active_face_mask],
                               metadata=self.source_mesh.metadata.copy(), process=False)

    def _bracket_target(self):
        return self.source_mesh if self._loaded_scan_editable() else self.printable_edit_mesh

    def _printable_for_tool(self, action, *, build=True):
        """Use an existing printable model or finish the current scan first."""
        if self.busy:
            return None
        if self._loaded_scan_editable():
            current = self.result.stages.get("Printable model") if self.result is not None else None
            if current is not None:
                self._choose_stage("Printable model")
            elif (build and self.worker_thread is None and self.source_path is not None
                  and getattr(self, "source_mesh", None) is not None and self.source_mesh.is_volume
                  and self.source_mesh.body_count == 1):
                # A closed single volume is already a finished model. Open it as one instead of
                # running tooth recognition and the whole build on it.
                path = self.source_path

                def open_as_model():
                    self._tool_after_load = (path, action)
                    self.load_scan(str(path), prepared=True)

                self._confirm_document_change(open_as_model)
                return None
            elif build and self.worker_thread is None:
                self.create_model()
                if self.worker_thread is not None:
                    self._tool_after_build = self.source_path, action
                    self.statusBar().showMessage("בונה את המודל ואז אפתח את הכלי שבחרת.", 5000)
                return None
        mesh = self._printable_target()
        if mesh is None or str(mesh.metadata.get("model_type")).startswith("Standing "):
            self.statusBar().showMessage("הכלי זמין על מודל סגור עם בסיס שטוח.", 5000)
            return None
        return mesh

    def _has_open_printable_draft(self) -> bool:
        mesh = self.result.final_mesh if self.result is not None else None
        report = self.result.report if mesh is not None else None
        return bool(mesh is not None and (mesh.metadata.get("printable_open_draft") or
                    (report is not None and (not report.watertight or report.components != 1
                                             or not report.winding_consistent))))

    def _update_edit_controls(self) -> None:
        self._update_unsaved_indicator()
        can_adjust = (not self.busy and self.source_mesh is not None and self.result is not None
                      and self.result.margin_edit_recognition is not None and "Cut comparison" in self.process_preview_views)
        self.edit_margin_button.setEnabled(can_adjust)
        self.draw_cut_button.setEnabled(can_adjust)
        self.edit_tooth_button.setEnabled(can_adjust and "Detected teeth" in self.process_preview_views)
        pending = bool(self.pending_margin_edits or self.pending_tooth_edits or self.pending_cut_strokes)
        self.apply_local_edits.setEnabled(can_adjust and pending)
        self.cancel_local_edits.setEnabled(can_adjust and pending)
        entry = self.active_batch_review
        settings = (entry[0].settings or {}) if entry else {}
        has_tooth_cut = (settings.get("gingival_margin_auto") or settings.get("gingival_margin_mm") is not None
                         if settings else self._tooth_trim_active())
        self.prepare_batch_cut.setVisible(bool(entry and not can_adjust and
                                               not entry[1].error and has_tooth_cut))
        self.prepare_batch_cut.setEnabled(not self.busy and self.worker_thread is None
                                          and bool(entry and Path(entry[1].source).is_file()))
        if not can_adjust or self.current_stage_name != "Detected teeth":
            self.edit_tooth_button.setChecked(False)
        if not can_adjust or self.current_stage_name != "Cut comparison":
            self.edit_margin_button.setChecked(False)
            self.draw_cut_button.setChecked(False)
            self.margin_drag = None
            self.cut_stroke = None
        printable_mesh = self._printable_target()
        editable_model = self._printable_target(include_draft=True) is not None
        standing = editable_model and str(self.result.final_mesh.metadata.get("model_type")).startswith("Standing ")
        printable = printable_mesh is not None and not standing
        source = self.current_stage_name == "Loaded scan" and self.source_mesh is not None
        editing = not self.busy and not self._rebuilding_current()
        for button in (
            self.brush_button, self.lasso_button, self.trace_button, self.cancel_selection_button,
            self.undo_edit_button, self.redo_edit_button, self.reset_edit_button,
        ):
            button.setEnabled(editing and (editable_model or source))
        if standing:
            self.brush_button.setEnabled(False)
            self.lasso_button.setEnabled(False)
            self.trace_button.setEnabled(False)
            self.cancel_selection_button.setEnabled(False)
            self.undo_edit_button.setEnabled(editing and bool(self.printable_undo))
            self.redo_edit_button.setEnabled(editing and bool(self.printable_redo))
            self.reset_edit_button.setEnabled(editing and bool(self.printable_undo))
            editable_model = False
        if editing and self._layer_history_matches(self._layer_undo):
            self.undo_edit_button.setEnabled(True)
        if editing and self._layer_history_matches(self._layer_redo):
            self.redo_edit_button.setEnabled(True)
        editable_surface = editable_model or source
        self.apply_lasso_button.setEnabled(editing and (printable or source))
        for button in (self.delete_only_button, self.fill_hole_button, self.remove_islands_button,
                       self.smooth_selection_button, self.add_volume_button):
            button.setEnabled(editable_surface and editing)
        self.find_brackets_button.setEnabled(
            editing and (editable_model or source) and self._bracket_job is None and self._bracket_dialog is None
        )
        self.inspect_open_edges.setVisible(bool(editable_model and self.result.report and self.result.report.boundary_edges))
        self.inspect_open_edges.setEnabled(editing)
        self.smooth_strength.setEnabled(editable_surface and editing)
        self.smooth_mode.setEnabled(editable_surface and editing)
        self.save_batch_edits.setVisible(bool(self.active_batch_review and self._has_unsaved_batch_edit() and editing))
        self.apply_engraving_button.setEnabled(printable and not self.busy)
        retry_engraving = self.result and any(
            warning.startswith("Name engraving could not be applied safely.") for warning in self.result.warnings
        )
        self.apply_engraving_button.setText(self._t("Retry engraving only" if retry_engraving else "Apply engraving / החל חריטה"))
        can_remove_engraving = printable and id(printable_mesh) in self.engraving_sources
        self.remove_engraving_button.setEnabled(editing and can_remove_engraving)
        self.remove_engraving_button.setToolTip(
            "משחזר את העותק הנקי שנשמר עד לאישור המודל."
            if can_remove_engraving else "זמין כשיש עותק זמני של המודל לפני החריטה."
        )
        self.pick_engraving_position.setEnabled(printable and not self.busy)
        self.drag_engraving.setEnabled(printable and not self.busy)
        available_printable = self.result.stages.get("Printable model") if self.result is not None else None
        self.add_tooth_button.setEnabled(editing and (printable or source))
        # Adding a tooth needs a closed model. It does not need tooth-recognition data,
        # so an opened printable STL qualifies. Say why it is unavailable when it is not.
        if standing:
            add_tooth_reason = "אי אפשר להוסיף שן למודל בעמידה."
        elif editable_model and not printable:
            add_tooth_reason = "הוספת שן דורשת מודל סגור ואטום. סגור קודם את הפתחים עם Find & fill hole."
        else:
            add_tooth_reason = ""
        self.add_tooth_button.setToolTip(
            add_tooth_reason or "הוספת שן מהספרייה. לא נדרשים נתוני זיהוי שיניים, מספיק מודל סגור."
        )
        self.print_support_button.setEnabled(
            editing and (printable or source or self._has_support_bar()) and self._support_dialog is None)
        if self.print_support_button.isEnabled():
            reason = "Print supports: add a rear bar or a standing foot, and edit them later. / תמיכות הדפסה: בר אחורי או רגלית לעמידה, עם אפשרות לערוך אחר כך."
        elif self.busy:
            reason = "Print supports are unavailable while a build or edit is running. / תמיכות הדפסה לא זמינות בזמן בנייה או עריכה."
        elif standing and not self._has_support_bar():
            reason = ("This model was built standing, so its bar is already part of the model. Rebuild it without the standing option to edit the bar. / "
                      "המודל נבנה בעמידה והבר כבר חלק ממנו. בנה מחדש בלי אפשרות העמידה כדי לערוך את הבר.")
        elif self.current_stage_name != "Printable model":
            reason = "Print supports work on the printable model. Switch to the Printable model stage. / תמיכות הדפסה פועלות על המודל המוכן. עבור לשלב Printable model."
        elif not printable:
            reason = "Print supports need a closed model. Close the open edges first with Find & fill hole. / תמיכות הדפסה דורשות מודל סגור. סגור קודם את הפתחים עם Find & fill hole."
        else:
            reason = "Print supports are not available now. / תמיכות הדפסה לא זמינות כרגע."
        self.print_support_button.setToolTip(self._t(reason))
        self.remove_tooth_button.setEnabled(bool(editing and (printable or source) and available_printable is not None
                                               and any(available_printable.metadata.get("crown_overlaps", ()))))
        self.remove_tooth_button.setToolTip("זמין לשיניים שנוספו עם נתוני שחזור של המשטח שמתחתיהן.")
        if not printable or self.busy:
            self.drag_engraving.setChecked(False)
            self._dragging_engraving = False
            if self._tooth_pick is not None:
                self._cancel_tooth_placement()
        self.reset_engraving_position.setEnabled(printable and not self.busy)
        if not printable:
            self.pick_engraving_position.setChecked(False)
        self._update_reuse_recognition_control()

    def _update_reuse_recognition_control(self) -> None:
        self.reuse_tooth_recognition.setEnabled(
            self._tooth_trim_active() and not self.busy and self.worker_thread is None
            and ((self.source_mesh is not None and self.original_scan_mesh is not None
                  and self.edit_vertices is getattr(self, "_original_scan_vertices", None))
                 or (self.source_mesh is None and self._failed_rebuild_source() is not None))
        )

    def _failed_rebuild_source(self) -> Path | None:
        if self.active_batch_review is not None and self.active_batch_review[1].error:
            path = Path(self.active_batch_review[1].source)
            if path.is_file():
                return path
        return None

    def _update_create_button(self) -> None:
        self.create_button.setEnabled(
            not self.busy and self.worker_thread is None
            and (self.source_mesh is not None or self._failed_rebuild_source() is not None)
        )

    def _leave_printable_tools(self) -> None:
        if self.scan_edit_state is None:
            return
        if self._bracket_dialog is not None:
            self._bracket_dialog.reject()
        self._set_edit_tool(None)
        for name, value in self.scan_edit_state.items():
            setattr(self, name, value)
        self.scan_edit_state = None
        self.lasso_locator = None
        self.printable_edit_mesh = None
        self.printable_editable_faces = None

    def _ensure_manual_spatial_index(self) -> None:
        if (
            self.edit_vertices is None
            or self.edit_faces is None
            or self.edit_face_centers is not None
        ):
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.cleanup_status.setText("מכין את כלי הסימון...")
            triangle_vertices = self.edit_vertices[self.edit_faces]
            self.edit_face_centers = triangle_vertices.mean(axis=1)
            self.edit_face_radii = np.linalg.norm(
                triangle_vertices - self.edit_face_centers[:, None, :], axis=2
            ).max(axis=1)
            self.max_face_radius = float(self.edit_face_radii.max(initial=0))
            edit_mesh = self.printable_edit_mesh
            if edit_mesh is None:
                edit_mesh = trimesh.Trimesh(self.edit_vertices, self.edit_faces, process=False)
            if self.edit_face_neighbors is None:
                self.edit_face_neighbors = triangle_neighbors(edit_mesh)
            transform = self._rotation_transform()
            self.display_face_centers = trimesh.transform_points(
                self.edit_face_centers, transform
            )
            self.display_face_tree = cKDTree(self.display_face_centers)
        finally:
            QApplication.restoreOverrideCursor()

    def _set_edit_tool(self, tool: str | None) -> None:
        if tool is not None and self.busy:
            return
        if tool is not None:
            saved = self._hidden_crown_previews.pop(None, None)
            if saved and self.current_preview_mesh is saved[0]:
                self.mesh_actor.mapper.dataset = saved[1]
                self._refresh_reference_panel()
            if self._support_dialog is not None:
                self._support_dialog.reject()
            self.pick_engraving_position.setChecked(False)
        target = self._printable_target(include_draft=True)
        if tool == "smooth" and target is None and not self._loaded_scan_editable():
            self.smooth_selection_button.setChecked(False)
            self.add_volume_button.setChecked(False)
            return
        if tool is not None and target is not None and self.scan_edit_state is None:
            from .printable_edit import refine_printable_for_editing

            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                self.printable_edit_mesh = refine_printable_for_editing(
                    target, max_edge_mm=1.2 if tool == "smooth" else 2.5,
                )
            finally:
                QApplication.restoreOverrideCursor()
            self.scan_edit_state = {name: getattr(self, name) for name in self.SCAN_TOOL_FIELDS}
            self._initialize_selection_mesh(self.printable_edit_mesh)
            floor = self.edit_vertices[:, 2] <= target.bounds[0, 2] + 1e-5
            self.printable_editable_faces = ~floor[self.edit_faces].any(axis=1)
        if tool is not None and self.current_stage_name != "Loaded scan" and target is None:
            self.brush_button.setChecked(False)
            self.lasso_button.setChecked(False)
            return
        if tool is not None and self.source_mesh is None and target is None:
            self.brush_button.setChecked(False)
            self.lasso_button.setChecked(False)
            self.shift_hint.hide()
            return
        self._trace_armed = False
        self._trace_last = None
        self.trace_button.setChecked(False)
        self.trace_done_button.hide()
        self.plotter.remove_actor("trace_marker", render=False)
        previous_tool = self.edit_tool
        if previous_tool == "brush" and tool != "brush":
            self._clear_pending_selection()
        self.edit_tool = tool
        self.tool_options.setVisible(tool is not None)
        self.radius_label.setVisible(tool in {"brush", "smooth"})
        self.brush_radius.setVisible(tool in {"brush", "smooth"})
        self.shift_hint.setText(self.shift_hint_sculpt if tool == "smooth" else "Hold Shift while selecting")
        self.shift_hint.setVisible(tool in {"brush", "smooth"} or (tool == "lasso" and target is None))
        self.smooth_strength.setVisible(tool == "smooth")
        self.smooth_mode.setVisible(tool == "smooth")
        self._update_lasso_depth_controls()
        self.last_brush_stroke_point = None
        self.brush_stroke_button = None
        self.smooth_stroke_faces = None
        self.smooth_stroke_changed = False
        self.shrink_flow_timer.stop()
        self.sculpt_pointer_timer.stop()
        self.sculpt_pointer_pending = None
        self.shrink_flow_faces = None
        self._restore_smooth_display()
        for button, name in ((self.brush_button, "brush"), (self.lasso_button, "lasso")):
            button.blockSignals(True)
            button.setChecked(tool == name)
            button.blockSignals(False)
        self._update_sculpt_buttons()
        try:
            self.plotter.disable_picking()
        except Exception:
            pass
        self._clear_lasso_visuals(clear_points=tool != "lasso")
        if tool is None:
            self.plotter.remove_actor("brush_cursor", render=False)
            self.last_brush_point = None
            self.plotter.enable_trackball_style()
            self._draw_selection_preview()
            self.cleanup_status.setText("כלי הניקוי כבוי. ניתן לסובב את המודל כרגיל.")
            return
        if tool != "smooth":
            self._ensure_manual_spatial_index()
        else:
            QTimer.singleShot(0, self, self._prepare_sculpt_brush)
        if target is not None and tool in {"brush", "lasso"} and self.mesh_actor.mapper.dataset.n_cells != len(target.faces):
            # A decimated model can cover triangles in the editing overlay.
            self.mesh_actor.mapper.dataset = _to_polydata(
                target, face_limit=len(target.faces), clean_points=False, consistent_normals=False,
            )
            self._apply_model_color()
        # Cleanup clicks are intercepted by the Qt event filter. Right-drag
        # remains available for rotation and middle/Shift-right for panning.
        self.plotter.enable_custom_trackball_style(
            left="rotate",
            shift_left="pan",
            control_left="spin",
            middle="pan",
            shift_middle="pan",
            control_middle="pan",
            right="rotate",
            shift_right="pan",
            control_right="rotate",
        )
        if tool == "brush":
            self.cleanup_status.setText(
                "Brush פעיל: Shift+שמאל מסמן, Shift+ימין מסיר, Shift+גלגלת משנה גודל."
            )
        elif tool == "smooth":
            self.cleanup_status.setText(
                "מברשת החלקה: החזק Shift ולחץ או גרור עם הכפתור השמאלי. Shift+גלגלת משנה רדיוס."
            )
        elif target is not None:
            self.cleanup_status.setText(
                "לחץ להוספת נקודה ולחץ פעמיים לסיום הסימון. לאחר מכן לחץ מחק מסומן."
            )
        else:
            self.cleanup_status.setText(
                "Lasso פעיל: Shift+לחיצה מוסיף נקודה; Shift+Double-click סוגר את הבחירה."
            )

    def _start_margin_drag(self, enabled):
        self.margin_drag = None
        if enabled:
            self.draw_cut_button.setChecked(False)
            self._choose_stage("Cut comparison")
            self.edit_margin_button.setChecked(True)
            self.statusBar().showMessage("החזק Shift וגרור את הקו הצהוב. לסיום לחץ החל תיקונים מקומיים.")

    def _start_tooth_marking(self, enabled):
        if enabled:
            if self.current_stage_name == "Detected teeth":
                self._display_process_preview("Detected teeth")
            else:
                self._choose_stage("Detected teeth")
            self.edit_tooth_button.setChecked(True)
            self.statusBar().showMessage("עם Shift, לחץ שמאל לשן או ימין לחניכיים. לסיום לחץ החל תיקונים מקומיים.")
        else:
            self.plotter.remove_actor("brush_cursor", render=True)
            if self.current_stage_name == "Detected teeth":
                self._display_process_preview("Detected teeth")

    def _prepare_batch_cut_edit(self):
        if self.busy or self.worker_thread is not None or self.active_batch_review is None:
            return
        self.build_after_source_load = "batch_cut"
        self.load_scan(self.active_batch_review[1].source, review_source=True)

    def _mark_local_tooth(self, event):
        kind = event.type()
        if kind == QEvent.Type.Leave:
            self.plotter.remove_actor("brush_cursor", render=True)
            return False
        if kind in (QEvent.Type.MouseMove, QEvent.Type.Wheel):
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier and (kind == QEvent.Type.Wheel or not event.buttons()):
                if kind == QEvent.Type.Wheel:
                    delta = event.angleDelta().y() or event.pixelDelta().y()
                    if delta:
                        self.brush_radius.setValue(self.brush_radius.value() + (0.25 if delta > 0 else -0.25))
                screen = self._event_to_display(event.position())
                pickable = self.mesh_actor.GetPickable()
                try:
                    point = self._pick_display_point(screen)
                finally:
                    self.mesh_actor.SetPickable(pickable)
                if point is not None:
                    self._draw_brush_cursor(point)
                    return True
            if self.plotter.remove_actor("brush_cursor", render=False):
                self.plotter.render()
            return kind == QEvent.Type.Wheel and bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if event.type() != QEvent.Type.MouseButtonPress or event.button() not in (
            Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton
        ) or not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            return False
        self.mesh_actor.SetPickable(True)
        try:
            point = self._pick_display_point(self._event_to_display(event.position()))
        finally:
            self.mesh_actor.SetPickable(False)
        if point is not None:
            self.pending_tooth_edits.append((*map(float, point), self.brush_radius.value(),
                                            event.button() == Qt.MouseButton.LeftButton))
            self._draw_local_cut_edits()
            self._update_edit_controls()
            self._draw_brush_cursor(point)
        return True

    def _clear_local_cut_edits(self):
        self.pending_margin_edits.clear()
        self.pending_tooth_edits.clear()
        self.pending_cut_strokes.clear()
        self.cut_stroke = None
        self.margin_drag = None
        self.plotter.remove_actor("local_margin_preview", render=False)
        self.plotter.remove_actor("local_tooth_preview")
        self.plotter.remove_actor("drawn_cut_preview")
        self._update_edit_controls()

    def _apply_local_cut_edits(self):
        self.create_model(margin_edits=tuple(self.pending_margin_edits),
                          tooth_edits=tuple(self.pending_tooth_edits), cut_strokes=tuple(self.pending_cut_strokes))

    def _start_cut_drawing(self, enabled):
        self.cut_stroke = None
        if enabled:
            self._choose_stage("Cut comparison")
            self.edit_margin_button.setChecked(False)
            self.draw_cut_button.setChecked(True)
            self.statusBar().showMessage("צייר על המשטח עם Shift ולחיצה שמאלית. בסיום לחץ החל תיקונים מקומיים.")

    def _draw_cut_event(self, event):
        kind = event.type()
        if kind == QEvent.Type.MouseButtonRelease and self.cut_stroke is not None:
            if len(self.cut_stroke) > 1:
                self.pending_cut_strokes.append(tuple(self.cut_stroke))
            self.cut_stroke = None
            self._draw_cut_strokes()
            self._update_edit_controls()
            return True
        if not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            return False
        if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            self.cut_stroke = []
        elif kind != QEvent.Type.MouseMove or self.cut_stroke is None:
            return False
        hit = self._viewport_surface_points([self._event_to_display(event.position())])[0]
        outline = self.process_preview_views["Cut comparison"][1]
        if hit is not None and outline is not None and outline.n_points:
            rim = outline.points
            nearest = rim[np.argmin(np.linalg.norm(rim - hit, axis=1))]
            if np.linalg.norm(nearest - hit) < 5 and (
                not self.cut_stroke or np.linalg.norm(nearest - self.cut_stroke[-1][:3]) >= 0.4
            ):
                self.cut_stroke.append((*map(float, nearest), float(np.clip(hit[2] - nearest[2], -3, 3)),
                                        *map(float, hit[:2])))
                self._draw_cut_strokes()
        return True

    def _draw_cut_strokes(self):
        strokes = [*self.pending_cut_strokes, self.cut_stroke or ()]
        lines = []
        for stroke in strokes:
            if len(stroke):
                points = np.array(stroke)
                if points.shape[1] >= 6:
                    points[:, :2] = points[:, 4:6]
                points[:, 2] += points[:, 3]
                lines.append(pv.lines_from_points(points[:, :3]) if len(points) > 1 else pv.PolyData(points[:, :3]))
        if lines:
            self._draw_editor_overlay("drawn_cut_preview", pv.merge(lines, merge_points=False), "#32f4ff", 5)
            self.plotter.render()
        else:
            self.plotter.remove_actor("drawn_cut_preview")

    def _draw_local_cut_edits(self, dragging=None):
        if self.current_stage_name == "Cut comparison":
            self._draw_cut_strokes()
            outline = self.process_preview_views["Cut comparison"][1]
            edits = [*self.pending_margin_edits, *([dragging] if dragging is not None else [])]
            if outline is None or not edits:
                return
            line = outline.copy()
            displacement = np.zeros(line.n_points)
            for x, y, z, delta in edits:
                radius = np.linalg.norm(outline.points - (x, y, z), axis=1) / 6
                displacement += delta * np.maximum(0, 1 - radius**2)**2
            line.points[:, 2] += np.clip(displacement, -3, 3)
            self._draw_editor_overlay("local_margin_preview", line, "#32f4ff", 4)
            self.plotter.render()
        elif self.current_stage_name == "Detected teeth" and self.pending_tooth_edits:
            surface = self.mesh_actor.mapper.dataset
            centers = surface.cell_centers().points
            labels = np.full(surface.n_cells, -1)
            for x, y, z, radius, is_tooth in self.pending_tooth_edits:
                labels[np.linalg.norm(centers - (x, y, z), axis=1) <= radius] = int(is_tooth)
            if np.any(labels >= 0):
                patch = surface.extract_cells(labels >= 0)
                colors = np.where(labels[labels >= 0, None] == 1, [29, 149, 202], [225, 138, 156]).astype(np.uint8)
                patch.cell_data["Correction"] = colors
                self.plotter.add_mesh(patch, scalars="Correction", rgb=True, preference="cell", show_scalar_bar=False,
                                      name="local_tooth_preview", pickable=False, reset_camera=False)
                mapper = self.plotter.renderer.actors["local_tooth_preview"].mapper
                mapper.SetResolveCoincidentTopologyToPolygonOffset()
                mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-2, -2)

    def _margin_drag_event(self, event):
        kind = event.type()
        if kind not in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove, QEvent.Type.MouseButtonRelease):
            return False
        outline = self.process_preview_views["Cut comparison"][1]
        if outline is None or not outline.n_points:
            return False
        screen = self._event_to_display(event.position())
        renderer = self.plotter.renderer
        if kind == QEvent.Type.MouseButtonPress:
            if event.button() != Qt.MouseButton.LeftButton or not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                return False
            picker = vtkCellPicker()
            picker.SetTolerance(0.004)
            self.mesh_actor.SetPickable(True)
            try:
                if not picker.Pick(*screen, 0, renderer) or picker.GetActor() is not self.mesh_actor:
                    return True
                hit = np.asarray(picker.GetPickPosition())
            finally:
                self.mesh_actor.SetPickable(False)
            points = np.asarray(outline.points)
            center = points[np.argmin(np.linalg.norm(points - hit, axis=1))]
            if np.linalg.norm(center - hit) > 2:
                self.statusBar().showMessage("התחל את הגרירה על הקו הצהוב.")
                return True
            projected = []
            for point in (center, center + [0, 0, 1]):
                renderer.SetWorldPoint(*point, 1)
                renderer.WorldToDisplay()
                projected.append(np.array(renderer.GetDisplayPoint()[:2]))
            axis = projected[1] - projected[0]
            if np.linalg.norm(axis) < 1:
                self.statusBar().showMessage("סובב את המודל למבט צד כדי לשנות את גובה הקו.")
                return True
            self.margin_drag = center.copy(), screen, axis
            return True
        if self.margin_drag is None:
            return False
        if kind == QEvent.Type.MouseMove and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.margin_drag = None
            self.plotter.remove_actor("local_margin_preview", render=False)
            self._draw_local_cut_edits()
            self.plotter.render()
            return False
        center, start, axis = self.margin_drag
        delta = float(np.clip((screen - start) @ axis / (axis @ axis), -3, 3))
        edit = (*map(float, center), delta)
        if kind == QEvent.Type.MouseMove:
            self._draw_local_cut_edits(edit)
            self.statusBar().showMessage(f"שינוי מקומי משוער {delta:+.1f} מ״מ")
        elif event.button() == Qt.MouseButton.LeftButton:
            self.plotter.remove_actor("local_margin_preview")
            self.margin_drag = None
            if abs(delta) >= 0.1:
                self.pending_margin_edits.append(edit)
            self._draw_local_cut_edits()
            self._update_edit_controls()
        return True

    def eventFilter(self, watched, event):
        self._restore_panel_when_shown(watched, event)
        if (isinstance(watched, QToolButton) and watched.property("tool_key") is not None
                and event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove, QEvent.Type.MouseButtonRelease)
                and hasattr(self, "_tool_drag") and self._tool_drag_event(watched, event)):
            return True
        viewport = hasattr(self, "plotter") and watched is self.plotter.interactor
        if viewport and event.type() == QEvent.Type.Resize:
            self._schedule_side_panels()
        if (viewport and not self.busy and getattr(self, "_articulator_placement", None) is not None
                and event.type() == QEvent.Type.MouseButtonPress
                and event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            if event.button() == Qt.MouseButton.RightButton:
                self._articulator_placement = None
                self.articulator_hint.hide()
                self.plotter.remove_actor("articulator_anchors")
                self.statusBar().clearMessage()
                return True
            if event.button() == Qt.MouseButton.LeftButton:
                self._place_articulator(event.position())
                return True
        if (viewport and not self.busy and self._support_picker is not None
                and event.type() == QEvent.Type.MouseButtonPress
                and event.button() == Qt.MouseButton.LeftButton
                and event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            self._support_picker(event.position())
            return True
        if viewport and self._route_smooth_pointer(event):
            return True
        in_view = viewport and not self.busy
        if (in_view and self._tooth_pick is not None and event.type() == QEvent.Type.MouseButtonPress
                and event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            if event.button() == Qt.MouseButton.RightButton:
                self._cancel_tooth_placement()
                return True
            if event.button() == Qt.MouseButton.LeftButton:
                self._pick_tooth_anchor(event.position())
                return True
        if in_view and (gizmo := self._crown_gizmo or getattr(self, "_reference_gizmo", None)) is not None:
            kind = event.type()
            if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                if gizmo.begin(self._event_to_display(event.position())):
                    return True
            elif gizmo.drag is not None and kind == QEvent.Type.MouseMove:
                gizmo.move(self._event_to_display(event.position()))
                if gizmo is getattr(self, "_reference_gizmo", None):
                    self._apply_position_matrix(gizmo.crown_actor.user_matrix.copy())
                return True
            elif gizmo.drag is not None and kind == QEvent.Type.MouseButtonRelease:
                gizmo.draw()
                self.plotter.render()
                return True
            elif kind == QEvent.Type.MouseMove:
                gizmo.hover(self._event_to_display(event.position()))
            elif kind == QEvent.Type.Leave:
                gizmo.hover(None)
        if in_view and self.drag_engraving.isChecked() and self._engraving_drag_event(event):
            return True
        if (in_view and self.edit_tooth_button.isChecked() and self.current_stage_name == "Detected teeth"
                and self._mark_local_tooth(event)):
            return True
        if (in_view and self.draw_cut_button.isChecked() and self.current_stage_name == "Cut comparison"
                and self._draw_cut_event(event)):
            return True
        if (not self.busy and hasattr(self, "plotter") and watched is self.plotter.interactor
                and self.edit_margin_button.isChecked() and self.current_stage_name == "Cut comparison"
                and self._margin_drag_event(event)):
            return True
        if (not self.busy and hasattr(self, "plotter") and watched is self.plotter.interactor
                and self.pick_engraving_position.isChecked()
                and event.type() == QEvent.Type.MouseButtonPress
                and event.button() == Qt.MouseButton.LeftButton):
            self._pick_manual_engraving_at(event.position())
            return True
        if (self.busy or not (hasattr(self, "plotter") and watched is self.plotter.interactor)
                or (self.current_stage_name != "Loaded scan" and self.scan_edit_state is None)):
            return super().eventFilter(watched, event)

        event_type = event.type()
        modifiers = event.modifiers() if hasattr(event, "modifiers") else Qt.KeyboardModifier.NoModifier
        shift_down = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        if self.edit_tool == "brush" and event_type == QEvent.Type.Wheel and shift_down:
            if event.angleDelta().y():
                self.brush_radius.setValue(self.brush_radius.value() + (0.25 if event.angleDelta().y() > 0 else -0.25))
                if self.last_brush_point is not None:
                    self._draw_brush_cursor(self.last_brush_point)
            return True
        if self.edit_tool == "smooth":
            if self._smooth_brush_event(event, shift_down):
                return True
            return super().eventFilter(watched, event)
        if self.edit_tool == "brush":

            if (event_type == QEvent.Type.MouseButtonRelease and self.brush_stroke_button is not None
                    and event.button() == self.brush_stroke_button):
                if shift_down and self.last_brush_stroke_point is not None:
                    endpoint = self._pick_display_point(self._event_to_display(event.position()))
                    if endpoint is not None and np.linalg.norm(endpoint - self.last_brush_stroke_point) > 1e-4:
                        self._paint_brush_dab(endpoint, self.brush_stroke_button)
                self.brush_stroke_button = None
                self.last_brush_stroke_point = None
                return True

            if (self._trace_armed and not shift_down
                    and event_type in {QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease}
                    and event.button() in {Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton}):
                if event_type == QEvent.Type.MouseButtonPress:
                    self._trace_press = event.position()
                elif self._trace_press is not None:
                    moved = (event.position() - self._trace_press).manhattanLength()
                    self._trace_press = None
                    if moved < 5:
                        if event.button() == Qt.MouseButton.LeftButton:
                            self._trace_click(event)
                        else:
                            self._finish_trace()
                return super().eventFilter(watched, event)
            brush_button = None
            if shift_down:
                if event_type in {
                    QEvent.Type.MouseButtonPress,
                    QEvent.Type.MouseButtonDblClick,
                } and event.button() in {Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton}:
                    self.brush_stroke_button = brush_button = event.button()
                    self.last_brush_stroke_point = None
                elif (event_type == QEvent.Type.MouseMove and self.brush_stroke_button is not None
                      and event.buttons() & self.brush_stroke_button):
                    brush_button = self.brush_stroke_button

            brush_hover = event_type == QEvent.Type.MouseMove and shift_down
            if brush_button is None and not brush_hover:
                if event_type == QEvent.Type.MouseMove:
                    self.plotter.remove_actor("brush_cursor", render=True)
                    self.last_brush_point = None
                    self.last_brush_stroke_point = None
                    if self.brush_stroke_button is not None:
                        return True
                return super().eventFilter(watched, event)

            screen_point = self._event_to_display(event.position())
            picked = self._pick_display_point(screen_point)
            if picked is None:
                self.plotter.remove_actor("brush_cursor", render=True)
                self.last_brush_point = None
                self.last_brush_stroke_point = None
                return brush_button is not None
            self.last_brush_point = picked
            if brush_button is not None:
                now = time.monotonic()
                if event_type != QEvent.Type.MouseMove or now - self.last_brush_event_time >= 1 / 60:
                    self.last_brush_event_time = now
                    self._paint_brush_dab(picked, brush_button)
                self._draw_brush_cursor(picked)
                return True
            self._draw_brush_cursor(picked)
            return False
        cleanup_click = (
            self.edit_tool == "lasso"
            and (shift_down or self.scan_edit_state is not None)
            and event_type in {
                QEvent.Type.MouseButtonPress,
                QEvent.Type.MouseButtonDblClick,
            }
            and event.button() == Qt.MouseButton.LeftButton
        )
        if not cleanup_click:
            return super().eventFilter(watched, event)

        screen_point = self._event_to_display(event.position())
        should_close = (
            event.type() == QEvent.Type.MouseButtonDblClick
            or (
                len(self.lasso_screen_points) >= 3
                and np.linalg.norm(screen_point - self.lasso_screen_points[0]) <= 22.0
            )
        )
        if should_close and len(self.lasso_screen_points) >= 3:
            self._apply_lasso_screen()
            self._set_edit_tool(None)
            self.cleanup_status.setText(
                "ה־Lasso נסגר והבחירה מסומנת באדום. לחץ מחק מסומן כדי להסיר."
            )
            return True
        if event.type() == QEvent.Type.MouseButtonPress:
            self.lasso_screen_points.append(screen_point)
            # Keep a marker exactly on the clicked scan surface. Background
            # clicks still use the camera focal plane so a lasso may surround
            # geometry without requiring every point to touch the mesh.
            world_point = self._pick_display_point(screen_point)
            if world_point is None:
                world_point = self._display_to_world(screen_point)
            self.lasso_points.append(world_point)
            self._draw_lasso_points()
            self.cleanup_status.setText(
                f"Lasso: נבחרו {len(self.lasso_screen_points)} נקודות; Double-click לסגירה."
            )
        return True

    def _toggle_trace_retainer(self, checked):
        if not checked:
            self._set_edit_tool(None)
            return
        self._set_edit_tool("brush")
        if self.edit_tool != "brush":
            self.trace_button.setChecked(False)
            return
        self._trace_armed = True
        self._trace_last = None
        self.trace_button.setChecked(True)
        self.shift_hint.setText("1. לחץ על תחילת החוט  ·  2. לחץ נקודות נוספות לאורכו, והרצועה האדומה תתארך  ·  "
                                "3. קליק ימני או Enter לסיום, ואז הרחבה ועובי  ·  Shift = מברשת")
        self.shift_hint.show()
        self.trace_done_button.show()
        self.cleanup_status.setText("מעקב קיבוע: לחץ על נקודה בתחילת החוט, ואז על נקודות נוספות לאורכו.")

    def _finish_trace(self):
        """End the wire tracing and go straight to the Retainer spacer thickness step."""
        if not self._trace_armed:
            return
        self._trace_armed = False
        self._trace_last = None
        self.trace_button.setChecked(False)
        self.trace_done_button.hide()
        self.plotter.remove_actor("trace_marker", render=True)
        marked = self.pending_face_mask is not None and bool(np.any(self.pending_face_mask))
        if not marked:
            self.cleanup_status.setText("לא סומן חוט. לחץ Trace retainer ונסה שוב.")
            return
        self.cleanup_status.setText("החוט מסומן באדום. הרחב את האזור על משטח השיניים, ואז בחר עובי.")
        if self._widen_marked_area():
            self._add_retainer_spacer()

    def _widen_marked_area(self):
        """Slider that grows the marked wire over the tooth surface only (stops at gaps and the gum crease)."""
        from .printable_edit import widen_marked_faces

        if self.pending_face_mask is None or self.edit_faces is None:
            return True
        base = self.pending_face_mask.copy()
        base_faces = np.flatnonzero(base & self.active_face_mask)
        if not len(base_faces):
            return True
        dialog = QDialog(self)
        dialog.setWindowTitle(self._t("Widen the marked area / הרחבת האזור המסומן"))
        layout = QVBoxLayout(dialog)
        note = QLabel("הרחב את הסימון האדום על פני השן בלבד. ההרחבה נעצרת בבקעים בין השיניים ובקו החניכיים. "
                      "0 משאיר את הסימון כמו שהוא.")
        note.setWordWrap(True)
        layout.addWidget(note)
        row = QHBoxLayout()
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(0, 60)
        slider.setValue(0)
        value = QLabel("0.0 mm")
        value.setFixedWidth(60)
        row.addWidget(slider, 1)
        row.addWidget(value)
        layout.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        def preview(tenths):
            value.setText(f"{tenths / 10:.1f} mm")
            grown = widen_marked_faces(self.edit_vertices, self.edit_faces, base_faces, tenths / 10) if tenths else base_faces
            self.pending_face_mask[:] = False
            self.pending_face_mask[grown] = True
            self._draw_selection_preview()

        slider.valueChanged.connect(preview)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            self.pending_face_mask[:] = base
            self._draw_selection_preview()
            self.cleanup_status.setText("ההרחבה בוטלה. הסימון נשאר כפי שהיה.")
            return False
        return True

    def _trace_click(self, event):
        from .printable_edit import segment_band_faces, trace_retainer_path

        picked = self._pick_display_point(self._event_to_display(event.position()))
        if picked is None or self.edit_vertices is None:
            return
        point = trimesh.transform_points([picked], np.linalg.inv(self._rotation_transform()))[0]
        self.plotter.add_mesh(pv.Sphere(radius=0.45, center=picked), color="#ffd23f", name="trace_marker",
                              pickable=False, reset_camera=False, render=True)
        if self._trace_last is None:
            self._trace_last = point
            self.cleanup_status.setText("נקודה ראשונה נקבעה. לחץ על נקודה נוספת לאורך החוט.")
            return
        faces = trace_retainer_path(self.edit_vertices, self.edit_faces, self._trace_last, point)
        followed = bool(len(faces))
        if not followed:
            # Could not follow the wire edges: join the two points with a straight band over the surface.
            faces = segment_band_faces(self.edit_vertices, self.edit_faces, self._trace_last, point)
        self._trace_last = point
        if not len(faces):
            self.cleanup_status.setText("לא ניתן לחבר בין הנקודות. לחץ נקודות קרובות יותר לאורך החוט.")
            return
        self._mark_faces(faces, "Trace")
        if not followed:
            self.cleanup_status.setText("לא הצלחתי לעקוב אחרי קצוות החוט בין הנקודות, אז חיברתי אותן בקו ישר. נסה נקודות קרובות יותר.")

    def _paint_brush_dab(self, point, button):
        selected = self._brush_face_ids(point, previous=self.last_brush_stroke_point)
        if button == Qt.MouseButton.LeftButton:
            self._mark_faces(selected, "Brush")
        else:
            self._unmark_faces(selected)
        self.last_brush_stroke_point = point.copy()

    def _close_sculpt_chunks(self):
        if self.sculpt_chunks is not None:
            self.sculpt_chunks.close()
            self.sculpt_chunks = None
            self.picker_target = None

    def _restore_smooth_display(self):
        self.dynamic_stroke = None
        if self.dynamic_job is not None:
            self.dynamic_job.cancel()
        self.dynamic_job = None
        self.dynamic_pending.clear()
        self.dynamic_path.clear()
        for actor in getattr(self, "dynamic_blocks", {}).values():
            self.plotter.remove_actor(actor, render=False)
        self.dynamic_blocks = {}
        if self.dynamic_render_revision is not None and self.mesh_actor is not None:
            self.mesh_actor.SetVisibility(True)
            self.picker_target = None
        self.dynamic_releasing = False
        self.dynamic_color_tree = None
        self.dynamic_render_revision = None
        self.plotter.remove_actor("dyntopo_patch", render=False)
        self._close_sculpt_chunks()
        if self.smooth_original_display is not None:
            self.mesh_actor.mapper.dataset = self.smooth_original_display
            self._apply_model_color()
            self.smooth_original_display = None
        self.live_smooth = None

    def _enable_volume_brush(self, checked):
        if checked:
            self.smooth_mode.setCurrentIndex(self.smooth_mode.findData("add"))
        self._set_edit_tool("smooth" if checked else None)

    def _sculpt_mode(self):
        """The effective mode: the combo's Smooth also covers Shrink (slider above 0) and Simplify (checkbox)."""
        base = self.smooth_mode.currentData()
        if base == "smooth":
            if self.simplify_mesh.isChecked():
                return "simplify"
            if self.shrink_amount.value() > 0:
                return "shrink"
        return base

    def _sculpt_mode_changed(self):
        if self.simplify_mesh.isChecked() and not self.dyntopo.isChecked():
            self.dyntopo.setChecked(True)
        self._update_sculpt_buttons()

    def _detail_mode_changed(self):
        mode = self.detailing.currentData()
        lo, hi, value, unit = {"relative": (1, 100, 8, " px"), "brush": (1, 100, 10, " %")}.get(
            mode, (0.1, 2., 0.3, " mm"))
        self.dynamic_detail.setRange(lo, hi)
        self.dynamic_detail.setValue(value)
        self.dynamic_detail.setSuffix(unit)
        self._update_sculpt_buttons()

    def _detail_length(self, point):
        value = self.dynamic_detail.value()
        mode = self.detailing.currentData()
        if mode == "brush":
            return value * self.brush_radius.value() / 100
        if mode == "relative":
            renderer = self.plotter.renderer
            renderer.SetWorldPoint(*point, 1.)
            renderer.WorldToDisplay()
            x, y, z = renderer.GetDisplayPoint()
            renderer.SetDisplayPoint(x + value, y, z)
            renderer.DisplayToWorld()
            world = np.asarray(renderer.GetWorldPoint())
            return max(1e-5, np.linalg.norm(world[:3] / world[3] - point))
        return value

    def _apply_detail_flood(self):
        operation = "scan_detail_flood" if self._loaded_scan_editable() else "detail_flood"
        self._start_printable_edit((self.dynamic_detail.value(), self.refine_method.currentData()),
                                   smooth=False, operation=operation)

    @Slot()
    def _update_sculpt_buttons(self):
        editing = self.edit_tool == "smooth"
        adding = self._sculpt_mode() == "add"
        dynamic_tool = editing and self._sculpt_mode() in {"add", "simplify", "smooth"}
        self.sculpt_settings.setVisible(dynamic_tool)
        self.draw_direction.setVisible(editing and adding)
        self.auto_smooth.setVisible(dynamic_tool and self._sculpt_mode() != "smooth")
        self.hardness.setVisible(dynamic_tool)
        for control in (self.refine_method, self.detailing):
            control.setVisible(dynamic_tool and self.dyntopo.isChecked())
        self.flood_detail.setVisible(dynamic_tool and self.dyntopo.isChecked()
                                     and self.detailing.currentData() in {"constant", "manual"})
        self.dyntopo.setVisible(dynamic_tool)
        self.dynamic_detail.setVisible(dynamic_tool and self.dyntopo.isChecked())
        self.shrink_amount.setVisible(editing and self.smooth_mode.currentData() == "smooth")
        self.simplify_mesh.setVisible(dynamic_tool and self.smooth_mode.currentData() == "smooth" and self.dyntopo.isChecked())
        self.smooth_selection_button.setChecked(editing and not adding)
        self.add_volume_button.setChecked(editing and adding)

    def _start_smooth_tool(self, checked):
        if checked and self._sculpt_mode() == "add":
            self.smooth_mode.setCurrentIndex(self.smooth_mode.findData("smooth"))
        self._set_edit_tool("smooth" if checked else None)

    def _finish_smooth_stroke(self) -> None:
        self.sculpt_pointer_timer.stop()
        if self.smooth_stroke_faces is not None:
            self._draw_latest_sculpt_pointer()
        stroke = self.smooth_stroke_faces
        self.shrink_flow_timer.stop()
        self.shrink_flow_faces = None
        if self.dynamic_job is not None:
            self.dynamic_releasing = True
            self._set_busy(True)
            return
        self.smooth_stroke_faces = None
        self.last_brush_stroke_point = None
        if self.dynamic_stroke is not None:
            if stroke and self.smooth_stroke_changed:
                self._start_printable_edit(self.dynamic_stroke, smooth=False,
                                           operation="scan_dyntopo" if self._loaded_scan_editable() else "dyntopo")
            self.dynamic_stroke = None
            return
        if not stroke:
            return
        mode = self._sculpt_mode()
        if not self.smooth_stroke_changed and (self._loaded_scan_editable() or mode in {"add", "flatten"} or self.live_smooth.has_editable_interior
                                               or self._has_open_printable_draft()):
            if mode == "add" and self.live_smooth.add_clearance_limited:
                self.cleanup_status.setText("אין מקום להוסיף נפח בנקודה הזאת בלי לגעת במשטח ממול.")
            else:
                self.cleanup_status.setText("אין שינוי נראה לעין. נסה לשנות את רדיוס המברשת או את העוצמה.")
            return
        vertices = self.live_smooth.surface.points.copy() if self.smooth_stroke_changed else None
        if vertices is not None and mode == "add":
            # Level the ridges that overlapping dabs leave, then show exactly what will be committed.
            from .printable_edit import relax_raised
            relax_raised(vertices, self.live_smooth.original, self.live_smooth.faces, iterations=6)
            self.live_smooth.points[:] = vertices  # the same array the viewport draws
        self._start_printable_edit(np.asarray(sorted(stroke), dtype=np.int64), smooth=True, smoothed_vertices=vertices,
                                   operation="add_volume" if mode == "add" else None)

    def _submit_dynamic_dab(self):
        stroke = self.dynamic_stroke
        count = 4 if self.dynamic_releasing else min(4, max(1, int(.04 / self.dynamic_dab_seconds)))
        batch, self.dynamic_pending = self.dynamic_pending[:count], self.dynamic_pending[count:]
        self.dynamic_job_started = time.perf_counter()
        self.dynamic_job_count = len(batch)
        future = self.dynamic_pool.submit(stroke.apply_path, batch)
        self.dynamic_job = future
        future.add_done_callback(lambda finished: self.dynamic_dab_finished.emit(stroke, finished))

    @Slot(object, object)
    def _dynamic_dab_ready(self, stroke, future):
        if self.dynamic_stroke is not stroke or self.dynamic_job is not future:
            return
        self.dynamic_job = None
        try:
            changed, actual_radius, message = future.result()
            if changed:
                self.smooth_stroke_faces.add(0)
                self.smooth_stroke_changed = True
                self._display_dynamic_patch(stroke)
                self.plotter.render()
                if actual_radius < self.brush_radius.value():
                    self.cleanup_status.setText(f"Local sculpt radius {actual_radius:.2f} mm to avoid a crossing.")
            else:
                self.cleanup_status.setText(message or "No editable surface in this footprint.")
        except Exception as exc:
            self.cleanup_status.setText(str(exc))
        elapsed = (time.perf_counter() - self.dynamic_job_started) / self.dynamic_job_count
        self.dynamic_dab_seconds = .7 * self.dynamic_dab_seconds + .3 * max(.001, elapsed)
        if self.dynamic_pending:
            self._submit_dynamic_dab()
        elif self.dynamic_releasing:
            self.dynamic_releasing = False
            self._set_busy(False)
            self._finish_smooth_stroke()

    def _display_dynamic_patch(self, stroke):
        original = self.smooth_original_display
        colors = original.point_data.get("Dental materials RGB") if self.color_model.isChecked() else None
        if self.dynamic_render_revision != stroke.revision:
            if self.dynamic_render_revision is None:
                self.dynamic_source_matches = (original.n_points == len(stroke.base.vertices)
                                               and np.array_equal(original.points, stroke.base.vertices))
                if colors is not None:
                    self.dynamic_color_tree = cKDTree(original.points)
            for i in stroke.display_dirty:
                faces = stroke.blocks[i]
                if i in stroke.region:
                    faces = faces[~stroke.region[i]]
                actor = self.dynamic_blocks.get(i)
                if not len(faces):
                    if actor is not None:
                        actor.SetVisibility(False)
                    continue
                used, inverse = np.unique(faces, return_inverse=True)
                points = stroke.points[used]
                outside = pv.PolyData(points, pv.CellArray.from_regular_cells(inverse.reshape(-1, 3)))
                initial = self.dynamic_render_revision is None and self.dynamic_source_matches
                if initial and original.GetPointData().GetNormals() is not None:
                    outside.point_data["Normals"] = original.point_data.active_normals[used]
                    outside.point_data.active_normals_name = "Normals"
                else:
                    outside.compute_normals(point_normals=True, cell_normals=False, consistent_normals=False, inplace=True)
                if colors is not None:
                    outside.point_data["Dental materials RGB"] = colors[used if initial else self.dynamic_color_tree.query(points)[1]]
                if actor is None:
                    actor = self.plotter.add_mesh(outside, color=self.mesh_actor.prop.color, render=False,
                                                  reset_camera=False, show_scalar_bar=False)
                    self.dynamic_blocks[i] = actor
                    actor.SetProperty(self.mesh_actor.GetProperty())
                    actor.user_matrix = self.mesh_actor.user_matrix
                else:
                    actor.mapper.dataset = outside
                actor.SetVisibility(True)
                actor.mapper.SetScalarVisibility(colors is not None)
                if colors is not None:
                    actor.mapper.SetScalarModeToUsePointFieldData()
                    actor.mapper.SelectColorArray("Dental materials RGB")
                    actor.mapper.SetColorModeToDirectScalars()
            stroke.display_dirty.clear()
            self.mesh_actor.SetVisibility(False)
            self.picker_target = None
            self.dynamic_render_revision = stroke.revision
        if stroke.tile is None:
            self.plotter.remove_actor("dyntopo_patch", render=False)
            return
        patch = _to_polydata(stroke.tile, face_limit=len(stroke.tile.faces),
                             clean_points=False, consistent_normals=False)
        if colors is not None:
            patch.point_data["Dental materials RGB"] = colors[self.dynamic_color_tree.query(patch.points)[1]]
        actor = self.plotter.renderer.actors.get("dyntopo_patch")
        if actor is None:
            actor = self.plotter.add_mesh(patch, name="dyntopo_patch", color=self.mesh_actor.prop.color,
                                          reset_camera=False, render=False, show_scalar_bar=False)
            actor.SetProperty(self.mesh_actor.GetProperty())
            actor.user_matrix = self.mesh_actor.user_matrix
        else:
            actor.mapper.dataset = patch
        for mapper in (self.mesh_actor.mapper, actor.mapper):
            if colors is not None:
                mapper.SetScalarModeToUsePointFieldData()
                mapper.SelectColorArray("Dental materials RGB")
                mapper.SetColorModeToDirectScalars()
            mapper.SetScalarVisibility(colors is not None)

    def _dynamic_mode_selected(self):
        mode = self._sculpt_mode()
        return mode == "simplify" or (mode in {"smooth", "add"} and self.dyntopo.isChecked())

    def _apply_smooth_dab(self, selected, point) -> bool:
        mode = self._sculpt_mode()
        modifiers = self.sculpt_modifiers
        polish = bool(modifiers & Qt.KeyboardModifier.AltModifier)
        draw = mode == "add" and not polish
        subtract = self.draw_direction.currentIndex() == 1 or bool(modifiers & Qt.KeyboardModifier.ControlModifier)
        draw_options = dict(subtract=subtract, hardness=0. if polish else self.hardness.value()/100,
                            auto_smooth=self.auto_smooth.value()/100)
        if self.dynamic_stroke is not None or (mode == "simplify" and polish) or (
                mode in {"add", "simplify", "smooth"} and self.dyntopo.isChecked()):
            from .dynamic_sculpt import DynamicStroke
            scan = self._loaded_scan_editable()
            if self.dynamic_stroke is None:
                target = self._source_edit_mesh() if scan else self.printable_edit_mesh
                if target is None:
                    return False
                self._restore_smooth_display()
                self.smooth_original_display = self.mesh_actor.mapper.dataset
                self.dynamic_stroke = DynamicStroke(
                    target, scan, ignore_smooth_crossings=self.ignore_smooth_crossings.isChecked())
            view = np.asarray(self.plotter.camera.direction)
            detail = self._detail_length(point)
            if scan:
                transform = self.mesh_actor.user_matrix
                point = (point - transform[:3, 3]) @ transform[:3, :3]
                view = view @ transform[:3, :3]
            # Blender's temporary Smooth stroke suspends dynamic topology.
            refine = "none" if polish or self.detailing.currentData() == "manual" else self.refine_method.currentData()
            args = (point.copy(), view, self.brush_radius.value(), self.smooth_strength.value()/100,
                    detail, draw, dict(simplify=mode == "simplify" and not polish, refine=refine,
                                       temporary_smooth=mode == "simplify" and polish, **draw_options))
            self.dynamic_pending.append(args)
            if len(self.dynamic_pending) > 4:
                # The existing path sampler has already projected these stamps
                # onto visible geometry. Thin that path without interpolating
                # through the surface or overwriting the recorded modifiers.
                pending = self.dynamic_pending
                same_operation = pending[1][4:] == pending[0][4:]
                del pending[1 if same_operation and
                            np.linalg.norm(pending[2][0] - pending[0][0]) <= .5 * args[2] else 0]
            if self.dynamic_job is None:
                self._submit_dynamic_dab()
            return False
        if mode == "simplify":
            self.cleanup_status.setText("Enable Dyntopo for Simplify")
            return False
        if not len(selected):
            return False
        self._prepare_sculpt_brush()
        if self.live_smooth is None:
            return False
        if self._loaded_scan_editable():
            selected = np.searchsorted(self._scan_sculpt_face_ids, selected)
            transform = self._rotation_transform()
            point = (point - transform[:3, 3]) @ transform[:3, :3]
        was_limited = self.live_smooth.add_clearance_limited
        changed = self.live_smooth.dab(
            selected, self.smooth_strength.value() / 100 * (
                max(0.25, self.shrink_amount.value() / 100) if self._sculpt_mode() == "shrink" else 1.),
            self.brush_radius.value(),
            shrink=self._sculpt_mode() == "shrink", flatten=self._sculpt_mode() == "flatten",
            add=draw, center=point, despike=self._sculpt_mode() == "smooth", **draw_options,
        )
        if changed:
            if self.sculpt_chunks is not None:
                self.sculpt_chunks.update(self.live_smooth.faces[self.live_smooth.affected_faces].ravel())
            self.smooth_stroke_faces.update(self.live_smooth.affected_faces)
        else:
            self.smooth_stroke_faces.update(selected)
        self.smooth_stroke_changed |= changed
        if self.live_smooth.add_clearance_limited and not was_limited:
            self.cleanup_status.setText("התוספת נעצרה ליד המשטח ממול. שאר המשיחה נשמרת בתצוגה.")
        return changed

    @Slot()
    def _prepare_sculpt_brush(self):
        scan = self._loaded_scan_editable()
        if self.edit_tool != "smooth" or self.busy or (self.printable_edit_mesh is None and not scan):
            return
        if self._sculpt_mode() == "simplify" or (
                self._sculpt_mode() in {"add", "smooth"} and self.dyntopo.isChecked()):
            return
        self._ensure_manual_spatial_index()
        if self.live_smooth is None:
            from .printable_edit import LiveSmoothBrush

            target = self._source_edit_mesh() if scan else self.printable_edit_mesh
            if scan:
                self._scan_sculpt_face_ids = np.flatnonzero(self.active_face_mask)
            self.live_smooth = LiveSmoothBrush(target, scan_surface=scan)
            self.smooth_original_display = self.mesh_actor.mapper.dataset
            self.mesh_actor.mapper.dataset = self.live_smooth.surface
            self._apply_model_color()
            if not scan and len(target.faces) > 40000:
                from .sculpt_chunks import SculptChunks
                if self.sculpt_chunks is None:
                    self.sculpt_chunks = SculptChunks(self.plotter, self.live_smooth.surface, self.mesh_actor)
                else:
                    self.sculpt_chunks.rebind(self.live_smooth.surface)
            self.plotter.render()
        self.live_smooth.prepare_incidence()
        self.live_smooth.prepare_collision()
        if self._sculpt_mode() == "add":
            self.live_smooth.prepare_add_clearance()

    @Slot()
    def _repeat_shrink_dab(self) -> None:
        if self.busy or self.edit_tool != "smooth" or self.smooth_stroke_faces is None:
            self.shrink_flow_timer.stop()
            return
        buttons = QApplication.mouseButtons()
        if not buttons & Qt.MouseButton.LeftButton:
            self._finish_smooth_stroke()
            return
        point = self.last_brush_point
        if (point is None or buttons != Qt.MouseButton.LeftButton or not self.isActiveWindow()
                or not QApplication.queryKeyboardModifiers() & (Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier)):
            return
        if time.monotonic() - self.last_brush_event_time < 0.09:
            return
        if self.dynamic_job is not None or self.dynamic_pending:
            return
        self.sculpt_modifiers = QApplication.queryKeyboardModifiers()
        if self.shrink_flow_faces is None and not self._dynamic_mode_selected():
            self._ensure_manual_spatial_index()
            self.shrink_flow_faces = self._brush_face_ids(point)
        if self._apply_smooth_dab(self.shrink_flow_faces, point):
            self.plotter.render()
        elif self.dynamic_job is None:
            self.shrink_flow_timer.stop()

    def _route_smooth_pointer(self, event) -> bool:
        """Keep a sculpt gesture away from the camera through its release."""
        sculpting = self.edit_tool == "smooth"
        if not sculpting and not self.smooth_pointer_captured:
            return False
        kind = event.type()
        wheel = kind == QEvent.Type.Wheel
        press = kind in {QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick}
        move = kind == QEvent.Type.MouseMove
        release = kind == QEvent.Type.MouseButtonRelease
        if not (wheel or press or move or release):
            return False
        left = Qt.MouseButton.LeftButton
        modifiers = event.modifiers()
        sculpt_keys = Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.ControlModifier
        shift = bool(modifiers & (Qt.KeyboardModifier.ShiftModifier if wheel else sculpt_keys))
        self.sculpt_modifiers = modifiers
        can_edit = sculpting and not self.busy and (self.scan_edit_state is not None or self._loaded_scan_editable())
        if wheel:
            if not (sculpting and shift):
                return self.smooth_pointer_captured
            delta = event.angleDelta().y() or event.pixelDelta().y()
            if delta:
                self.brush_radius.setValue(self.brush_radius.value() + (0.25 if delta > 0 else -0.25))
                self.shrink_flow_faces = None
                if can_edit:
                    if self.smooth_stroke_faces is not None:
                        self.shrink_flow_timer.start()
                    if self.last_brush_point is not None:
                        self._draw_brush_cursor(self.last_brush_point)
            return True
        if press and event.button() == left:
            self.smooth_pointer_captured = sculpting and shift
        elif (move and event.buttons() == left and shift and sculpting
              and not self.smooth_pointer_captured):
            # Shift was added during a camera drag. End that drag without
            # turning it into a sculpt stroke halfway through.
            self.plotter.iren.interactor.LeftButtonReleaseEvent()
            self.smooth_pointer_captured = True
        if not self.smooth_pointer_captured and not (sculpting and shift and move):
            return False
        if release and event.button() == left:
            self.smooth_pointer_captured = False
        if can_edit:
            self._smooth_brush_event(event, shift)
        return True

    def _smooth_brush_event(self, event, shift_down: bool) -> bool:
        event_type = event.type()
        stroke = self.smooth_stroke_faces
        if event_type == QEvent.Type.MouseButtonRelease:
            if event.button() != Qt.MouseButton.LeftButton or stroke is None:
                return False
            self._finish_smooth_stroke()
            return True

        if event_type == QEvent.Type.Leave or (event_type == QEvent.Type.MouseMove and not shift_down):
            self.sculpt_pointer_timer.stop()
            self.sculpt_pointer_pending = None
            if self.last_brush_point is not None:
                self.plotter.remove_actor("brush_cursor", render=True)
            self.last_brush_point = None
            self.last_brush_stroke_point = None
            return stroke is not None and event_type == QEvent.Type.MouseMove
        if not shift_down:
            return False

        if event_type in {QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick}:
            if event.button() != Qt.MouseButton.LeftButton or self.printable_edit_thread is not None:
                return False
            stroke = self.smooth_stroke_faces = set()
            self.smooth_stroke_changed = False
            if self.live_smooth is not None:
                self.live_smooth.has_editable_interior = False
                self.live_smooth.add_clearance_limited = False
            self.last_brush_stroke_point = None
        elif event_type != QEvent.Type.MouseMove or event.buttons() & (Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton):
            return False

        self.last_brush_event_time = time.monotonic()
        self.sculpt_pointer_pending = self._event_to_display(event.position()), bool(event.buttons() & Qt.MouseButton.LeftButton)
        if self.sculpt_pointer_pending[1] and self._dynamic_mode_selected():
            self.dynamic_path.append((self.sculpt_pointer_pending[0], self.sculpt_modifiers))
        if event_type == QEvent.Type.MouseMove:
            if not self.sculpt_pointer_timer.isActive():
                self.sculpt_pointer_timer.start()
        else:
            self.sculpt_pointer_timer.stop()
            self._draw_latest_sculpt_pointer()
        return True

    @Slot()
    def _draw_latest_sculpt_pointer(self):
        pending, self.sculpt_pointer_pending = self.sculpt_pointer_pending, None
        if pending is None or self.busy or self.edit_tool != "smooth":
            return
        if getattr(self, "dynamic_path", None) and self.smooth_stroke_faces is not None:
            samples, self.dynamic_path = self.dynamic_path, []
            self._draw_dynamic_path(samples)
            return
        screen, pressed = pending
        point = self._pick_display_point(screen)
        if point is None:
            if self.plotter.remove_actor("brush_cursor", render=False):
                self.plotter.render()
            self.last_brush_point = None
            self.last_brush_stroke_point = None
            return
        self.last_brush_point = point
        previous = self.last_brush_stroke_point
        spacing = min(0.20, 0.08 * self.brush_radius.value())
        if (self.smooth_stroke_faces is not None and pressed
                and (previous is None or np.linalg.norm(point - previous) >= spacing)):
            self.shrink_flow_faces = None
            if not self.shrink_flow_timer.isActive():
                self.shrink_flow_timer.start()
            selected = None
            if not self._dynamic_mode_selected():
                self._ensure_manual_spatial_index()
                selected = self._brush_face_ids(point, previous=self.last_brush_stroke_point)
            self._apply_smooth_dab(selected, point)
            self.last_brush_stroke_point = point.copy()
        self._draw_brush_cursor(point)

    def _draw_dynamic_path(self, samples):
        radius = self.brush_radius.value()
        spacing = radius * 0.25
        renderer = self.plotter.renderer
        modifiers = self.sculpt_modifiers
        for screen, keys in samples:
            previous = self.last_brush_stroke_point
            hit = self._pick_display_point(screen)
            self.last_brush_point = hit
            if hit is None:
                self.last_brush_stroke_point = None
                continue
            if previous is not None:
                distance = np.linalg.norm(hit - previous)
                if distance < spacing:
                    continue
                renderer.SetWorldPoint(*previous, 1.)
                renderer.WorldToDisplay()
                start = np.array(renderer.GetDisplayPoint()[:2])
                # Project intermediate stamps onto the visible surface, even
                # across a long mouse event. Never interpolate through the jaw.
                count = min(int(np.ceil(distance / spacing)), max(1, int(np.ceil(np.linalg.norm(screen - start)))))
            else:
                count = 1
            self.sculpt_modifiers = keys
            for step in range(1, count + 1):
                point = hit if step == count else self._pick_display_point(start + (screen - start) * step/count)
                if point is not None:
                    self._apply_smooth_dab(None, point)
            self.last_brush_stroke_point = hit.copy()
            self.last_brush_event_time = time.monotonic()
            self.shrink_flow_timer.start()
        self.sculpt_modifiers = modifiers
        if self.last_brush_point is not None:
            self._draw_brush_cursor(self.last_brush_point)
        elif self.plotter.remove_actor("brush_cursor", render=False):
            self.plotter.render()

    def _event_to_display(self, position: QPointF) -> np.ndarray:
        """Convert Qt logical pixels to VTK render-window coordinates."""
        widget_width = max(float(self.plotter.interactor.width()), 1.0)
        widget_height = max(float(self.plotter.interactor.height()), 1.0)
        render_width, render_height = self.plotter.render_window.GetSize()
        scale_x = float(render_width) / widget_width
        scale_y = float(render_height) / widget_height
        return np.array([
            float(position.x()) * scale_x,
            (widget_height - float(position.y())) * scale_y,
        ])

    def _pick_display_point(self, screen_point: np.ndarray) -> np.ndarray | None:
        if self.mesh_actor is None:
            return None
        picker = self.brush_picker
        data = self.mesh_actor.mapper.dataset
        patch = self.plotter.renderer.actors.get("dyntopo_patch") if getattr(self, "dynamic_stroke", None) is not None else None
        has_dynamic_blocks = bool(getattr(self, "dynamic_blocks", None))
        mutable = has_dynamic_blocks or patch is not None or (self.live_smooth is not None and data is self.live_smooth.surface)
        if mutable:
            hit = self._viewport_surface_points(np.asarray([screen_point]))[0]
            if hit is not None:
                return hit
        if self.sculpt_chunks is not None:
            if self.picker_target is not self.sculpt_chunks:
                picker.InitializePickList()
                picker.RemoveAllLocators()
                for _, _, actor in self.sculpt_chunks.parts:
                    picker.AddPickList(actor)
                self.picker_target = self.sculpt_chunks
            if picker.Pick(float(screen_point[0]), float(screen_point[1]), 0., self.plotter.renderer):
                return np.asarray(picker.GetPickPosition(), dtype=float)
            return None
        target = (self.mesh_actor, data, mutable, patch)
        if (self.picker_target is None or self.picker_target[0] is not target[0]
                or self.picker_target[1] is not data or self.picker_target[2] != mutable or self.picker_target[3] is not patch):
            picker.InitializePickList()
            if not has_dynamic_blocks:
                picker.AddPickList(self.mesh_actor)
            else:
                for actor in self.dynamic_blocks.values():
                    if actor.GetVisibility():
                        picker.AddPickList(actor)
            if patch is not None:
                picker.AddPickList(patch)
            picker.RemoveAllLocators()
            if not mutable:
                locator = vtkStaticCellLocator()
                locator.SetDataSet(data)
                locator.BuildLocator()
                picker.AddLocator(locator)
            self.picker_target = target
        # Limit the ray to the current model, including after a preview swap.
        self.mesh_actor.SetPickable(True)
        picker.Pick(float(screen_point[0]), float(screen_point[1]), 0.0, self.plotter.renderer)
        if picker.GetActor() is None or picker.GetCellId() < 0:
            return None
        return np.asarray(picker.GetPickPosition(), dtype=float)

    def _viewport_surface_points(self, pixels):
        window = self.plotter.render_window
        width, height = window.GetSize()
        pixels = np.rint(pixels).astype(int)
        valid = (pixels >= 0).all(axis=1) & (pixels < (width, height)).all(axis=1)
        points = [None] * len(pixels)
        if not valid.any():
            return points
        x0, y0 = pixels[valid].min(axis=0)
        x1, y1 = pixels[valid].max(axis=0)
        buffer = vtkFloatArray()
        if not window.GetZbufferData(int(x0), int(y0), int(x1), int(y1), buffer):
            return points
        depth = vtk_to_numpy(buffer).reshape(y1 - y0 + 1, x1 - x0 + 1)
        renderer = self.plotter.renderer
        for i in np.flatnonzero(valid):
            x, y = map(int, pixels[i])
            z = float(depth[y - y0, x - x0])
            if z < 1:
                renderer.SetDisplayPoint(x, y, z)
                renderer.DisplayToWorld()
                world = np.asarray(renderer.GetWorldPoint())
                if world[3] != 0:
                    points[i] = world[:3] / world[3]
        return points

    def _draw_brush_cursor(self, center: np.ndarray) -> None:
        direction = np.asarray(self.plotter.camera.direction, dtype=float)
        up = np.asarray(self.plotter.camera.up, dtype=float)
        right = np.cross(direction, up)
        norm = float(np.linalg.norm(right))
        if norm < 1e-9:
            return
        right /= norm
        screen_up = np.cross(right, direction)
        screen_up /= max(float(np.linalg.norm(screen_up)), 1e-9)
        surface_cursor = self.edit_tool == "smooth" or self.current_stage_name == "Detected teeth"
        if surface_cursor:
            # A ring in the local tangent plane foreshortens with the actual surface.
            normal = None
            if self.live_smooth is not None and self.display_face_tree is not None:
                distance, nearest = self.display_face_tree.query(center)
                if distance <= self.max_face_radius + self.live_smooth.offset_bound:
                    ids = self.edit_faces[nearest]
                    normal = self.live_smooth.surface.point_data["Normals"][ids].mean(axis=0)
                    if self._loaded_scan_editable():
                        normal = self._rotation_transform()[:3, :3] @ normal
            else:
                renderer = self.plotter.renderer
                renderer.SetWorldPoint(*center, 1.)
                renderer.WorldToDisplay()
                pixel = np.array(renderer.GetDisplayPoint()[:2])
                nearby = self._viewport_surface_points(pixel + np.array([[-4, 0], [4, 0], [0, -4], [0, 4]]))
                if all(hit is not None and np.linalg.norm(hit - center) < 2 for hit in nearby):
                    normal = np.cross(nearby[1] - nearby[0], nearby[3] - nearby[2])
            if normal is not None:
                size = np.linalg.norm(normal)
                if size > 1e-9 and abs(normal @ direction) / size > 0.2:
                    normal /= size
                    right = np.cross(screen_up, normal)
                    right /= max(np.linalg.norm(right), 1e-9)
                    screen_up = np.cross(normal, right)
        angles = np.linspace(0.0, 2.0 * np.pi, 41 if surface_cursor else 65)[:-1]
        radius = self.brush_radius.value()
        points = center + radius * (
            np.cos(angles)[:, None] * right + np.sin(angles)[:, None] * screen_up
        )
        actor = self.plotter.renderer.actors.get("brush_cursor")
        color = "#087f8c" if self.edit_tool == "smooth" else "#ff7a00"
        if surface_cursor:
            if self.edit_tool == "smooth" and self.smooth_stroke_faces is not None:
                loop = np.r_[len(points) + 1, np.arange(len(points)), 0]
                self._draw_editor_overlay("brush_cursor", pv.PolyData(points, lines=loop), "#49f0fa", 3)
                self.plotter.render()
                return
            renderer = self.plotter.renderer
            pixels = []
            for point in points:
                renderer.SetWorldPoint(*point, 1.)
                renderer.WorldToDisplay()
                pixels.append(renderer.GetDisplayPoint()[:2])
            samples = self._viewport_surface_points(pixels)
            depth_limit = min(2., max(0.6, radius * 0.45))
            valid = np.array([point is not None and abs((point - center) @ direction) <= depth_limit for point in samples])
            surface_points = np.asarray([hit if ok else point
                                         for hit, point, ok in zip(samples, points, valid, strict=True)])
            indices = np.arange(len(points))
            cursor = pv.PolyData(surface_points, lines=np.c_[np.full(len(points), 2), indices,
                                                           (indices + 1) % len(points)].ravel())
            cursor.cell_data["Cursor RGB"] = np.where((valid & np.roll(valid, -1))[:, None],
                                                     [73, 240, 250], [150, 183, 191]).astype(np.uint8)
            self._draw_editor_overlay("brush_cursor", cursor, "#49f0fa", 3, colors="Cursor RGB")
            self.plotter.render()
            return
        if actor is None or isinstance(actor, vtkActor2D):
            self.plotter.add_mesh(pv.lines_from_points(points, close=True), name="brush_cursor",
                                  pickable=False, color=color, line_width=3, lighting=False, render=False)
        else:
            actor.mapper.dataset.points[:] = points
            actor.prop.color = color
        self.plotter.render()

    def _draw_editor_overlay(self, name, geometry, color, width, *, colors=None):
        renderer = self.plotter.renderer
        actor = renderer.actors.get(name)
        if not isinstance(actor, vtkActor2D):
            actor = vtkActor2D()
            coordinates = vtkCoordinate()
            coordinates.SetCoordinateSystemToWorld()
            mapper = vtkPolyDataMapper2D()
            mapper.SetTransformCoordinate(coordinates)
            actor.SetMapper(mapper)
            actor.SetUseBounds(False)
            renderer.add_actor(actor, name=name, render=False, pickable=False)
        mapper = actor.GetMapper()
        mapper.SetInputData(geometry)
        mapper.SetScalarVisibility(colors is not None)
        if colors is not None:
            geometry.GetCellData().SetActiveScalars(colors)
            mapper.SetScalarModeToUseCellData()
            mapper.SetColorModeToDirectScalars()
        prop = actor.GetProperty()
        prop.SetColor(pv.Color(color).float_rgb)
        prop.SetLineWidth(width)
        prop.SetPointSize(width + 3)

    def _brush_face_ids(
        self, picked: np.ndarray, previous: np.ndarray | None = None
    ) -> np.ndarray:
        """Select a continuous screen-facing brush stroke without mesh gaps."""
        if (
            self.display_face_tree is None
            or self.display_face_centers is None
            or self.edit_face_radii is None
            or self.active_face_mask is None
        ):
            return np.empty(0, dtype=np.int64)

        radius = float(self.brush_radius.value())
        if previous is None:
            samples = picked[None, :]
        else:
            distance = float(np.linalg.norm(picked - previous))
            sample_count = max(2, int(np.ceil(distance / max(radius * 0.3, 0.25))) + 1)
            samples = np.linspace(previous, picked, sample_count)

        direction = np.asarray(self.plotter.camera.direction, dtype=float)
        direction /= max(float(np.linalg.norm(direction)), 1e-9)
        live = self.live_smooth if self.edit_tool == "smooth" else None
        vertices = live.surface.points if live is not None else self.display_vertices
        transform = self._rotation_transform() if live is not None and self._loaded_scan_editable() else None
        depth_limit = min(2.0, max(0.6, radius * 0.45))
        search_radius = radius + depth_limit + self.max_face_radius + (live.offset_bound if live is not None else 0)
        selected_parts: list[np.ndarray] = []

        for sample, nearby in zip(samples, self.display_face_tree.query_ball_point(samples, search_radius), strict=True):
            candidates = np.asarray(nearby, dtype=np.int64)
            if not len(candidates):
                continue
            candidates = candidates[self.active_face_mask[candidates]]
            if not len(candidates):
                continue
            triangles = vertices[self.edit_faces[candidates]]
            if transform is not None:
                triangles = triangles @ transform[:3, :3].T + transform[:3, 3]
            centers = triangles.mean(axis=1) if live is not None else self.display_face_centers[candidates]
            selected_parts.append(brush_patch(
                sample, direction, radius, centers, triangles, candidates, self.edit_face_neighbors, depth_limit,
                sculpt=live is not None,
            ))

        if not selected_parts:
            return np.empty(0, dtype=np.int64)
        return np.unique(np.concatenate(selected_parts))
    def _display_to_world(self, screen_point: np.ndarray) -> np.ndarray:
        renderer = self.plotter.renderer
        focal = np.asarray(self.plotter.camera.focal_point, dtype=float)
        renderer.SetWorldPoint(float(focal[0]), float(focal[1]), float(focal[2]), 1.0)
        renderer.WorldToDisplay()
        depth = renderer.GetDisplayPoint()[2]
        renderer.SetDisplayPoint(float(screen_point[0]), float(screen_point[1]), depth)
        renderer.DisplayToWorld()
        world = np.asarray(renderer.GetWorldPoint(), dtype=float)
        return world[:3] / world[3]

    def _apply_lasso_screen(self) -> None:
        if (
            len(self.lasso_screen_points) < 3
            or self.active_face_mask is None
            or self.display_face_centers is None
        ):
            return
        width, height = self.plotter.render_window.GetSize()
        aspect = self.plotter.renderer.GetTiledAspectRatio()
        vtk_matrix = self.plotter.camera.GetCompositeProjectionTransformMatrix(
            aspect, -1.0, 1.0
        )
        matrix = pv.array_from_vtkmatrix(vtk_matrix)
        clip = self.display_face_centers @ matrix[(0, 1, 3), :3].T + matrix[(0, 1, 3), 3]
        divisor = clip[:, 2]
        ids = np.flatnonzero(self.active_face_mask & (divisor > 1e-12))
        projected = (clip[ids, :2] / divisor[ids, None] + 1.0) * (width / 2, height / 2)
        polygon = np.asarray(self.lasso_screen_points)
        in_box = ((projected >= polygon.min(axis=0)) & (projected <= polygon.max(axis=0))).all(axis=1)
        ids, projected = ids[in_box], projected[in_box]
        x, y = projected[:, 0], projected[:, 1]
        px, py = polygon[:, 0], polygon[:, 1]
        inside = np.zeros(len(projected), dtype=bool)
        previous = len(polygon) - 1
        for index in range(len(polygon)):
            crossing = ((py[index] > y) != (py[previous] > y)) & (
                x < (px[previous] - px[index]) * (y - py[index])
                / (py[previous] - py[index] + 1e-30) + px[index]
            )
            inside ^= crossing
            previous = index
        selected = ids[inside]
        selected = self._lasso_visible_faces(selected)
        self._clear_lasso_visuals(clear_points=True)
        self._mark_faces(selected, "Lasso")

    def _lasso_visible_faces(self, selected):
        mode = self.lasso_depth_mode.currentData()
        if not len(selected) or mode == "through":
            return selected
        camera = self.plotter.camera
        locator = None
        if self.scan_edit_state is not None:
            if self.lasso_locator is None or self.lasso_locator[0] is not self.display_vertices:
                self.lasso_locator = self.display_vertices, lasso_surface_locator(
                    self.display_vertices, self.edit_faces, self.active_face_mask,
                )
            locator = self.lasso_locator[1]
        return visible_face_ids(self.display_vertices, self.edit_faces, self.active_face_mask, selected,
                                np.asarray(camera.position), np.asarray(camera.direction),
                                parallel=bool(camera.GetParallelProjection()),
                                local_depth=self.lasso_depth.value() if mode == "local" else 0.,
                                neighbors=self.edit_face_neighbors if mode == "local" else None,
                                surface_locator=locator)

    def _update_lasso_depth_controls(self):
        lasso = self.edit_tool == "lasso"
        self.lasso_depth_mode.setVisible(lasso)
        self.lasso_depth.setVisible(lasso and self.lasso_depth_mode.currentData() == "local")

    def _on_manual_pick(self, point: np.ndarray) -> None:
        if point is None or self.active_face_mask is None or self.display_face_centers is None:
            return
        picked = np.asarray(point, dtype=float)
        if self.edit_tool == "brush":
            delta = self.display_face_centers - picked
            radius_sq = self.brush_radius.value() ** 2
            selected = np.flatnonzero(
                self.active_face_mask & (np.einsum("ij,ij->i", delta, delta) <= radius_sq)
            )
            self._mark_faces(selected, "Brush")
        elif self.edit_tool == "lasso":
            if len(self.lasso_points) >= 3:
                close_distance = max(self.brush_radius.value() * 1.5, 3.0)
                if np.linalg.norm(picked - self.lasso_points[0]) <= close_distance:
                    self._apply_lasso()
                    self._set_edit_tool(None)
                    self.cleanup_status.setText(
                        "ה־Lasso נסגר והבחירה מסומנת באדום. לחץ מחק מסומן כדי להסיר."
                    )
                    return
            self.lasso_points.append(picked)
            self._draw_lasso_points()
            self.cleanup_status.setText(
                f"Lasso: נבחרו {len(self.lasso_points)} נקודות. לחץ Apply Lasso בסיום."
            )

    def _draw_lasso_points(self) -> None:
        self._clear_lasso_visuals(clear_points=False)
        if not self.lasso_points:
            return
        points = np.asarray(self.lasso_points)
        self.plotter.add_points(
            points,
            name="manual_lasso_points",
            pickable=False,
            color="#ff7a00",
            point_size=12,
            render_points_as_spheres=True,
        )
        if len(points) >= 2:
            self.plotter.add_mesh(
                pv.lines_from_points(points, close=False),
                name="manual_lasso_line",
                pickable=False,
                color="#ff7a00",
                line_width=3,
            )

    def _clear_lasso_visuals(self, clear_points: bool = True) -> None:
        self.plotter.remove_actor("manual_lasso_points", render=False)
        self.plotter.remove_actor("manual_lasso_line", render=False)
        if clear_points:
            if hasattr(self, "lasso_overlay"):
                self.lasso_overlay.clear()
            self.lasso_points.clear()
            self.lasso_screen_points.clear()

    @Slot()
    def _apply_lasso(self) -> None:
        if len(self.lasso_points) < 3 or self.active_face_mask is None or self.display_face_centers is None:
            self.cleanup_status.setText("Lasso דורש לפחות 3 נקודות סביב האזור למחיקה.")
            return
        points = np.asarray(self.lasso_points)
        center = points.mean(axis=0)
        _, _, vh = np.linalg.svd(points - center, full_matrices=False)
        basis = vh[:2]
        normal = vh[2]
        polygon = (points - center) @ basis.T
        projected = (self.display_face_centers - center) @ basis.T
        depth = np.abs((self.display_face_centers - center) @ normal)
        x, y = projected[:, 0], projected[:, 1]
        inside = np.zeros(len(projected), dtype=bool)
        px, py = polygon[:, 0], polygon[:, 1]
        j = len(polygon) - 1
        for i in range(len(polygon)):
            crossing = ((py[i] > y) != (py[j] > y)) & (
                x < (px[j] - px[i]) * (y - py[i]) / (py[j] - py[i] + 1e-30) + px[i]
            )
            inside ^= crossing
            j = i
        depth_limit = max(self.brush_radius.value() * 2.0, 4.0)
        selected = np.flatnonzero(self.active_face_mask & inside & (depth <= depth_limit))
        selected = self._lasso_visible_faces(selected)
        self._clear_lasso_visuals(clear_points=True)
        self._mark_faces(selected, "Lasso")

    def _mark_faces(self, face_ids: np.ndarray, tool_name: str) -> None:
        if self.pending_face_mask is None or not len(face_ids):
            self.cleanup_status.setText(f"{tool_name}: לא נמצא אזור לסימון. נסה שוב.")
            return
        face_ids = np.asarray(face_ids, dtype=np.int64)
        face_ids = face_ids[self.active_face_mask[face_ids]]
        if self.pending_face_mask[face_ids].all():
            return
        self.pending_face_mask[face_ids] = True
        self._draw_selection_preview(render=tool_name != "Brush")
        count = int(np.count_nonzero(self.pending_face_mask))
        if self.scan_edit_state is not None and self._has_open_printable_draft():
            action = "לחץ Delete only בסיום."
        elif self.printable_editable_faces is not None and np.any(
            self.pending_face_mask & ~self.printable_editable_faces
        ):
            action = "הסימון נוגע בתחתית. Delete only ימחק אותו וישאיר פתח לעריכה."
        else:
            action = "בחר Delete only או Delete & fill."
        if tool_name == "Trace":
            action = "לחץ עוד נקודה לאורך החוט, או קליק ימני / Enter לסיום ובחירת עובי."
        self.cleanup_status.setText(f"{tool_name}: מסומנים באדום {count:,} משולשים. {action}")

    def _unmark_faces(self, face_ids: np.ndarray) -> None:
        if self.pending_face_mask is None or not len(face_ids):
            return
        if not self.pending_face_mask[face_ids].any():
            return
        self.pending_face_mask[face_ids] = False
        self._draw_selection_preview(render=False)
        count = int(np.count_nonzero(self.pending_face_mask))
        self.cleanup_status.setText(
            f"Brush: הוסר הסימון באזור. נשארו {count:,} משולשים אדומים."
        )

    def _draw_selection_preview(self, *, render=True) -> None:
        if (
            (self.current_stage_name != "Loaded scan" and self.scan_edit_state is None)
            or self.pending_face_mask is None
            or self.edit_vertices is None
            or self.edit_faces is None
            or not np.any(self.pending_face_mask)
        ):
            self.plotter.remove_actor("manual_selection_preview", render=render)
            self._update_selection_dock(False)
            return
        self._update_selection_dock(True)
        cells = pv.CellArray.from_regular_cells(self.edit_faces[self.pending_face_mask])
        actor = self.plotter.renderer.actors.get("manual_selection_preview")
        if actor is None:
            overlay = pv.PolyData(self.edit_vertices, cells)
            actor = self.plotter.add_mesh(overlay, name="manual_selection_preview", pickable=False,
                                          color="#ef3340", opacity=0.5, smooth_shading=False,
                                          lighting=False, render=False)
        else:
            actor.mapper.dataset.SetPolys(cells)
        actor.mapper.SetResolveCoincidentTopologyToPolygonOffset()
        actor.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(0, -4)
        actor.user_matrix = self._rotation_transform()
        if render:
            self.plotter.render()

    def _update_selection_dock(self, has_selection: bool | None = None) -> None:
        """Show the marked-area actions in a movable panel while an area is marked.

        Without an argument the marked-area state is kept.
        """
        newly_marked = bool(has_selection) and not getattr(self, "_selection_marked", False)
        if has_selection is None:
            has_selection = getattr(self, "_selection_marked", False)
        self._selection_marked = has_selection
        dock = getattr(self, "_selection_dock", None)
        if dock is None:
            if not has_selection:
                return
            dock = QDockWidget("⠿", self)
            dock.setObjectName("selection_actions_dock")
            body = QWidget(dock)
            column = QVBoxLayout(body)
            column.setContentsMargins(3, 3, 3, 3)
            column.setSpacing(3)
            self._selection_count = QLabel()
            self._selection_count.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._selection_count.setToolTip("מספר המשולשים המסומנים")
            column.addWidget(self._selection_count)
            self._selection_buttons = {}
            for key, source, tip, handler in (
                ("delete", self.delete_only_button, "Delete / מחיקה: מוחק רק את המשולשים שסומנו, בלי למלא את הפתח.",
                 lambda: self._delete_marked_faces(delete_only=True)),
                ("delete_fill", self.apply_lasso_button, "Delete & Fill / מחיקה ומילוי: מוחק את האזור המסומן וממלא את הפתח שנוצר.",
                 lambda: self._delete_marked_faces()),
                ("fill", self.fill_hole_button, "Fill / מילוי: מאתר פתחים ברשת ופותח את בחירת הפתחים למילוי.",
                 lambda: self._find_and_fill_hole()),
                ("spacer", self.retainer_spacer_button, "Retainer spacer / מרווח לקיבוע: מוסיף שכבת נפח קטנה על האזור המסומן, שדועכת לקצוות, כדי שהמודל לא ייתפס על חוט הקיבוע.",
                 lambda: self._add_retainer_spacer()),
            ):
                button = QToolButton(body)
                button.setObjectName("mesh_tool")
                button.setIcon(source.icon())
                button.setIconSize(source.iconSize())
                button.setFixedSize(source.size() if source.size().isValid() and source.width() > 0 else QSize(30, 30))
                button.setToolTip(tip)
                button.setAccessibleName(tip.split(":")[0])
                button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                button.clicked.connect(lambda _checked=False, run=handler: run())
                column.addWidget(button, 0, Qt.AlignmentFlag.AlignHCenter)
                self._selection_buttons[key] = button
            column.addStretch(1)
            dock.setWidget(body)
            fresh = not self.settings_store.contains("docks/selection_actions_dock/area")
            self._register_dock(dock, Qt.DockWidgetArea.RightDockWidgetArea)
            if fresh and self.dockWidgetArea(self.mesh_tools_strip) == Qt.DockWidgetArea.RightDockWidgetArea:
                self.splitDockWidget(self.mesh_tools_strip, dock, Qt.Orientation.Vertical)
                self.resizeDocks([self.mesh_tools_strip, dock], [600, 150], Qt.Orientation.Vertical)
            self._selection_dock = dock
        if has_selection:
            count = int(np.count_nonzero(self.pending_face_mask)) if self.pending_face_mask is not None else 0
            self._selection_count.setText(f"{count:,}")
            self._selection_buttons["delete"].setEnabled(self.delete_only_button.isEnabled())
            self._selection_buttons["delete_fill"].setEnabled(self.apply_lasso_button.isEnabled())
            self._selection_buttons["fill"].setEnabled(self.fill_hole_button.isEnabled())
            self._selection_buttons["spacer"].setEnabled(self.delete_only_button.isEnabled())
        dock.setVisible(has_selection)
        if newly_marked:
            # The panel may sit behind another panel's tab, or float on a screen that is gone.
            if dock.isFloating() and QApplication.screenAt(dock.frameGeometry().center()) is None:
                dock.setFloating(False)
            dock.raise_()

    def _clear_pending_selection(self) -> None:
        if self.pending_face_mask is None:
            return
        self.pending_face_mask[:] = False
        self._draw_selection_preview()
        self.plotter.render()

    @Slot()
    def _cancel_manual_selection(self) -> None:
        if self.busy:
            return
        self._clear_pending_selection()
        self.cleanup_status.setText("הסימון האדום בוטל ללא מחיקת משולשים.")

    @Slot()
    def _delete_marked_faces(self, *, delete_only=False) -> None:
        if (self.busy or self.pending_face_mask is None
                or (self.current_stage_name != "Loaded scan" and self.scan_edit_state is None)):
            return
        selected = np.flatnonzero(self.pending_face_mask & self.active_face_mask)
        if not len(selected):
            self.cleanup_status.setText("אין אזור אדום למחיקה. בחר Brush או Lasso וסמן אזור.")
            return
        if self.scan_edit_state is not None:
            self._start_printable_edit(selected, smooth=False, operation="delete_only" if delete_only else None)
            return
        if not delete_only:
            selected = np.searchsorted(np.flatnonzero(self.active_face_mask), selected)
            self._start_printable_edit(selected, smooth=False, operation="scan_delete_fill")
            return
        self.pending_face_mask[:] = False
        self._remove_faces(selected, "Delete only")

    def _add_retainer_spacer(self):
        """Add a thin, edge-faded layer over the marked area, so a lingual retainer does not lock the model."""
        from .printable_edit import retainer_spacer_points

        if (self.busy or self.pending_face_mask is None
                or (self.current_stage_name != "Loaded scan" and self.scan_edit_state is None)):
            self.cleanup_status.setText("סמן את אזור הקיבוע בסריקה עם Brush או Lasso, ואז לחץ על מרווח לקיבוע.")
            return
        marked = np.flatnonzero(self.pending_face_mask & self.active_face_mask)
        if not len(marked):
            self.cleanup_status.setText("אין אזור מסומן. סמן את חוט הקיבוע עם Brush או Lasso.")
            return
        thickness, accepted = QInputDialog.getDouble(
            self, self._t("Retainer spacer"), self._t("Added thickness (mm) / עובי הנפח המוסף (מ״מ)"),
            self.settings_store.value("retainer_spacer_mm", 0.3, type=float), 0.1, 1.5, 2, step=0.1)
        if not accepted:
            return
        self.settings_store.setValue("retainer_spacer_mm", thickness)
        if self._loaded_scan_editable():
            target = self._source_edit_mesh()
            local = np.searchsorted(np.flatnonzero(self.active_face_mask), marked)
        elif self.printable_edit_mesh is not None and self.scan_edit_state is not None:
            target = self.printable_edit_mesh
            local = marked[self.printable_editable_faces[marked]]
            if not len(local):
                self.cleanup_status.setText("האזור המסומן נמצא בבסיס שאינו ניתן לעריכה.")
                return
        else:
            return
        points = retainer_spacer_points(target.vertices, target.faces, local, thickness)
        if not np.any(points != np.asarray(target.vertices)):
            self.cleanup_status.setText("אין שינוי: האזור המסומן קטן מדי.")
            return
        self.pending_face_mask[:] = False
        self._draw_selection_preview()
        self._start_printable_edit(local, smooth=True, smoothed_vertices=points.copy(), operation="add_volume")

    @Slot()
    def _standing_option_clicked(self):
        if self.standing_batch.isChecked() or self.standing_foot_engraving.isChecked():
            self._preview_standing_from_sidebar()

    @Slot()
    def _preview_standing_from_sidebar(self):
        if self.busy or self._support_dialog is not None:
            return
        if self._printable_target() is None and self.result is not None and self.result.final_mesh is not None:
            self._choose_stage("Printable model")
        mesh = self._printable_target()
        if mesh is None or str(mesh.metadata.get("model_type")).startswith("Standing "):
            message = ("Open a flat printable model to preview the standing foot. / "
                       "פתח מודל מוכן עם בסיס שטוח כדי להציג את הרגלית.")
            self.statusBar().showMessage(self._t(message), 7000)
            return
        self._open_print_support(sidebar_preview=True)

    def _show_viewport_hint(self, text):
        label = getattr(self, "_viewport_hint", None)
        parent = self.plotter.interactor
        if label is None:
            label = QLabel(parent)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setWordWrap(True)
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            label.setStyleSheet("background: rgba(15, 108, 117, 235); color: white; font-size: 15px; font-weight: 700;"
                                " padding: 8px 18px; border-radius: 8px;")
            self._viewport_hint = label
        label.setText(text)
        width = min(max(parent.width() - 40, 200), 760)
        label.setFixedWidth(width)
        label.adjustSize()
        label.move(max(0, (parent.width() - label.width()) // 2), 12)
        label.show()
        label.raise_()

    def _hide_viewport_hint(self):
        label = getattr(self, "_viewport_hint", None)
        if label is not None:
            label.hide()

    def _restore_support_origin(self, origin, record):
        """Put the model with its bar back after the bar dialog was cancelled or the rebuild failed."""
        mesh, report = origin
        if self.result is None or self.result.final_mesh is mesh:
            return
        self._set_printable_version(mesh, report)
        if record is not None:
            record = dict(record)
            record["origin"] = None
            self.support_records[id(mesh)] = record
        self._refresh_reference_panel()

    def _has_support_bar(self):
        return bool(self.result is not None and self.current_stage_name == "Printable model"
                    and self.result.final_mesh is not None and id(self.result.final_mesh) in self.support_records)

    @Slot()
    def _remove_support_bar(self):
        if self.busy or not self._has_support_bar():
            return
        current = self.result.final_mesh
        base = self.support_records[id(current)]["base"]
        self.printable_undo.append((current, self.result.report))
        self.printable_undo = self.printable_undo[-5:]
        self.printable_redo.clear()
        self._set_printable_version(base, MeshReport.from_mesh(base))
        self.cleanup_status.setText(self._t("The bar was removed. Undo brings it back. / הבר הוסר. Undo מחזיר אותו."))
        self._refresh_reference_panel()

    @Slot()
    def _open_print_support(self, *, sidebar_preview=False) -> None:
        from .print_support import (
            automatic_rear_anchors, rear_bar, standing_bed_transform,
            standing_foot_metrics, standing_placement, support_lettering, overhang_area, overhang_faces,
        )

        record = None
        origin = None
        if (not sidebar_preview and self.result is not None and self.current_stage_name == "Printable model"
                and not self.busy and self._support_dialog is None):
            record = self.support_records.get(id(self.result.final_mesh))
        if record is not None:
            # Edit an attached bar: show the model as it was before the bar and rebuild from there.
            origin = (self.result.final_mesh, self.result.report)
            mesh = record["base"]
            self._set_printable_version(mesh, MeshReport.from_mesh(mesh))
        else:
            mesh = self._printable_target() if sidebar_preview else self._printable_for_tool(self._open_print_support)
        if (mesh is None or self.busy or self._support_dialog is not None
                or str(mesh.metadata.get("model_type")).startswith("Standing ")):
            return
        committed = False
        self._set_edit_tool(None)
        dialog = QDialog(self)
        dialog.setWindowTitle(self._t("Standing base preview / תצוגה מקדימה של בסיס בעמידה")
                              if sidebar_preview else "Print supports / תמיכות להדפסה")
        dialog.resize(*((360, 175) if sidebar_preview else (460, 510)))
        dialog.setProperty("standingSidebarPreview", sidebar_preview)
        form = QFormLayout(dialog)
        mode = QComboBox(dialog)
        mode.addItem("Rear bar / בר אחורי", False)
        mode.addItem("Standing STL / בסיס להדפסה בעמידה", True)
        form.addRow(mode)
        if sidebar_preview:
            mode.setCurrentIndex(1)
        hint = QLabel(self._t("Rotate the model, then hold SHIFT and left-click to place the bar at each rear end. / סובב את המודל, החזק SHIFT ולחץ קליק שמאלי כדי למקם את הבר בכל קצה אחורי."))
        hint.setWordWrap(True)
        form.addRow(hint)

        def measurement(label, minimum, maximum, value, suffix=" mm"):
            field = ScrollSafeDoubleSpinBox(dialog)
            field.setRange(minimum, maximum)
            field.setSingleStep(0.25)
            field.setValue(value)
            field.setSuffix(suffix)
            form.addRow(self._t(label), field)
            return field

        depth = measurement("Bar thickness / עובי הבר", 1.5, 15, self.standing_bar_thickness.value())
        height = measurement("Bar height / גובה הבר", 1, 15, self.standing_bar_height.value())
        offset = measurement("Rear offset / הזזה לאחור", -8, 8, 0)
        lateral = measurement("Side offset / הזזה ימינה–שמאלה", -20, 20, 0)
        vertical = measurement("Vertical offset / הזזה למעלה–למטה", -15, 15, 0)
        overlap = measurement("Overlap at each end / חפיפה בקצוות", 0.5, 20, 2)
        tilt = measurement("Tilt from vertical / הטיה מהאנך", 0, 45, self.standing_tilt.value(), "°")
        foot_width = measurement("Foot depth / עומק הרגלית", 4, 24, self.standing_foot_depth.value())
        level_ends = QCheckBox(self._t('Level both rear ends'))
        level_ends.setChecked(True)
        level_ends.setToolTip(self._t("Levels the model using the height difference between the two attachment points. The foot stays flat on the build plate. / מיישר את המודל לפי הפרשי הגובה בין שתי נקודות החיבור. הרגלית נשארת שטוחה על משטח ההדפסה."))
        form.addRow(level_ends)
        engrave = QCheckBox(self._t('Engrave on bar'))
        form.addRow(engrave)
        name = QLineEdit(self.engraving_name.text().strip())
        name.setPlaceholderText(self._t("Type the engraving name here / הקלד כאן את השם לחריטה"))
        form.addRow(self._t("Engraving name / שם לחריטה"), name)
        letter_height = measurement("Letter height / גובה אותיות", 1.05, 50, self.engraving_height.value())
        letter_depth = measurement("Letter depth / עומק חריטה", 0.05, 30, self.engraving_depth.value())
        if sidebar_preview:
            for source, target in ((self.engraving_height, letter_height), (self.engraving_depth, letter_depth)):
                target.setRange(source.minimum(), source.maximum())
        fit_text = QCheckBox(self._t('Auto-fit text'))
        fit_text.setChecked(True)
        fit_text.setToolTip(self._t("Reduces the letter height or engraving depth to fit the bar. Proportions follow the font. / מקטין את גובה האותיות או עומק החריטה לפי מידות הבר. הגובה והרוחב נשמרים לפי יחס הגופן."))
        form.addRow(fit_text)
        overhang_label = QLabel()
        overhang_label.setWordWrap(True)
        form.addRow(overhang_label)
        suggest_tilt = QPushButton(self._t("Suggest the best tilt / הצע זווית הטיה מיטבית"))
        suggest_tilt.setToolTip(self._t(
            "Tries tilts from 0 to 45 degrees and picks the one with the least area that needs supports, "
            "while the center of mass stays over the foot. / בודק זוויות מ־0 עד 45 מעלות ובוחר את זו עם הכי פחות שטח שדורש תמיכות, "
            "כשמרכז המסה נשאר מעל הרגלית."))
        form.addRow(suggest_tilt)
        print_check = QLabel()
        print_check.setWordWrap(True)
        print_check.setToolTip(self._t("Geometric estimate from the center of mass and foot area. Check islands and supports in the slicer. / אומדן גיאומטרי לפי מרכז המסה ושטח הרגלית. בסלייסר אפשר לבדוק איים ותמיכות."))
        form.addRow(print_check)
        lettering_check = QLabel()
        lettering_check.setWordWrap(True)
        form.addRow(lettering_check)
        lettering_image = QLabel()
        lettering_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lettering_image.setToolTip(self._t("The actual engraving shape, seen from the front / צורת החריטה בפועל, כפי שהיא נראית ממול"))
        form.addRow(lettering_image)
        show_lettering = QPushButton(self._t("Show engraved side / הצג את צד החריטה"))
        form.addRow(show_lettering)
        reset = QPushButton(self._t('Reset anchors'))
        form.addRow(reset)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        apply = buttons.button(QDialogButtonBox.StandardButton.Ok)
        form.addRow(buttons)
        if sidebar_preview:
            for field in (mode, depth, height, offset, lateral, vertical, overlap, tilt, foot_width, reset, engrave):
                form.setRowVisible(field, False)
            apply.hide()
            buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(self._t("Close preview / סגור תצוגה מקדימה"))
        anchors = []
        original_camera = self.plotter.camera_position
        original_scale = self.plotter.camera.parallel_scale
        original_matrix = self.mesh_actor.user_matrix.copy()
        display_matrix = original_matrix
        previous_standing = False
        engraving_normal = None
        rear_candidates = ()
        candidate_height = None
        sidebar_connections = []
        last_placement = {}

        def placement():
            points = np.asarray(anchors) + [0, 0, vertical.value()]
            return points, {
                "depth": depth.value(), "height": height.value(), "offset": offset.value(),
                "overlap": overlap.value(), "lateral": lateral.value(),
                "level_ends": bool(mode.currentData()) and level_ends.isChecked(),
            }

        def preview():
            nonlocal display_matrix, previous_standing, engraving_normal, rear_candidates, candidate_height
            standing = bool(mode.currentData())
            for field in (tilt, foot_width, level_ends):
                form.setRowVisible(field, standing and not sidebar_preview)
            form.setRowVisible(print_check, standing)
            form.setRowVisible(overhang_label, standing)
            form.setRowVisible(suggest_tilt, standing and not sidebar_preview)
            self.plotter.remove_actor("support_overhang_preview", render=False)
            overhang_label.clear()
            last_placement.clear()
            engrave.setText("Engrave on foot / חריטה על הרגלית" if standing else "Engrave on bar / חריטה על הבר")
            print_check.clear()
            lettering_check.clear()
            for field in (name, letter_height, letter_depth, fit_text):
                form.setRowVisible(field, engrave.isChecked() and not sidebar_preview)
            for field in (lettering_check, show_lettering):
                form.setRowVisible(field, engrave.isChecked())
            form.setRowVisible(lettering_image, False)
            apply.setText("Apply standing base" if standing else "Attach rear bar")
            self.plotter.remove_actor("support_bar_preview", render=False)
            self.plotter.remove_actor("support_foot_preview", render=False)
            self.plotter.remove_actor("support_anchor_preview", render=False)
            self.plotter.remove_actor("support_text_preview", render=False)
            show_lettering.setEnabled(False)
            engraving_normal = None
            apply.setEnabled(False)
            display_matrix = original_matrix
            foot = None
            bar, frame = None, None
            if sidebar_preview:
                placement_error = None
                if candidate_height != height.value():
                    candidate_height = height.value()
                    try:
                        rear_candidates = tuple(automatic_rear_anchors(mesh, candidate_height))
                    except (ValueError, RuntimeError):
                        rear_candidates = ()
                anchors.clear()
                for pair in rear_candidates:
                    try:
                        bar, frame = rear_bar(mesh, pair, depth=depth.value(), height=height.value(),
                                              offset=0., overlap=2., level_ends=True)
                        display_matrix, foot = standing_placement(mesh, bar, frame, tilt.value(), foot_width.value())
                    except ValueError as exc:
                        placement_error = str(exc)
                        continue
                    anchors.extend(pair)
                    break
            if len(anchors) == 2:
                self._hide_viewport_hint()
                points, options = placement()
                try:
                    if not sidebar_preview:
                        bar, frame = rear_bar(mesh, points, **options)
                        if standing:
                            display_matrix, foot = standing_placement(mesh, bar, frame, tilt.value(), foot_width.value())
                except ValueError as exc:
                    hint.setText(str(exc))
                else:
                    preview_surface = pv.PolyData(trimesh.transform_points(bar.vertices, display_matrix),
                                                  pv.CellArray.from_regular_cells(bar.faces))
                    self.plotter.add_mesh(preview_surface, name="support_bar_preview", color="#55cad8", opacity=0.6,
                                          pickable=False, reset_camera=False, render=False)
                    apply.setEnabled(True)
                    if engrave.isChecked():
                        try:
                            if not name.text().strip():
                                raise ValueError(self._t("There is no patient name for the foot engraving. / חסר שם מטופל לחריטה על הרגלית."))
                            _, glyphs, fitted_height, fitted_depth = support_lettering(
                                bar, frame, name.text().strip(), self.engraving_font.currentFont().family(),
                                letter_height.value(), letter_depth.value(), autofit=fit_text.isChecked(), foot=foot,
                            )
                        except ValueError as exc:
                            lettering_check.setText(str(exc))
                            apply.setEnabled(False)
                        else:
                            target = self._t("Foot wall / דופן הרגלית" if standing else "Bar wall / דופן הבר")
                            sizes = self._t(f"Height {fitted_height:.2f} mm · Depth {fitted_depth:.2f} mm / "
                                            f"גובה {fitted_height:.2f} מ״מ · עומק {fitted_depth:.2f} מ״מ")
                            lettering_check.setText(f"{target} · {sizes}")
                            overlay = pv.PolyData(glyphs.vertices, pv.CellArray.from_regular_cells(glyphs.faces))
                            label_actor = self.plotter.add_mesh(
                                overlay, name="support_text_preview", color="#ffbf68",
                                pickable=False, lighting=False, reset_camera=False, render=False,
                            )
                            label_actor.mapper.SetResolveCoincidentTopologyToPolygonOffset()
                            label_actor.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(0, -4)
                            across = np.array([1., 0., 0.]) if standing else frame[:3, 0]
                            lettering_image.setPixmap(self._support_lettering_thumbnail(glyphs, across))
                            form.setRowVisible(lettering_image, True)
                            engraving_normal = np.array([0., -1., 0.]) if standing else -frame[:3, 1].copy()
                            show_lettering.setEnabled(True)
                    if sidebar_preview:
                        hint.setText(self._t("Automatic preview with the current settings. / תצוגה אוטומטית לפי ההגדרות הנוכחיות."))
                    else:
                        hint.setText(self._t("Adjust the bar position using the preview. / כוון את מיקום הבר לפי התצוגה.")
                                     if not standing else self._t("The model and foot are tilted in the preview. Approve, then export with Export. / המודל והרגלית מוטים בתצוגה. אשר ואז ייצא דרך Export."))
            else:
                hint.setText((placement_error or self._t("Could not locate two rear attachment points. / לא נמצאו שתי נקודות חיבור אחוריות."))
                             if sidebar_preview else self._t(f"Hold SHIFT and left-click to place the bar at each rear end ({len(anchors)}/2). / החזק SHIFT ולחץ קליק שמאלי כדי למקם את הבר בכל קצה אחורי ({len(anchors)}/2)."))
                bar, frame = None, None
                if not sidebar_preview:
                    self.statusBar().showMessage(hint.text(), 15000)
                    self._show_viewport_hint(hint.text())
            if standing and foot is None:
                if frame is None:
                    frame = np.eye(4)
                    frame[:3, :3] = np.diag([-1., -1., 1.])
                    direction = np.asarray(mesh.metadata.get("engraving_rear_rotation", []))
                    if direction.shape == (2, 2):
                        frame[:2, :2] = -direction
                    frame[:3, 3] = mesh.bounds.mean(axis=0)
                display_matrix = standing_bed_transform(mesh, frame, tilt.value(), bar)
            if foot is not None:
                center = trimesh.transform_points(np.asarray(mesh.center_mass)[None, :], display_matrix)[0]
                area, clearance = standing_foot_metrics(foot, center)
                relation = (self._t(f"Center of mass inside, {clearance:.1f} mm from the edge / מרכז המסה בפנים, {clearance:.1f} מ״מ מהקצה")
                            if clearance >= 0 else self._t(f"Center of mass outside the foot by {-clearance:.1f} mm / מרכז המסה מחוץ לרגלית ב־{-clearance:.1f} מ״מ"))
                print_check.setText(self._t(f"Estimated foot area {area:.0f} mm² / שטח רגלית משוער {area:.0f} ממ״ר") + f" · {relation}")
                if bar is not None:
                    last_placement.update(bar=bar, frame=frame)
                mask = overhang_faces(mesh, display_matrix)
                if mask.any():
                    patch = mesh.submesh([np.flatnonzero(mask)], append=True)
                    self.plotter.add_mesh(
                        pv.PolyData(trimesh.transform_points(patch.vertices, display_matrix),
                                    pv.CellArray.from_regular_cells(patch.faces)),
                        name="support_overhang_preview", color="#ff4d4d", opacity=0.95, pickable=False,
                        reset_camera=False, render=False)
                overhang_label.setText(self._t(
                    f"Red areas need supports: {mesh.area_faces[mask].sum():.0f} mm² at {tilt.value():g}° tilt. / "
                    f"האזורים באדום דורשים תמיכות: {mesh.area_faces[mask].sum():.0f} ממ״ר בהטיה של {tilt.value():g}°."))
                self.plotter.add_mesh(pv.PolyData(foot.vertices, pv.CellArray.from_regular_cells(foot.faces)),
                                      name="support_foot_preview", color="#55cad8", pickable=False,
                                      reset_camera=False, render=False)
            if anchors and not sidebar_preview:
                self.plotter.add_points(trimesh.transform_points(anchors, display_matrix),
                                        name="support_anchor_preview", color="#ffb62c",
                                        point_size=12, render_points_as_spheres=True, pickable=False,
                                        reset_camera=False, render=False)
            self.mesh_actor.user_matrix = display_matrix
            grid_bounds = np.asarray(self.mesh_actor.bounds).reshape(3, 2).T.copy()
            if standing:
                grid_bounds[0, 2] = 0.
            self._redraw_reference_grid(grid_bounds)
            if previous_standing != standing:
                if standing:
                    self.plotter.view_isometric(render=False)
                    self.plotter.reset_camera(render=False)
                else:
                    self.plotter.camera_position = original_camera
                    self.plotter.camera.parallel_scale = original_scale
                previous_standing = standing
            self.plotter.renderer.reset_camera_clipping_range()
            self.plotter.render()

        def change_mode():
            if mode.currentData() and not anchors:
                try:
                    anchors.extend(next(automatic_rear_anchors(mesh, height.value()), ()))
                except (ValueError, RuntimeError):
                    pass
            preview()

        def pick(position):
            if self._printable_target() is not mesh or len(anchors) == 2:
                return
            point = self._pick_display_point(self._event_to_display(position))
            if point is not None:
                anchors.append(trimesh.transform_points(point[None, :], np.linalg.inv(display_matrix))[0])
                preview()

        def clear():
            anchors.clear()
            preview()

        def face_lettering():
            if engraving_normal is not None:
                self.plotter.view_vector(engraving_normal + [0., 0., 0.13], viewup=(0., 0., 1.), render=False)
                self.plotter.reset_camera()

        def engraving_toggled(checked):
            preview()
            if checked:
                name.setFocus()
                name.selectAll()
                face_lettering()

        def commit():
            if sidebar_preview:
                return
            if self._printable_target() is not mesh or self.busy:
                dialog.reject()
                return
            points, options = placement()
            text = name.text().strip() if engrave.isChecked() else ""
            if engrave.isChecked() and not text:
                hint.setText(self._t("Enter the text to engrave on the bar. / הזן טקסט לחריטה על הבר."))
                return
            options.update(text=text, font=self.engraving_font.currentFont().family(),
                           letter_height=letter_height.value(), letter_depth=letter_depth.value(),
                           autofit=fit_text.isChecked())
            standing = bool(mode.currentData())
            if standing:
                options.update(tilt=tilt.value(), foot_depth=foot_width.value())
            nonlocal committed
            committed = True
            self._pending_support = {
                "base": mesh, "standing": standing, "origin": origin,
                "anchors": [np.asarray(point, dtype=float).copy() for point in anchors],
                "values": {"depth": depth.value(), "height": height.value(), "offset": offset.value(),
                           "lateral": lateral.value(), "vertical": vertical.value(), "overlap": overlap.value(),
                           "tilt": tilt.value(), "foot_width": foot_width.value(), "level_ends": level_ends.isChecked(),
                           "engrave": engrave.isChecked(), "name": name.text(), "letter_height": letter_height.value(),
                           "letter_depth": letter_depth.value(), "fit_text": fit_text.isChecked()},
            }
            dialog.accept()
            self._start_printable_edit((points, options, self.engraving_sources.get(id(mesh))),
                                       smooth=False, operation="upright_support" if standing else "rear_support")

        def finish(_result):
            self._hide_viewport_hint()
            if origin is not None and not committed and not self.busy:
                self._restore_support_origin(origin, record)
            for signal, handler in sidebar_connections:
                signal.disconnect(handler)
            self._support_dialog = None
            self._support_picker = None
            self.plotter.remove_actor("support_anchor_preview", render=False)
            self.plotter.remove_actor("support_foot_preview", render=False)
            self.plotter.remove_actor("support_text_preview", render=False)
            self.plotter.remove_actor("support_overhang_preview", render=False)
            self.mesh_actor.user_matrix = original_matrix
            self.plotter.camera_position = original_camera
            self.plotter.camera.parallel_scale = original_scale
            self._redraw_reference_grid(mesh.bounds)
            self.plotter.remove_actor("support_bar_preview", render=True)
            self._update_edit_controls()
            dialog.deleteLater()

        def suggest():
            if "bar" not in last_placement:
                return
            best = None
            for angle in range(0, 46, 3):
                try:
                    matrix, candidate = standing_placement(mesh, last_placement["bar"], last_placement["frame"],
                                                           float(angle), foot_width.value())
                except ValueError:
                    continue
                center = trimesh.transform_points(np.asarray(mesh.center_mass)[None, :], matrix)[0]
                _, clearance = standing_foot_metrics(candidate, center)
                if clearance < 1.0:
                    continue
                score = overhang_area(mesh, matrix)
                if best is None or score < best[1] - 1e-6:
                    best = (angle, score)
            if best is None:
                overhang_label.setText(self._t(
                    "No tilt keeps the center of mass over the foot. Increase the foot depth. / "
                    "אין זווית שבה מרכז המסה נשאר מעל הרגלית. הגדל את עומק הרגלית."))
                return
            tilt.setValue(best[0])
            overhang_label.setText(overhang_label.text() + "\n" + self._t(
                f"Best tilt found: {best[0]}° · {best[1]:.0f} mm² need supports. / "
                f"הזווית המיטבית: {best[0]}° · {best[1]:.0f} ממ״ר דורשים תמיכות."))

        suggest_tilt.clicked.connect(suggest)
        reset.clicked.connect(clear)
        buttons.accepted.connect(commit)
        buttons.rejected.connect(dialog.reject)
        dialog.finished.connect(finish)
        for field in (depth, height, offset, lateral, vertical, overlap, tilt, foot_width, letter_height, letter_depth):
            field.valueChanged.connect(preview)
        fit_text.toggled.connect(preview)
        level_ends.toggled.connect(preview)
        engrave.toggled.connect(engraving_toggled)
        show_lettering.clicked.connect(face_lettering)
        name.textChanged.connect(preview)
        mode.currentIndexChanged.connect(change_mode)
        if record is not None:
            values = record["values"]
            for field, key in ((depth, "depth"), (height, "height"), (offset, "offset"), (lateral, "lateral"),
                               (vertical, "vertical"), (overlap, "overlap"), (tilt, "tilt"),
                               (foot_width, "foot_width"), (letter_height, "letter_height"),
                               (letter_depth, "letter_depth")):
                with QSignalBlocker(field):
                    field.setValue(values[key])
            for box, key in ((level_ends, "level_ends"), (engrave, "engrave"), (fit_text, "fit_text")):
                with QSignalBlocker(box):
                    box.setChecked(values[key])
            with QSignalBlocker(name):
                name.setText(values["name"])
            with QSignalBlocker(mode):
                mode.setCurrentIndex(1 if record["standing"] else 0)
            anchors.extend(np.asarray(point, dtype=float).copy() for point in record["anchors"])
        self._support_dialog = dialog
        self._support_picker = None if sidebar_preview else pick
        self.print_support_button.setEnabled(False)
        if sidebar_preview:
            timer = QTimer(dialog)
            timer.setSingleShot(True)
            timer.setInterval(100)
            fields = ((self.standing_bar_thickness, depth), (self.standing_bar_height, height),
                      (self.standing_tilt, tilt), (self.standing_foot_depth, foot_width),
                      (self.engraving_height, letter_height), (self.engraving_depth, letter_depth))

            def refresh():
                was_engraving = engrave.isChecked()
                for source, target in fields:
                    with QSignalBlocker(target):
                        target.setValue(source.value())
                for target, value in ((fit_text, self.engraving_autofit.isChecked()),
                                      (engrave, self.standing_foot_engraving.isChecked())):
                    with QSignalBlocker(target):
                        target.setChecked(value)
                name_text = scan_details(self.source_path)[0] if self.source_path is not None else self.engraving_name.text().strip()
                with QSignalBlocker(name):
                    name.setText(name_text)
                preview()
                if engrave.isChecked() and not was_engraving:
                    face_lettering()

            def schedule(*_):
                timer.start()

            timer.timeout.connect(refresh)
            dialog.finished.connect(timer.stop)
            for signal in [*(source.valueChanged for source, _ in fields),
                           self.standing_foot_engraving.toggled, self.engraving_autofit.toggled,
                           self.engraving_font.currentFontChanged]:
                signal.connect(schedule)
                sidebar_connections.append((signal, schedule))
            refresh()
            dialog.adjustSize()
            dialog.move(self.mapToGlobal(QPoint(max(0, self.width() - dialog.width() - 24), 80)))
        else:
            preview()
        dialog.show()

    @staticmethod
    def _support_lettering_thumbnail(glyphs, across):
        """Show the actual cutter silhouette even when the engraved side is hidden."""
        up = np.cross(glyphs.face_normals[0], across)
        coords = glyphs.vertices @ np.column_stack((across, -up))
        middle = (coords.min(axis=0) + coords.max(axis=0)) / 2
        width, height = 300, 48
        scale = min((width - 22) / max(np.ptp(coords[:, 0]), 1e-6),
                    (height - 14) / max(np.ptp(coords[:, 1]), 1e-6))
        points = (coords - middle) * scale + [width / 2, height / 2]
        image = QPixmap(width, height)
        image.fill(QColor("#28323a"))
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#ffbf68"))
        for face in glyphs.faces:
            painter.drawPolygon(QPolygonF([QPointF(*point) for point in points[face]]))
        painter.end()
        return image

    @Slot()
    def _find_similar_brackets(self) -> None:
        from .brackets import suggest_brackets

        if self._bracket_job is not None or self._bracket_dialog is not None:
            return
        target = self._bracket_target()
        if self.busy or target is None or self.pending_face_mask is None:
            self.cleanup_status.setText("סמן ברקט אחד עם Brush או Lasso.")
            return
        allowed = self.active_face_mask if self._loaded_scan_editable() else self.active_face_mask & self.printable_editable_faces
        selected = np.flatnonzero(self.pending_face_mask & allowed)
        if len(selected) < 5:
            self.cleanup_status.setText("סמן את רוב הברקט האחד, כולל החלק הבולט שלו.")
            return
        self._ensure_manual_spatial_index()
        future = self._bracket_pool.submit(
            suggest_brackets, self.edit_vertices, self.edit_faces, self.edit_face_neighbors, allowed, selected,
        )
        self._bracket_job = future, target, self.pending_face_mask.copy()
        self.find_brackets_button.setEnabled(False)
        self.cleanup_status.setText("מחפש ברקטים דומים…")
        QTimer.singleShot(100, self, self._finish_bracket_search)

    @Slot()
    def _finish_bracket_search(self) -> None:
        if self._bracket_job is None:
            return
        future, mesh, selection = self._bracket_job
        if not future.done():
            QTimer.singleShot(100, self, self._finish_bracket_search)
            return
        self._bracket_job = None
        self._update_edit_controls()
        if self.busy or self._bracket_target() is not mesh or not np.array_equal(self.pending_face_mask, selection):
            return
        try:
            groups = future.result()
        except Exception as exc:
            self.cleanup_status.setText(str(exc))
            return
        self._review_brackets(mesh, selection, groups)

    def _review_brackets(self, mesh, selection, groups) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle(self._t('Review bracket candidates'))
        form = QFormLayout(dialog)
        message = ("בדוק את הברקטים המסומנים ובטל בחירה באזורים שאינך רוצה להסיר."
                   if len(groups) > 1 else "לא נמצאו התאמות מספיק קרובות לברקט שסומן.")
        form.addRow(QLabel(message))
        choices = QListWidget(dialog)
        choices.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        choices.addItems(["ברקט לדוגמה", *(f"מועמד {index}" for index in range(1, len(groups)))])
        form.addRow(choices)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        apply = buttons.button(QDialogButtonBox.StandardButton.Ok)
        apply.setText(self._t('Remove & fill selected'))
        mark = buttons.addButton("Mark only", QDialogButtonBox.ButtonRole.ActionRole)
        mark.clicked.connect(dialog.accept)
        form.addRow(buttons)
        apply_now = False

        def remove_selected():
            nonlocal apply_now
            apply_now = True
            dialog.accept()

        buttons.accepted.connect(remove_selected)
        buttons.rejected.connect(dialog.reject)

        def highlight():
            rows = choices.selectedIndexes()
            apply.setEnabled(bool(rows) and not self._has_open_printable_draft())
            mark.setEnabled(bool(rows))
            if not rows or self._bracket_target() is not mesh or self.busy:
                self.plotter.remove_actor("bracket_candidates")
                return
            ids = np.unique(np.concatenate([groups[row.row()] for row in rows]))
            overlay = pv.PolyData(self.edit_vertices, pv.CellArray.from_regular_cells(self.edit_faces[ids]))
            actor = self.plotter.add_mesh(overlay, name="bracket_candidates", color="#ffb62c", pickable=False,
                                          lighting=False, reset_camera=False, render=False)
            actor.mapper.SetResolveCoincidentTopologyToPolygonOffset()
            actor.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(0, -8)
            actor.user_matrix = self._rotation_transform()
            self.plotter.render()

        choices.selectAll()
        choices.itemSelectionChanged.connect(highlight)
        self._bracket_dialog = dialog
        self.find_brackets_button.setEnabled(False)
        highlight()

        def finish(result):
            self._bracket_dialog = None
            self.plotter.remove_actor("bracket_candidates", render=True)
            self._update_edit_controls()
            rows = choices.selectedIndexes()
            if result == QDialog.DialogCode.Accepted and rows and self._bracket_target() is mesh and not self.busy:
                if np.array_equal(self.pending_face_mask, selection):
                    self.pending_face_mask[:] = False
                    selected = np.unique(np.concatenate([groups[row.row()] for row in rows]))
                    self._mark_faces(selected, "Bracket candidates")
                    if apply_now:
                        if self._loaded_scan_editable():
                            selected = np.searchsorted(np.flatnonzero(self.active_face_mask), selected)
                            self._start_printable_edit(selected, smooth=False, operation="scan_brackets")
                        else:
                            self._delete_marked_faces()
                else:
                    self.cleanup_status.setText("הסימון השתנה. הפעל שוב את חיפוש הברקטים מהסימון החדש.")
            dialog.deleteLater()

        dialog.finished.connect(finish)
        dialog.show()

    @Slot()
    def _remove_printable_islands(self):
        if self._loaded_scan_editable():
            self._start_printable_edit(None, smooth=False, operation="scan_remove_islands")
        elif self._printable_target(include_draft=True) is not None:
            self._start_printable_edit(None, smooth=False, operation="remove_islands")

    @Slot()
    def _find_and_fill_hole(self) -> None:
        from .printable_edit import find_printable_holes, find_touching_holes

        if self.busy or self.printable_edit_thread is not None:
            return
        source = self._loaded_scan_editable()
        mesh = self._source_edit_mesh() if source else self._printable_target(include_draft=True)
        if mesh is None:
            return
        loops, unresolved = find_printable_holes(mesh)
        groups = [(ring,) for ring in loops]
        if unresolved:
            groups.extend(find_touching_holes(mesh))
        if not groups:
            if unresolved:
                status = f"המודל פתוח ב־{unresolved:,} קצוות. השפה לא יוצרת מסלולים שניתן לסגור בבטחה."
            elif not mesh.is_watertight:
                status = "הרשת אינה אטומה בגלל חיבורים לא תקינים בין משולשים. אין שפה פתוחה שאפשר למלא."
            else:
                status = "לא נמצאו פתחים ברשת. פתח הבסיס התקין של HOLLOW נשאר פתוח."
            self.cleanup_status.setText(status)
            return
        labels = []
        outlines = [[np.asarray(mesh.vertices[ring]) for ring in group] for group in groups]
        for index, paths in enumerate(outlines, start=1):
            perimeter = sum(np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1).sum() for points in paths)
            label = f"Opening {index}" if len(paths) == 1 else f"Junction {index} · {len(paths)} touching openings"
            labels.append(f"{label} · {perimeter:.1f} mm perimeter")

        def highlight():
            selected = opening.selectedIndexes()
            if not selected:
                self.plotter.remove_actor("hole_outline")
                return
            paths = [pv.lines_from_points(points, close=True)
                     for row in selected for points in outlines[row.row()]]
            overlay = self.plotter.add_mesh(paths[0] if len(paths) == 1 else pv.merge(paths, merge_points=False),
                                           color="#ffbd29", name="hole_outline", line_width=6, render=False,
                                           pickable=False, lighting=False, reset_camera=False)
            if source:
                overlay.user_matrix = self._rotation_transform()
            self.plotter.render()

        dialog = QDialog(self)
        dialog.setWindowTitle(self._t('Find & fill hole'))
        form = QFormLayout(dialog)
        hint = "בחר פתח אחד או כמה. אפשר לבחור כמה עם Ctrl או Shift."
        if source:
            hint += "\nשפת הסריקה החיצונית יכולה להופיע גם היא ברשימה. בחר רק את הפתחים שתרצה לסגור."
        label = QLabel(hint)
        label.setWordWrap(True)
        form.addRow(label)
        opening = QListWidget(dialog)
        opening.addItems(labels)
        opening.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        opening.itemSelectionChanged.connect(highlight)
        form.addRow(self._t('Opening'), opening)
        method = QComboBox(dialog)
        method.addItem("Automatic", "fill_hole")
        method.addItem("Flat fill", "flat_fill_hole")
        form.addRow(self._t('Fill type'), method)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        apply = buttons.button(QDialogButtonBox.StandardButton.Ok)
        apply.setText(self._t('Fill selected holes'))
        opening.itemSelectionChanged.connect(lambda: apply.setEnabled(bool(opening.selectedIndexes())))
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        apply.setEnabled(False)
        if not source:
            opening.setCurrentRow(0)
        try:
            accepted = dialog.exec() == QDialog.DialogCode.Accepted
        finally:
            self.plotter.remove_actor("hole_outline", render=True)
        if accepted:
            operation = method.currentData()
            self._start_printable_edit([groups[row.row()] for row in opening.selectedIndexes()],
                                       smooth=False, operation=f"scan_{operation}" if source else operation)

    def _start_printable_edit(self, selected, *, smooth, engraving=None, smoothed_vertices=None, operation=None):
        from time import perf_counter

        target = self._printable_target(include_draft=operation is not None or smooth)
        if self._loaded_scan_editable() and (smooth or operation and operation.startswith("scan_")):
            target = self._source_edit_mesh()
            if smooth:
                operation = "scan_add" if operation == "add_volume" else "scan_sculpt"
        if target is None or self.printable_edit_thread is not None:
            return
        for name in ("closure_candidate", "closure_rim", "closure_contact"):
            self.plotter.remove_actor(name, render=False)
        self._set_busy(True)
        self.stage_combo.setEnabled(False)
        if engraving is not None:
            target, options = engraving
            stage = "Applying engraving to printable model"
        else:
            if self.printable_edit_mesh is not None and operation not in {
                "fill_hole", "flat_fill_hole", "remove_islands", "add_tooth", "remove_tooth", "replace_tooth", "rear_support", "upright_support",
            }:
                target = self.printable_edit_mesh
            options = None
            stages = {
                "detail_flood": "Applying mesh detail", "scan_detail_flood": "Applying scan detail",
                "dyntopo": "Saving sculpt stroke", "scan_dyntopo": "Saving scan sculpt stroke",
                "delete_only": "Deleting marked triangles", "fill_hole": "Filling the selected hole",
                "remove_islands": "Removing disconnected islands",
                "flat_fill_hole": "Filling the selected hole · Flat fill",
                "add_tooth": "Attaching the library crown",
                "remove_tooth": "Removing the library crown",
                "replace_tooth": "Updating the library crown",
                "rear_support": "Attaching the rear support bar",
                "upright_support": "Building the angled standing foot",
                "add_volume": "Validating volume added with the brush",
                "scan_add": "Validating added volume on the scan",
                "scan_sculpt": "Smoothing the scanned surface",
                "scan_brackets": "Replacing the marked bracket surfaces",
                "scan_fill_hole": "Filling the selected scan openings",
                "scan_flat_fill_hole": "Filling the selected scan openings · Flat fill",
                "scan_delete_fill": "Cutting and filling the selected area of the scan",
                "scan_remove_islands": "Removing disconnected scan islands",
            }
            stage = stages.get(operation, "Smoothing the brushed area" if smooth else "Closing the marked cut")
        self.printable_edit_timing = stage, perf_counter()
        self._on_progress(stage, 45)
        self.cleanup_status.setText(
            "חורט את השם ובודק את תקינות המודל…" if engraving is not None
            else "עורך את הסריקה…" if operation and operation.startswith("scan_")
            else "עורך את האזור המסומן ובודק את סגירת המודל…"
        )
        thread = QThread(self)
        worker = PrintableEditWorker(
            target, selected, smooth, smooth_strength=self.smooth_strength.value() / 100,
            brush_radius=self.brush_radius.value(), engraving=options, smoothed_vertices=smoothed_vertices,
            operation=operation,
            original_report=self.result.report if smoothed_vertices is not None and not self._loaded_scan_editable() else None,
            scan_fixed_vertices=self.live_smooth.open_rim.copy() if smoothed_vertices is not None
            and self._loaded_scan_editable() and self.live_smooth is not None else None,
            checked_live=smoothed_vertices is not None and self.live_smooth is not None
            and self.live_smooth.all_dabs_checked,
            shrink_smooth=smooth and self._sculpt_mode() != "smooth",
        )
        self.printable_edit_thread = thread
        self.printable_edit_worker = worker
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.complete.connect(self._on_printable_edited)
        worker.failed.connect(self._on_printable_edit_failed)
        worker.complete.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.complete.connect(worker.deleteLater)
        worker.failed.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._printable_edit_finished)
        thread.start()

    @Slot(object, object, object)
    def _on_printable_edited(self, mesh, report, preview):
        operation = self.printable_edit_worker.operation if self.printable_edit_worker is not None else None
        if operation and operation.startswith("scan_"):
            self._record_printable_edit()
            if mesh is self.printable_edit_worker.mesh:
                self.stage_combo.setEnabled(True)
                self._set_busy(False)
                self.cleanup_status.setText("לא נמצאו איים מנותקים.")
                return
            self._remember_scan_edit()
            live_preview = (self.live_smooth.surface if self.printable_edit_worker.checked_live
                            and self.live_smooth is not None else None)
            self._restore_smooth_display()
            self._restore_scan_geometry((np.asarray(mesh.vertices), np.asarray(mesh.faces),
                                         np.ones(len(mesh.faces), dtype=bool)), preview=live_preview)
            self.stage_combo.setEnabled(True)
            self._set_busy(False)
            self.cleanup_status.setText("העריכה נשמרה בסריקה ומשמשת לבניית המודל.")
            return
        live_add_limited = operation == "add_volume" and self.live_smooth is not None and self.live_smooth.add_clearance_limited
        if operation == "remove_islands" and mesh is self.result.final_mesh:
            self._record_printable_edit()
            self._set_busy(False)
            self.stage_combo.setEnabled(True)
            self.cleanup_status.setText("לא נמצאו איים מנותקים.")
            return
        if preview is None and self.live_smooth is not None:
            preview = self.live_smooth.surface
        self._record_printable_edit()
        self.stage_combo.setEnabled(True)
        self.printable_undo.append((self.result.final_mesh, self.result.report))
        self.printable_undo = self.printable_undo[-5:]
        self.printable_redo.clear()
        clean = getattr(self.printable_edit_worker, "updated_clean_base", None)
        if clean is not None:
            self.engraving_sources[id(mesh)] = clean
        engraved = self.printable_edit_worker is not None and self.printable_edit_worker.engraving is not None
        if engraved:
            base = self.printable_edit_worker.mesh
            if not base.metadata.get("engraved_name"):
                self.engraving_sources[id(mesh)] = base
                self._stage_engraving_review(mesh, base)
            self.live_engraving.setChecked(False)
            self.result.warnings = [
                warning for warning in self.result.warnings
                if not warning.startswith("Name engraving could not be applied safely.")
            ]
        pending, self._pending_support = self._pending_support, None
        if pending is not None and pending.get("origin") is not None and self.printable_undo:
            self.printable_undo[-1] = pending["origin"]
        self._set_printable_version(mesh, report, preview)
        if pending is not None and operation in {"rear_support", "upright_support"}:
            self.support_records[id(mesh)] = pending
            self._refresh_reference_panel()
            self._update_edit_controls()
        if operation == "upright_support":
            clearance = mesh.metadata["standing_center_clearance_mm"]
            area = mesh.metadata["standing_foot_area_mm2"]
            relation = (f"מרכז המסה בפנים, {clearance:.1f} מ״מ מהקצה"
                        if clearance >= 0 else f"מרכז המסה מחוץ לרגלית ב־{-clearance:.1f} מ״מ")
            self.cleanup_status.setText(f"הבסיס מחובר · שטח רגלית {area:.0f} ממ״ר · {relation} · Export printable STL")
            if self.active_batch_review is None:
                self._archive_standalone_result()
            return
        if operation in {"add_tooth", "remove_tooth", "replace_tooth"}:
            status = {"add_tooth": "השן צורפה למודל.", "replace_tooth": "מיקום השן עודכן.",
                      "remove_tooth": "השן שנוספה הוסרה והמשטח באזור שוחזר."}[operation]
            self.cleanup_status.setText(f"{status} אפשר לשמור או לבטל באמצעות Undo.")
            self._archive_standalone_result()
            return
        if operation == "delete_only":
            status = f"נמחקו {mesh.metadata['marked_faces_applied']:,} משולשים."
            if report.boundary_edges:
                status += f" המודל פתוח ב־{report.boundary_edges:,} קצוות. לסגירה בחר Find & fill hole."
            self.cleanup_status.setText(status)
            self._archive_standalone_result()
            return
        if operation == "remove_islands":
            status = f"הוסרו {mesh.metadata['removed_islands']:,} איים מנותקים."
            if report.boundary_edges:
                status += f" נותרו {report.boundary_edges:,} קצוות פתוחים שאפשר לתקן עם Find & fill hole."
            self.cleanup_status.setText(status)
            self._archive_standalone_result()
            return
        if operation in {"fill_hole", "flat_fill_hole"}:
            if report.boundary_edges:
                status = f"הפתח שנבחר נסגר. נותרו {report.boundary_edges:,} קצוות פתוחים ברשת."
            elif mesh.metadata.get("printable_open_draft"):
                status = "הפתח נסגר. המודל עדיין דורש תיקון לפני יצוא."
            else:
                status = "הפתח נסגר והמודל עבר בדיקת תקינות."
            if mesh.metadata.get("rim_band_repair"):
                status += " שפת החיתוך נבנתה מחדש בתוך מרווח של עד 0.45 מ״מ."
            if mesh.metadata.get("junction_corner_repair"):
                status += " בוצע גם חיתוך מקומי זעיר בפינות המשותפות של השפה."
            if band := mesh.metadata.get("band_rebuild"):
                status += (f" השפה הייתה מקופלת, ולכן נבנתה מחדש רצועה של {band['width_mm']:g} מ״מ סביב החיתוך"
                           f" (שינוי מרבי {band['max_change_mm']:.1f} מ״מ)."
                           f" נוספו {band['new_crossings']} משולשים חותכים, ולכן כדאי לבדוק את המודל ב־slicer לפני הדפסה.")
            if band and band.get("tooth"):
                status += " פני השן שונו עד 1.5 מ״מ סביב הפתח."
            if scraps := mesh.metadata.get("hole_fill_scrap_faces", 0):
                status += f" הוסרו {scraps} משולשים מנותקים משפת החיתוך."
            self.cleanup_status.setText(status)
            self._archive_standalone_result()
            return
        peak = mesh.metadata.get("smoothing_peak_mm")
        status = "העריכה נשמרה במודל." if peak is None else f"ההחלקה בוצעה. השינוי המרבי במשטח: {peak:.2f} מ״מ."
        if operation == "add_volume" and peak is not None:
            status = f"הנפח נוסף והמעבר הוחלק. תוספת מרבית: {peak:.2f} מ״מ."
        if mesh.metadata.get("smoothing_stroke_fraction"):
            status += " העוצמה הופחתה כדי למנוע חציה של דופן אחרת."
        if live_add_limited or mesh.metadata.get("sculpt_limited_vertices"):
            status += " העריכה הוגבלה מקומית כדי שלא תחצה דופן אחרת."
        if removed := mesh.metadata.get("smooth_removed_faces", 0):
            status += f" צומצמו {removed:,} משולשים באזור ההחלקה."
        if engraved:
            status = f"החריטה הוחלה על המודל בגובה {mesh.metadata['engraved_height_mm']:.2f} מ״מ."
            if mesh.metadata.get("engraving_has_backing"):
                status += " נוספה תמיכה מקומית מאחורי האותיות, בתוך החלל."
            self.engraving_preview_status.setText(status)
            self.engraving_preview_status.show()
        requested = mesh.metadata.get("marked_faces_requested", 0)
        applied = mesh.metadata.get("marked_faces_applied", requested)
        if applied < requested:
            status += f" נמחקו {applied:,} מתוך {requested:,} המשולשים שסומנו כדי להשאיר שפה שניתן לסגור."
        if mesh.metadata.get("folded_rim_repair"):
            status += " הבליטה הוסרה בחיתוך נפחי מקומי והחיבור לדופן נשמר."
        if mesh.metadata.get("cut_island_faces", 0):
            status += " הוסרו גם חלקים קטנים שהתנתקו בחיתוך."
        if mesh.metadata.get("cut_gap_faces", 0):
            status += " נסגרו רווחים זעירים בתוך הסימון."
        if mesh.metadata.get("rim_band_repair"):
            status += " שפת החיתוך נבנתה מחדש בתוך מרווח של עד 0.45 מ״מ."
        if mesh.metadata.get("cut_blend_faces", 0):
            status += " המשטח שוחזר עם מעבר חלק באזור הסימון."
        if mesh.metadata.get("model_type") == "Hollow":
            status += " פתח ה־Hollow נשאר רציף."
        if self.edit_tool == "smooth":
            status += " אפשר להמשיך להחליק עם Shift ולחיצה או גרירה."
        self.cleanup_status.setText(status)
        self._archive_standalone_result()

    @Slot(str, object)
    def _on_printable_edit_failed(self, error, preview=None):
        if self.live_smooth is not None or self.smooth_original_display is not None:
            self._restore_smooth_display()
            self.plotter.render()
        self._record_printable_edit(error)
        pending, self._pending_support = self._pending_support, None
        if pending is not None and pending.get("origin") is not None:
            self._restore_support_origin(pending["origin"], self.support_records.get(id(pending["origin"][0])) or pending)
        self._keep_manual_failure(error, "Printable edit failed")
        self._set_busy(False)
        self.stage_combo.setEnabled(True)
        if preview:
            triangles = preview["patch"]
            points, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
            patch = pv.PolyData(points, pv.CellArray.from_regular_cells(inverse.reshape(-1, 3)))
            outline = patch.extract_feature_edges(boundary_edges=True, feature_edges=False,
                                                  manifold_edges=False, non_manifold_edges=False)
            self.plotter.add_mesh(patch, color="#69c6ef", opacity=0.45, name="closure_candidate",
                                  pickable=False, reset_camera=False, render=False)
            if outline.n_cells:
                self.plotter.add_mesh(outline, color="#ffc107", line_width=4, name="closure_rim",
                                      pickable=False, reset_camera=False, render=False)
            contact = pv.PolyData(preview["contact"], [3, 0, 1, 2])
            self.plotter.add_mesh(contact, color="#ff2525", show_edges=True, line_width=4,
                                  name="closure_contact", pickable=False, reset_camera=False)
            error += "\nאחד מניסיונות הסגירה מוצג בתכלת, שפתו בצהוב ומשולש הדופן שבו זוהתה התנגשות באדום."
        self.cleanup_status.setText(error)
        if self.printable_edit_worker is not None and self.printable_edit_worker.smooth:
            self.statusBar().showMessage(f"המשיחה לא נשמרה: {error}", 8500)
        self.progress_text.setText(self._t('Printable edit could not be applied'))
        worker = self.printable_edit_worker
        if (worker is not None and worker.engraving is not None and not worker.engraving.get("freehand")
                and error.startswith("Automatic engraving could not fit")):
            box = QMessageBox(QMessageBox.Icon.Information, "מיקום החריטה",
                              "המיקום האוטומטי לא התאים לכל הכיתוב. אפשר לבחור את מרכז השם על הדופן ולחרוט את החלק שנוגע במודל.",
                              parent=self)
            pick = box.addButton("בחר מיקום על המודל", QMessageBox.ButtonRole.ActionRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            if box.clickedButton() is pick:
                self.pick_engraving_position.setChecked(True)
        elif (worker is not None and not worker.smooth and worker.engraving is None
              and worker.operation not in {"add_tooth", "remove_tooth", "replace_tooth", "rear_support", "upright_support",
                                           "remove_islands", "scan_remove_islands"}):
            box = QMessageBox(QMessageBox.Icon.Warning, "Printable model edit", error, parent=self)
            box.addButton(QMessageBox.StandardButton.Ok)
            save = box.addButton("שמור מקרה לבדיקה…", QMessageBox.ButtonRole.ActionRole)
            box.exec()
            if box.clickedButton() is save:
                path, _ = QFileDialog.getSaveFileName(self, "שמור רשת וסימון לבדיקה", "cut_repair_case.npz",
                                                      "Repair case (*.npz)")
                if path:
                    rings = ([ring for group in worker.selected for ring in group]
                             if worker.operation in {"fill_hole", "flat_fill_hole", "scan_fill_hole", "scan_flat_fill_hole"}
                             else [worker.selected])
                    try:
                        with open(path, "wb") as stream:
                            np.savez_compressed(stream, vertices=np.asarray(worker.mesh.vertices),
                                                faces=np.asarray(worker.mesh.faces), selection=np.concatenate(rings),
                                                lengths=np.asarray([len(ring) for ring in rings]),
                                                operation=worker.operation or "delete_fill",
                                                model_type=worker.mesh.metadata.get("model_type") or "",
                                                color_crown_cells=worker.mesh.metadata.get("color_crown_cells") or "",
                                                engraving_tooth_columns=np.asarray(
                                                    worker.mesh.metadata.get("engraving_tooth_columns", []), dtype=float))
                    except OSError as exc:
                        QMessageBox.warning(self, self._t('Repair case'), str(exc))
        elif self.edit_tool != "smooth":
            QMessageBox.warning(self, self._t('Printable model edit'), error)

    @Slot()
    def _printable_edit_finished(self):
        self.printable_edit_thread = None
        self.printable_edit_worker = None

    def _record_printable_edit(self, error=None):
        from time import perf_counter

        if self.printable_edit_timing is None:
            return
        stage, start = self.printable_edit_timing
        self.printable_edit_timing = None
        step = {"stage": stage, "seconds": round(perf_counter() - start, 3)}
        if self.active_batch_review is not None:
            run, item = self.active_batch_review
            try:
                with run.lock:
                    item.steps.append(step)
                    if error:
                        item.diagnostics.append(f"{stage} — {error}")
                    run.save_report()
            except OSError as report_error:
                self.statusBar().showMessage(f"Could not update Batch report: {report_error}")
        elif self.last_build_diagnostics is not None:
            self.last_build_diagnostics.steps.append(step)
            if error:
                self.last_build_diagnostics.diagnostics.append(f"{stage} — {error}")

    def _set_printable_version(self, mesh, report, preview=None):
        keep_smooth = self.edit_tool == "smooth"
        keep_view = keep_smooth and preview is not None and self.live_smooth is not None
        if not keep_view:
            self._leave_printable_tools()
        self.preview_cache.pop(id(self.result.final_mesh), None)
        self.result.stages["Printable model"] = mesh
        self._mark_catalog_pair_changed()
        self.result.auto_approved = False
        retained = {id(mesh), *(id(version) for version, _ in self.printable_undo + self.printable_redo)}
        if self.printable_baseline is not None:
            retained.add(id(self.printable_baseline[0]))
        self.engraving_sources = {key: value for key, value in self.engraving_sources.items() if key in retained}
        self.support_records = {key: value for key, value in self.support_records.items() if key in retained}
        self.result.report = report
        if self.active_batch_review is not None:
            self.result.review_required = self.active_batch_review[1].review or mesh is not self.staged_review_mesh
        if preview is not None:
            self.preview_cache[id(mesh)] = preview
        if keep_view:
            if preview is not self.live_smooth.surface:
                self._close_sculpt_chunks()
            self.live_smooth = None
            self.smooth_original_display = None
            self.picker_target = None
            self.current_preview_mesh = mesh
            self.mesh_actor.mapper.dataset = preview
            self.printable_edit_mesh = mesh
            self._initialize_selection_mesh(mesh)
            floor = self.edit_vertices[:, 2] <= mesh.bounds[0, 2] + 1e-5
            self.printable_editable_faces = ~floor[self.edit_faces].any(axis=1)
            self._apply_model_color()
        self._set_busy(False)
        if keep_view:
            self.plotter.renderer.reset_camera_clipping_range()
            self.plotter.render()
        else:
            self._display_mesh(mesh, "Printable model")
            if keep_smooth:
                self._set_edit_tool("smooth")
        self._refresh_reference_panel()
        self._show_report(report, self.result.warnings)
        self.progress_text.setText(
            f"מודל פתוח · {report.boundary_edges:,} קצוות פתוחים · Find & fill hole" if report.boundary_edges
            else "קיימים קצוות שמשותפים ליותר משני משולשים · אפשר להמשיך לערוך או לחזור עם Undo" if not report.watertight
            else f"המודל מכיל {report.components} חלקים מנותקים · בדוק עם Remove islands" if report.components > 1
            else "כיוון המשולשים אינו עקבי · אפשר לחזור עם Undo" if not report.winding_consistent
            else "טיוטה סגורה · עדיין נדרשת בדיקת תקינות לפני אישור" if mesh.metadata.get("printable_open_draft")
            else "המודל סגור · ממתין לאישור" if self.result.review_required else "המודל סגור ומוכן לייצוא"
        )

    def _remove_faces(self, face_ids: np.ndarray, tool_name: str) -> None:
        if self.active_face_mask is None or not len(face_ids):
            self.cleanup_status.setText(f"{tool_name}: לא נמצא אזור למחיקה. נסה שוב.")
            return
        self._remember_scan_edit()
        self.active_face_mask[face_ids] = False
        self._commit_manual_mesh()
        self.cleanup_status.setText(f"{tool_name}: נמחקו {len(face_ids):,} משולשים.")

    def _scan_geometry(self):
        return self.edit_vertices, self.edit_faces, self.active_face_mask.copy()

    def _remember_scan_edit(self):
        self.edit_undo.append(self._scan_geometry())
        self.edit_undo = self.edit_undo[-20:]
        self.edit_redo.clear()

    def _restore_scan_geometry(self, state, *, preview=None):
        self._restore_smooth_display()
        vertices, faces, active = state
        if self.edit_vertices is not vertices or self.edit_faces is not faces:
            same_faces = (self.edit_faces is not None and self.edit_faces.shape == faces.shape
                          and np.array_equal(self.edit_faces, faces))
            neighbors = self.edit_face_neighbors if same_faces else None
            self.edit_vertices, self.edit_faces = vertices, faces
            self.edit_face_centers = self.display_face_centers = None
            self.edit_face_radii = self.display_face_tree = None
            self.edit_face_neighbors = neighbors
            self.lasso_locator = None
            self.pending_face_mask = np.zeros(len(faces), dtype=bool)
        self.active_face_mask = active.copy()
        self.pending_face_mask[:] = False
        self._clear_lasso_visuals(clear_points=True)
        self._commit_manual_mesh(preview=preview)

    def _commit_manual_mesh(self, *, preview=None) -> None:
        if self.edit_vertices is None or self.edit_faces is None or self.active_face_mask is None:
            return
        edited = self._source_edit_mesh()
        edited.remove_unreferenced_vertices()
        transform = self._rotation_transform()
        self.display_vertices = trimesh.transform_points(self.edit_vertices, transform)
        if self.edit_face_centers is not None:
            self.display_face_centers = trimesh.transform_points(
                self.edit_face_centers, transform
            )
            self.display_face_tree = cKDTree(self.display_face_centers)
        self.source_mesh = edited
        self.result = None
        if self.active_batch_review is not None and self.active_batch_review[1].error:
            self.failed_source_dirty = self.edit_vertices is not self._original_scan_vertices or not bool(self.active_face_mask.all())
        else:
            self.active_batch_review = None
        self.export_button.setEnabled(not self.busy)
        self.approve_cut_button.hide()
        self.preview_cache.clear()
        if preview is not None and preview.n_points == len(edited.vertices):
            self.preview_cache[id(edited)] = preview
        self.process_preview_views.clear()
        self.file_label.setText(
            f"{self.source_path.name if self.source_path else 'Scan'}\n{len(edited.faces):,} triangles"
        )
        self._display_mesh(edited, "Loaded scan", keep_camera=self.current_stage_name == "Loaded scan")

    @Slot()
    def _undo_manual_edit(self) -> None:
        if self.busy or getattr(self, "_reference_task", None) is not None:
            return
        if self._restore_reference_layers(self._layer_undo, self._layer_redo):
            return
        if self._printable_target(include_draft=True) is not None:
            if self.printable_undo:
                self.printable_redo.append((self.result.final_mesh, self.result.report))
                self._set_printable_version(*self.printable_undo.pop())
            return
        if not self.edit_undo:
            self.cleanup_status.setText("אין פעולת ניקוי לביטול.")
            return
        self.edit_redo.append(self._scan_geometry())
        self.edit_redo = self.edit_redo[-20:]
        self._restore_scan_geometry(self.edit_undo.pop())
        self.cleanup_status.setText(
            f"פעולת הניקוי האחרונה בוטלה. נותרו {len(self.edit_undo)} שלבי Undo."
        )

    @Slot()
    def _redo_manual_edit(self) -> None:
        if self.busy or getattr(self, "_reference_task", None) is not None:
            return
        if self._restore_reference_layers(self._layer_redo, self._layer_undo):
            return
        if self._printable_target(include_draft=True) is not None:
            if self.printable_redo:
                self.printable_undo.append((self.result.final_mesh, self.result.report))
                self._set_printable_version(*self.printable_redo.pop())
            return
        if not self.edit_redo:
            self.cleanup_status.setText("אין פעולת ניקוי לביצוע מחדש.")
            return
        self.edit_undo.append(self._scan_geometry())
        self.edit_undo = self.edit_undo[-20:]
        self._restore_scan_geometry(self.edit_redo.pop())
        self.cleanup_status.setText(
            f"פעולת הניקוי בוצעה מחדש. נותרו {len(self.edit_redo)} שלבי Redo."
        )

    @Slot()
    def _reset_manual_edit(self) -> None:
        if self.busy:
            return
        if self._printable_target(include_draft=True) is not None:
            self.printable_undo.clear()
            self.printable_redo.clear()
            baseline = getattr(self, "_printable_reset_baseline", None) or self.printable_baseline
            self.printable_baseline = baseline
            self._set_printable_version(*baseline)
            return
        if self.edit_faces is None:
            return
        self.edit_undo.clear()
        self.edit_redo.clear()
        faces = np.asarray(self.original_scan_mesh.faces)
        self._restore_scan_geometry((self._original_scan_vertices, faces, np.ones(len(faces), dtype=bool)))
        self.cleanup_status.setText("כל הניקוי הידני אופס.")

    @Slot()
    def open_stl(self) -> None:
        if self.busy:
            return
        start = str(self.source_path.parent) if self.source_path else ""
        path, _ = QFileDialog.getOpenFileName(
            self, "Open dental scan", start, mesh_formats.IMPORT_FILTER
        )
        if not path:
            return
        path = self._convert_import(path)
        if path is None:
            return
        self._confirm_document_change(lambda: self.load_scan(path))

    def _dropped_mesh_path(self, event):
        for url in event.mimeData().urls():
            if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in {".stl", ".obj", ".ply"}:
                return url.toLocalFile()
        return None

    def dragEnterEvent(self, event):
        if not self.busy and self._dropped_mesh_path(event) is not None:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        path = self._dropped_mesh_path(event)
        if path is None or self.busy:
            event.ignore()
            return
        event.acceptProposedAction()
        converted = self._convert_import(path)
        if converted is not None:
            QTimer.singleShot(0, lambda: self._confirm_document_change(lambda: self.load_scan(converted)))

    @Slot()
    def open_printable_stl(self) -> None:
        if self.busy:
            return
        start = str(self.source_path.parent) if self.source_path else ""
        path, _ = QFileDialog.getOpenFileName(self, "Open printable STL for editing", start, mesh_formats.IMPORT_FILTER)
        path = self._convert_import(path) if path else None
        if path:
            self._confirm_document_change(lambda: self.load_scan(path, prepared=True))

    def _convert_import(self, path):
        """Convert an OBJ or PLY file to a cached STL. Returns None after showing why it could not be read."""
        try:
            converted = mesh_formats.ensure_stl(path)
        except (mesh_formats.MeshFormatError, OSError) as error:
            QMessageBox.warning(self, self._t('Could not open scan'), str(error))
            return None
        if str(converted) != str(path):
            self.statusBar().showMessage(self._t(mesh_formats.IGNORED_NOTE), 9000)
        return str(converted)

    def load_scan(
        self, path: str, *, batch_review: tuple[BatchRun, BatchItem] | None = None, review_source=False,
        prepared=False, catalog_entry=None,
    ) -> None:
        if self.load_thread is not None and self.load_thread.isRunning():
            return
        self.pending_batch_review = batch_review
        self.loading_review_source = review_source
        self.pending_source_path = Path(path)
        self._set_busy(True)
        self.progress_text.setText(self._t('Loading STL'))
        self.statusBar().showMessage(f"Loading {self.pending_source_path.name}")
        self.load_thread = QThread(self)
        artifact = path
        diagnostic = False
        model_type = None
        engraving_base = None
        if batch_review is not None:
            run, item = batch_review
            model_type = item.model_type
            if item.engraving_base and item.engraving_geometry.get("engraved_name"):
                engraving_base = run.folder / item.engraving_base
            diagnostic = bool(item.error and item.failure_preview and (run.folder / item.failure_preview).is_file())
            relative = item.failure_preview if item.error else item.artifact
            if relative and (run.folder / relative).is_file():
                artifact = run.folder / relative
            elif not item.error:
                self.load_thread.deleteLater()
                self.load_thread = None
                self._on_load_failed("The prepared STL is missing from its staging folder.")
                return
        prepared_load = prepared or (batch_review is not None and not bool(batch_review[1].error))
        self.load_worker = LoadWorker(
            str(artifact), prepared=prepared_load,
            diagnostic=diagnostic, catalog_entry=catalog_entry, model_type=model_type, engraving_base=engraving_base,
            allow_open=prepared_load or catalog_entry is not None,
        )
        self.load_worker.raw_scan = review_source and self.build_after_source_load == "batch_cut"
        self.load_worker.batch_edit_draft = bool(batch_review and batch_review[1].open_edit_draft)
        self.load_worker.moveToThread(self.load_thread)
        self.load_thread.started.connect(self.load_worker.run)
        self.load_worker.progress.connect(self._on_progress)
        self.load_worker.complete.connect(self._on_load_complete)
        self.load_worker.failed.connect(self._on_load_failed)
        self.load_worker.complete.connect(self.load_thread.quit)
        self.load_worker.failed.connect(self.load_thread.quit)
        self.load_worker.complete.connect(self.load_worker.deleteLater)
        self.load_worker.failed.connect(self.load_worker.deleteLater)
        self.load_thread.finished.connect(self.load_thread.deleteLater)
        self.load_thread.finished.connect(self._load_thread_finished)
        self.load_thread.start()

    @Slot()
    def open_batch_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Select STL files for batch", "", mesh_formats.IMPORT_FILTER)
        if paths:
            converted = [self._convert_import(path) for path in paths]
            if all(converted):
                self.start_batch(converted)

    @Slot()
    def open_batch_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select folder with STL scans")
        if not folder:
            return
        paths = sorted(path for path in Path(folder).iterdir() if path.is_file() and mesh_formats.is_importable(path))
        if not paths:
            QMessageBox.information(self, self._t('Batch'), self._t('There are no STL files in that folder.'))
            return
        converted = [self._convert_import(path) for path in paths]
        if all(converted):
            self.start_batch([Path(path) for path in converted])

    def start_batch(self, paths, *, destination=None, settings=None, watch_root=None, watch_jobs=None, resume=None) -> None:
        if self.busy or self.batch_thread is not None:
            return
        destination = destination or QFileDialog.getExistingDirectory(self, "Select output folder for this batch")
        if not destination:
            return
        self.batch_completed = False
        self.batch_size = len(paths)
        self.current_watch_root = watch_root
        self.batch_thread = QThread(self)
        self.batch_worker = BatchWorker(
            paths, destination, settings or self._settings(batch=True), catalog=self.catalog,
            watch_root=watch_root, watch_jobs=watch_jobs, resume=resume,
        )
        self.batch_worker.moveToThread(self.batch_thread)
        self.batch_thread.started.connect(self.batch_worker.run)
        self.batch_worker.progress.connect(self._on_batch_progress)
        self.batch_worker.changed.connect(self._batch_updated)
        self.batch_worker.complete.connect(self._batch_complete)
        self.batch_worker.failed.connect(self._on_batch_failed)
        self.batch_worker.complete.connect(self.batch_thread.quit)
        self.batch_worker.failed.connect(self.batch_thread.quit)
        self.batch_worker.complete.connect(self.batch_worker.deleteLater)
        self.batch_worker.failed.connect(self.batch_worker.deleteLater)
        self.batch_thread.finished.connect(self._batch_thread_finished)
        self.batch_thread.finished.connect(self.batch_thread.deleteLater)
        self._set_busy(self.busy)
        self.batch_thread.start()
        self._register_loaded_files(paths, watch_root=watch_root)

    @Slot()
    def stop_batch(self) -> None:
        if self.batch_thread is not None:
            if self.current_watch_root is not None:
                self.watch_paused = True
            self.batch_thread.requestInterruption()
            self.statusBar().showMessage("Batch will stop after the current STL.")

    @Slot(object)
    def _batch_complete(self, result: BatchRun) -> None:
        self.batch_result = result
        self.batch_completed = True

    @Slot(object)
    def _batch_updated(self, run: BatchRun) -> None:
        if self.batch_result is not run:
            self._remember_batch_report(run.folder / "batch_report.json")
        self.batch_result = run
        self._update_batch_actions()
        self._update_batch_navigation()

    @Slot(str, int)
    def _on_batch_progress(self, message: str, percent: int) -> None:
        self.live_batch.setToolTip(message)
        if not self.busy:
            self.statusBar().showMessage(f"Batch {percent}% · {message}")

    @Slot(str)
    def _on_batch_failed(self, error: str) -> None:
        self.live_batch.setToolTip(error)
        self.statusBar().showMessage(f"Batch failed: {error}")

    @Slot()
    def _batch_thread_finished(self) -> None:
        self.batch_thread = None
        self.batch_worker = None
        self.current_watch_root = None
        self._update_batch_actions()
        if self.batch_completed and self.batch_result is not None:
            if not self.busy:
                self.statusBar().showMessage(f"{len(self.batch_result.items)} batch files processed.")
            if self.settings_store.value("auto_export_after_batch", False, type=bool):
                self._auto_export_after_batch(self.batch_result)

    def _auto_export_after_batch(self, run: BatchRun) -> None:
        """Publish the models that need no review as soon as a Batch or Folder Watch run ends."""
        before = {id(i): i.exported for i in run.items}
        try:
            count, errors = run.export_ready(self._batch_export_stem)
        except OSError as exc:
            self.statusBar().showMessage(f"Automatic export failed: {exc}")
            return
        message = f"Automatically exported {count} models to {run.export_directory or run.folder.parent}"
        if errors:
            message += f" ({len(errors)} failed)"
        self.statusBar().showMessage(message, 15000)
        if count and self.open_slicer.isChecked() and self.isVisible():
            from .slicer import open_in_slicer
            try:
                open_in_slicer([i.exported for i in run.items if i.exported and i.exported != before[id(i)]],
                               self.settings_store.value("slicer_path", "", type=str) or None)
            except OSError as exc:
                self.statusBar().showMessage(str(exc), 15000)
        self._update_batch_navigation()

    def _open_saved_batch(self):
        if self.busy or self.batch_thread is not None:
            return
        last_report = self.settings_store.value("last_batch_report", "", type=str)
        root = reports_folder()
        skipped = {}
        try:
            watch_reports = self.watch_queue.recent_reports()
        except (OSError, sqlite3.Error):
            watch_reports = []
        entries = saved_batches(root, last_report=last_report,
                                recent_reports=[*self._recent_batch_reports(), *watch_reports], skipped=skipped,
                                additional_roots=(legacy_reports_folder(),))
        dialog = QDialog(self)
        dialog.setWindowTitle(self._t('Open saved Batch'))
        dialog.resize(850, 420)
        layout = QVBoxLayout(dialog)
        search = QLineEdit()
        search.setPlaceholderText("Search by scan, date or Batch folder")
        layout.addWidget(search)
        if skipped:
            notice = QLabel(f"{len(skipped)} Batch report(s) could not be opened. Hover for details.")
            notice.setToolTip("\n".join(f"{path.parent.name}: {error}" for path, error in skipped.items()))
            layout.addWidget(notice)
        table = QTableWidget(len(entries), 7)
        table.setHorizontalHeaderLabels([self._t(text) for text in ("Batch date", "First scan", "Models", "Ready", "Review", "Failed", "Exported")])
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.verticalHeader().hide()
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for row, (report, updated, run) in enumerate(entries):
            prepared = run.prepared_items
            values = (
                time.strftime("%d/%m/%Y  %H:%M", time.localtime(updated)),
                (f"{run.name} · " if run.name else "") + Path(run.items[0].source if run.items else run.pending_sources[0]).name,
                len(run.items) + len(run.pending_sources),
                sum(1 for item in prepared if not item.review and not item.exported),
                sum(1 for item in prepared if item.review),
                sum(1 for item in run.items if item.error),
                sum(1 for item in run.items if item.exported),
            )
            for column, value in enumerate(values):
                cell = QTableWidgetItem(str(value))
                cell.setToolTip(f"{value}\n{report.parent.name}")
                table.setItem(row, column, cell)
        layout.addWidget(table)
        buttons = QHBoxLayout()
        delete = QPushButton(self._t('Delete Batch…'))
        buttons.addWidget(delete)
        merge = QPushButton("Merge selected Batches… / איחוד ריצות")
        merge.setToolTip("בחר שתי ריצות או יותר (Ctrl או Shift) כדי לאחד אותן לריצה אחת עם כינוי. הריצות הישנות נכנסות לריצה המאוחדת ולא נשארות בנפרד.")
        buttons.addWidget(merge)
        merged_report = None
        from_file = QPushButton(self._t('Open from file…'))
        buttons.addWidget(from_file)
        pending_report = None

        def browse_report():
            nonlocal pending_report
            filename, _ = QFileDialog.getOpenFileName(
                dialog, "Open saved Batch report", str(root), "Batch report (batch_report.json)",
            )
            if filename:
                pending_report = Path(filename)
                dialog.accept()

        from_file.clicked.connect(browse_report)
        buttons.addStretch()
        open_batch = QPushButton(self._t('Open Batch'))
        open_batch.setDefault(True)
        cancel = QPushButton(self._t('Cancel'))
        buttons.addWidget(cancel)
        buttons.addWidget(open_batch)
        layout.addLayout(buttons)
        cancel.clicked.connect(dialog.reject)
        open_batch.clicked.connect(dialog.accept)
        table.cellDoubleClicked.connect(dialog.accept)

        def selected_rows():
            return sorted({index.row() for index in table.selectionModel().selectedRows()
                           if 0 <= index.row() < len(entries) and not table.isRowHidden(index.row())})

        def merge_selection():
            nonlocal merged_report
            rows = selected_rows()
            if len(rows) < 2:
                return
            models = sum(len(entries[row][2].items) for row in rows)
            nickname, accepted = QInputDialog.getText(
                dialog, self._t('Merge Batches'),
                f"Merge {len(rows)} Batches ({models} models) into one Batch.\n"
                "Each model keeps its status, notes and links to its files, and the separate Batches are removed "
                "after the merge.\n\nNickname for the merged Batch (optional):",
            )
            if not accepted:
                return
            try:
                merged = merge_batches([entries[row][2] for row in rows], reports_folder(), name=nickname)
            except (OSError, ValueError, TypeError, RuntimeError) as error:
                QMessageBox.warning(dialog, self._t('Merge Batches'), str(error))
                return
            if merged.kept_runs:
                QMessageBox.information(dialog, self._t('Merge Batches'), "Some Batches were kept because they could not be removed safely:\n"
                                        + "\n".join(f"{name}: {why}" for name, why in merged.kept_runs))
            merged_report = merged.folder / "batch_report.json"
            dialog.accept()

        def update_selection():
            row = table.currentRow()
            selectable = 0 <= row < len(entries) and not table.isRowHidden(row)
            merge.setEnabled(len(selected_rows()) >= 2)
            open_batch.setEnabled(selectable)
            delete.setEnabled(any(entries[r][0].parent.name.startswith("DentalBatch_") for r in selected_rows())
                              or (selectable and entries[row][0].parent.name.startswith("DentalBatch_")))

        def delete_selection():
            rows = [r for r in selected_rows() if entries[r][0].parent.name.startswith("DentalBatch_")]
            if not rows:
                row = table.currentRow()
                rows = [row] if 0 <= row < len(entries) else []
            if len(rows) > 1:
                models = sum(len(entries[r][2].items) for r in rows)
                answer = QMessageBox.question(
                    dialog, self._t('Delete Batch'),
                    f"Permanently delete {len(rows)} selected Batches ({models} models) and all files in their "
                    "staging folders?\n\nThis cannot be undone.",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
            removed = []
            for row in rows:
                if self._delete_batch_entry(dialog, entries[row][0], entries[row][2], ask=len(rows) == 1):
                    removed.append(row)
            for row in sorted(removed, reverse=True):
                entries.pop(row)
                table.removeRow(row)
            if removed:
                filter_entries(search.text())

        def filter_entries(query):
            query = query.strip().casefold()
            first_visible = None
            for row, (report, _, run) in enumerate(entries):
                matches = (query in str(report.parent).casefold()
                           or query in table.item(row, 0).text().casefold()
                           or any(query in Path(item.source).name.casefold() for item in run.items))
                table.setRowHidden(row, not matches)
                if matches and first_visible is None:
                    first_visible = row
            table.setCurrentCell(first_visible if first_visible is not None else -1, 0)
            update_selection()

        delete.clicked.connect(delete_selection)
        merge.clicked.connect(merge_selection)
        search.textChanged.connect(filter_entries)
        table.currentItemChanged.connect(update_selection)
        table.itemSelectionChanged.connect(update_selection)
        from PySide6.QtGui import QKeySequence, QShortcut

        QShortcut(QKeySequence(Qt.Key.Key_Delete), table, activated=lambda: delete.isEnabled() and delete_selection())
        filter_entries("")
        if dialog.exec() and not self.busy and self.batch_thread is None:
            if merged_report is not None:
                self._load_saved_batch(merged_report, show=True)
            elif pending_report is not None:
                self._load_saved_batch(pending_report, show=True)
            elif table.currentRow() >= 0:
                report, _, run = entries[table.currentRow()]
                self._activate_saved_batch(report, run, show=True)

    def _delete_batch_entry(self, parent, report, run, *, ask=True):
        folder = run.folder

        def in_use():
            return (self.busy or self.batch_thread is not None or self.pending_batch_archives.get(folder)
                    or (self.retry_batch_entry is not None and self.retry_batch_entry[0].folder == folder))

        if in_use():
            QMessageBox.information(parent, self._t('Delete Batch'), "Wait for the current Batch operation to finish.")
            return False
        answer = QMessageBox.StandardButton.Yes if not ask else QMessageBox.question(
            parent, self._t('Delete Batch'),
            f"Permanently delete this Batch and all files in its staging folder?\n\n{folder}\n\n"
            f"{len(run.items)} models · includes prepared STL, diagnostic STL, and engraving drafts.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes or in_use():
            return False
        try:
            delete_saved_batch(report)
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            QMessageBox.warning(parent, self._t('Delete Batch'), str(error))
            return False
        if self.batch_result is not None and self.batch_result.folder == folder:
            self.batch_result = None
        if self.active_batch_review is not None and self.active_batch_review[0].folder == folder:
            self._close_deleted_batch_model()
        self.retry_drafts = {key: value for key, value in self.retry_drafts.items() if key[0] != folder}
        deleted = str(report)
        recent = [name for name in self._recent_batch_reports() if name != deleted]
        self.settings_store.setValue("recent_batch_reports", recent)
        if self.settings_store.value("last_batch_report", "", type=str) == deleted:
            self.settings_store.setValue("last_batch_report", next(iter(recent), ""))
        self.settings_store.sync()
        self._set_busy(False)
        self.statusBar().showMessage("Batch staging folder deleted.", 5000)
        return True

    def _close_deleted_batch_model(self):
        if self._tooth_editor is not None:
            self._tooth_editor.reject()
        self.pending_margin_edits.clear()
        self.pending_tooth_edits.clear()
        self.pending_cut_strokes.clear()
        self._leave_printable_tools()
        self._set_edit_tool(None)
        self.active_batch_review = None
        self.staged_review_mesh = None
        self.result = None
        self.source_path = self.source_mesh = self.original_scan_mesh = None
        self.failed_cut_mesh = None
        self.failed_source_dirty = False
        self.printable_baseline = None
        self.printable_undo.clear()
        self.printable_redo.clear()
        self.engraving_sources.clear()
        self.support_records.clear()
        self.preview_cache.clear()
        self.process_preview_views.clear()
        for name in self.SCAN_TOOL_FIELDS:
            setattr(self, name, [] if name in {"edit_undo", "edit_redo"} else None)
        self.current_preview_mesh = None
        self.current_stage_name = ""
        self.stage_combo.clear()
        self.stage_combo.setEnabled(False)
        self.file_label.setText(self._t("No scan loaded"))
        self.color_model.setEnabled(False)
        self._load_engraving_name()
        self._show_recognition_counts([])
        self._reset_engraving_placement()
        self.report_label.setText(self._t("Create a model to run printability checks."))
        self.progress_text.setText("")
        self.plotter.clear()
        self.plotter.render()

    def _load_saved_batch(self, report, *, show):
        try:
            run = BatchRun.from_report(report)
        except (OSError, RuntimeError, ValueError, TypeError) as error:
            if show:
                QMessageBox.warning(self, self._t('Batch report'), str(error))
            return
        self._activate_saved_batch(report, run, show=show)

    def _activate_saved_batch(self, report, run, *, show):
        if self.active_batch_review is not None and self.active_batch_review[0].folder == run.folder:
            run = self.active_batch_review[0]
        self.batch_result = run
        self._remember_batch_report(report)
        self._update_batch_actions()
        self._update_batch_navigation()
        if show:
            self.show_batch_results()

    def _recent_batch_reports(self):
        reports = self.settings_store.value("recent_batch_reports", [])
        if isinstance(reports, str):
            return [reports] if reports else []
        return reports or []

    def _remember_batch_report(self, report):
        path = str(report.resolve())
        recent = [path, *(name for name in self._recent_batch_reports() if name != path)]
        self.settings_store.setValue("last_batch_report", path)
        self.settings_store.setValue("recent_batch_reports", recent[:30])
        self.settings_store.sync()

    def _open_engraving_draft(self):
        if self.busy:
            return
        entries = saved_batches(reports_folder(), drafts=True, additional_roots=(legacy_reports_folder(),))
        if not entries:
            QMessageBox.information(self, "Engraving draft", "There are no engraving drafts awaiting approval.")
            return
        names = [
            f"{index}. {Path(run.items[0].source).name} · {time.strftime('%d/%m/%Y %H:%M', time.localtime(date))}"
            for index, (_, date, run) in enumerate(entries, 1)
        ]
        picked, ok = QInputDialog.getItem(self, "Engraving drafts", "Select a model", names, 0, False)
        if ok:
            run = entries[names.index(picked)][2]
            self._open_batch_model(run, run.items[0])

    def _current_watch_settings(self):
        current = self._settings(batch=True)
        if self.result is None:
            return current
        metadata = self.result.final_mesh.metadata
        kind = str(metadata.get("model_type", ""))
        standing = kind.startswith("Standing ")
        picked = metadata.get("standing_print_options", {}) if standing else {}
        source_type = kind.removeprefix("Standing ")
        model_type = source_type if source_type in {"Hollow", "Horseshoe", "Full Base"} else current.model_type
        return replace(current, standing_print=standing, model_type=model_type, **{
            key: picked[key] for key in (
                "standing_tilt_deg", "standing_foot_depth_mm", "standing_bar_height_mm", "standing_bar_thickness_mm",
                "standing_engrave_foot",
            ) if key in picked
        })

    def _configure_watch(self):
        try:
            config = self.watch_queue.configuration(with_destination=True)
            settings = ModelSettings(**config[1]) if config else self._current_watch_settings()
        except Exception as error:
            QMessageBox.warning(self, self._t('Folder watch'), str(error))
            return

        dialog = QDialog(self)
        dialog.setWindowTitle(self._t('Watch settings'))
        dialog.resize(640, 650)
        layout = QVBoxLayout(dialog)
        paths = QFormLayout()
        layout.addLayout(paths)

        def directory_field(label, initial):
            row = QHBoxLayout()
            field = QLineEdit(str(initial))
            browse = QPushButton(self._t('Browse…'))
            def choose():
                path = QFileDialog.getExistingDirectory(dialog, label, field.text())
                if path:
                    field.setText(path)
            browse.clicked.connect(choose)
            row.addWidget(field)
            row.addWidget(browse)
            paths.addRow(label, row)
            return field

        source = directory_field("Watch folder / תיקיית מעקב", config[0] if config else "")
        export = directory_field("Export folder / תיקיית ייצוא", config[2] if config else self.watch_queue.storage / "watch-runs")
        source.setToolTip("קבצי STL חדשים בתיקייה הזו ובתתי־תיקיות נכנסים לתור העיבוד.")
        export.setToolTip("התיקייה שאליה יישמרו קובצי ההדפסה שאושרו לייצוא.")
        layout.addWidget(QLabel("הגדרות עיבוד לקבצים הבאים שייכנסו לתור"))
        tabs = QTabWidget(dialog)
        layout.addWidget(tabs, 1)
        fields = {}
        choices = {"model_type": ["Full Base", "Horseshoe", "Hollow"], "engraving_side": ["both", "left", "right"]}
        optional = {"model_height_mm", "trim_height_mm", "gingival_margin_mm", "engraving_height_mm"}
        groups = {
            "מודל ובסיס": {
                "סוג הבסיס": (
                    ("model_type", "סוג מודל", "בסיס מלא, פרסה או Hollow."),
                    ("wall_thickness_mm", "עובי דופן Hollow", "עובי היעד במ״מ לדגם חלול."),
                    ("allow_thinner_wall", "חלופה לעובי דופן", "נסה דופן של 3 מ״מ אם העובי המבוקש לא יוצר פתח רציף."),
                ),
                "מידות": (
                    ("model_scale_percent", "קנה מידה (%)", "מגדיל או מקטין את כל המודל."),
                    ("model_height_mm", "גובה כולל (מ״מ)", "גובה סופי מהבסיס עד לנקודה הגבוהה. ריק בוחר גובה אוטומטי."),
                    ("base_height_mm", "גובה בסיס (מ״מ)", "גובה חומר הבסיס לפני פתיחת החלל."),
                ),
            },
            "חיתוך וזיהוי": {
                "חיתוך": (
                    ("automatic_trim", "חיתוך אוטומטי", "בחר את החיתוך לפי הסריקה."),
                    ("gingival_margin_auto", "מרווח חניכיים אוטומטי", "בחר מרווח מקומי לאורך גבול השיניים."),
                    ("gingival_margin_mm", "מרווח חניכיים (מ״מ)", "כמות החניכיים להשאיר מעבר לגבול השן."),
                    ("trim_height_mm", "גובה חיתוך ידני (מ״מ)", "גובה מישור החיתוך כשהחיתוך ידני."),
                    ("smart_cleanup", "ניקוי חכם", "נקה איים ושאריות סריקה בעיבוד המקדים."),
                ),
                "זיהוי וסקירה": (
                    ("tooth_gpu", "זיהוי ב־GPU", "השתמש בכרטיס הגרפי לזיהוי שיניים."),
                    ("tooth_gpu_face_limit", "משולשים לזיהוי ב־GPU", "תקציב המשולשים לזיהוי ב־GPU."),
                    ("auto_approve_verified_cut", "אישור חיתוך מאומת", "אשר חיתוך שעבר את בדיקות החניכיים והשיניים."),
                    ("batch_review_exceptions_only", "חריגים בלבד", "העבר מקרים חריגים לבדיקה ושמור את החששות בדוח."),
                ),
                "מתקדם": (
                    ("trim_percentile", "אחוזון חיתוך", "נקודת ההתחלה להערכת גובה החיתוך האוטומטי."),
                    ("keep_component_ratio", "סף גודל לרכיב", "יחס גודל בינו לבין הרכיב המרכזי לצורכי ניקוי."),
                    ("rotation_x_deg", "סיבוב X (מעלות)", "הטיית הסריקה סביב ציר X לפני בניית הבסיס."),
                    ("rotation_y_deg", "סיבוב Y (מעלות)", "הטיית הסריקה סביב ציר Y לפני בניית הבסיס."),
                ),
            },
            "הדפסה בעמידה": {
                "כיוון ורגלית": (
                    ("standing_print", "הדפסה בעמידה", "מצא חיבור אחורי והטה את המודל על רגלית שטוחה."),
                    ("standing_tilt_deg", "הטיה מהאנך (מעלות)", "אפס מציב את הקשת אנכית. ערך גבוה יותר מחזיר אותה לכיוון המשטח."),
                    ("standing_foot_depth_mm", "עומק הרגלית (מ״מ)", "עומק שטח המגע עם מיטת ההדפסה."),
                    ("standing_engrave_foot", "חריטה על הרגלית", "חרוט את שם המטופל משם הקובץ על הדופן הגלויה של הרגלית. מידות וגופן נלקחים מלשונית חריטה."),
                ),
                "בר אחורי": (
                    ("standing_bar_height_mm", "גובה הבר (מ״מ)", "גובה הבר המחבר את שני קצות הלסת."),
                    ("standing_bar_thickness_mm", "עובי הבר (מ״מ)", "עובי החומר של הבר בכיוון קדימה–אחורה."),
                ),
            },
            "חריטה": {
                "טקסט ומידות": (
                    ("engrave_name", "חרוט את שם המטופל", "התוכנה לוקחת את שם המטופל משם הקובץ."),
                    ("engraving_font", "גופן", "שם הגופן המותקן במחשב שישמש לחריטה."),
                    ("engraving_height_mm", "גובה האותיות (מ״מ)", "גובה פיזי של האותיות על המודל."),
                    ("engraving_depth_mm", "עומק (מ״מ)", "עומק החריטה בתוך הדופן."),
                    ("engraving_autofit", "התאמת גודל", "התאם את גובה האותיות לפי שטח הדופן הזמין."),
                    ("engraving_raised", "אותיות מוגבהות", "האותיות בולטות מהדופן במקום להיחרט בתוכה. המיקום נקבע אוטומטית באותו מקום של החריטה."),
                ),
                "מיקום": (
                    ("engraving_side", "צד החריטה", "בחר חריטה מימין, משמאל או בשני הצדדים."),
                    ("engraving_auto_molar", "מיקום לפי הטוחנת", "חפש מיקום סמוך לטוחנת הראשונה."),
                    ("engraving_forward_mm", "מרחק קדימה (מ״מ)", "מרחק לאורך הדופן האחורית לכיוון קדמת הלסת."),
                    ("engraving_gum_gap_mm", "מרחק מקו החניכיים (מ״מ)", "הזזה אנכית ביחס לקו החניכיים."),
                ),
            },
        }
        for title, sections in groups.items():
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            panel = QWidget()
            column = QVBoxLayout(panel)
            scroll.setWidget(panel)
            tabs.addTab(scroll, title)
            for heading, entries in sections.items():
                group = QFrame()
                group.setObjectName("controlCard")
                form = QFormLayout(group)
                caption = QLabel(heading)
                caption.setObjectName("section")
                form.addRow(caption)
                for key, label, description in entries:
                    value = getattr(settings, key)
                    if key in choices:
                        field = QComboBox()
                        field.addItems(choices[key])
                        field.setCurrentText(value)
                    elif isinstance(value, bool):
                        field = QCheckBox()
                        field.setChecked(value)
                    else:
                        field = QLineEdit("" if value is None else str(value))
                        if key in optional:
                            field.setPlaceholderText(self._t('Auto'))
                    caption = QLabel(label)
                    caption.setToolTip(description)
                    field.setToolTip(description)
                    form.addRow(caption, field)
                    fields[key] = field
                column.addWidget(group)
            column.addStretch(1)

        show_window = QCheckBox(self._t("Open the application window for each detected scan / פתח את חלון התוכנה לכל סריקה שזוהתה"))
        show_window.setToolTip("כבוי: העיבוד קורה ברקע בלי חלון, ובפתיחה הבאה מוצג דוח. דלוק: התוכנה נפתחת כמו קודם.")
        show_window.setChecked(self.watch_queue.visible_mode())
        layout.addWidget(show_window)
        copy_settings = QPushButton(self._t('Use current model settings'))
        copy_settings.setToolTip("מעתיק את הגדרות העיבוד, כולל מצב עומד או שוכב ומידות הרגלית. נתיבי התיקיות נשארים כפי שהוגדרו.")
        def copy_from_workspace():
            current = asdict(self._current_watch_settings())
            for key, field in fields.items():
                value = current[key]
                if isinstance(field, QComboBox):
                    field.setCurrentText(value)
                elif isinstance(field, QCheckBox):
                    field.setChecked(value)
                else:
                    field.setText("" if value is None else str(value))
        copy_settings.clicked.connect(copy_from_workspace)
        layout.addWidget(copy_settings)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        layout.addWidget(buttons)
        buttons.rejected.connect(dialog.reject)
        def save():
            try:
                if not source.text().strip() or not export.text().strip():
                    raise ValueError("Choose both the watch folder and the export folder.")
                values = asdict(settings)
                for key, field in fields.items():
                    if isinstance(field, QComboBox):
                        values[key] = ui_localize.source_text(field)
                    elif isinstance(field, QCheckBox):
                        values[key] = field.isChecked()
                    else:
                        value = field.text().strip()
                        if key in optional and not value:
                            values[key] = None
                        else:
                            parser = float if key in optional else type(values[key])
                            try:
                                values[key] = parser(value)
                            except ValueError:
                                raise ValueError(f"Invalid value for {key.replace('_', ' ')}.") from None
                updated = ModelSettings(**values)
                updated.validate()
                self.watch_queue.configure(source.text().strip(), updated, export.text().strip())
                self.watch_queue.set_visible_mode(show_window.isChecked())
                start_background()
            except Exception as error:
                QMessageBox.warning(dialog, self._t('Folder watch'), str(error))
                return
            self.watch_paused = False
            dialog.accept()
            self.statusBar().showMessage(f"Watching {source.text()} · Export folder: {export.text()}")
        buttons.accepted.connect(save)
        dialog.exec()

    def _disable_watch(self):
        try:
            self.watch_queue.disable()
            remove_background_startup()
        except OSError as error:
            QMessageBox.warning(self, self._t('Folder watch'), str(error))
            return
        self.statusBar().showMessage(self._t('Folder watch stopped.'))

    def _show_watch_status(self):
        try:
            config = self.watch_queue.configuration(with_destination=True)
            folder = str(config[0]) if config else "No folder configured"
        except Exception as error:
            QMessageBox.warning(self, self._t('Folder watch'), str(error))
            return
        try:
            startup = "Enabled" if startup_registered() else "Disabled"
        except OSError:
            startup = "Unable to read the Windows startup setting"
        destination = str(config[2]) if config else "—"
        QMessageBox.information(self, self._t('Folder watch'), f"Watch folder\n{folder}\n\nExport folder\n{destination}\n\nWindows sign-in startup: {startup}")

    def _resume_watch(self):
        try:
            config = self.watch_queue.configuration()
            if config:
                self.watch_queue.resume(config[0])
                self.watch_paused = False
        except Exception as error:
            QMessageBox.warning(self, self._t('Folder watch'), str(error))

    def start_background_mode(self):
        """Folder Watch without a window: process what was detected, then quit when the queue is empty."""
        self.background_mode = True
        self._idle_checks = 0
        self.background_timer = QTimer(self)
        self.background_timer.timeout.connect(self._background_check)
        self.background_timer.start(5000)

    def _background_check(self):
        working = (self.busy or self.batch_thread is not None or self.pending_batch_archives
                   or self.worker_thread is not None)
        config = self.watch_queue.configuration()
        waiting = config is not None and self.watch_queue.pending(config[0], include_running=True)
        self._idle_checks = 0 if (working or waiting) else self._idle_checks + 1
        if self._idle_checks >= 3 or config is None:
            QApplication.instance().quit()

    def _show_background_report(self):
        """After a normal launch, list what the hidden watcher finished since the window was last opened."""
        last = self.settings_store.value("watch/report_seen", 0.0, type=float)
        now = time.time()
        self.settings_store.setValue("watch/report_seen", now)
        try:
            rows = self.watch_queue.activity_since(last) if last else []
        except Exception:
            return
        if not rows:
            return
        done = [row for row in rows if row["state"] == "done"]
        failed = [row for row in rows if row["state"] == "failed"]
        lines = [f"{self._t('Finished while the application was closed')}: {len(done)}"]
        if failed:
            lines.append(f"{self._t('Failed, needs a look')}: {len(failed)}")
        lines.append("")
        lines += [("✓ " if row["state"] == "done" else "✗ ") + Path(row["path"]).name for row in rows[-25:]]
        QMessageBox.information(self, self._t('Folder watch report'), "\n".join(lines))

    def _poll_watch_queue(self):
        if self.busy or self.batch_thread is not None or self.watch_paused:
            return
        jobs = {}
        try:
            config = self.watch_queue.configuration(with_destination=True)
            if config is None:
                return
            root, values, destination = config
            settings = ModelSettings(**{
                "batch_review_exceptions_only": self.batch_review_exceptions_only.isChecked(),
                **values,
            })
            settings.validate()
            destination.mkdir(parents=True, exist_ok=True)
            jobs = self.watch_queue.take(root)
            if jobs:
                self.start_batch(list(jobs), destination=str(destination), settings=settings,
                                 watch_root=root, watch_jobs=jobs)
        except Exception as error:
            for job in jobs.values():
                self.watch_queue.complete(job, "pending")
            self.statusBar().showMessage(f"Folder watch: {error}")

    def _register_loaded_files(self, paths, model_type=SCAN, watch_root=None):
        """List loaded files in the catalog at once, then back them up without delaying finished models."""
        paths = list(paths)

        def failed(error):
            try:
                self.archive_finished.emit(None, None, (None, error))
            except RuntimeError:
                pass  # The window closed.

        def pack():
            try:
                errors = self.catalog.pack_pending(lambda: self._closing)
            except Exception as error:
                errors = [str(error)]
            if errors:
                logging.getLogger(__name__).warning("Catalog backup failed: %s", "; ".join(errors))

        def register():
            for path in paths:
                try:
                    self.catalog.register_file(path, model_type, watch_root)
                except Exception as error:
                    failed(f"{Path(path).name}: {error}")
            try:
                self.scan_backup_executor.submit(pack)
            except RuntimeError:
                pass  # Closing. The backup is completed after the next file is loaded.

        self.archive_executor.submit(register)

    def _queue_archive(self, item, *, path=None, mesh=None, run=None):
        staged_artifact = item.artifact
        if run is not None:
            self.pending_batch_archives[run.folder] = self.pending_batch_archives.get(run.folder, 0) + 1

        def save():
            from time import perf_counter

            start = perf_counter()
            try:
                if path is None:
                    with TemporaryDirectory() as directory:
                        stl = Path(directory) / f"{Path(item.source).stem}_printable.stl"
                        DentalModelPipeline.export(mesh, stl)
                        model_id = self.catalog.archive(item, stl, item.watch_root)
                else:
                    model_id = self.catalog.archive(item, path, item.watch_root)
                outcome = model_id, None
            except Exception as error:
                outcome = None, str(error)
            if run is not None:
                try:
                    with run.lock:
                        if item.artifact == staged_artifact:
                            item.catalog_id, item.catalog_error = outcome
                            item.steps.append({"stage": "Archiving validated STL", "seconds": round(perf_counter() - start, 3)})
                            run.save_report()
                except OSError as error:
                    outcome = None, str(error)
            try:
                self.archive_finished.emit(run, item, outcome)
            except RuntimeError:
                pass  # The window closed after the archive was written.

        self.archive_executor.submit(save)

    @Slot(object, object, object)
    def _archive_completed(self, run, item, outcome):
        if run is not None:
            pending = self.pending_batch_archives.get(run.folder, 0)
            if pending > 1:
                self.pending_batch_archives[run.folder] = pending - 1
            else:
                self.pending_batch_archives.pop(run.folder, None)
        model_id, error = outcome
        if error:
            self.statusBar().showMessage(f"Catalog archive failed: {error}", 10000)
        elif model_id is not None and not self.busy:
            self.statusBar().showMessage("Validated model archived in the catalog.", 4000)

    def _archive_standalone_result(self):
        if self._catalog_pair_ids is not None or self._pair_save_target() is not None:
            return
        if self._has_open_printable_draft():
            return
        if self.source_path is None or self.result is None or self.result.review_required or self.active_batch_review:
            return
        mesh = self.result.final_mesh
        report = self.result.report
        if mesh is not None and report is not None and report.watertight and report.components == 1 and mesh.is_volume:
            item = BatchItem(str(self.source_path), model_type=mesh.metadata.get("model_type"),
                             engraving_geometry=engraving_geometry(mesh))
            self._queue_archive(item, mesh=mesh)

    def _stage_engraving_review(self, mesh, base):
        self.result.review_required = True
        if self.source_path is None:
            return
        if self.active_batch_review is None:
            try:
                folder = Path(mkdtemp(prefix="EngravingDraft_", dir=reports_folder()))
                item = BatchItem(str(self.source_path))
                run = BatchRun(folder, [item], started_at=time.time(), export_directory=self.source_path.parent)
                save_batch_summary(run)
            except OSError as error:
                self.result.warnings.append(f"Could not save the engraving draft: {error}")
                return
        else:
            run, item = self.active_batch_review
        try:
            reuse_base = self.engraving_sources.get(id(self.result.final_mesh)) is base
            stage_engraving_draft(run, item, mesh, base, notes=self.result.warnings, reuse_base=reuse_base)
        except OSError as error:
            self.result.warnings.append(f"Could not save the engraving draft: {error}")
            return
        self.active_batch_review = run, item
        self.staged_review_mesh = mesh

    def _save_build_diagnostics(self):
        from .diagnostics import shareable_item

        if self.last_build_diagnostics is None:
            QMessageBox.information(self, self._t('Build diagnostics'), self._t('Build a model first.'))
            return
        report = {"models": [shareable_item(1, self.last_build_diagnostics)]}
        try:
            folder = Path(mkdtemp(prefix="Build_", dir=reports_folder()))
            path = folder / "build_diagnostics.json"
            path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
        except OSError as error:
            QMessageBox.warning(self, self._t('Build diagnostics'), str(error))

    @Slot(object, object)
    def _build_diagnostics(self, timer, error):
        self.last_build_diagnostics = BatchItem(
            str(self.source_path or ""), error=error, model_type=self.model_type.currentData(),
            elapsed_seconds=timer.elapsed_seconds, steps=timer.steps,
            recognition_triangles=recognition_triangle_counts(timer.steps),
        )
        from .diagnostics import shareable_item

        try:
            path = reports_folder() / "latest_build_diagnostics.json"
            pending = path.with_suffix(".tmp")
            pending.write_text(json.dumps({"models": [shareable_item(1, self.last_build_diagnostics)]},
                                          ensure_ascii=False, indent=2), encoding="utf-8")
            pending.replace(path)
        except OSError:
            pass  # The report remains available from the File menu.

    def _save_regression_case(self):
        if self.busy or self.result is None or self.source_mesh is None or self.result.build_settings is None:
            QMessageBox.information(self, "מקרי בדיקה", "צור מודל מהסריקה בחלון העבודה כדי לשמור מקרה ייחוס.")
            return
        label, ok = QInputDialog.getText(self, "מקרה ייחוס מקומי", "כינוי למקרה שבו התוצאה מקובלת עליך:")
        if ok and label.strip():
            from .regression import save_case
            try:
                path = save_case(label.strip(), self.source_mesh, self.result.final_mesh, self.result.build_settings)
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "מקרי בדיקה", str(error))
            else:
                self.statusBar().showMessage(f"מקרה הבדיקה נשמר: {path}")

    def _show_catalog(self, *, reference=False):
        dialog = QDialog(self)
        dialog.setWindowTitle(self._t('Model catalog'))
        dialog.resize(820, 420)
        layout = QVBoxLayout(dialog)
        filters = QHBoxLayout()
        search = QLineEdit()
        search.setPlaceholderText("Search patient, clinic, date or filename")
        jaw_filter = QComboBox()
        jaw_filter.addItem("All jaws", None)
        jaw_filter.addItem("Upper", "upper")
        jaw_filter.addItem("Lower", "lower")
        filters.addWidget(search, 1)
        filters.addWidget(jaw_filter)
        clinic_filter = QComboBox()
        filters.addWidget(clinic_filter)
        layout.addLayout(filters)
        table = QTableWidget()
        table.setColumnCount(7)
        table.setHorizontalHeaderLabels([self._t(text) for text in ("Patient", "Scan date", "Jaw", "Clinic", "Processed", "Model", "Backup")])
        table.horizontalHeaderItem(1).setToolTip(self._t("היום שבו קובץ הסריקה נקלט בתיקייה. מחוץ למעקב משמש תאריך יצירת הקובץ."))
        table.horizontalHeaderItem(4).setToolTip(self._t("מועד שמירת המודל המאומת בקטלוג."))
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection if reference
                               else QTableWidget.SelectionMode.ExtendedSelection)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(table)
        buttons = QHBoxLayout()
        edit = QPushButton(self._t('Edit details…'))
        open_model = QPushButton(self._t('Open model'))
        open_pair = QPushButton("פתח זוג לסתות…")
        save_pair = QPushButton(self._t('Link two jaws'))
        open_pair.setToolTip("בחר שתי שורות באמצעות Ctrl ולחיצה, או שורה אחת לחיפוש התאמה אוטומטי.")
        restore = QPushButton(self._t('Restore file…'))
        delete = QPushButton("מחיקה מהקטלוג…")
        open_storage = QPushButton(self._t('Open storage folder'))
        if reference:
            dialog.setWindowTitle("בחר מודל נוסף מהקטלוג")
            open_model.setText("הוסף מודל")
            for button in (open_pair, save_pair, edit, restore, delete, open_storage):
                button.hide()
        buttons.addWidget(open_model)
        buttons.addWidget(open_pair)
        buttons.addWidget(save_pair)
        buttons.addWidget(edit)
        buttons.addWidget(restore)
        buttons.addWidget(delete)
        buttons.addWidget(open_storage)
        buttons.addStretch()
        model_count = QLabel()
        model_count.setObjectName("catalog_model_count")
        buttons.addWidget(model_count)
        layout.addLayout(buttons)
        rows = []
        catalog_rows = []
        grouped_rows = {}
        catalog_pairs = []

        def show_matches():
            matches = filter_models(catalog_rows, search.text(), jaw_filter.currentData(), clinic_filter.currentData())
            rows.clear()
            grouped_rows.clear()
            by_id = {model["id"]: model for model in catalog_rows}
            pairs_by_id = {}
            if not reference and jaw_filter.currentData() is None:
                for upper, lower in catalog_pairs:
                    if upper in pairs_by_id or lower in pairs_by_id or upper not in by_id or lower not in by_id:
                        continue
                    pair = (by_id[upper], by_id[lower])
                    pairs_by_id[upper] = pairs_by_id[lower] = pair
            seen = set()
            for model in matches:
                if model["id"] in seen:
                    continue
                pair = pairs_by_id.get(model["id"])
                if pair:
                    grouped_rows[len(rows)] = pair
                    seen.update(jaw["id"] for jaw in pair)
                    model = pair[0]
                rows.append(model)
            model_count.setText(self._t(f"{len(rows):,} rows · {len(catalog_rows):,} models in the catalog"))
            table.setRowCount(0)
            table.setRowCount(len(rows))
            for index, model in enumerate(rows):
                pair = grouped_rows.get(index)
                values = [model[key] or "" for key in ("patient", "scan_date", "jaw", "clinic", "processed_at", "model_type")]
                size = sum(jaw["packed_size"] for jaw in pair) if pair else model["packed_size"]
                values.append(f"{size / 1e6:.2f} MB" if size else "…")
                if model["model_type"] in UNFINISHED:
                    values[5] = self._t("Scan, not built yet" if model["model_type"] == SCAN else "Open model, needs repair")
                for column, value in enumerate(values):
                    table.setItem(index, column, QTableWidgetItem(value))
                if pair:
                    cell = QWidget(table)
                    jaw_buttons = QHBoxLayout(cell)
                    jaw_buttons.setContentsMargins(2, 0, 2, 0)
                    for label, jaw in zip(("U", "L"), pair, strict=True):
                        button = QToolButton(cell)
                        button.setText(label)
                        button.setToolTip(jaw["filename"])
                        button.clicked.connect(lambda _checked=False, entry=jaw: accept_model(entry))
                        jaw_buttons.addWidget(button)
                    table.setCellWidget(index, 2, cell)
            if rows:
                table.selectRow(0)
            update_catalog_actions()

        def update_catalog_actions():
            selected = table.selectionModel().selectedRows()
            count = len(selected)
            unfinished = any(rows[index.row()]["model_type"] in UNFINISHED for index in selected)
            grouped = any(index.row() in grouped_rows for index in selected)
            for button in (edit, restore):
                button.setEnabled(count == 1)
            delete.setEnabled(count == 1)
            open_model.setEnabled(count == 1 and not self.busy)
            open_pair.setEnabled(not unfinished and (count == 1 or (count == 2 and not grouped)))
            save_pair.setEnabled(count == 2 and not grouped and not unfinished)

        def limit_catalog_selection(selected, _deselected):
            selection = table.selectionModel()
            excess = len(selection.selectedRows()) - 2
            if excess > 0:
                additions = sorted({index.row() for index in selected.indexes()}, reverse=True)
                for row in additions[:excess]:
                    selection.select(table.model().index(row, 0),
                                     QItemSelectionModel.SelectionFlag.Deselect | QItemSelectionModel.SelectionFlag.Rows)
            update_catalog_actions()

        def refresh():
            self.catalog.pair_unlinked_models()
            catalog_rows[:] = [model for model in self.catalog.models()
                               if not reference or model["model_type"] not in UNFINISHED]
            catalog_pairs[:] = self.catalog.jaw_pairs()
            previous = clinic_filter.currentData()
            clinic_filter.blockSignals(True)
            clinic_filter.clear()
            clinic_filter.addItem("All clinics", None)
            clinics = {}
            for model in catalog_rows:
                clinic = model["clinic"] or ""
                clinics.setdefault(clinic.casefold(), clinic)
            for clinic in sorted(clinics.values(), key=str.casefold):
                clinic_filter.addItem(clinic or "Unassigned clinic", clinic)
            clinic_filter.setCurrentIndex(max(0, clinic_filter.findData(previous)))
            clinic_filter.blockSignals(False)
            show_matches()

        def catalog_action_target(title):
            selection = table.selectionModel().selectedRows()
            if len(selection) != 1:
                return None
            index = selection[0].row()
            pair = grouped_rows.get(index)
            if pair is None:
                return rows[index]
            choices = [f"{self._t(label)} · {entry['filename']}"
                       for label, entry in zip(("Upper jaw", "Lower jaw"), pair, strict=True)]
            choice, accepted = QInputDialog.getItem(dialog, title, self._t("Choose jaw"),
                                                  choices, editable=False)
            return pair[choices.index(choice)] if accepted else None

        def edit_details():
            model = catalog_action_target(self._t("Edit details…"))
            if model is None:
                return
            editor = QDialog(dialog)
            editor.setWindowTitle(self._t('Catalog details'))
            form = QFormLayout(editor)
            patient = QLineEdit(model["patient"])
            date = QLineEdit(model["scan_date"] or "")
            date.setPlaceholderText("YYYY-MM-DD")
            clinic = QLineEdit(model["clinic"] or "")
            jaw = QComboBox()
            for label, value in (("Unspecified", None), ("Upper", "upper"), ("Lower", "lower")):
                jaw.addItem(label, value)
            jaw.setCurrentIndex(max(0, jaw.findData(model["jaw"])))
            for label, control in (("Patient", patient), ("Scan date", date), ("Jaw", jaw), ("Clinic", clinic)):
                form.addRow(label, control)
            save = QPushButton(self._t('Save'))
            save.clicked.connect(editor.accept)
            form.addRow(save)
            if editor.exec():
                try:
                    self.catalog.update(model["id"], patient.text(), date.text().strip() or None, jaw.currentData(), clinic.text())
                    refresh()
                except Exception as error:
                    QMessageBox.warning(dialog, self._t('Catalog'), str(error))

        def restore_stl():
            model = catalog_action_target(self._t("Restore STL"))
            if model is None:
                return
            target, _ = QFileDialog.getSaveFileName(dialog, self._t('Restore file'), model["filename"], "STL (*.stl)")
            if target:
                try:
                    self.catalog.restore(model, target)
                except Exception as error:
                    QMessageBox.warning(dialog, self._t('Restore file'), str(error))
                else:
                    self.statusBar().showMessage(f"Restored {Path(target).name}")

        selected_model = None

        def delete_model():
            if table.currentRow() < 0:
                return
            model = rows[table.currentRow()]
            targets = [model]
            if pair := grouped_rows.get(table.currentRow()):
                choice, accepted = QInputDialog.getItem(
                    dialog, self._t('Delete from catalog'), "איזה חלק מהזוג למחוק?",
                    ["לסת עליונה", "לסת תחתונה", "כל הזוג"], editable=False,
                )
                if not accepted:
                    return
                targets = list(pair) if choice == "כל הזוג" else [pair[0 if choice == "לסת עליונה" else 1]]
            names = "\n".join(target["filename"] for target in targets)
            answer = QMessageBox.question(
                dialog, self._t('Delete from catalog'),
                f"Delete from the catalog for {model['patient']}?\n{names}\n\n"
                "The catalog backup is deleted if this is the last record that uses it. "
                "The source and export files stay in place.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
            )
            if answer == QMessageBox.StandardButton.Yes:
                try:
                    for target in targets:
                        self.catalog.delete(target)
                except Exception as error:
                    QMessageBox.warning(dialog, self._t('Catalog'), str(error))
                refresh()

        def accept_model(model):
            nonlocal selected_model
            if not self.busy:
                selected_model = model
                dialog.accept()

        def choose_model():
            if not self.busy and len(table.selectionModel().selectedRows()) == 1 and table.currentRow() >= 0:
                pair = grouped_rows.get(table.currentRow())
                if pair:
                    label, accepted = QInputDialog.getItem(dialog, "פתח לסת", "בחר לסת", ["U", "L"], editable=False)
                    if accepted:
                        accept_model(pair[0 if label == "U" else 1])
                else:
                    accept_model(rows[table.currentRow()])

        def choose_pair():
            selected = table.selectionModel().selectedRows()
            if len(selected) == 1 and (pair := grouped_rows.get(selected[0].row())):
                dialog.accept()
                self._open_catalog_pair_in_workspace({"upper": pair[0], "lower": pair[1]})
                return
            if len(selected) > 2:
                QMessageBox.information(dialog, "תצוגת סגר", "בחר לסת עליונה אחת ולסת תחתונה אחת.")
                return
            if len(selected) == 2:
                models = [rows[index.row()] for index in selected]
                if {model["jaw"] for model in models} != {"upper", "lower"}:
                    QMessageBox.information(dialog, "תצוגת סגר", "יש לבחור לסת עליונה אחת ולסת תחתונה אחת.")
                    return
                pair = {model["jaw"]: model for model in models}
                sources = [model["source"] for model in models]
                if all(sources) and Path(sources[0]).resolve() == Path(sources[1]).resolve():
                    QMessageBox.information(dialog, "תצוגת סגר", "שתי הרשומות מצביעות על אותו קובץ סריקה.")
                    return
                dialog.accept()
                self._open_catalog_pair_in_workspace(pair)
                return
            if table.currentRow() < 0:
                return
            model = rows[table.currentRow()]
            opposite = {"upper": "lower", "lower": "upper"}.get(model["jaw"])
            by_id = {row["id"]: row for row in catalog_rows}
            for upper, lower in self.catalog.jaw_pairs():
                if model["id"] in (upper, lower) and upper in by_id and lower in by_id:
                    dialog.accept()
                    self._open_catalog_pair_in_workspace({"upper": by_id[upper], "lower": by_id[lower]})
                    return
            if opposite is None or not model["scan_date"]:
                QMessageBox.information(dialog, "תצוגת סגר", "נדרשים סוג לסת ותאריך.")
                return
            matches = {}
            for candidate in catalog_rows:
                if (candidate["model_type"] not in UNFINISHED
                        and candidate["jaw"] == opposite and candidate["scan_date"] == model["scan_date"]
                        and all((candidate[key] or "").strip().casefold() == (model[key] or "").strip().casefold()
                                for key in ("patient", "clinic"))):
                    matches[f"{candidate['filename']} · {candidate['id']}"] = candidate
            if not matches:
                QMessageBox.information(dialog, "תצוגת סגר", "לא נמצאה סריקה של הלסת הנגדית עם אותו שם, תאריך ומרפאה. אפשר לבחור אותה ידנית דרך תצוגת סגר בתפריט File.")
                return
            source = next(iter(matches))
            if len(matches) > 1:
                source, accepted = QInputDialog.getItem(dialog, "תצוגת סגר", "בחר את סריקת הלסת הנגדית", list(matches), editable=False)
                if not accepted:
                    return
            dialog.accept()
            self._open_catalog_pair_in_workspace({model["jaw"]: model, opposite: matches[source]})

        open_model.clicked.connect(choose_model)
        open_pair.clicked.connect(choose_pair)
        def store_pair():
            selected = [rows[index.row()] for index in table.selectionModel().selectedRows()]
            pair = {row["jaw"]: row["id"] for row in selected}
            if len(selected) != 2 or set(pair) != {"upper", "lower"}:
                QMessageBox.information(dialog, "שמור זוג", "בחר לסת עליונה אחת ולסת תחתונה אחת.")
                return
            try:
                self.catalog.save_jaw_pair(pair["upper"], pair["lower"])
            except (ValueError, OSError, sqlite3.Error) as error:
                QMessageBox.warning(dialog, "שמור זוג", str(error))
            else:
                self.statusBar().showMessage("זוג הלסתות נשמר בקטלוג.", 5000)
                refresh()

        save_pair.clicked.connect(store_pair)
        table.selectionModel().selectionChanged.connect(limit_catalog_selection)
        table.cellDoubleClicked.connect(choose_model)
        edit.clicked.connect(edit_details)
        delete.clicked.connect(delete_model)
        restore.clicked.connect(restore_stl)
        search.textChanged.connect(show_matches)
        jaw_filter.currentIndexChanged.connect(show_matches)
        clinic_filter.currentIndexChanged.connect(show_matches)
        open_storage.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.catalog.root))))
        try:
            refresh()
        except Exception as error:
            QMessageBox.warning(self, self._t('Catalog'), str(error))
            return
        if dialog.exec() and selected_model is not None:
            if reference:
                return selected_model
            self._request_catalog_document(selected_model)

    @Slot()
    def show_batch_results(self) -> None:
        run = self.batch_result
        if run is None or self.busy:
            return
        from .batch_results import BatchResultsDialog

        rebuilding = self.retry_batch_entry[1] if self.retry_batch_entry is not None else None
        dialog = BatchResultsDialog(
            self, run, status=self._batch_item_status, rebuilding=rebuilding,
            only_exceptions=self.batch_exceptions.isChecked(), language=self.ui_language,
            can_resume=bool(run.pending_sources and run.settings and self.batch_thread is None),
        )
        accepted = dialog.exec()
        if self.batch_exceptions.isChecked() != dialog.only_exceptions.isChecked():
            self.batch_exceptions.setChecked(dialog.only_exceptions.isChecked())
            self._update_batch_navigation()
        if not accepted:
            return
        chosen, item = dialog.action, dialog.item
        if chosen == "open" and item is not None:
            self._open_batch_model(run, item)
        elif chosen == "failure_report":
            self._show_failure_report(run, item)
            QTimer.singleShot(0, self.show_batch_results)
        elif chosen == "resume":
            self.start_batch(run.pending_sources, destination=run.export_directory or run.folder.parent,
                             settings=ModelSettings(**run.settings), resume=run)
        elif chosen == "change_export":
            folder = QFileDialog.getExistingDirectory(self, "Export folder for this Batch",
                                                      str(run.export_directory or run.folder.parent))
            if folder:
                try:
                    run.set_export_directory(folder)
                except (OSError, ValueError) as error:
                    QMessageBox.warning(self, self._t('Batch export'), str(error))
                else:
                    self.statusBar().showMessage(f"Batch export folder: {folder}")
            if self.batch_result is run:
                QTimer.singleShot(0, self.show_batch_results)
        elif chosen == "open_folder":
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(run.folder)))
        elif chosen == "share":
            try:
                (run.folder / "batch_diagnostics.json").write_text(
                    json.dumps(run.share_report(), ensure_ascii=False, indent=2), encoding="utf-8",
                )
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(run.folder)))
            except OSError as error:
                QMessageBox.warning(self, self._t('Batch report'), str(error))
        elif chosen == "archive":
            unarchived = [item for item in run.prepared_items if not item.review and item.catalog_id is None]
            for item in unarchived:
                self._queue_archive(item, path=run.folder / item.artifact, run=run)
            self.statusBar().showMessage(f"Archiving {len(unarchived)} validated models.")
        elif chosen == "export":
            try:
                count, errors = run.export_ready(self._batch_export_stem)
            except OSError as exc:
                QMessageBox.critical(self, self._t('Batch export'), str(exc))
            else:
                if errors:
                    QMessageBox.warning(self, self._t('Batch export'), f"Exported {count}.\n" + "\n".join(errors))
                else:
                    self.statusBar().showMessage(f"Exported {count} STL files to {run.export_directory or run.folder.parent}")
                self._update_batch_navigation()

    def _batch_item_status(self, item: BatchItem) -> str:
        if self.retry_batch_entry is not None and self.retry_batch_entry[1] is item:
            return "Rebuilding"
        if item.error:
            return "Failed"
        if item.review:
            return "Review"
        if item.auto_approved:
            return "Auto-approved · Exported" if item.exported else "Auto-approved"
        if item.approved:
            return "Approved · Exported" if item.exported else "Approved"
        return "Exported" if item.exported else "Ready"

    def _batch_model_position(self):
        if self.active_batch_review is None:
            return self.batch_result.browsable_items if self.batch_result else [], -1
        run, current = self.active_batch_review
        if self.batch_result is not None and self.batch_result.folder != run.folder:
            return self.batch_result.browsable_items, -1
        items = run.browsable_items
        return items, next((index for index, item in enumerate(items) if item is current), -1)

    def _has_unsaved_batch_edit(self) -> bool:
        if self._rebuilding_current():
            return False
        return bool(self.pending_margin_edits or self.pending_tooth_edits or self.pending_cut_strokes
                    or self.failed_source_dirty
                    or (self.result is not None and self.result.final_mesh is not self.staged_review_mesh))

    def _rebuilding_current(self):
        return (self.retry_batch_entry is not None and self.active_batch_review is not None
                and self.retry_batch_entry[1] is self.active_batch_review[1])

    def _batch_navigation_target(self, items, position, step):
        target = position + step
        if position < 0:
            target = 0 if step > 0 else len(items) - 1
        while 0 <= target < len(items):
            item = items[target]
            if (not self.retry_batch_entry or item is not self.retry_batch_entry[1]) and (
                not self.batch_exceptions.isChecked() or item.review or item.error
            ):
                return item
            target += step
        return None

    def _toggle_batch_exceptions(self, checked):
        self._update_batch_navigation()
        items, position = self._batch_model_position()
        if checked and position >= 0 and not (items[position].error or items[position].review):
            self._open_next_exception()

    def _open_next_exception(self):
        items, position = self._batch_model_position()
        candidates = items if position < 0 else items[position + 1:] + items[:position]
        for item in candidates:
            if (item.error or item.review) and not (self.retry_batch_entry and item is self.retry_batch_entry[1]):
                self._open_batch_model(self.active_batch_review[0] if position >= 0 else self.batch_result, item)
                return
        self.statusBar().showMessage("אין כרגע חריגים נוספים לטיפול. כבה את מסנן החריגים לדפדוף בכולם.")

    def _export_ready_models(self):
        run = self.active_batch_review[0] if self.active_batch_review else self.batch_result
        if run is None or self.busy:
            return
        ready = [i for i in run.items if i.artifact and not (i.review or i.error)]
        previously = [i for i in ready if i.exported]
        again = False
        if previously and len(previously) == len(ready):
            answer = QMessageBox.question(
                self, self._t('Batch export'),
                self._t("All ready models were already exported. Export them again as new copies? Existing files are not overwritten."))
            if answer != QMessageBox.StandardButton.Yes:
                return
            again = True
        elif previously:
            box = QMessageBox(self)
            box.setWindowTitle(self._t('Batch export'))
            box.setText(self._t("Some models were already exported."))
            only_new = box.addButton(self._t("Only new"), QMessageBox.ButtonRole.AcceptRole)
            everything = box.addButton(self._t("All again (new copies)"), QMessageBox.ButtonRole.ActionRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            if box.clickedButton() is everything:
                again = True
            elif box.clickedButton() is not only_new:
                return
        already = set() if again else {i.exported for i in run.items if i.exported}
        before = {id(i): i.exported for i in run.items}
        try:
            count, errors = run.export_ready(self._batch_export_stem, include_exported=again)
        except OSError as exc:
            QMessageBox.critical(self, self._t('Batch export'), str(exc))
            return
        folder = run.export_directory or run.folder.parent
        if count and self.open_slicer.isChecked():
            from .slicer import open_in_slicer
            try:
                open_in_slicer([i.exported for i in run.items if i.exported and (i.exported != before[id(i)] or i.exported not in already)],
                    self.settings_store.value("slicer_path", "", type=str) or None)
            except OSError as exc:
                QMessageBox.warning(self, self._t('Batch export'), str(exc))
        if errors:
            QMessageBox.warning(self, self._t('Batch export'), f"Exported {count}.\n" + "\n".join(errors))
        elif count:
            self.statusBar().showMessage(f"Exported {count} models to {folder}", 8000)
            QMessageBox.information(self, self._t('Batch export'), f"Exported {count} models to\n{folder}")
        else:
            QMessageBox.information(self, self._t('Batch export'), self._t("No ready models are waiting to be exported."))
        self._update_batch_navigation()

    def _update_batch_navigation(self) -> None:
        self.failure_reason_button.setVisible(self._model_failure() is not None)
        items, position = self._batch_model_position()
        self.batch_navigation.setVisible(bool(items))
        self.export_ready_button.setVisible(bool(items))
        self.export_ready_button.setEnabled(not self.busy and any(
            not (i.review or i.error) and i.artifact for i in items))
        if position < 0:
            self.batch_position.setText(f"0 / {len(items)}")
            self.batch_position.setStyleSheet("")
        if position >= 0:
            status = "Unsaved edits" if self._has_unsaved_batch_edit() else self._batch_item_status(items[position])
            counter = f"{position + 1} / {len(items)}"
            if self.batch_exceptions.isChecked():
                exceptions = [i for i, item in enumerate(items) if item.review or item.error]
                counter = (f"חריג {exceptions.index(position) + 1} / {len(exceptions)}" if position in exceptions
                           else f"חריגים: {len(exceptions)}")
            self.batch_position.setText(f"{counter}\n{status}")
            gray = self.gray_theme_action.isChecked()
            approved, failed = ("#79d9a8", "#ff9e9d") if gray else ("#087443", "#a42626")
            color = approved if status.startswith(("Approved", "Auto-approved")) else failed if status == "Failed" else None
            self.batch_position.setStyleSheet(f"color: {color}; font-weight: bold;" if color else "")
        self.batch_previous_button.setEnabled(
            not self.busy and self._batch_navigation_target(items, position, -1) is not None
        )
        self.batch_next_button.setEnabled(
            not self.busy and self._batch_navigation_target(items, position, 1) is not None
        )

    def _step_batch_model(self, step: int) -> None:
        items, position = self._batch_model_position()
        target = self._batch_navigation_target(items, position, step)
        if not self.busy and target is not None:
            self._open_batch_model(self.active_batch_review[0] if position >= 0 else self.batch_result, target)

    def _open_batch_model(self, run: BatchRun, item: BatchItem) -> None:
        if self.busy:
            return
        if self.retry_batch_entry is not None and self.retry_batch_entry[1] is item:
            self.statusBar().showMessage("This model is being rebuilt. You can work on other Batch models.")
            return
        if self.active_batch_review is not None:
            active_run, active_item = self.active_batch_review
            if active_run is run and active_item is item:
                if not item.error:
                    self._choose_stage("Printable model")
                return
            if self._has_unsaved_batch_edit():
                dialog = QMessageBox(self)
                dialog.setWindowTitle(self._t('Unsaved Batch edits'))
                dialog.setText("יש עריכות למודל הנוכחי. בחר איך להמשיך.")
                save = dialog.addButton("שמור טיוטה ועבור", QMessageBox.ButtonRole.AcceptRole)
                discard = dialog.addButton("עבור בלי לשמור", QMessageBox.ButtonRole.DestructiveRole)
                stay = dialog.addButton("הישאר במודל", QMessageBox.ButtonRole.RejectRole)
                dialog.setDefaultButton(stay)
                dialog.exec()
                selected = dialog.clickedButton()
                if selected is save:
                    if not self._save_active_batch_edit():
                        return
                elif selected is not discard:
                    return
        open_item = lambda: self.load_scan(item.source, batch_review=(run, item))
        if self.active_batch_review is None:
            self._confirm_document_change(open_item)
        else:
            open_item()

    def _save_active_batch_edit(self):
        if self.active_batch_review is None or self.busy:
            return False
        if self.pending_margin_edits or self.pending_tooth_edits or self.pending_cut_strokes:
            QMessageBox.information(self, self._t('Batch draft'), "לחץ החל תיקונים מקומיים לפני שמירת השינויים האלה במודל.")
            return False
        run, item = self.active_batch_review
        if self.failed_source_dirty and self.original_scan_mesh is not None:
            self.retry_drafts[run.folder, item.source] = (hash(self.original_scan_mesh), self._scan_geometry())
            self.failed_source_dirty = False
            self.statusBar().showMessage("עריכת הסריקה נשמרה למשך ההפעלה הזו.")
        elif self.result is not None and self.result.final_mesh is not None:
            mesh = self.result.final_mesh
            try:
                stage_engraving_draft(run, item, mesh, self.engraving_sources.get(id(mesh)),
                                      notes=self.result.warnings, reuse_base=True, allow_open=True)
            except (OSError, ValueError, RuntimeError) as error:
                QMessageBox.warning(self, self._t('Batch draft'), str(error))
                return False
            self.staged_review_mesh = mesh
            self.result.review_required = True
            self.statusBar().showMessage("טיוטת המודל נשמרה ב־Batch.")
        else:
            return False
        self._set_busy(False)
        return True

    @Slot(object, object, object)
    def _on_load_complete(
        self, mesh: trimesh.Trimesh, preview: pv.PolyData, report: MeshReport | None
    ) -> None:
        path = self.pending_source_path
        self.pending_source_path = None
        batch_review, self.pending_batch_review = self.pending_batch_review, None
        from_catalog = self._opening_catalog_document
        if not self.loading_review_source and batch_review is None and not from_catalog and path is not None:
            self._register_loaded_files([path], SCAN if report is None else OPEN_DRAFT
                                        if mesh.metadata.get("printable_open_draft") else mesh.metadata.get("model_type"))
        if self.loading_review_source:
            self.loading_review_source = False
            rebuild, self.build_after_source_load = self.build_after_source_load, False
            self._leave_printable_tools()
            self.source_mesh = mesh
            self.preview_cache[id(mesh)] = preview
            self._initialize_manual_edit(mesh, preserve_reuse=True)
            if self.result is not None:
                self.result.stages = {"Loaded scan": mesh, **self.result.stages}
            self._set_busy(False)
            self._display_mesh(mesh, "Loaded scan")
            self.stage_combo.blockSignals(True)
            self._choose_stage("Loaded scan")
            self.stage_combo.blockSignals(False)
            self._restore_rebuild_draft()
            self.progress_text.setText(self._t('Original scan ready'))
            if rebuild:
                self.create_model(batch_cut=rebuild == "batch_cut")
            return
        self._leave_printable_tools()
        self.pending_margin_edits.clear()
        self.pending_tooth_edits.clear()
        self.pending_cut_strokes.clear()
        self.failed_cut_mesh = None
        self.failed_source_dirty = False
        self._clear_workspace_references()
        self._saved_document_mesh = mesh
        item = batch_review[1] if batch_review is not None else None
        if item is not None and item.error:
            self._show_batch_failure(batch_review, mesh=mesh, preview=preview)
            return
        if report is not None:
            if self._opening_catalog_document:
                self._opening_catalog_document = False
                self.batch_result = None
                self.batch_results_action.setEnabled(False)
                self._saved_document_mesh = mesh
            self.source_path = path
            self._load_engraving_name(mesh.metadata.get("catalog_patient"))
            self.source_mesh = None
            self.original_scan_mesh = None
            self.reuse_tooth_recognition.setChecked(False)
            for name in self.SCAN_TOOL_FIELDS:
                setattr(self, name, [] if name in {"edit_undo", "edit_redo"} else None)
            self.active_batch_review = batch_review
            self._show_recognition_counts(item.completed_recognition_triangles if item else [])
            self.staged_review_mesh = mesh if item else None
            self.preview_cache.clear()
            self.process_preview_views.clear()
            self.preview_cache[id(mesh)] = preview
            model_type = item.model_type if item else mesh.metadata.get("model_type")
            if item is not None and model_type is None:
                match = re.search(r"_(hollow|horseshoe|solid)(?:_edited)?(?:_\d+)?$", Path(item.artifact).stem)
                if match:
                    model_type = {"hollow": "Hollow", "horseshoe": "Horseshoe", "solid": "Full Base"}[match[1]]
            if model_type is not None:
                mesh.metadata["model_type"] = model_type
            if item is not None:
                mesh.metadata.update(item.engraving_geometry)
            base = mesh.metadata.pop("draft_clean_mesh", None)
            if base is not None:
                base.metadata["model_type"] = model_type
                base.metadata.update({
                    key: value for key, value in item.engraving_geometry.items()
                    if key not in {"engraved_name", "engraved_height_mm", "engraving_has_backing"}
                })
            warnings = list(item.notes) if item else []
            if warning := mesh.metadata.pop("draft_baseline_warning", None):
                warnings.append(warning)
            self.file_label.setText(f"{mesh.metadata.get('catalog_filename', path.name)}\n{len(mesh.faces):,} triangles")
            pending = getattr(self, "_pending_workspace_pair", None)
            self._pending_workspace_pair = None
            self._on_complete(PipelineResult(
                stages={"Printable model": mesh}, report=report, warnings=warnings,
                review_required=item.review if item else False, engraving_source=base,
                auto_approved=item.auto_approved if item else False,
            ), archive=False)
            if pending and mesh.metadata.get("catalog_model_id") == pending[0]:
                QTimer.singleShot(0, lambda: self._add_catalog_partner(pending))
            after_load, self._tool_after_load = self._tool_after_load, None
            if after_load is not None and after_load[0] == path and self._printable_target() is not None:
                QTimer.singleShot(0, self, after_load[1])
            return
        if from_catalog:
            self._opening_catalog_document = False
            self._pending_workspace_pair = None
            self.batch_result = None
            self.batch_results_action.setEnabled(False)
        self.source_path = path
        self._load_engraving_name()
        self.source_mesh = mesh
        self._reset_engraving_placement()
        self._show_recognition_counts([])
        self.result = None
        self.active_batch_review = None
        self.staged_review_mesh = None
        self.printable_baseline = None
        self.printable_undo.clear()
        self.printable_redo.clear()
        self.preview_cache.clear()
        self.process_preview_views.clear()
        self.preview_cache[id(mesh)] = preview
        self._initialize_manual_edit(mesh)
        self.file_label.setText(
            f"{path.name if path else 'Scan'}\n{len(mesh.faces):,} triangles"
        )
        self.create_button.setEnabled(True)
        self.export_button.setEnabled(False)
        self.stage_combo.clear()
        self._add_stage_item("Loaded scan")
        self.stage_combo.setEnabled(True)
        self.report_label.setText(self._t("Create a model to run printability checks."))
        self._display_mesh(mesh, "Loaded scan")
        self._set_busy(False)
        self.progress_text.setText(self._t('Scan ready'))
        self.statusBar().showMessage(
            f"Loaded {path.name if path else 'scan'}"
        )

    @Slot(str)
    def _on_load_failed(self, error: str) -> None:
        self._tool_after_load = None
        self._opening_catalog_document = False
        self._pending_workspace_pair = None
        if self.pending_batch_review is not None and self.pending_batch_review[1].error:
            batch_review, self.pending_batch_review = self.pending_batch_review, None
            self.pending_source_path = None
            self._show_batch_failure(batch_review, preview_error=error)
            return
        if self.loading_review_source:
            self.loading_review_source = False
            self.build_after_source_load = False
            self._choose_stage("Last completed cut" if self.failed_cut_mesh is not None else "Printable model")
        self._set_busy(False)
        self._keep_manual_failure(error, "Opening the scan failed")
        self.progress_text.setText(self._t('Load failed'))
        self.statusBar().showMessage(self._t('Could not open scan'))
        self.pending_source_path = None
        self.pending_batch_review = None
        QMessageBox.critical(self, self._t('Could not open scan'), error)

    def _show_batch_failure(self, batch_review, *, mesh=None, preview=None, preview_error=None):
        run, item = batch_review
        self._leave_printable_tools()
        self.result = None
        self._reset_engraving_placement()
        self.source_mesh = None
        self.original_scan_mesh = None
        self.reuse_tooth_recognition.setChecked(False)
        self.failed_cut_mesh = None
        self.failed_source_dirty = False
        self.source_path = Path(item.source)
        self._load_engraving_name()
        self.staged_review_mesh = None
        self.printable_baseline = None
        self.printable_undo.clear()
        self.printable_redo.clear()
        self.active_batch_review = batch_review
        self._show_recognition_counts(item.completed_recognition_triangles)
        self.preview_cache.clear()
        self.process_preview_views.clear()
        label = "Last completed cut" if item.failure_preview and (run.folder / item.failure_preview).is_file() else "Loaded scan"
        self.stage_combo.blockSignals(True)
        self.stage_combo.clear()
        self._add_stage_item("Loaded scan")
        if mesh is not None and label != "Loaded scan":
            self._add_stage_item(label)
        self._choose_stage(label)
        self.stage_combo.setEnabled(mesh is not None or Path(item.source).is_file())
        self.stage_combo.blockSignals(False)
        if mesh is not None:
            if label == "Loaded scan":
                self.source_mesh = mesh
                self._initialize_manual_edit(mesh)
            else:
                self.failed_cut_mesh = mesh
            self.preview_cache[id(mesh)] = preview
            self._display_mesh(mesh, label)
            if label == "Loaded scan":
                self._restore_rebuild_draft()
        else:
            self.current_preview_mesh = None
            self.current_stage_name = ""
            self.color_model.setEnabled(False)
            self.plotter.clear()
        self.file_label.setText(self.source_path.name)
        self._set_busy(False)
        self.progress_text.setText(self._t('Batch build failed'))
        location = f"\n\nMagenta marker: {item.failure_location_reason}" if item.failure_location_reason else ""
        self.report_label.setText(item.error + location + (f"\n\nPreview unavailable: {preview_error}" if preview_error else ""))
        self.statusBar().showMessage(self._t('Batch build failed · see Model Check for the reason'))

    @Slot()
    def _load_thread_finished(self) -> None:
        self.load_worker = None
        self.load_thread = None

    def _restore_rebuild_draft(self):
        if self.active_batch_review is None or self.source_mesh is None:
            return
        run, item = self.active_batch_review
        draft = self.retry_drafts.get((run.folder, item.source))
        if draft is None:
            return
        original_hash, state = draft
        if hash(self.source_mesh) != original_hash:
            self.retry_drafts.pop((run.folder, item.source), None)
            return
        if np.array_equal(state[0], self._original_scan_vertices) and np.array_equal(state[1], self.edit_faces):
            state = self._original_scan_vertices, self.edit_faces, state[2]
        self._restore_scan_geometry(state)
    def _settings(self, *, batch=False) -> ModelSettings:
        return ModelSettings(
            model_type=self.model_type.currentData(),
            model_scale_percent=self.model_scale.value(),
            model_height_mm=self.model_height.value() or None,
            base_height_mm=self.base_height.value(),
            wall_thickness_mm=self.wall_thickness.value(),
            automatic_trim=self.auto_trim.isChecked(),
            smart_cleanup=self.smart_cleanup.isChecked(),
            trim_percentile=8.0,
            trim_height_mm=self.cut_height.value(),
            rotation_x_deg=self.rotation_x.value(),
            rotation_y_deg=self.rotation_y.value(),
            source_is_oriented=True,
            gingival_margin_mm=self.gingival_margin.value() if self._tooth_trim_active() else None,
            gingival_margin_auto=self._tooth_trim_active() and self.auto_gingival_margin.isChecked(),
            auto_approve_verified_cut=self._tooth_trim_active() and self.auto_approve_verified_cut.isChecked(),
            batch_review_exceptions_only=batch and self.batch_review_exceptions_only.isChecked(),
            standing_print=batch and self.standing_batch.isChecked(),
            standing_engrave_foot=self.standing_foot_engraving.isChecked(),
            standing_tilt_deg=self.standing_tilt.value(),
            standing_foot_depth_mm=self.standing_foot_depth.value(),
            standing_bar_height_mm=self.standing_bar_height.value(),
            standing_bar_thickness_mm=self.standing_bar_thickness.value(),
            tooth_gpu=self.tooth_gpu.isChecked(),
            tooth_gpu_face_limit=self.tooth_gpu_face_limit.value(),
            allow_thinner_wall=self.allow_thinner_wall.isChecked(),
            engrave_name=self.engrave_patient_name.isChecked(),
            engraving_height_mm=self.engraving_height.value(),
            engraving_depth_mm=self.engraving_depth.value(),
            engraving_font=self.engraving_font.currentFont().family(),
            engraving_forward_mm=self.engraving_forward.value(),
            engraving_gum_gap_mm=self.engraving_gap.value(),
            engraving_autofit=self.engraving_autofit.isChecked(),
            engraving_side=self.engraving_side.currentData(),
            engraving_auto_molar=self.engraving_auto_molar.isChecked(),
            engraving_raised=self.engraving_raised.isChecked(),
        )

    @Slot()
    def create_model(self, *, margin_edits=(), tooth_edits=(), cut_strokes=(), batch_cut=False) -> None:
        if self.busy or self.worker_thread is not None:
            return
        if self.source_mesh is None:
            path = self._failed_rebuild_source()
            if path is not None:
                self.build_after_source_load = True
                self.load_scan(path, review_source=True)
            return
        current = self.result.stages.get("Printable model") if self.result is not None else None
        baseline = self.printable_baseline[0] if self.printable_baseline is not None else None
        preserve_edits = current is not None and baseline is not None and current is not baseline
        if preserve_edits and not batch_cut and current.metadata.get("printable_open_draft"):
            QMessageBox.information(self, "Cut editing", "סגור את הפתחים במודל הערוך לפני בניית קו החיתוך מחדש.")
            return
        self._leave_printable_tools()
        if (
            self.pending_face_mask is not None
            and self.active_face_mask is not None
            and np.any(self.pending_face_mask & self.active_face_mask)
        ):
            QMessageBox.warning(
                self,
                "Selection not deleted",
                "האזור האדום עדיין רק מסומן. לחץ קודם על 'מחק מסומן', "
                "ורק לאחר מכן צור את המודל.",
            )
            return
        self._set_edit_tool(None)
        self.retry_batch_entry = self.active_batch_review if self.active_batch_review and self.active_batch_review[1].error else None
        self.latest_failure_geometry = None
        self.last_build_failure = None
        self.retry_steps = []
        cut_edit = bool(margin_edits or tooth_edits or cut_strokes or batch_cut)
        if self.retry_batch_entry is None and not cut_edit:
            self.active_batch_review = None
        elif self.retry_batch_entry is not None:
            run, item = self.retry_batch_entry
            key = run.folder, item.source
            if self.failed_source_dirty:
                self.retry_drafts[key] = (hash(self.original_scan_mesh), self._scan_geometry())
            else:
                self.retry_drafts.pop(key, None)
        if current is not None:
            self._previous_build_views = dict(self.process_preview_views)
        else:
            self._previous_build_views = None
        self.process_preview_views.clear()
        for name in ("Detected teeth", "Cut comparison"):
            index = self.stage_combo.findData(name)
            if index >= 0:
                self.stage_combo.removeItem(index)
        settings = self._settings()
        if batch_cut:
            stored = self.active_batch_review[0].settings
            if stored:
                settings = ModelSettings(**stored)
            settings = replace(settings, source_is_oriented=False)
        if self.retry_batch_entry is not None:
            # The same recognition rule as the Batch, otherwise the rebuild can fail where the Batch would succeed.
            settings = replace(settings, batch_review_exceptions_only=bool((self.retry_batch_entry[0].settings or {}).get(
                "batch_review_exceptions_only", self.batch_review_exceptions_only.isChecked())))
        saved_recognition = None
        if margin_edits or tooth_edits or cut_strokes:
            previous = self.result.margin_edit_settings
            settings = replace(previous, local_margin_edits=(*previous.local_margin_edits, *margin_edits),
                               local_tooth_edits=(*previous.local_tooth_edits, *tooth_edits),
                               local_cut_strokes=(*previous.local_cut_strokes, *cut_strokes))
            saved_recognition = self.result.margin_edit_recognition
        elif not batch_cut and self.result is not None and self._tooth_trim_active():
            previous = self.result.margin_edit_settings
            if (previous is not None and self.result.margin_edit_source is self.source_mesh
                    and self.result.margin_edit_source_hash == hash(self.source_mesh)):
                settings = replace(settings, local_margin_edits=previous.local_margin_edits,
                                   local_tooth_edits=previous.local_tooth_edits,
                                   local_cut_strokes=previous.local_cut_strokes)
                recognition_keys = ("source_is_oriented", "model_scale_percent", "keep_component_ratio",
                                    "rotation_x_deg", "rotation_y_deg", "tooth_gpu", "tooth_gpu_face_limit")
                if all(getattr(previous, key) == getattr(settings, key) for key in recognition_keys):
                    saved_recognition = self.result.margin_edit_recognition
        reuse_recognition = None
        if saved_recognition is None and self.reuse_tooth_recognition.isEnabled() and self.reuse_tooth_recognition.isChecked():
            batch_settings = (self.retry_batch_entry[0].settings or {}) if self.retry_batch_entry else {}
            recognition_settings = replace(settings, **{
                name: batch_settings[name]
                for name in ("tooth_gpu", "tooth_gpu_face_limit", "gingival_margin_auto")
                if name in batch_settings
            })
            reuse_recognition = (self.original_scan_mesh, self.active_face_mask.copy(), recognition_settings)
        if settings.engrave_name:
            settings = replace(settings, engraving_text=self._engraving_text())
        self.worker_thread = QThread(self)
        if saved_recognition is None:
            self._show_recognition_counts([])
        self._set_busy(self.retry_batch_entry is None)
        self.worker = BuildWorker(
            self.source_mesh, settings, show_previews=self.show_process_preview.isChecked() or cut_edit,
            rebuild_folder=self.retry_batch_entry[0].folder if self.retry_batch_entry else None,
            source_name=self.source_path.stem if self.source_path is not None else "",
            reuse_recognition=reuse_recognition,
        )
        self._build_phase_started = time.monotonic()
        self._build_elapsed_timer = QTimer(self)
        self._build_elapsed_timer.setInterval(1000)
        self._build_elapsed_timer.timeout.connect(self._update_build_elapsed)
        if self.retry_batch_entry is None:
            self._build_elapsed_timer.start()
        self.worker.moveToThread(self.worker_thread)
        self.worker.saved_recognition = saved_recognition
        if saved_recognition is not None:
            self.worker.previous_cut = self.result
        if batch_cut and current is not None:
            self.worker.prepare_cut_mesh = current
        elif preserve_edits:
            self.worker.manual_edit_pair = baseline, current
        elif current is not None:
            self.worker.attached_crowns = tuple(current.metadata.get("attached_crowns", ()))
        self.worker_thread.started.connect(self.worker.run)
        if self.retry_batch_entry is None:
            self.worker.progress.connect(self._on_progress)
            self.worker.diagnostics.connect(self._build_diagnostics)
            self.worker.process_preview.connect(self._on_process_preview)
            self.worker.complete.connect(self._on_complete)
            self.worker.failure_geometry.connect(self._remember_failure_geometry)
            self.worker.failed.connect(self._on_failed)
        else:
            self.worker.progress.connect(self._on_rebuild_progress)
            self.worker.diagnostics.connect(self._record_rebuild_steps)
            self.worker.failure_geometry.connect(self._remember_failure_geometry)
            self.worker.process_preview.connect(self._on_rebuild_preview)
            self.worker.complete.connect(self._on_rebuild_complete)
            self.worker.failed.connect(self._on_rebuild_failed)
        self.worker.complete.connect(self.worker_thread.quit)
        self.worker.failed.connect(self.worker_thread.quit)
        self.worker.complete.connect(self.worker.deleteLater)
        self.worker.failed.connect(self.worker.deleteLater)
        self.worker_thread.finished.connect(self._build_thread_finished)
        self.worker_thread.finished.connect(self.worker_thread.deleteLater)
        self.worker_thread.start()

    def _set_busy(self, busy: bool) -> None:
        if busy and self._tooth_editor is not None:
            self._tooth_editor.reject()
        if busy and self._support_dialog is not None and self._support_dialog.property("standingSidebarPreview"):
            self._support_dialog.reject()
        self.busy = busy
        self._update_batch_actions()
        self._update_batch_navigation()
        self.open_button.setEnabled(not busy)
        self.open_printable_button.setEnabled(not busy)
        self._update_create_button()
        failed = self.active_batch_review and self.active_batch_review[1].error
        self.create_button.setText(self._t("Rebuild repaired scan" if failed else "Create printable model"))
        open_draft = self._has_open_printable_draft()
        can_export = not busy and (self.result is not None or self.source_mesh is not None)
        self.export_button.setEnabled(can_export)
        pending_engraving = bool(self.active_batch_review and self.active_batch_review[1].engraving_base)
        self.approve_cut_button.setText(self._t(
            "Approve model / אשר מודל" if pending_engraving else "Approve automatic cut / אשר חיתוך אוטומטי"
        ))
        self.approve_cut_button.setVisible(
            not busy and self.result is not None and self.result.review_required and not open_draft
        )
        self.progress.setVisible(busy)
        self.show_process_preview.setEnabled(not busy)
        self._update_edit_controls()
        if busy:
            self.progress.setValue(0)

    def _update_batch_actions(self):
        running = self.batch_thread is not None
        can_start = not self.busy and not running
        self.batch_files_action.setEnabled(can_start)
        self.batch_folder_action.setEnabled(can_start)
        self.batch_open_action.setEnabled(can_start)
        self.batch_results_action.setEnabled(not self.busy and self.batch_result is not None)
        self.batch_stop_action.setEnabled(running)
        self.live_batch.setVisible(self.batch_result is not None or running)
        self.live_batch.setEnabled(not self.busy and self.batch_result is not None)
        count = len(self.batch_result.items) if self.batch_result is not None else 0
        self.live_batch.setText(f"Batch results · {count}/{self.batch_size}" if running else "Batch results")

    @Slot(str, int)
    def _on_progress(self, message: str, value: int) -> None:
        self._show_recognition_progress(message)
        self.progress.setValue(value)
        self.progress_text.setText(message)
        self.statusBar().showMessage(message)
        if self.worker_thread is not None:
            self._build_phase_started = time.monotonic()
            self._update_build_elapsed()

    @Slot()
    def _update_build_elapsed(self):
        minutes, seconds = divmod(int(time.monotonic() - self._build_phase_started), 60)
        self.progress.setFormat(f"%p% · {minutes}:{seconds:02d}")

    def _show_recognition_counts(self, counts):
        self.recognition_counts = list(counts)
        self.recognition_triangle_label.setText(
            f"{format_recognition_triangles(counts)} triangles" if counts else "—"
        )

    def _start_gpu_detection(self):
        """Check the graphics card in the background; the result arrives through gpu_status_ready."""
        from threading import Thread

        self.tooth_device_label.setText("Checking the graphics card…")

        def run():
            try:
                status = detect_gpu()
            except Exception as error:  # the check must never stop the app
                logging.getLogger(__name__).exception("Graphics card check failed")
                status = GpuStatus(False, "none", detail=str(error))
            self.gpu_status_ready.emit(status)

        Thread(target=run, name="gpu-detect", daemon=True).start()

    @Slot(object)
    def _on_gpu_status(self, status, remember=True):
        self.gpu_status = status
        if remember:
            self.settings_store.setValue("gpu_status", status.to_json())
            logging.getLogger(__name__).info("Graphics card check: %s %s", status.summary(), status.detail)
        self._show_gpu_status()
        if self.tooth_device_auto.isChecked():
            self.tooth_gpu.setChecked(status.usable and gpu_failure() is None)

    def _show_gpu_status(self):
        status = self.gpu_status
        if gpu_failure() is not None:
            text = "The graphics card failed during tooth recognition. Recognition runs on the CPU (slower)."
        elif status is None:
            text = "Not checked yet"
        else:
            text = status.summary()
        if not self.tooth_device_auto.isChecked():
            text = f"{text}\nManual choice: {'GPU' if self.tooth_gpu.isChecked() else 'CPU'}"
        self.tooth_device_label.setText(text)
        self.tooth_device_label.setToolTip(status.detail if status is not None else "")

    @Slot(bool)
    def _tooth_device_auto_changed(self, checked):
        if checked and self.gpu_status is not None:
            self.tooth_gpu.setChecked(self.gpu_status.usable and gpu_failure() is None)
        self._trim_mode_changed(checked)
        self._show_gpu_status()

    def _show_recognition_progress(self, message):
        if "GPU tooth recognition failed" in message and self.tooth_device_auto.isChecked():
            self.tooth_gpu.setChecked(False)
            self._show_gpu_status()
        count = recognition_triangle_count(message)
        if count is not None and count not in self.recognition_counts:
            self._show_recognition_counts([*self.recognition_counts, count])

    @Slot(str, object, object)
    def _on_process_preview(
        self, name: str, surface: pv.PolyData, outline: pv.PolyData | None
    ) -> None:
        self.process_preview_views[name] = (surface, outline)
        show_current = self.stage_combo.currentData() == name
        if self.stage_combo.findData(name) < 0:
            self._add_stage_item(name)
        self.stage_combo.setEnabled(True)
        if show_current:
            self.show_stage(name)
        else:
            self._choose_stage(name)

    @Slot(object)
    def _on_complete(self, result: PipelineResult, *, archive=True) -> None:
        self._previous_build_views = None
        self._leave_printable_tools()
        self.pending_margin_edits.clear()
        self.pending_tooth_edits.clear()
        self.pending_cut_strokes.clear()
        if self.active_batch_review is not None and self.staged_review_mesh is not result.final_mesh:
            result.review_required = True
            result.auto_approved = False
        self.result = result
        self._reset_engraving_placement()
        self.engraving_sources.clear()
        self.support_records.clear()
        if result.engraving_source is not None:
            self.engraving_sources[id(result.final_mesh)] = result.engraving_source
            if archive and self.staged_review_mesh is not result.final_mesh:
                self._stage_engraving_review(result.final_mesh, result.engraving_source)
        elif archive and self.active_batch_review is None and any(
            message.startswith("Name engraving — ") for message in result.diagnostics
        ):
            # Keep the finished base as a reopenable draft for an engraving-only retry.
            self._stage_engraving_review(result.final_mesh, result.final_mesh)
        if result.unedited_printable is None:
            self.printable_baseline = result.final_mesh, result.report
            self._printable_reset_baseline = self.printable_baseline
        else:
            self.printable_baseline = result.unedited_printable, MeshReport.from_mesh(result.unedited_printable)
        self.printable_undo.clear()
        self.printable_redo.clear()
        self._set_busy(False)
        engraved = bool(result.final_mesh.metadata.get("engraved_name"))
        engraving_error = next((message.removeprefix("Name engraving — ") for message in result.diagnostics
                                if message.startswith("Name engraving — ")), None) if not engraved else None
        self.progress_text.setText(
            "Open mesh draft" if self._has_open_printable_draft()
            else f"המודל נוצר ללא חריטה · {engraving_error}" if engraving_error
            else "השם נחרט · ממתין לאישור" if engraved and result.review_required
            else "המודל מוכן עם חריטה" if engraved
            else "Review automatic cut" if result.review_required else "Auto-approved" if result.auto_approved else "Model ready"
        )
        self.stage_combo.blockSignals(True)
        self.stage_combo.clear()
        if self.active_batch_review is not None and "Loaded scan" not in result.stages:
            self._add_stage_item("Loaded scan")
        for name in result.stages:
            if name == "Trimmed":
                for preview_name in self.process_preview_views:
                    self._add_stage_item(preview_name)
            self._add_stage_item(name)
        stage = "Printable model"
        if result.review_required and not (engraved or engraving_error):
            if "Cut comparison" in self.process_preview_views:
                stage = "Cut comparison"
            elif "Trimmed" in result.stages:
                stage = "Trimmed"
        self._choose_stage(stage)
        self.stage_combo.setEnabled(True)
        self.stage_combo.blockSignals(False)
        self.show_stage(stage)
        self._refresh_reference_panel()
        self._show_report(result.report, result.warnings)
        if self.active_batch_review is None and self.last_build_diagnostics is not None:
            self.last_build_diagnostics.notes = list(result.warnings)
            self.last_build_diagnostics.review = result.review_required
            self.last_build_diagnostics.diagnostics = list(result.diagnostics)
        self.statusBar().showMessage(self.progress_text.text())
        if archive:
            self._mark_catalog_pair_changed()
            self._archive_standalone_result()

    @Slot()
    def _build_thread_finished(self):
        self._build_elapsed_timer.stop()
        self._build_elapsed_timer.deleteLater()
        self.progress.setFormat("%p%")
        self.worker_thread = None
        self.worker = None
        self._update_create_button()
        self._update_reuse_recognition_control()
        pending, self._tool_after_build = self._tool_after_build, None
        if pending is not None and pending[0] == self.source_path and self.result is not None:
            self._choose_stage("Printable model")
            if self._printable_target() is not None:
                QTimer.singleShot(0, self, pending[1])

    @Slot(str, int)
    def _on_rebuild_progress(self, message, percent):
        if self._rebuilding_current() and not self.busy:
            self._show_recognition_progress(message)
            self.progress_text.setText(f"Rebuild {percent}% · {message}")

    @Slot(str, object, object)
    def _on_rebuild_preview(self, name, surface, outline):
        if self._rebuilding_current() and not self.busy:
            self._on_process_preview(name, surface, outline)

    @Slot(object, object)
    def _record_rebuild_steps(self, timer, _error):
        self.retry_steps = timer.steps
        counts = recognition_triangle_counts(timer.steps)
        if counts:
            run, item = self.retry_batch_entry
            with run.lock:
                item.recognition_triangles = counts

    @Slot(object)
    def _on_rebuild_complete(self, payload):
        result, (saved, model_type, clean) = payload
        run, item = self.retry_batch_entry
        visible = self._rebuilding_current() and not self.busy
        self.retry_batch_entry = None
        self.retry_drafts.pop((run.folder, item.source), None)
        report_error = None
        with run.lock:
            item.diagnostics.append(f"Previous failure — {item.error}")
            item.diagnostics.extend(result.diagnostics)
            item.error = None
            item.artifact = saved.relative_to(run.folder).as_posix()
            item.engraving_base = clean
            item.model_type = model_type
            item.review = result.review_required
            item.auto_approved = result.auto_approved and not item.review
            item.approved = item.auto_approved
            item.notes = result.warnings
            item.engraving_geometry = engraving_geometry(result.final_mesh)
            item.steps.extend(self.retry_steps)
            try:
                run.save_report()
            except OSError as error:
                report_error = f"Repaired STL saved, but the Batch report could not be updated: {error}"
        if not item.review:
            self._queue_archive(item, path=saved, run=run)
        if visible:
            self._show_recognition_counts(item.completed_recognition_triangles)
            self.failed_source_dirty = False
            self.failed_cut_mesh = None
            self.staged_review_mesh = result.final_mesh
            self._on_complete(result)
        self._update_batch_navigation()
        self.statusBar().showMessage(report_error or f"Rebuild finished · {Path(item.source).name}", 8000)

    @Slot(object)
    def _remember_failure_geometry(self, error):
        self.latest_failure_geometry = error

    @Slot()
    def _approve_automatic_cut(self) -> None:
        if self._has_open_printable_draft():
            return
        if not self.busy and self.result is not None and self.result.review_required:
            if self.active_batch_review is not None:
                run, item = self.active_batch_review
                clean = item.engraving_base
                previous_auto_approved = item.auto_approved
                previous_open_draft = item.open_edit_draft
                previous_review, previous_artifact, previous_export, previous_approval, previous_geometry, previous_notes = (
                    item.review, item.artifact, item.exported, item.approved, item.engraving_geometry, item.notes,
                )
                saved = None
                try:
                    if self.result.final_mesh is not self.staged_review_mesh:
                        artifact = run.folder / item.artifact
                        with TemporaryDirectory(dir=run.folder) as folder:
                            draft = Path(folder) / f"{artifact.stem}_edited.stl"
                            DentalModelPipeline.export(self.result.final_mesh, draft)
                            saved = copy_unique(draft, artifact.parent)
                    with run.lock:
                        if saved is not None:
                            item.artifact = saved.relative_to(run.folder).as_posix()
                            item.exported = None
                            item.engraving_geometry = engraving_geometry(self.result.final_mesh)
                            item.notes = list(self.result.warnings)
                        item.review = False
                        item.approved = True
                        item.auto_approved = False
                        item.engraving_base = None
                        item.open_edit_draft = False
                        run.save_report()
                except (OSError, ValueError, RuntimeError) as exc:
                    with run.lock:
                        (item.review, item.artifact, item.exported, item.approved, item.engraving_geometry, item.notes) = (
                            previous_review, previous_artifact, previous_export, previous_approval, previous_geometry, previous_notes,
                        )
                        item.engraving_base = clean
                        item.auto_approved = previous_auto_approved
                        item.open_edit_draft = previous_open_draft
                    if saved is not None:
                        saved.unlink(missing_ok=True)
                    QMessageBox.warning(self, self._t('Batch review'), str(exc))
                    return
                try:
                    discard_engraving_base(run.folder, clean)
                except OSError as error:
                    QMessageBox.warning(self, "Engraving draft", f"The model was approved. Could not remove the temporary copy: {error}")
                self.staged_review_mesh = self.result.final_mesh
                if saved is not None or item.catalog_id is None:
                    self._queue_archive(item, path=run.folder / item.artifact, run=run)
            self.result.review_required = False
            self.result.engraving_source = None
            self.engraving_sources.clear()
            self.support_records.clear()
            self._set_busy(False)
            self.progress_text.setText(self._t('Approved'))
            self._choose_stage("Printable model")
            self.statusBar().showMessage(self._t('Automatic cut approved'))
            self._archive_standalone_result()
            if self.active_batch_review is not None and self.batch_exceptions.isChecked():
                self._open_next_exception()

    @Slot(str)
    def _on_rebuild_failed(self, error: str) -> None:
        visible = self._rebuilding_current() and not self.busy
        run, item = self.retry_batch_entry
        self.retry_batch_entry = None
        failure, self.latest_failure_geometry = self.latest_failure_geometry, None
        mesh = getattr(failure, "diagnostic_mesh", None)
        try:
            with run.lock:
                item.diagnostics.append(f"Previous failure — {item.error}")
                item.error = error
                item.steps.extend(self.retry_steps)
                if mesh is not None:
                    try:
                        save_failure_preview(run.folder, run.items.index(item), item, failure, mesh)
                    except (ValueError, OSError) as report_error:
                        item.diagnostics.append(f"Could not save the last cut: {report_error}")
                        mesh = None
                run.save_report()
        except OSError as report_error:
            error += f"\nCould not update Batch diagnostics: {report_error}"
        if visible:
            self._show_recognition_counts(item.completed_recognition_triangles)
            if mesh is not None:
                self.failed_cut_mesh = mesh
                if self.stage_combo.findData("Last completed cut") < 0:
                    self._add_stage_item("Last completed cut")
            self._choose_stage("Loaded scan")
            self.progress_text.setText(self._t('Rebuild failed'))
            self.report_label.setText(error)
            self._update_edit_controls()
        self._update_batch_navigation()
        self.statusBar().showMessage(f"Rebuild failed · {Path(item.source).name} · See Batch results", 10000)

    @Slot(str)
    def _on_failed(self, error: str) -> None:
        last_step = self.progress_text.text()
        failure, self.latest_failure_geometry = self.latest_failure_geometry, None
        if self.source_path is not None:
            from .failure_report import build_report

            self.last_build_failure = self.source_path, build_report(self.source_path, error, failure)
        self._set_busy(False)
        if getattr(self, "_previous_build_views", None) is not None:
            self.process_preview_views = self._previous_build_views
            self._previous_build_views = None
            for name in ("Detected teeth", "Cut comparison"):
                if name in self.process_preview_views and self.stage_combo.findData(name) < 0:
                    self._add_stage_item(name)
            self._choose_stage("Printable model")
        self.progress_text.setText(self._t('Build failed'))
        self._keep_manual_failure(error, f"Build failed after: {last_step}")
        self.statusBar().showMessage(self._t('Could not create model'))
        if "No single horizontal cut" in error:
            error = (
                "לא נמצא עדיין קו חיתוך אופקי ונקי שעובר מעל כל קצוות הסריקה.\n\n"
                "נסה לשנות את מחווני ההטיה. השינוי מופיע מיד. אם עדיין נשארת כנף חיצונית, "
                "סמן אותה באדום בעזרת Brush או Lasso ולחץ מחק מסומן. אפשר גם לבטל Automatic trim "
                "ולהעלות ידנית את Cut line."
            )
        details = [error]
        if last_step:
            details.insert(0, last_step)
        if self.batch_thread is None and self.source_path is not None:
            details.insert(0, self.source_path.name)
        self.report_label.setText("\n\n".join(details))
        QMessageBox.critical(self, "Model creation failed", error)

    @Slot(str)
    def show_stage(self, name: str) -> None:
        if not name:
            return
        if name in self.process_preview_views:
            self._display_process_preview(name)
        elif self.result and name in self.result.stages:
            self._display_mesh(self.result.stages[name], name)
        elif name == "Loaded scan" and self.source_mesh is not None:
            self._display_mesh(self.source_mesh, name)
        elif name == "Loaded scan" and self.active_batch_review is not None and not self.busy:
            self.load_scan(self.active_batch_review[1].source, review_source=True)
        elif name == "Last completed cut" and self.failed_cut_mesh is not None:
            self._display_mesh(self.failed_cut_mesh, name)

    def _show_failure_markers(self):
        self.plotter.remove_actor("failure_points", render=False)
        if not self.active_batch_review or not self.active_batch_review[1].error:
            return
        _, item = self.active_batch_review
        if self.current_stage_name == "Last completed cut":
            points = item.failure_points
        elif self.current_stage_name == "Loaded scan":
            points = item.failure_source_points
        else:
            return
        if points:
            positions = np.asarray(points, dtype=float)
            if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
                return
            if self.current_stage_name == "Loaded scan":
                positions = trimesh.transform_points(positions, self._rotation_transform())
            self.plotter.add_points(positions, name="failure_points", color="#e000ac", point_size=15,
                                    render_points_as_spheres=True, pickable=False, render=False)
            if self.current_stage_name == "Last completed cut":
                camera = self.plotter.camera
                center = (positions.min(axis=0) + positions.max(axis=0)) * .5
                offset = np.asarray(camera.position) - np.asarray(camera.focal_point)
                camera.focal_point = tuple(center)
                camera.position = tuple(center + offset)

    def _engraving_text(self):
        default = scan_details(self.source_path)[0] if self.source_path is not None else ""
        return self.engraving_name.text().strip() or default

    def _load_engraving_name(self, catalog_name=None):
        default = catalog_name if catalog_name is not None else (
            scan_details(self.source_path)[0] if self.source_path is not None else ""
        )
        self.engraving_name.setText(self.engraving_names.get(self.source_path, default))
        self._show_patient_name()

    def _remember_engraving_name(self, text):
        if self.source_path is not None:
            self.engraving_names[self.source_path] = text
        self._show_patient_name()

    def _show_patient_name(self):
        name = self._engraving_text()
        self.patient_label.setText(name)
        self.patient_label.setVisible(bool(name))

    def _pick_engraving_toggled(self, picking: bool):
        if picking:
            self._set_edit_tool(None)
            self.cleanup_status.setText("לחץ על הדופן במקום שבו תרצה למרכז את החריטה.")

    def _reset_engraving_placement(self):
        self.manual_engraving_placement = None
        self._engraving_locator_cache = None
        self.pick_engraving_position.setChecked(False)
        self.reset_engraving_position.hide()
        for setting in (self.engraving_gap, self.engraving_side, self.engraving_auto_molar):
            setting.setEnabled(True)
        self._engraving_position_mode_changed()
        if self.live_engraving.isChecked():
            self._schedule_engraving_preview()

    def _start_engraving_drag(self, enabled):
        self._dragging_engraving = False
        if enabled:
            self._set_edit_tool(None)
            self.pick_engraving_position.setChecked(False)
            self.live_engraving.setChecked(True)
            self.statusBar().showMessage("גרור את הכיתוב על הדופן בלחיצה שמאלית. לסיום לחץ Apply engraving.")

    def _engraving_drag_event(self, event):
        kind = event.type()
        if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            self._dragging_engraving = self._pick_manual_engraving_at(event.position(), dragging=True)
            return True
        if self._dragging_engraving and kind == QEvent.Type.MouseMove:
            self._pick_manual_engraving_at(event.position(), dragging=True)
            return True
        if self._dragging_engraving and kind == QEvent.Type.MouseButtonRelease:
            self._dragging_engraving = False
            return True
        return False

    def _pick_manual_engraving_at(self, position, *, dragging=False):
        picker = vtkCellPicker()
        picker.SetTolerance(0.003)
        x, y = self._event_to_display(position)
        picker.Pick(x, y, 0.0, self.plotter.renderer)
        if picker.GetActor() is not self.mesh_actor or picker.GetCellId() < 0:
            return False
        point = np.asarray(picker.GetPickPosition())
        normal = np.asarray(picker.GetPickNormal())
        if np.linalg.norm(normal) < 1e-8:
            return False
        if normal @ np.asarray(self.plotter.camera.direction) > 0:
            normal = -normal
        up = np.array([0., 0., 1.])
        if abs(up @ normal) > 0.9 and dragging:
            return False
        if abs(up @ normal) > 0.9:
            up = np.asarray(self.plotter.camera.up)
        self.manual_engraving_placement = (point, normal, up)
        self.pick_engraving_position.setChecked(False)
        self.reset_engraving_position.show()
        for setting in (self.engraving_gap, self.engraving_side, self.engraving_auto_molar):
            setting.setEnabled(False)
        self._engraving_position_mode_changed()
        self.live_engraving.setChecked(True)
        self._schedule_engraving_preview()
        return True

    def _start_tooth_insert(self):
        target = self._printable_for_tool(self._start_tooth_insert)
        if target is None or self.busy:
            return
        if self._tooth_editor is not None:
            self._show_tooth_panel()
            return
        self._cancel_tooth_placement()
        library = Path(__file__).resolve().parents[1] / "Tooth Library STL"
        if not library.is_dir():
            folder = QFileDialog.getExistingDirectory(self, "Choose Tooth Library STL folder")
            if not folder:
                return
            library = Path(folder)
        paths = sorted(library.glob("*/*.stl"))
        if not paths:
            QMessageBox.warning(self, self._t('Tooth library'), self._t('No STL crowns were found in the library subfolders.'))
            return
        names = [f"{path.parent.name} / {path.stem}" for path in paths]
        choice, accepted = QInputDialog.getItem(self, self._t("Tooth library / ספריית שיניים"),
                                                self._t("Choose a tooth / בחר שן"), names, 0, False)
        if not accepted:
            return
        from .tooth_library import load_crown

        try:
            crown = load_crown(paths[names.index(choice)])
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.warning(self, self._t('Tooth library'), str(error))
            return
        self._set_edit_tool(None)
        self.drag_engraving.setChecked(False)
        self.pick_engraving_position.setChecked(False)
        self._tooth_pick = target, crown, []
        self._refresh_tooth_placement_hint()

    def _refresh_tooth_placement_hint(self):
        self.tooth_placement_strip.setVisible(self._tooth_pick is not None)
        if self._tooth_pick is None:
            return
        count = len(self._tooth_pick[2])
        messages = (
            "1 of 3 · Hold Shift and click the neighboring tooth on one side of the gap. / "
            "1 מתוך 3 · החזק Shift ולחץ על השן הסמוכה בצד אחד של הרווח.",
            "2 of 3 · Hold Shift and click the neighboring tooth on the other side. / "
            "2 מתוך 3 · החזק Shift ולחץ על השן הסמוכה מהצד השני.",
            "3 of 3 · Hold Shift and click the gum where the new tooth should sit. / "
            "3 מתוך 3 · החזק Shift ולחץ על החניכיים במקום שבו בסיס השן החדשה יישב.",
        )
        # Both versions include the keyboard shortcut, so split explicitly.
        self.tooth_placement_hint.setText(messages[count].split(" / ")[int(self.ui_language == "he")])
        self.tooth_placement_back.setEnabled(count > 0)

    @Slot()
    def _cancel_tooth_placement(self):
        self._tooth_pick = None
        self._clear_tooth_anchor_markers()
        self._refresh_tooth_placement_hint()

    @Slot()
    def _back_tooth_anchor(self):
        if self._tooth_pick is None or not self._tooth_pick[2]:
            return
        anchors = self._tooth_pick[2]
        anchors.pop()
        self._draw_tooth_anchors(anchors)
        self._refresh_tooth_placement_hint()

    def _clear_tooth_anchor_markers(self):
        self.plotter.remove_actor("tooth_anchors-labels", reset_camera=False, render=False)
        self.plotter.remove_actor("tooth_anchors-points", reset_camera=False)

    def _draw_tooth_anchors(self, anchors):
        if not anchors:
            self._clear_tooth_anchor_markers()
            return
        self.plotter.add_point_labels(np.asarray(anchors), [str(i + 1) for i in range(len(anchors))],
                                      text_color="#102d3a", shape_color="#caf8fb", point_color="#32d6e5",
                                      point_size=10, font_size=15, always_visible=True, pickable=False,
                                      reset_camera=False, name="tooth_anchors")

    def _remove_added_tooth(self, *, preselected=None):
        from .tooth_library import stored_crown

        mesh = self._printable_for_tool(self._remove_added_tooth, build=False)
        if mesh is None:
            return
        indices = [i for i, patch in enumerate(mesh.metadata.get("crown_overlaps", ())) if patch]
        if not indices:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(self._t('Remove added tooth'))
        form = QFormLayout(dialog)
        form.addRow(QLabel("בחר שן. הפעולה משחזרת את המשטח המקומי כפי שהיה לפני ההוספה."))
        choices = QComboBox()
        for index in indices:
            choices.addItem(f"Added tooth {index + 1}", index)
        if preselected is not None:
            choices.setCurrentIndex(max(0, choices.findData(preselected)))
        form.addRow(choices)

        def preview():
            crown = stored_crown(mesh.metadata["attached_crowns"][choices.currentData()])
            self.plotter.add_mesh(_to_polydata(crown), name="remove_crown_preview", color="#ff795e",
                                  opacity=0.7, pickable=False, reset_camera=False)

        choices.currentIndexChanged.connect(preview)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        preview()
        try:
            accepted = dialog.exec() == QDialog.DialogCode.Accepted
        finally:
            self.plotter.remove_actor("remove_crown_preview")
        if accepted:
            self._start_printable_edit((choices.currentData(), self.engraving_sources.get(id(mesh))),
                                       smooth=False, operation="remove_tooth")

    def _pick_tooth_anchor(self, position):
        target, crown, anchors = self._tooth_pick
        if target is not self._printable_target():
            self._cancel_tooth_placement()
            return
        point = self._pick_display_point(self._event_to_display(position))
        if point is None:
            return
        if len(anchors) == 1 and np.linalg.norm((point - anchors[0])[:2]) < 0.5:
            self.tooth_placement_hint.setText(self._t(
                "2 of 3 · Hold Shift and click across the gap, away from point 1. / "
                "2 מתוך 3 · החזק Shift ולחץ מעבר לרווח, הרחק מנקודה 1."
            ))
            return
        anchors.append(point)
        self._draw_tooth_anchors(anchors)
        if len(anchors) < 3:
            self._refresh_tooth_placement_hint()
        else:
            self._tooth_pick = None
            self._refresh_tooth_placement_hint()
            self._adjust_library_tooth(target, crown, anchors)

    def _edit_added_crown(self, jaw, index):
        from .tooth_library import remove_crown, stored_crown

        if self.busy or getattr(self, "_reference_task", None) is not None:
            return
        if self._tooth_editor is not None:
            self._show_tooth_panel()
            return
        if jaw is not None:
            selected = self.reference_export_meshes.get(jaw)
            self._edit_reference_jaw(jaw)
            if self.current_preview_mesh is not selected:
                return
        target = self._printable_target()
        if target is None or index >= len(target.metadata.get("attached_crowns", ())):
            return
        self._set_edit_tool(None)

        def prepare():
            crown = stored_crown(target.metadata["attached_crowns"][index])
            gum = remove_crown(target, index)
            return crown, gum, _model_preview(gum)

        def show(result):
            if self._printable_target() is not target or self.busy or self._tooth_editor is not None:
                return
            crown, gum, surface = result
            center = crown.bounds.mean(axis=0)
            width = max(0.5, float(crown.extents[0]))
            span = np.array([width * 0.5, 0., 0.])
            anchors = (center - span, center + span, center)
            local = crown.copy()
            local.apply_translation(-center)
            self._adjust_library_tooth(target, local, anchors, replacement=(index, gum, surface))

        self._run_reference_task("מכין את השן לעריכה…", prepare, show)

    def _adjust_library_tooth(self, target, crown, anchors, *, replacement=None):
        from .tooth_library import position_crown
        from .crown_gizmo import CrownGizmo

        width = np.linalg.norm((anchors[1] - anchors[0])[:2])
        if width < 0.5:
            self._clear_tooth_anchor_markers()
            QMessageBox.warning(self, self._t('Tooth placement'), self._t('Choose two distinct points across the gap.'))
            return
        title = self._t("Tooth placement / מיקום שן")
        dock = QDockWidget(title, self)
        dock.setObjectName("tooth_placement_dock")
        dock.installEventFilter(self)
        dock.setProperty("side_attached", False)
        first_time = self.settings_store.value("docks/tooth_placement_dock/area") is None
        self._register_dock(dock, Qt.DockWidgetArea.RightDockWidgetArea)
        grip = QLabel("⋯", dock)  # slim drag handle, like the Model Browser, instead of a title bar
        grip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        grip.setFixedHeight(10)
        grip.setCursor(Qt.CursorShape.SizeAllCursor)
        grip.setToolTip(title)
        dock.setTitleBarWidget(grip)
        if first_time and not dock.isFloating():
            # By default float over the viewport instead of stacking in the tools column.
            dock.setFloating(True)
            corner = self.plotter.interactor.mapToGlobal(QPoint(24, 24))
            dock.move(corner)
        dialog = QDialog(dock)
        dialog.setWindowFlags(Qt.WindowType.Widget)
        dock.setWidget(dialog)
        self._tooth_placement_dock = dock
        self._tooth_editor = dialog
        form = QFormLayout(dialog)
        mode = QComboBox()
        for option in ("All", "Move", "Rotate", "Scale", "Hidden"):
            mode.addItem(self._t(option), option)
        form.addRow(self._t('Gizmo'), mode)
        instructions = QLabel(self._t(
            "Move the blue tooth so its base overlaps the gum slightly. Adjust with the arrows, rings or scale handles, then click Attach tooth. / "
            "מקם את השן הכחולה כך שהבסיס שלה יחפוף מעט לחניכיים. השתמש בחצים, בטבעות או בידיות הגודל, ואז לחץ חבר שן."
        ))
        instructions.setWordWrap(True)
        form.addRow(instructions)
        controls = []
        for label, value, minimum, maximum, step in (
            ("Scale (%)", 100 if replacement else np.clip(100 * width / crown.extents[0], 30, 180), 10, 250, 2),
            ("Scale X (%)", 100, 10, 250, 2), ("Scale Y (%)", 100, 10, 250, 2),
            ("Scale Z (%)", 100, 10, 250, 2),
            ("Tilt X (°)", 0, -180, 180, 5), ("Tilt Y (°)", 0, -180, 180, 5),
            ("Rotation Z (°)", 0, -180, 180, 5),
            ("Along gap (mm)", 0, -20, 20, 0.2), ("Across arch (mm)", 0, -20, 20, 0.2),
            ("Height (mm)", 0 if replacement else -0.8, -20, 20, 0.2),
        ):
            control = QDoubleSpinBox()
            control.setRange(minimum, maximum)
            control.setSingleStep(step)
            control.setValue(float(value))
            form.addRow(label, control)
            controls.append(control)

        flip_row = QHBoxLayout()
        for coordinate, label in enumerate(("X", "Y"), start=4):
            flip = QPushButton(f"Flip {label} 180°")
            flip.clicked.connect(lambda _checked=False, field=controls[coordinate]:
                                 field.setValue(field.value() + (180 if field.value() <= 0 else -180)))
            flip_row.addWidget(flip)
        form.addRow(flip_row)
        placed = actor = None
        jaw_actor = self.mesh_actor
        original_surface = jaw_actor.mapper.dataset
        if replacement is not None:
            jaw_actor.mapper.dataset = replacement[2]

        def refresh_gizmo():
            self._crown_gizmo.mode = mode.currentData()
            self._crown_gizmo.draw()
            self.plotter.render()

        def update():
            nonlocal placed, actor
            values = [control.value() for control in controls]
            scale = values[0] * np.asarray(values[1:4]) / 10_000
            placed = position_crown(crown, anchors, scale, values[4:7], values[7:])
            surface = _to_polydata(placed)
            if actor is None:
                actor = self.plotter.add_mesh(surface, color="#78d9df", opacity=0.78,
                                              name="tooth_insert_preview", pickable=False, reset_camera=False)
            else:
                actor.mapper.dataset = surface
            if self._crown_gizmo is None:
                self._crown_gizmo = CrownGizmo(self.plotter, actor)
            refresh_gizmo()

        for control in controls:
            control.valueChanged.connect(update)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(
            self._t("Apply tooth edit / החל עריכת שן") if replacement else self._t("Attach tooth / חבר שן")
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        update()
        mode.currentTextChanged.connect(refresh_gizmo)

        def finish(code):
            final = placed.copy()
            final.apply_transform(actor.user_matrix)
            self._crown_gizmo.close()
            self._crown_gizmo = None
            self._tooth_editor = None
            self._tooth_placement_dock = None
            dock.hide()
            self.removeDockWidget(dock)
            dock.deleteLater()
            self.tooth_reopen.hide()
            self.plotter.remove_actor("tooth_insert_preview", render=False)
            self._clear_tooth_anchor_markers()
            if replacement is not None and self.mesh_actor is jaw_actor:
                jaw_actor.mapper.dataset = original_surface
            self.plotter.render()
            if code == QDialog.DialogCode.Accepted and not self.busy and self._printable_target() is target:
                clean = self.engraving_sources.get(id(target))
                if replacement is None:
                    self._start_printable_edit((final, clean), smooth=False, operation="add_tooth")
                else:
                    index, gum, _ = replacement
                    self._start_printable_edit((index, gum, final, clean), smooth=False, operation="replace_tooth")

        dialog.finished.connect(finish)
        self._place_side_panel(dock)
        dialog.show()
        dock.show()
        self._schedule_side_panels()

    def _engraving_position_mode_changed(self):
        mesh = self._printable_target()
        has_landmarks = mesh is not None and len(mesh.metadata.get("engraving_molar_targets", ())) > 0
        self.engraving_forward.setEnabled(
            self.manual_engraving_placement is None and not (has_landmarks and self.engraving_auto_molar.isChecked())
        )
        self._schedule_engraving_preview()

    def _engraving_options(self, mesh):
        cut_height = mesh.metadata.get("engraving_cut_height", self.result.trim_height_mm)
        rotation = mesh.metadata.get("engraving_rear_rotation")
        if (self.manual_engraving_placement is None and rotation is None
                and "engraving_cut_height" in mesh.metadata and "Trimmed" in self.result.stages):
            from experiments.crown_cut_line_preview import face_front

            rotation = face_front(self.result.stages["Trimmed"])[:2, :2].T
            mesh.metadata["engraving_rear_rotation"] = rotation
        if (self.manual_engraving_placement is None
                and mesh.metadata.get("engraving_wall") is None and cut_height is None):
            try:
                mesh.metadata.update(infer_engraving_geometry(mesh))
            except ValueError as error:
                raise ValueError("לא נמצאה דופן אוטומטית. לחץ Pick engraving spot ובחר מקום על המודל.") from error
            cut_height = mesh.metadata["engraving_cut_height"]
            rotation = mesh.metadata["engraving_rear_rotation"]
        return {
            "text": self._engraving_text(), "cut_height": cut_height, "rear_rotation": rotation,
            "text_height": self.engraving_height.value(), "font": self.engraving_font.currentFont().family(),
            "forward_mm": self.engraving_forward.value(), "gum_gap_mm": self.engraving_gap.value(),
            "autofit": self.engraving_autofit.isChecked(), "wall_side": self.engraving_side.currentData(),
            "manual_placement": self.manual_engraving_placement,
            "auto_molar": self.engraving_auto_molar.isChecked(),
        }

    @Slot()
    def _apply_engraving(self):
        mesh = self._printable_target()
        if mesh is None or self.busy or self.printable_edit_thread is not None:
            return
        base = self.engraving_sources.get(id(mesh))
        try:
            if base is None and mesh.metadata.get("engraved_name") and self.manual_engraving_placement is None:
                raise ValueError("כדי להחליף חריטה נדרש העותק שלפני החריטה. אם המודל כבר אושר, בנה אותו מחדש מהסריקה.")
            base = mesh if base is None else base
            options = self._engraving_options(base)
        except (ImportError, ValueError, RuntimeError) as error:
            self.engraving_preview_status.setText(str(error))
            self.engraving_preview_status.show()
            return
        if self.engraving_raised.isChecked() and self.manual_engraving_placement is None:
            self.engraving_preview_status.setText("אותיות מוגבהות דורשות בחירת מקום: לחץ Pick engraving spot ובחר נקודה על המודל.")
            self.engraving_preview_status.show()
            return
        if self.live_engraving.isChecked() and self.manual_engraving_placement is None:
            options["depth"] = self.engraving_depth.value()
            cache = self._engraving_plan_cache
            if cache is None or cache[0] is not base or cache[1] != self._engraving_plan_key(options):
                self._schedule_engraving_preview()
                self.engraving_preview_status.setText("מכין תצוגה בגודל שנבחר. כשהשם יופיע, לחץ החל חריטה.")
                self.engraving_preview_status.show()
                return
            options["prepared_plan"] = cache[2]
        self._start_printable_edit(None, smooth=False, engraving=(base, {
            **options, "depth": self.engraving_depth.value(), "freehand": self.manual_engraving_placement is not None,
            "raised": self.engraving_raised.isChecked(),
        }))

    @Slot()
    def _remove_engraving(self):
        mesh = self._printable_target()
        if mesh is None or self.busy or self._rebuilding_current():
            return
        base = self.engraving_sources.get(id(mesh))
        if base is None:
            return
        self.live_engraving.setChecked(False)
        self.printable_undo.append((mesh, self.result.report))
        self.printable_undo = self.printable_undo[-5:]
        self.printable_redo.clear()
        if self.active_batch_review is not None and self.active_batch_review[1].engraving_base:
            self._stage_engraving_review(base, base)
        self._set_printable_version(base, MeshReport.from_mesh(base))
        self.engraving_preview_status.setText("המודל חזר למצב שלפני החריטה.")
        self.engraving_preview_status.show()
        self._archive_standalone_result()

    def _engraving_height_changed(self, *_args):
        # A size entered by the editor takes precedence over automatic shrinking.
        self.engraving_autofit.setChecked(False)
        self._schedule_engraving_preview()

    def _schedule_engraving_preview(self, *_args):
        if self.live_engraving.isChecked():
            if self._dragging_engraving:
                if not self.engraving_preview_timer.isActive():
                    self.engraving_preview_timer.start(45)
            else:
                self.engraving_preview_timer.start(150)
        else:
            self.engraving_preview_timer.stop()
            if self.plotter.remove_actor("engraving_preview", render=False):
                self.plotter.render()
            self.engraving_preview_status.hide()

    @staticmethod
    def _engraving_plan_key(options):
        return tuple((k, np.asarray(v).tobytes() if k == "rear_rotation" and v is not None else v)
                     for k, v in options.items())

    @staticmethod
    def _prepare_engraving_preview(mesh, options):
        plan = automatic_engraving_plan(mesh, **options, hollow=mesh.metadata.get("model_type") == "Hollow")
        return plan, engraving_contact_patch(mesh, plan)

    def _refresh_engraving_preview(self):
        if self.busy:
            return
        self.plotter.remove_actor("engraving_preview", render=False)
        mesh = self._printable_target()
        caption = "בחר Printable model לאחר יצירת בסיס כדי לראות את הכיתוב."
        if mesh is not None:
            try:
                base = self.engraving_sources.get(id(mesh), mesh)
                options = self._engraving_options(base)
                height = options["text_height"]
                options["depth"] = self.engraving_depth.value()
                if self.manual_engraving_placement is not None:
                    from .printable_edit import patch_locator

                    cached = self._engraving_locator_cache
                    if cached is None or cached[0] is not base:
                        cached = self._engraving_locator_cache = (base, patch_locator(base))
                    lettering, contact = freehand_preview(
                        cached[1], options["text"], options["font"], height, options["depth"],
                        self.manual_engraving_placement,
                    )
                    poly = pv.PolyData(lettering.vertices, pv.CellArray.from_regular_cells(lettering.faces))
                    colors = np.where(contact[:, None], [65, 205, 230], [255, 148, 42]).astype(np.uint8)
                    self.plotter.add_mesh(poly, scalars=colors, rgb=True, preference="point", name="engraving_preview",
                                          lighting=False, pickable=False, reset_camera=False, render=False)
                    self.engraving_preview_status.setText(
                        f"חריטה ידנית · {height:.2f} מ״מ · תכלת: מגע משוער עם המודל · כתום: מחוץ למשטח."
                    )
                    columns = np.asarray(base.metadata.get("engraving_tooth_columns", []))
                    if len(columns) and hits_tooth_columns(lettering, columns):
                        self.engraving_preview_status.setText("הכיתוב קרוב לשן מזוהה. בחר נקודה מעט נמוכה יותר לכיוון הבסיס.")
                    self.engraving_preview_status.show()
                    self.plotter.render()
                    return
                options["text_height"] = height
                key = self._engraving_plan_key(options)
                cached = self._engraving_plan_cache
                if cached is None or cached[0] is not base or cached[1] != key:
                    work = self._engraving_preview_work
                    if work is not None and not work[2].done():
                        self.engraving_preview_timer.start(100)
                        return
                    self._engraving_preview_work = None
                    if work is None or work[0] is not base or work[1] != key:
                        future = self._engraving_preview_pool.submit(self._prepare_engraving_preview, base, options)
                        self._engraving_preview_work = base, key, future
                        self.engraving_preview_status.setText("מחשב את שטח החריטה על הדופן…")
                        self.engraving_preview_status.show()
                        self.plotter.render()
                        self.engraving_preview_timer.start(100)
                        return
                    plan, lettering = work[2].result()
                    self._engraving_plan_cache = base, key, plan, lettering
                else:
                    _, _, plan, lettering = cached
                height = plan[1]
            except (ImportError, ValueError, RuntimeError) as error:
                caption = str(error)
            else:
                self.plotter.add_mesh(
                    pv.PolyData(lettering.vertices + lettering.vertex_normals * 0.045, pv.CellArray.from_regular_cells(lettering.faces)), name="engraving_preview",
                    color="#d758ff" if self.gray_theme_action.isChecked() else "#8022ad",
                    lighting=False, pickable=False, reset_camera=False, render=False,
                )
                caption = f"סגול: שטח החריטה על הדופן · גובה בפועל {height:.2f} מ״מ."
        self.engraving_preview_status.setText(caption)
        self.engraving_preview_status.show()
        self.plotter.render()

    def _refresh_cut_line(self, *_args) -> None:
        if not hasattr(self, "plotter"):
            return
        self.plotter.remove_actor("cut_line_preview", render=False)
        self.plotter.remove_actor("base_plane_preview", render=False)
        mesh = self.current_preview_mesh
        processed = self.current_stage_name in {"Oriented", "Dental region", "Trimmed"}
        if (
            mesh is None
            or self.current_stage_name == "Printable model"
            or self._tooth_trim_active()
            or (processed and self.result is not None and self.result.trim_height_mm is None)
        ):
            self.plotter.render()
            return
        vertices = np.asarray(mesh.vertices)
        if self.current_stage_name == "Loaded scan" and self.edit_vertices is not None:
            vertices = trimesh.transform_points(vertices, self._rotation_transform())
        z = vertices[:, 2]
        if self.result is not None and processed:
            height = float(self.result.trim_height_mm)
        elif self.auto_trim.isChecked():
            height = float(np.percentile(z, 8.0))
        else:
            height = float(np.min(z) + self.cut_height.value())
        center = vertices.mean(axis=0)
        width = max(float(np.ptp(vertices[:, 0])) * 1.15, 1.0)
        depth = max(float(np.ptp(vertices[:, 1])) * 1.15, 1.0)
        cut_plane = pv.Plane(
            center=(center[0], center[1], height),
            direction=(0.0, 0.0, 1.0),
            i_size=width,
            j_size=depth,
        )
        self.plotter.add_mesh(
            cut_plane,
            name="cut_line_preview",
            pickable=False,
            color="#ff6b00",
            opacity=0.28,
            show_edges=True,
            edge_color="#d94f00",
            line_width=3,
            lighting=False,
            render=False,
        )

        if self.model_height.value() > 0.0:
            base_level = float(np.max(z) - self.model_height.value())
        else:
            base_level = height - self.base_height.value()
        base_plane = pv.Plane(
            center=(center[0], center[1], base_level),
            direction=(0.0, 0.0, 1.0),
            i_size=width,
            j_size=depth,
        )
        self.plotter.add_mesh(
            base_plane,
            name="base_plane_preview",
            pickable=False,
            color="#2368d8",
            opacity=0.20,
            show_edges=True,
            edge_color="#174a9c",
            line_width=2,
            lighting=False,
            render=False,
        )
        self.plotter.render()

    @staticmethod
    def _recognize_model_color(mesh, settings):
        from .tooth_based import saved_prediction
        from .model_color import pack_crowns

        _, scores = saved_prediction(mesh, settings.tooth_gpu, lambda *_: None,
                                     face_limit=settings.tooth_face_limit)
        crowns = mesh.vertices[scores >= 0.5]
        if not len(crowns):
            raise ValueError("לא נמצאו שיניים לצביעה במודל הזה.")
        return pack_crowns(crowns)

    def _toggle_model_color(self, checked):
        mesh = self.current_preview_mesh
        if mesh is None or self.mesh_actor is None:
            return
        if checked and not self._has_model_color(mesh):
            self.color_model.setEnabled(False)
            self.statusBar().showMessage("מזהה שיניים לצביעה…")
            self._color_job = (mesh, self._engraving_preview_pool.submit(
                self._recognize_model_color, mesh, self._settings()))
            self._color_timer.start()
            return
        if checked:
            self._recognize_reference_colors()
        self._apply_model_color()
        self.plotter.render()

    @staticmethod
    def _has_model_color(mesh):
        return bool(mesh.metadata.get("color_crown_cells") or len(mesh.metadata.get("engraving_tooth_columns", ())))

    def _finish_model_color(self):
        mesh, job = self._color_job
        if not job.done():
            return
        self._color_timer.stop()
        self._color_job = None
        try:
            mesh.metadata["color_crown_cells"] = job.result()
        except Exception as error:
            if mesh is self.current_preview_mesh:
                self.color_model.setChecked(False)
                self.statusBar().showMessage(f"זיהוי השיניים לצביעה נכשל: {error}")
        else:
            if mesh is self.current_preview_mesh:
                self._apply_model_color()
                self.plotter.render()
                self.statusBar().showMessage("תצוגת צבע מוכנה", 3500)
        self.color_model.setEnabled(self.current_preview_mesh is not None)
        if self.color_model.isChecked():
            self._recognize_reference_colors()

    def _apply_model_color(self):
        from .model_color import crown_mask, dental_rgb

        mesh = self.current_preview_mesh
        if mesh is None or self.mesh_actor is None:
            return
        mapper = self.mesh_actor.mapper
        enabled = self.color_model.isChecked() and self._has_model_color(mesh)
        if enabled:
            surface = mapper.dataset
            if "Dental materials RGB" not in surface.point_data:
                pts = np.asarray(surface.points)
                mask = crown_mask(pts, mesh.metadata)
                if mask.any():
                    surface.point_data["Dental materials RGB"] = dental_rgb(pts, mask, mesh.metadata)
                else:
                    enabled = False
                    self.statusBar().showMessage("נתוני זיהוי השיניים השמורים לא מתאימים למשטח הנוכחי.")
            if enabled:
                mapper.SetScalarModeToUsePointFieldData()
                mapper.SelectColorArray("Dental materials RGB")
                mapper.SetColorModeToDirectScalars()
        mapper.SetScalarVisibility(bool(enabled))
        prop = self.mesh_actor.GetProperty()
        prop.SetAmbient(0.33 if enabled else 0.24)
        prop.SetDiffuse(0.66 if enabled else 0.78)
        prop.SetSpecular(0.085 if enabled else 0.06)
        prop.SetSpecularPower(30 if enabled else 22)
        if self.sculpt_chunks is not None and self.sculpt_chunks.source is mapper.dataset:
            self.sculpt_chunks.update_style()
        self._apply_reference_colors()

    def _recognize_reference_colors(self):
        missing = [(key, mesh) for key, mesh in self.reference_export_meshes.items()
                   if key != self.articulator_key and not self._has_model_color(mesh)]
        if not missing:
            return
        settings = self._settings()

        def work():
            results = []
            for key, mesh in missing:
                try:
                    results.append((key, mesh, self._recognize_model_color(mesh, settings)))
                except (ValueError, OSError, RuntimeError):
                    logging.getLogger(__name__).info("Could not recognize reference teeth", exc_info=True)
            return results

        def apply(results):
            for key, mesh, crowns in results:
                if self.reference_export_meshes.get(key) is mesh:
                    mesh.metadata["color_crown_cells"] = crowns
            self._apply_reference_colors()
            self.plotter.render()

        self._run_reference_task("מזהה שיניים בלסת הנוספת לצביעה…", work, apply)

    def _apply_reference_colors(self):
        from .model_color import crown_mask, dental_rgb

        for key, mesh in self.reference_export_meshes.items():
            if key == self.articulator_key:
                continue
            actor = self.plotter.renderer.actors.get(key)
            if actor is None:
                continue
            mapper = actor.mapper
            enabled = self.color_model.isChecked() and self._has_model_color(mesh)
            if enabled:
                surface = mapper.dataset
                if "Dental materials RGB" not in surface.point_data:
                    points = np.asarray(surface.points)
                    mask = crown_mask(points, mesh.metadata)
                    if mask.any():
                        surface.point_data["Dental materials RGB"] = dental_rgb(points, mask, mesh.metadata)
                enabled = "Dental materials RGB" in surface.point_data
                if enabled:
                    mapper.SetScalarModeToUsePointFieldData()
                    mapper.SelectColorArray("Dental materials RGB")
                    mapper.SetColorModeToDirectScalars()
            mapper.SetScalarVisibility(bool(enabled))

    def _display_mesh(self, mesh: trimesh.Trimesh, name: str, *, keep_camera=False) -> None:
        for field in ("_reference_transform_dialog", "_reference_opening_dialog", "_connector_engraving_dialog"):
            if dialog := getattr(self, field, None):
                dialog.reject()
        if self._support_dialog is not None and self.current_preview_mesh is not mesh:
            self._support_dialog.reject()
        if self._tooth_editor is not None:
            self._tooth_editor.reject()
        if name != self.current_stage_name and self.edit_tool is not None:
            self._set_edit_tool(None)
        if name != "Printable model" or self.current_preview_mesh is not mesh:
            self._leave_printable_tools()
        preserve_view = keep_camera or name in {"Trimmed", "Printable model"} and (
            self.current_stage_name in self.process_preview_views or self.current_stage_name == name == "Printable model"
        )
        old_type = self.current_preview_mesh.metadata.get("model_type") if self.current_preview_mesh is not None else None
        changes_print_orientation = str(old_type).startswith("Standing ") != str(mesh.metadata.get("model_type")).startswith("Standing ")
        preserve_view = preserve_view and not changes_print_orientation
        camera = self.plotter.camera_position if preserve_view else None
        parallel_scale = self.plotter.camera.parallel_scale if preserve_view else None
        self._hidden_crown_previews.clear()
        self.current_preview_mesh = mesh
        self.current_stage_name = name
        self._update_edit_controls()
        self._engraving_position_mode_changed()
        self.plotter.clear()
        self._set_preview_lights()
        cache_key = id(mesh)
        surface = self.preview_cache.get(cache_key)
        if surface is None:
            surface = _model_preview(mesh)
            self.preview_cache[cache_key] = surface
        self.mesh_actor = self.plotter.add_mesh(
            surface,
            color="#adadad",
            smooth_shading=False,
            lighting=True,
            ambient=0.24,
            diffuse=0.78,
            specular=0.06,
            specular_power=22,
            show_edges=False,
            reset_camera=False if preserve_view else None,
            render=False,
        )
        self.mesh_actor.GetProperty().SetInterpolationToPhong()
        self.mesh_actor.prop.opacity = self.jaw_opacity[None]
        self.mesh_actor.SetVisibility(None not in self.hidden_jaws)
        self._draw_reference_stl()
        self.color_model.setEnabled(self._color_job is None)
        if not self._has_model_color(mesh) and (self._color_job is None or self._color_job[0] is not mesh):
            self.color_model.blockSignals(True)
            self.color_model.setChecked(False)
            self.color_model.blockSignals(False)
        self._apply_model_color()
        if name == "Loaded scan" and self.edit_vertices is not None:
            self.mesh_actor.user_matrix = self._rotation_transform()

        self.plotter.add_axes(line_width=2, color="#314b5c")
        self._redraw_reference_grid(mesh.bounds)
        if camera is None:
            self.plotter.reset_camera()
            frame = self.view_cube.frame
            self.plotter.view_vector(frame @ (1., -1., 1.), viewup=frame[:, 2], render=False)
            self.plotter.camera.zoom(1.15)
        else:
            self.plotter.camera_position = camera
            self.plotter.camera.parallel_scale = parallel_scale
        self._show_failure_markers()
        self._refresh_cut_line()
        self._draw_selection_preview()
        if self.live_engraving.isChecked():
            self._schedule_engraving_preview()
        self.plotter.render()

    def _display_process_preview(self, name: str) -> None:
        if self._support_dialog is not None:
            self._support_dialog.reject()
        if self._tooth_editor is not None:
            self._tooth_editor.reject()
        self._leave_printable_tools()
        surface, outline = self.process_preview_views[name]
        if name == "Detected teeth" and self.edit_tooth_button.isChecked() and self.printable_baseline is not None:
            current = self.result.stages.get("Printable model") if self.result is not None else None
            if current is not None and current is not self.printable_baseline[0] and self._has_model_color(current):
                from .model_color import crown_mask
                from .tooth_based import tooth_preview_surface

                edited = pv.PolyData(current.vertices, pv.CellArray.from_regular_cells(current.faces))
                surface = tooth_preview_surface(edited, crown_mask(current.vertices, current.metadata),
                                                marked_color=(43, 154, 213))
        previous_view = self.current_stage_name in self.process_preview_views
        camera = self.plotter.camera_position if previous_view else None
        self.current_preview_mesh = None
        self.current_stage_name = name
        self.color_model.setEnabled(False)
        self._update_edit_controls()
        self.plotter.clear()
        if self.live_engraving.isChecked():
            self._schedule_engraving_preview()
        self._set_preview_lights()
        self.mesh_actor = self.plotter.add_mesh(
            surface, scalars="Process colors", rgb=True, preference="cell",
            smooth_shading=True, show_scalar_bar=False, pickable=False, render=False,
        )
        if outline is not None and outline.n_cells:
            self.plotter.add_mesh(outline, color="#f3b600", line_width=3, lighting=False,
                                  pickable=False, render=False)
        self._draw_process_caption()
        if not self.busy:
            self._draw_local_cut_edits()
        self.plotter.add_axes(line_width=2, color="#314b5c")
        self._redraw_reference_grid(surface.bounds)
        if camera is None:
            self.plotter.reset_camera()
            self.plotter.view_isometric()
        else:
            self.plotter.camera_position = camera
        self.plotter.render()

    def _draw_process_caption(self):
        name = self.current_stage_name
        surface, _ = self.process_preview_views[name]
        caption = "Blue: detected teeth" if name == "Detected teeth" else "Red: removed   Yellow: cut line"
        if np.any(np.all(surface.cell_data["Process colors"] == (171, 80, 200), axis=1)):
            caption += "   Purple: review"
        color = "#e4e8e9" if self.gray_theme_action.isChecked() else "#17324d"
        self.plotter.add_text(caption, color=color, font_size=12, position="upper_left", name="process_caption")

    def _set_preview_lights(self) -> None:
        self.plotter.remove_all_lights()
        self.plotter.add_light(pv.Light(light_type="headlight", intensity=0.26))
        self.plotter.add_light(
            pv.Light(
                position=(-1.0, 0.95, 1.65),
                focal_point=(0.0, 0.0, 0.0),
                color="#ffffff",
                intensity=0.75,
                light_type="camera light",
            )
        )
        self.plotter.add_light(
            pv.Light(
                position=(1.0, -0.45, 1.15),
                focal_point=(0.0, 0.0, 0.0),
                color="#ffffff",
                intensity=0.27,
                light_type="camera light",
            )
        )

    def _show_report(self, report: MeshReport | None, warnings: list[str]) -> None:
        if report is None:
            return
        status = "✓ Watertight" if report.watertight else f"⚠ Not watertight · {report.boundary_edges:,} open edges"
        size = " × ".join(f"{x:.1f}" for x in report.bounds_mm)
        text = (
            f"{status}\n"
            f"{report.faces:,} triangles · {report.components} component(s)\n"
            f"Size: {size} mm"
        )
        if report.volume_mm3 is not None:
            text += f"\nVolume: {report.volume_mm3:,.0f} mm³"
        if warnings:
            text += "\n\n" + "\n".join(warnings)
        self.report_label.setText(text)

    def _show_export_edges(self, data):
        reopened = trimesh.load_mesh(BytesIO(data), file_type="stl")
        counts = np.bincount(reopened.edges_unique_inverse)
        kinds = ((counts == 1, "#ffbd49", "export_open_edges"),
                 (counts > 2, "#ff5260", "export_shared_edges"))
        if not any(mask.any() for mask, _, _ in kinds):
            return
        self._choose_stage("Printable model")
        first = None
        for mask, color, name in kinds:
            if mask.any():
                points = reopened.vertices[reopened.edges_unique[mask]].reshape(-1, 3)
                self._draw_editor_overlay(name, pv.lines_from_points(points, close=False)
                                          if len(points) == 2 else pv.line_segments_from_points(points), color, 6)
                if first is None or name == "export_shared_edges":
                    first = points[:2].mean(axis=0)
        camera = self.plotter.camera
        offset = np.asarray(camera.position) - np.asarray(camera.focal_point)
        camera.focal_point = tuple(first)
        camera.position = tuple(first + offset)
        self.plotter.render()

    @Slot()
    def export_stl(self) -> None:
        if self.busy:
            return
        mesh = self.result.final_mesh if self.result is not None else self.source_mesh
        if mesh is None:
            return
        if (self.current_stage_name == "Printable model" and self.result is not None
                and any(key != self.articulator_key for key in self.reference_export_meshes)):
            options = ["המודל הראשי בלבד", "זוג במנח הנוכחי", "כל לסת במנח ההדפסה שלה"]
            if self.articulator_key in self.reference_models:
                options.extend(["זוג במנח הנוכחי עם Articulator", "כל לסת במנח שלה עם Articulator"])
            choice, accepted = QInputDialog.getItem(self, self._t('Export printable STL'), "בחר מה לייצא", options, editable=False)
            if not accepted:
                return
            if choice != options[0]:
                index = options.index(choice)
                self._export_reference_pair(common_frame=index in (1, 3), with_articulator=index >= 3)
                return
        draft = self.result is None or bool(mesh.metadata.get("printable_open_draft"))
        model_type = mesh.metadata.get("model_type")
        repaired_export = False
        for name in ("export_open_edges", "export_shared_edges"):
            self.plotter.remove_actor(name, render=False)
        try:
            data = mesh.export(file_type="stl")
        except (ValueError, RuntimeError) as error:
            QMessageBox.warning(self, self._t('Printability check'), str(error))
            return
        if draft and self.result is not None:
            try:
                repaired = repair_isolated_stl_edge(data, model_type)
            except (ValueError, RuntimeError):
                repaired = None
            if repaired is not None:
                data, exported = repaired
                draft = False
                repaired_export = True
        if not draft and not repaired_export:
            try:
                exported = validate_final_stl(BytesIO(data), model_type)
            except (ValueError, RuntimeError) as error:
                try:
                    repaired = repair_isolated_stl_edge(data, model_type)
                except (ValueError, RuntimeError):
                    repaired = None
                if repaired is not None:
                    data, exported = repaired
                    repaired_export = True
                else:
                    self._show_export_edges(data)
                    choice = QMessageBox.question(
                        self, self._t("Export draft STL / ייצוא STL כטיוטה"),
                        f"{error}\n\n" + self._t(
                            "Save a draft STL for inspection in the slicer? / לשמור STL כטיוטה לבדיקה בסלייסר?"
                        ),
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                        QMessageBox.StandardButton.No,
                    )
                    if choice != QMessageBox.StandardButton.Yes:
                        return
                    draft = True
        check = self._t("One closed model · no open edges or islands / מודל אחד סגור · ללא קצוות פתוחים או איים")
        if repaired_export:
            check += "\n" + self._t("One shared edge repaired in the exported STL / קצה משותף אחד תוקן בקובץ המיוצא")
        if draft:
            check = self._t("Draft STL · printability not verified / טיוטת STL · תקינות להדפסה לא נבדקה")
            if self.result is not None:
                self._show_export_edges(data)
        elif model_type == "Hollow":
            from shapely.ops import nearest_points
            from experiments.approved_base_hollow import hollow_base_contours

            outer, inner = hollow_base_contours(exported)
            a, b = nearest_points(outer.boundary, inner.boundary)
            rim = a.distance(b)
            check += "\n" + self._t(f"Hollow opening verified · minimum base rim {rim:.2f} mm / "
                                     f"פתח Hollow תקין · עובי שפה מינימלי {rim:.2f} מ״מ")
            target = mesh.metadata.get("hollow_effective_wall_thickness_mm")
            if target is not None and rim < float(target) - 0.03:
                self._choose_stage("Printable model")
                points = np.c_[[[a.x, a.y], [b.x, b.y]], [exported.bounds[0, 2]] * 2]
                self._draw_editor_overlay("thin_hollow_rim", pv.lines_from_points(points), "#ff635c", 5)
                self.plotter.render()
                warning = self._t(f"The highlighted base rim is below the {float(target):g} mm wall setting. / "
                                  f"השפה המסומנת דקה מהעובי שנקבע, {float(target):g} מ״מ.")
                QMessageBox.warning(self, self._t('Printability check'), f"{check}\n{warning}")
                return
        self.plotter.remove_actor("thin_hollow_rim", render=False)
        jaw = self._export_jaw_name(mesh, self.source_path)
        stem = (self._export_file_stem(self._export_patient_name(mesh), jaw, model_type) + ".stl" if jaw in ("upper", "lower")
                else f"{self.source_path.stem}_printable.stl" if self.source_path else "printable_model.stl")
        if draft:
            stem = f"{self.source_path.stem if self.source_path else 'model'}_draft.stl"
        elif str(model_type).startswith("Standing "):
            stem = f"{Path(stem).stem}_upright.stl"
        start = str((self.source_path.parent / stem) if self.source_path else stem)
        if self.active_batch_review:
            run, _ = self.active_batch_review
            start = str((run.export_directory or run.folder.parent) / stem)
        path, _ = QFileDialog.getSaveFileName(self, "Export printable model", start, mesh_formats.EXPORT_FILTER)
        if not path:
            return
        destination = Path(path)
        if destination.suffix.lower() not in {".stl", ".obj", ".ply"}:
            destination = destination.with_suffix(".stl")
        try:
            destination.write_bytes(mesh_formats.convert_stl_bytes(data, destination.suffix))
        except (OSError, mesh_formats.MeshFormatError) as exc:
            QMessageBox.critical(self, self._t('Export failed'), str(exc))
            return
        self.statusBar().showMessage(f"Exported {destination.name}")
        if self.active_batch_review is not None and not draft:
            # A model exported from the menu counts as exported in the Batch results window.
            run, batch_item = self.active_batch_review
            with run.lock:
                batch_item.exported = str(destination)
            try:
                run.save_report()
            except OSError as exc:
                self.statusBar().showMessage(f"The export was not recorded in the Batch report: {exc}", 8000)
            self._update_batch_navigation()
        if self.open_slicer.isChecked():
            from .slicer import open_in_slicer
            try:
                open_in_slicer([str(destination)], self.settings_store.value("slicer_path", "", type=str) or None)
            except OSError as exc:
                QMessageBox.warning(self, self._t("Export complete"), self._t(
                    "The file was saved but the slicer could not be opened. Choose the slicer in Settings > Export settings.") + f"\n{exc}")
        QMessageBox.information(self, self._t('Export complete'), f"{destination}\n\n{check}")


def main(app=None, splash=None, background=False) -> None:
    def progress(text, percent):
        if splash is not None:
            splash.update_status(text, percent)

    if sys.platform == "win32":
        from ctypes import windll

        windll.shell32.SetCurrentProcessExplicitAppUserModelID("OpenDentalTools.DentalModelBuilder")
    app = app or QApplication(sys.argv)
    progress("Preparing the workspace…", 55)
    app.setWindowIcon(QIcon(str(Path(__file__).with_name("dental-model.ico"))))
    app.setApplicationName("Dental Model Builder")
    app.setOrganizationName("OpenDentalTools")
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLE + click_feedback.STYLE)
    app._click_feedback = click_feedback.ClickFeedback(app)
    storage = data_root()
    storage.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(storage / "desktop.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        if splash is not None:
            splash.finish()
        return
    progress("Checking the local catalog…", 65)
    if not os.environ.get("DENTAL_MODEL_DATA"):
        legacy = legacy_data_root()
        if legacy != storage and legacy.is_dir():
            legacy_lock = QLockFile(str(legacy / "desktop.lock"))
            legacy_lock.setStaleLockTime(0)
            if not legacy_lock.tryLock(0):
                QMessageBox.information(None, "Dental Model Builder", "Close the previous application instance before migrating its catalog.")
                return
            try:
                if copy_legacy_catalog(storage, legacy=legacy) and WatchQueue(storage).configuration() is not None:
                    WatchQueue(legacy).disable()
                    launch_background()
            except Exception as error:
                QMessageBox.warning(None, "Catalog migration", str(error))
            finally:
                legacy_lock.unlock()
    diagnostics = storage / "diagnostics"
    diagnostics.mkdir(exist_ok=True)
    latest = diagnostics / "desktop.log"
    if latest.exists():
        latest.replace(diagnostics / "desktop.previous.log")
    with latest.open("w", encoding="utf-8", buffering=1) as log:
        faulthandler.enable(log)
        handler = logging.StreamHandler(log)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        root_logger = logging.getLogger()
        root_logger.addHandler(handler)
        default_hook = sys.excepthook

        def report_exception(kind, error, trace):
            root_logger.error("Unhandled desktop exception", exc_info=(kind, error, trace))
            default_hook(kind, error, trace)

        sys.excepthook = report_exception
        try:
            log.write(f"Dental Model Builder desktop · Python {sys.version.split()[0]}\n")
            progress("Recovering the folder watch queue…", 75)
            WatchQueue(storage).recover()
            progress("Building the interface…", 85)
            window = MainWindow()
            progress("Opening the workspace…", 97)
            if background:
                window.start_background_mode()
            elif splash is not None:
                splash.finish(window)
            else:
                window.show()
            QTimer.singleShot(2500, window._start_gpu_detection)
            if not background:
                QTimer.singleShot(1500, window._show_background_report)
                QTimer.singleShot(12000, window._auto_update_check)
            status = app.exec()
        finally:
            sys.excepthook = default_hook
            root_logger.removeHandler(handler)
            faulthandler.disable()
    sys.exit(status)


if __name__ == "__main__":
    main()
