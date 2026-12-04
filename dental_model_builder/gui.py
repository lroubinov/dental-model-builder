"""PySide6 desktop interface with an embedded PyVista mesh preview."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import sqlite3
import time
from dataclasses import asdict, replace
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np
import pyvista as pv
import trimesh
from PySide6.QtCore import QEvent, QLockFile, QObject, QPointF, QSettings, QThread, QTimer, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QAction, QBrush, QCloseEvent, QColor, QDesktopServices, QFont, QIcon, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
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
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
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
    BatchItem, BatchRun, StageTimes, copy_unique, prepare_batch, remove_old_batch_reports, reports_folder, saved_batches,
    delete_saved_batch, discard_engraving_base, save_batch_summary, save_engraving_base, save_failure_preview,
    stage_engraving_draft,
)
from .brush import brush_patch, triangle_neighbors, visible_face_ids
from .catalog import Catalog, copy_legacy_catalog, data_root, filter_models, legacy_data_root, scan_details, validate_final_stl
from .diagnostics import format_recognition_triangles, recognition_triangle_count, recognition_triangle_counts
from .engraving import (engrave_name, engraving_geometry, freehand_preview, hits_tooth_columns,
                        infer_engraving_geometry, automatic_engraving_plan, engraving_contact_patch)
from .folder_watch import WatchQueue, launch_background, remove_background_startup, start_background, startup_registered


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
                else:
                    catalog, entry = self.catalog_entry
                    self.progress.emit("Reading catalog backup", 20)
                    mesh = trimesh.load_mesh(BytesIO(catalog.read_stl(entry)), file_type="stl")
                    model_type = entry["model_type"]
                    if entry.get("engraving_geometry"):
                        mesh.metadata.update(json.loads(entry["engraving_geometry"]))
                    mesh.metadata["catalog_filename"] = entry["filename"]
                    mesh.metadata["catalog_patient"] = entry["patient"]
                self.progress.emit("Checking prepared model", 55)
                report = MeshReport.from_mesh(mesh)
                if not mesh.is_volume or report.components != 1:
                    if not (self.batch_edit_draft or (self.allow_open and report.boundary_edges > 0)):
                        raise ValueError("The printable STL must be one closed volume.")
                    mesh.metadata["printable_open_draft"] = True
                from experiments.approved_base_hollow import HollowOpeningError, verify_exported_opening

                if not mesh.metadata.get("printable_open_draft") and (model_type is None or model_type == "Hollow"):
                    try:
                        verify_exported_opening(mesh)
                    except HollowOpeningError:
                        if model_type == "Hollow":
                            raise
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
            loaded = pipeline.load(self.path)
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
            if self.attached_crowns:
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
        model_type = result.final_mesh.metadata.get("model_type", self.settings.model_type)
        suffix = {"Hollow": "hollow", "Full Base": "solid", "Horseshoe": "horseshoe"}.get(model_type, "printable")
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
                 smoothed_vertices=None, original_report=None, operation=None, shrink_smooth=False):
        super().__init__()
        self.mesh = mesh
        self.selected = selected
        self.smooth = smooth
        self.smooth_strength = smooth_strength
        self.brush_radius = brush_radius
        self.engraving = engraving
        self.smoothed_vertices = smoothed_vertices
        self.original_report = original_report
        self.operation = operation
        self.shrink_smooth = shrink_smooth

    @Slot()
    def run(self):
        from .printable_edit import closure_preview, delete_printable_faces, edit_printable, fill_selected_openings

        preview_failure = {} if not self.smooth and self.engraving is None else None
        token = closure_preview.set(preview_failure)
        try:
            hollow = self.mesh.metadata.get("model_type") == "Hollow"
            if self.engraving is not None:
                mesh = engrave_name(self.mesh, hollow=hollow, **self.engraving)
            elif self.operation == "add_tooth":
                from .tooth_library import attach_crown

                crown, clean = self.selected
                mesh = attach_crown(self.mesh, crown)
                self.updated_clean_base = attach_crown(clean, crown) if clean is not None else None
            elif self.operation == "remove_tooth":
                from .tooth_library import remove_crown

                index, clean = self.selected
                mesh = remove_crown(self.mesh, index)
                self.updated_clean_base = remove_crown(clean, index) if clean is not None else None
            elif self.operation == "delete_only":
                mesh = delete_printable_faces(self.mesh, self.selected)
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
                )
            preview = None if self.smoothed_vertices is not None and not self.shrink_smooth else _model_preview(mesh)
            report = self.original_report
            if (report is None or report.vertices != len(mesh.vertices) or report.faces != len(mesh.faces)):
                report = MeshReport.from_mesh(mesh)
            else:
                report = replace(report, volume_mm3=float(mesh.volume), bounds_mm=tuple(map(float, mesh.extents)))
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

    def __init__(self, paths, destination, settings, *, catalog=None, watch_root=None, watch_jobs=None):
        super().__init__()
        self.paths = paths
        self.destination = destination
        self.settings = settings
        self.catalog = catalog
        self.watch_root = watch_root
        self.watch_jobs = dict(watch_jobs or {})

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
            )
        except Exception as exc:
            self.failed.emit(str(exc))
        else:
            self.complete.emit(result)
        finally:
            for job in self.watch_jobs.values():
                WatchQueue(self.catalog.root).complete(job, "paused" if cancelled() else "pending")


class MainWindow(QMainWindow):
    archive_finished = Signal(object, object, object)
    SCAN_TOOL_FIELDS = (
        "edit_vertices", "edit_faces", "edit_face_centers", "display_face_centers", "display_vertices",
        "edit_face_radii", "max_face_radius", "display_face_tree", "active_face_mask", "pending_face_mask", "edit_undo", "edit_redo",
        "edit_face_neighbors",
    )

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Dental Model Builder")
        self.resize(1280, 800)
        self.settings_store = QSettings("OpenDentalTools", "DentalModelBuilder")
        self.source_path: Path | None = None
        self.source_mesh: trimesh.Trimesh | None = None
        self.result: PipelineResult | None = None
        self.worker_thread: QThread | None = None
        self.worker: BuildWorker | None = None
        self.batch_thread: QThread | None = None
        self.batch_worker: BatchWorker | None = None
        self.batch_result: BatchRun | None = None
        self.batch_completed = False
        self.batch_size = 0
        self.catalog = Catalog()
        self.archive_executor = ThreadPoolExecutor(max_workers=1)
        self.pending_batch_archives = {}
        self.archive_finished.connect(self._archive_completed)
        self.watch_queue = WatchQueue(self.catalog.root)
        self.current_watch_root = None
        self.watch_paused = False
        self.last_build_diagnostics = None
        self.engraving_names = {}
        self.engraving_sources = {}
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
        self.brush_stroke_button = None
        self.live_smooth = None
        self.smooth_original_display = None
        self.smooth_stroke_changed = False
        self.shrink_flow_faces = None
        self.shrink_flow_timer = QTimer(self)
        self.shrink_flow_timer.setInterval(100)
        self.shrink_flow_timer.timeout.connect(self._repeat_shrink_dab)
        self.last_brush_event_time = 0.0
        self.lasso_points: list[np.ndarray] = []
        self.lasso_screen_points: list[np.ndarray] = []
        self.current_preview_mesh: trimesh.Trimesh | None = None
        self.mesh_actor = None
        self.brush_picker = vtkCellPicker()
        self.brush_picker.SetTolerance(0.005)
        self.brush_picker.PickFromListOn()
        self.picker_target = None
        self.current_stage_name = ""
        self._build_ui()
        self._restore_settings()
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
        try:
            remove_old_batch_reports(reports_folder(), keep=protected)
        except OSError as error:
            self.statusBar().showMessage(f"Could not check Batch report retention: {error}")

    def _build_ui(self) -> None:
        open_action = QAction("Open STL…", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.open_stl)
        open_printable_action = QAction("Open printable STL for editing…", self)
        open_printable_action.triggered.connect(self.open_printable_stl)
        export_action = QAction("Export STL…", self)
        export_action.setShortcut("Ctrl+E")
        export_action.triggered.connect(self.export_stl)
        file_menu = self.menuBar().addMenu("File")
        file_menu.addActions([open_action, open_printable_action, export_action])
        file_menu.addAction("Save last build diagnostics…", self._save_build_diagnostics)
        file_menu.addAction("Resume engraving draft…", self._open_engraving_draft)
        file_menu.addAction("הורדת גרסה עדכנית…", lambda: QDesktopServices.openUrl(
            QUrl("https://github.com/lroubinov/dental-model-builder/releases/latest")))
        batch_menu = self.menuBar().addMenu("Batch")
        self.batch_files_action = batch_menu.addAction("Prepare STL files…", self.open_batch_files)
        self.batch_folder_action = batch_menu.addAction("Prepare folder…", self.open_batch_folder)
        self.batch_results_action = batch_menu.addAction("Batch results…", self.show_batch_results)
        self.batch_results_action.setEnabled(False)
        self.batch_stop_action = batch_menu.addAction("Stop after current STL", self.stop_batch)
        self.batch_stop_action.setEnabled(False)
        self.batch_open_action = batch_menu.addAction("Recent Batches…", self._open_saved_batch)
        watch_menu = self.menuBar().addMenu("Folder watch")
        watch_menu.addAction("Watch settings… / הגדרות מעקב", self._configure_watch)
        watch_menu.addAction("Watch status…", self._show_watch_status)
        watch_menu.addAction("Resume paused files", self._resume_watch)
        watch_menu.addAction("Stop folder watch", self._disable_watch)
        self.menuBar().addAction("Catalog…", self._show_catalog)
        file_menu.addAction("שמור מודל כמקרה בדיקה מקומי…", self._save_regression_case)
        view_menu = self.menuBar().addMenu("View")
        self.gray_theme_action = view_menu.addAction("Gray workspace / ערכת צבעים אפורה")
        self.gray_theme_action.setCheckable(True)
        self.gray_theme_action.toggled.connect(self._set_workspace_theme)
        self.reference_grid_action = view_menu.addAction("Reference grid / קווי רשת")
        self.reference_grid_action.setCheckable(True)
        self.reference_grid_action.setChecked(True)
        self.reference_grid_action.toggled.connect(self._toggle_reference_grid)

        root = QSplitter()
        root.setChildrenCollapsible(False)
        self.setCentralWidget(root)

        panel = QFrame()
        panel.setObjectName("controlCard")
        panel.setMinimumWidth(310)
        panel.setMaximumWidth(390)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(7)

        self.open_button = QPushButton("Open dental scan STL")
        self.open_button.setObjectName("secondary")
        self.open_button.clicked.connect(self.open_stl)
        self.open_printable_button = QPushButton("Open printable STL / פתח מודל מוכן")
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
        self.batch_previous_button = QPushButton("‹ Previous")
        self.batch_previous_button.clicked.connect(lambda: self._step_batch_model(-1))
        self.batch_next_button = QPushButton("Next ›")
        self.batch_next_button.clicked.connect(lambda: self._step_batch_model(1))
        self.batch_position = QLabel()
        self.batch_position.setAlignment(Qt.AlignmentFlag.AlignCenter)
        batch_row.addWidget(self.batch_previous_button)
        batch_row.addWidget(self.batch_position, 1)
        batch_row.addWidget(self.batch_next_button)
        self.batch_exceptions = QPushButton("חריגים בלבד")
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
        category_headers = QVBoxLayout()
        category_headers.setSpacing(4)
        layout.addLayout(category_headers)
        sections = QWidget()
        sections.setObjectName("settings_body")
        section_layout = QVBoxLayout(sections)
        section_layout.setContentsMargins(0, 0, 3, 0)
        section_layout.setSpacing(5)
        self.settings_sections = {}
        model_form = self._add_settings_section(category_headers, section_layout, "model",
                                                "Model and base / מודל ובסיס", expanded=True)
        cut_form = self._add_settings_section(category_headers, section_layout, "cut", "Cut and cleanup / חיתוך וניקוי")
        tooth_form = self._add_settings_section(category_headers, section_layout, "teeth", "Tooth recognition / זיהוי שיניים")
        engraving_form = self._add_settings_section(category_headers, section_layout, "engraving", "Name engraving / חריטת שם")
        check_form = self._add_settings_section(category_headers, section_layout, "report", "Model Check / בדיקת מודל")
        section_layout.addStretch(1)
        panel_scroll.setWidget(sections)
        layout.addWidget(panel_scroll, 1)
        self.model_type = QComboBox()
        self.model_type.addItems(["Full Base", "Horseshoe", "Hollow"])
        self.model_type.setToolTip(
            "Full Base – בסיס מלא וסגור. Horseshoe – מרכז פתוח. Hollow – בסיס מלא עם חלל פנימי."
        )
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
            "Full Base is solid, so it has no wall thickness. "
            "This setting will be enabled for Hollow models."
        )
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
        tooth_form.addRow(self.tooth_gpu)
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
        self.brush_button = QPushButton("Brush")
        self.brush_button.setToolTip("סימון במברשת")
        self.brush_button.setCheckable(True)
        self.brush_button.clicked.connect(
            lambda checked: self._set_edit_tool("brush" if checked else None)
        )
        self.lasso_button = QPushButton("Lasso")
        self.lasso_button.setToolTip("סימון אזור לפי נקודות")
        self.lasso_button.setCheckable(True)
        self.lasso_button.clicked.connect(
            lambda checked: self._set_edit_tool("lasso" if checked else None)
        )
        self.apply_lasso_button = QPushButton("Delete marked area")
        self.apply_lasso_button.setToolTip("מחק את האזור המסומן")
        self.apply_lasso_button.clicked.connect(self._delete_marked_faces)
        self.delete_only_button = QPushButton("Delete only")
        self.delete_only_button.setToolTip("מוחק רק את המשולשים שסומנו, בלי למלא את הפתח.")
        self.delete_only_button.clicked.connect(lambda: self._delete_marked_faces(delete_only=True))
        self.fill_hole_button = QPushButton("Find & fill hole")
        self.fill_hole_button.setToolTip("מאתר פתחים ברשת ומדגיש את הפתח שתבחר לסגור.")
        self.fill_hole_button.clicked.connect(self._find_and_fill_hole)
        self.smooth_selection_button = QPushButton("Smooth brush")
        self.smooth_selection_button.setToolTip("החלקה במברשת")
        self.smooth_selection_button.setCheckable(True)
        self.smooth_selection_button.clicked.connect(self._start_smooth_tool)
        self.smooth_selection_button.setEnabled(False)
        self.smooth_strength = ScrollSafeSpinBox()
        self.smooth_strength.setRange(10, 100)
        self.smooth_strength.setSingleStep(10)
        self.smooth_strength.setValue(70)
        self.smooth_strength.setPrefix("Smooth strength ")
        self.smooth_strength.setSuffix(" %")
        self.smooth_strength.setToolTip("עוצמת ההחלקה בכל לחיצה או גרירה.")
        self.smooth_strength.hide()
        self.smooth_mode = QComboBox()
        self.smooth_mode.addItem("Flatten · השטחה", "flatten")
        self.smooth_mode.addItem("Smooth · החלקה עדינה", "smooth")
        self.smooth_mode.addItem("Shrink smooth · כיווץ", "shrink")
        self.smooth_mode.addItem("Add · הוספת נפח", "add")
        self.add_volume_button = QPushButton("Add")
        self.add_volume_button.setToolTip("הוסף נפח בעזרת Shift ומברשת")
        self.add_volume_button.clicked.connect(self._enable_volume_brush)
        self.smooth_mode.setToolTip("במצב השטחה החזק Shift ולחיצה שמאלית או גרור כדי ליישר את האזור לפי הדופן סביבו.")
        self.smooth_mode.hide()
        self.cancel_selection_button = QPushButton("Clear selection")
        self.cancel_selection_button.clicked.connect(self._cancel_manual_selection)
        self.undo_edit_button = QPushButton("Undo")
        self.undo_edit_button.clicked.connect(self._undo_manual_edit)
        self.redo_edit_button = QPushButton("Redo")
        self.redo_edit_button.clicked.connect(self._redo_manual_edit)
        for label, key, handler in (
            ("Undo mesh edit", "Ctrl+Z", self._undo_manual_edit),
            ("Redo mesh edit", "Ctrl+Y", self._redo_manual_edit),
        ):
            action = QAction(label, self)
            action.setShortcut(key)
            action.triggered.connect(handler)
            self.addAction(action)
        self.reset_edit_button = QPushButton("Reset")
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
        self.export_button = QPushButton("Export printable STL")
        self.export_button.setObjectName("secondary")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export_stl)
        layout.addWidget(self.create_button)
        layout.addWidget(self.export_button)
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
        self.stage_combo.currentTextChanged.connect(self.show_stage)
        layout.addWidget(self.stage_combo)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)
        self.progress.hide()
        self.progress_text = QLabel("")
        self.progress_text.setObjectName("subtitle")
        layout.addWidget(self.progress)
        layout.addWidget(self.progress_text)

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
        self.color_model = QPushButton("Color Model")
        self.color_model.setCheckable(True)
        self.color_model.setEnabled(False)
        self.color_model.setToolTip("הדמיית חניכיים ושיניים בגוון A2 לפי זיהוי השיניים")
        self.color_model.toggled.connect(self._toggle_model_color)
        header_row.addWidget(self.color_model)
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
        for label in (self.patient_label, self.file_label):
            label.setAlignment(Qt.AlignmentFlag.AlignRight)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            workspace_info.addWidget(label)
        self.patient_label.hide()
        preview_layout.addWidget(workspace_header)
        edit_toolbar = QFrame()
        edit_toolbar.setObjectName("edit_toolbar")
        edit_toolbar.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        edit_toolbar_layout = QHBoxLayout(edit_toolbar)
        edit_toolbar_layout.setContentsMargins(12, 7, 12, 7)
        edit_toolbar_layout.setSpacing(4)
        edit_toolbar_layout.addWidget(self.brush_button)
        edit_toolbar_layout.addWidget(self.lasso_button)
        self.lasso_visible_only = QCheckBox("Visible only")
        self.lasso_visible_only.setChecked(True)
        self.lasso_visible_only.hide()
        edit_toolbar_layout.addWidget(self.lasso_visible_only)
        edit_toolbar_layout.addWidget(QLabel("Radius:"))
        edit_toolbar_layout.addWidget(self.brush_radius)
        edit_toolbar_layout.addWidget(self.apply_lasso_button)
        edit_toolbar_layout.addWidget(self.smooth_selection_button)
        edit_toolbar_layout.addWidget(self.add_volume_button)
        edit_toolbar_layout.addWidget(self.cancel_selection_button)
        edit_toolbar_layout.addWidget(self.undo_edit_button)
        edit_toolbar_layout.addWidget(self.redo_edit_button)
        edit_toolbar_layout.addWidget(self.reset_edit_button)
        self.add_tooth_button = QPushButton("הוסף שן…")
        self.add_tooth_button.clicked.connect(self._start_tooth_insert)
        edit_toolbar_layout.addWidget(self.add_tooth_button)
        self.remove_tooth_button = QPushButton("Remove added tooth…")
        self.remove_tooth_button.clicked.connect(self._remove_added_tooth)
        edit_toolbar_layout.addWidget(self.remove_tooth_button)
        edit_toolbar_layout.addStretch(1)
        preview_layout.addWidget(edit_toolbar)
        cleanup_row = QHBoxLayout()
        cleanup_row.addWidget(self.delete_only_button)
        cleanup_row.addWidget(self.fill_hole_button)
        cleanup_row.addWidget(self.cleanup_status, 1)
        cleanup_row.addWidget(self.shift_hint)
        cleanup_row.addWidget(self.smooth_strength)
        cleanup_row.addWidget(self.smooth_mode)
        preview_layout.addLayout(cleanup_row)
        self.plotter = QtInteractor(preview)
        self.plotter.interactor.setMouseTracking(True)
        self.plotter.interactor.installEventFilter(self)
        self.plotter.set_background("#cbd5dc", top="#f7f9fa")
        self.plotter.renderer.SetTwoSidedLighting(True)
        self._set_preview_lights()
        self.plotter.add_axes(line_width=2, color="#314b5c")
        self.plotter.enable_anti_aliasing("fxaa")
        preview_layout.addWidget(self.plotter.interactor, 1)
        self.engraving_preview_timer = QTimer(self)
        self.engraving_preview_timer.setSingleShot(True)
        self.engraving_preview_timer.setInterval(25)
        self._engraving_plan_cache = None
        self._engraving_preview_work = None
        self._engraving_preview_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="engraving-preview")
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

        root.addWidget(panel)
        root.addWidget(preview)
        root.setStretchFactor(1, 1)
        root.setSizes([352, 928])
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Open an STL scan to begin")

    def _add_settings_section(self, headers, bodies, key, title, *, expanded=False):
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
                self.settings_scroll.verticalScrollBar().setValue(0)

        headers.addWidget(header)
        bodies.addWidget(body)
        header.toggled.connect(set_expanded)
        header.setChecked(expanded)
        set_expanded(expanded)
        return form

    def _set_workspace_theme(self, gray):
        QApplication.instance().setStyleSheet(APP_STYLE + (GRAY_STYLE if gray else ""))
        bottom, top = ("#303538", "#52575c") if gray else ("#cbd5dc", "#f7f9fa")
        self.plotter.set_background(bottom, top=top)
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
        saved_model_index = self.model_type.findText(saved_model_type)
        self.model_type.setCurrentIndex(max(0, saved_model_index))
        self.engrave_patient_name.setChecked(self.settings_store.value("engrave_patient_name", False, type=bool))
        saved_letter_height = self.settings_store.value("engraving_height", 1.80, type=float)
        self.engraving_height.setValue(saved_letter_height if saved_letter_height >= 1.05 else 1.80)
        self.engraving_depth.setValue(self.settings_store.value("engraving_depth", 0.30, type=float))
        self.engraving_font.setCurrentFont(QFont(self.settings_store.value("engraving_font", "Arial", type=str)))
        self.engraving_forward.setValue(self.settings_store.value("engraving_forward_mm", 6.0, type=float))
        self.engraving_auto_molar.setChecked(self.settings_store.value("engraving_auto_molar", True, type=bool))
        self._engraving_position_mode_changed()
        self.engraving_gap.setValue(self.settings_store.value("engraving_gum_gap_mm", 0.15, type=float))
        self.engraving_autofit.setChecked(self.settings_store.value("engraving_autofit", True, type=bool))
        self.engraving_side.setCurrentIndex(max(0, self.engraving_side.findData(self.settings_store.value("engraving_side", "both"))))
        self.base_height.setValue(float(self.settings_store.value("base_height", 3.0)))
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
            self.statusBar().showMessage("Wait for the current model build to finish.")
            event.ignore()
            return
        if self.printable_edit_thread is not None or (
            self.load_thread is not None and self.load_thread.isRunning()
        ):
            event.ignore()
            return
        if self.batch_thread is not None:
            self.stop_batch()
            event.ignore()
            return
        self.settings_store.setValue("model_type", self.model_type.currentText())
        self.settings_store.setValue("gray_workspace", self.gray_theme_action.isChecked())
        self.settings_store.setValue("reference_grid", self.reference_grid_action.isChecked())
        self.settings_store.setValue("engrave_patient_name", self.engrave_patient_name.isChecked())
        self.settings_store.setValue("engraving_height", self.engraving_height.value())
        self.settings_store.setValue("engraving_depth", self.engraving_depth.value())
        self.settings_store.setValue("engraving_font", self.engraving_font.currentFont().family())
        self.settings_store.setValue("engraving_forward_mm", self.engraving_forward.value())
        self.settings_store.setValue("engraving_auto_molar", self.engraving_auto_molar.isChecked())
        self.settings_store.setValue("engraving_gum_gap_mm", self.engraving_gap.value())
        self.settings_store.setValue("engraving_autofit", self.engraving_autofit.isChecked())
        self.settings_store.setValue("engraving_side", self.engraving_side.currentData())
        self.settings_store.setValue("base_height", self.base_height.value())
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
        self.settings_store.setValue("tooth_gpu_face_limit", self.tooth_gpu_face_limit.value())
        self.settings_store.setValue("allow_thinner_wall", self.allow_thinner_wall.isChecked())
        self.settings_store.setValue("show_process_preview", self.show_process_preview.isChecked())
        self.watch_timer.stop()
        self.report_retention_timer.stop()
        self.engraving_preview_timer.stop()
        self._engraving_preview_pool.shutdown(wait=True, cancel_futures=True)
        self.archive_executor.shutdown(wait=False)
        self.plotter.close()
        super().closeEvent(event)

    @Slot(int)
    def _model_type_changed(self, _index: int) -> None:
        hollow = self.model_type.currentText() == "Hollow"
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
        return self.tooth_trim.isChecked() and self.model_type.currentText() != "Horseshoe"

    @Slot(bool)
    def _trim_mode_changed(self, _enabled: bool) -> None:
        tooth_based = self._tooth_trim_active()
        automatic = self.auto_trim.isChecked()
        self.tooth_trim.setEnabled(self.model_type.currentText() != "Horseshoe")
        self.auto_gingival_margin.setEnabled(tooth_based)
        self.auto_approve_verified_cut.setEnabled(tooth_based)
        self.gingival_margin.setEnabled(tooth_based and not self.auto_gingival_margin.isChecked())
        self.tooth_gpu.setEnabled(tooth_based)
        self.tooth_gpu_face_limit.setEnabled(tooth_based and self.tooth_gpu.isChecked())
        self.allow_thinner_wall.setEnabled(tooth_based and self.model_type.currentText() == "Hollow")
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
        self.cleanup_status.setText("הסריקה מוכנה. בחר Brush או Lasso לניקוי ידני.")

    def _initialize_selection_mesh(self, mesh: trimesh.Trimesh) -> None:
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
            if mesh is not None and mesh.metadata.get("printable_open_draft"):
                return mesh if include_draft else None
            report = self.result.report
            if report is not None and report.watertight and report.components == 1:
                return self.result.final_mesh
        return None

    def _has_open_printable_draft(self) -> bool:
        mesh = self.result.final_mesh if self.result is not None else None
        return bool(mesh is not None and mesh.metadata.get("printable_open_draft"))

    def _update_edit_controls(self) -> None:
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
        printable = printable_mesh is not None
        editable_model = self._printable_target(include_draft=True) is not None
        source = self.current_stage_name == "Loaded scan" and self.source_mesh is not None
        editing = not self.busy and not self._rebuilding_current()
        for button in (
            self.brush_button, self.lasso_button, self.cancel_selection_button,
            self.undo_edit_button, self.redo_edit_button, self.reset_edit_button,
        ):
            button.setEnabled(editing and (editable_model or source))
        self.apply_lasso_button.setText("Delete & fill" if editable_model else "Delete marked area")
        self.apply_lasso_button.setEnabled(editing and (printable or source))
        self.delete_only_button.setVisible(editable_model)
        self.delete_only_button.setEnabled(editing and editable_model)
        self.fill_hole_button.setVisible(editable_model)
        self.fill_hole_button.setEnabled(editing and editable_model)
        self.inspect_open_edges.setVisible(bool(editable_model and self.result.report and self.result.report.boundary_edges))
        self.inspect_open_edges.setEnabled(editing)
        self.smooth_selection_button.setVisible(editable_model)
        self.smooth_selection_button.setEnabled(editable_model and editing)
        self.add_volume_button.setVisible(editable_model)
        self.add_volume_button.setEnabled(editable_model and editing)
        self.smooth_strength.setEnabled(editable_model and editing)
        self.smooth_mode.setEnabled(editable_model and editing)
        self.save_batch_edits.setVisible(bool(self.active_batch_review and self._has_unsaved_batch_edit() and editing))
        self.apply_engraving_button.setEnabled(printable and not self.busy)
        retry_engraving = self.result and any(
            warning.startswith("Name engraving could not be applied safely.") for warning in self.result.warnings
        )
        self.apply_engraving_button.setText("נסה שוב רק את החריטה" if retry_engraving else "Apply engraving / החל חריטה")
        can_remove_engraving = printable and id(printable_mesh) in self.engraving_sources
        self.remove_engraving_button.setEnabled(editing and can_remove_engraving)
        self.remove_engraving_button.setToolTip(
            "משחזר את העותק הנקי שנשמר עד לאישור המודל."
            if can_remove_engraving else "זמין כשיש עותק זמני של המודל לפני החריטה."
        )
        self.pick_engraving_position.setEnabled(printable and not self.busy)
        self.drag_engraving.setEnabled(printable and not self.busy)
        self.add_tooth_button.setEnabled(printable and not self.busy)
        self.remove_tooth_button.setVisible(bool(printable and printable_mesh.metadata.get("attached_crowns")))
        self.remove_tooth_button.setEnabled(bool(printable and not self.busy and any(
            printable_mesh.metadata.get("crown_overlaps", ()))))
        self.remove_tooth_button.setToolTip("זמין לשיניים שנוספו עם נתוני שחזור של המשטח שמתחתיהן.")
        if not printable or self.busy:
            self.drag_engraving.setChecked(False)
            self._dragging_engraving = False
            self._tooth_pick = None
        self.reset_engraving_position.setEnabled(printable and not self.busy)
        if not printable:
            self.pick_engraving_position.setChecked(False)
        self._update_reuse_recognition_control()

    def _update_reuse_recognition_control(self) -> None:
        self.reuse_tooth_recognition.setEnabled(
            self._tooth_trim_active() and not self.busy and self.worker_thread is None
            and ((self.source_mesh is not None and self.original_scan_mesh is not None)
                 or self._failed_rebuild_source() is not None)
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
        self._set_edit_tool(None)
        for name, value in self.scan_edit_state.items():
            setattr(self, name, value)
        self.scan_edit_state = None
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
            self.pick_engraving_position.setChecked(False)
        target = self._printable_target(include_draft=True)
        if tool == "smooth" and target is None:
            self.smooth_selection_button.setChecked(False)
            return
        if tool is not None and target is not None and self.scan_edit_state is None:
            from .printable_edit import refine_printable_for_editing

            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                self.printable_edit_mesh = refine_printable_for_editing(target)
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
        previous_tool = self.edit_tool
        if previous_tool == "brush" and tool != "brush":
            self._clear_pending_selection()
        self.edit_tool = tool
        self.shift_hint.setVisible(tool in {"brush", "smooth"} or (tool == "lasso" and target is None))
        self.smooth_strength.setVisible(tool == "smooth")
        self.smooth_mode.setVisible(tool == "smooth")
        self.lasso_visible_only.setVisible(tool == "lasso")
        self.last_brush_stroke_point = None
        self.brush_stroke_button = None
        self.smooth_stroke_faces = None
        self.smooth_stroke_changed = False
        self.shrink_flow_timer.stop()
        self.shrink_flow_faces = None
        self._restore_smooth_display()
        for button, name in ((self.brush_button, "brush"), (self.lasso_button, "lasso"),
                             (self.smooth_selection_button, "smooth")):
            button.blockSignals(True)
            button.setChecked(tool == name)
            button.blockSignals(False)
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
            self.stage_combo.setCurrentText("Cut comparison")
            self.edit_margin_button.setChecked(True)
            self.statusBar().showMessage("החזק Shift וגרור את הקו הצהוב. לסיום לחץ החל תיקונים מקומיים.")

    def _start_tooth_marking(self, enabled):
        if enabled:
            self.stage_combo.setCurrentText("Detected teeth")
            self.edit_tooth_button.setChecked(True)
            self.statusBar().showMessage("עם Shift, לחץ שמאל לשן או ימין לחניכיים. לסיום לחץ החל תיקונים מקומיים.")

    def _prepare_batch_cut_edit(self):
        if self.busy or self.worker_thread is not None or self.active_batch_review is None:
            return
        if self._has_unsaved_batch_edit():
            QMessageBox.information(self, "Cut editing", "אשר או בטל את העריכה הנוכחית לפני בנייה מהסריקה.")
            return
        self.build_after_source_load = "batch_cut"
        self.load_scan(self.active_batch_review[1].source, review_source=True)

    def _mark_local_tooth(self, event):
        if event.type() == QEvent.Type.MouseMove:
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier and not event.buttons():
                point = self._viewport_surface_points([self._event_to_display(event.position())])[0]
                if point is not None:
                    self._draw_brush_cursor(point)
                    return True
            if self.plotter.remove_actor("brush_cursor", render=False):
                self.plotter.render()
            return False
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
            self.stage_combo.setCurrentText("Cut comparison")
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
            surface = self.process_preview_views["Detected teeth"][0]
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
        in_view = hasattr(self, "plotter") and watched is self.plotter.interactor and not self.busy
        if (in_view and self._tooth_pick is not None and event.type() == QEvent.Type.MouseButtonPress
                and event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            if event.button() == Qt.MouseButton.RightButton:
                self._tooth_pick = None
                self.plotter.remove_actor("tooth_anchors")
                return True
            if event.button() == Qt.MouseButton.LeftButton:
                self._pick_tooth_anchor(event.position())
                return True
        if in_view and self._crown_gizmo is not None:
            gizmo = self._crown_gizmo
            kind = event.type()
            if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                if gizmo.begin(self._event_to_display(event.position())):
                    return True
            elif gizmo.drag is not None and kind == QEvent.Type.MouseMove:
                gizmo.move(self._event_to_display(event.position()))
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
        if self.edit_tool in {"brush", "smooth"} and event_type == QEvent.Type.Wheel and shift_down:
            if event.angleDelta().y():
                self.brush_radius.setValue(self.brush_radius.value() + (0.25 if event.angleDelta().y() > 0 else -0.25))
                self.shrink_flow_faces = None
                if self.edit_tool == "smooth" and self.smooth_mode.currentData() != "smooth" and self.smooth_stroke_faces is not None:
                    self.shrink_flow_timer.start()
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
                self.brush_stroke_button = None
                self.last_brush_stroke_point = None
                return True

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
                if event_type != QEvent.Type.MouseMove or now - self.last_brush_event_time >= 0.04:
                    self.last_brush_event_time = now
                    selected = self._brush_face_ids(
                        picked, previous=self.last_brush_stroke_point
                    )
                    if brush_button == Qt.MouseButton.LeftButton:
                        self._mark_faces(selected, "Brush")
                    else:
                        self._unmark_faces(selected)
                    self.last_brush_stroke_point = picked.copy()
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

    def _restore_smooth_display(self):
        if self.smooth_original_display is not None:
            self.mesh_actor.mapper.dataset = self.smooth_original_display
            self._apply_model_color()
            self.smooth_original_display = None
        self.live_smooth = None

    def _enable_volume_brush(self):
        self.smooth_mode.setCurrentIndex(self.smooth_mode.findData("add"))
        self._set_edit_tool("smooth")

    def _start_smooth_tool(self, checked):
        if checked and self.smooth_mode.currentData() == "add":
            self.smooth_mode.setCurrentIndex(self.smooth_mode.findData("smooth"))
        self._set_edit_tool("smooth" if checked else None)

    def _finish_smooth_stroke(self) -> None:
        stroke = self.smooth_stroke_faces
        self.shrink_flow_timer.stop()
        self.shrink_flow_faces = None
        self.smooth_stroke_faces = None
        self.last_brush_stroke_point = None
        if not stroke:
            return
        mode = self.smooth_mode.currentData()
        if not self.smooth_stroke_changed and (mode in {"add", "flatten"} or self.live_smooth.has_editable_interior
                                               or self._has_open_printable_draft()):
            self.cleanup_status.setText("אין שינוי נראה לעין. נסה לשנות את רדיוס המברשת או את העוצמה.")
            return
        vertices = self.live_smooth.surface.points.copy() if self.smooth_stroke_changed else None
        self._start_printable_edit(np.asarray(sorted(stroke), dtype=np.int64), smooth=True, smoothed_vertices=vertices,
                                   operation="add_volume" if mode == "add" else None)

    def _apply_smooth_dab(self, selected, point) -> bool:
        if not len(selected):
            return False
        if self.live_smooth is None:
            from .printable_edit import LiveSmoothBrush

            self.live_smooth = LiveSmoothBrush(self.printable_edit_mesh)
            self.smooth_original_display = self.mesh_actor.mapper.dataset
            self.mesh_actor.mapper.dataset = self.live_smooth.surface
            self._apply_model_color()
        self.smooth_stroke_faces.update(selected)
        changed = self.live_smooth.dab(
            selected, self.smooth_strength.value() / 100, self.brush_radius.value(),
            shrink=self.smooth_mode.currentData() == "shrink", flatten=self.smooth_mode.currentData() == "flatten",
            add=self.smooth_mode.currentData() == "add", center=point,
        )
        self.smooth_stroke_changed |= changed
        return changed

    @Slot()
    def _repeat_shrink_dab(self) -> None:
        if self.busy or self.edit_tool != "smooth" or self.smooth_stroke_faces is None or self.smooth_mode.currentData() == "smooth":
            self.shrink_flow_timer.stop()
            return
        buttons = QApplication.mouseButtons()
        if not buttons & Qt.MouseButton.LeftButton:
            self._finish_smooth_stroke()
            return
        point = self.last_brush_point
        if (point is None or buttons != Qt.MouseButton.LeftButton or not self.isActiveWindow()
                or not QApplication.queryKeyboardModifiers() & Qt.KeyboardModifier.ShiftModifier):
            return
        if time.monotonic() - self.last_brush_event_time < 0.09:
            return
        if self.shrink_flow_faces is None:
            self._ensure_manual_spatial_index()
            selected = self._brush_face_ids(point)
            self.shrink_flow_faces = selected[self.printable_editable_faces[selected]]
        if self._apply_smooth_dab(self.shrink_flow_faces, point):
            self.plotter.render()
        else:
            self.shrink_flow_timer.stop()

    def _smooth_brush_event(self, event, shift_down: bool) -> bool:
        event_type = event.type()
        stroke = self.smooth_stroke_faces
        if event_type == QEvent.Type.MouseButtonRelease:
            if event.button() != Qt.MouseButton.LeftButton or stroke is None:
                return False
            self._finish_smooth_stroke()
            return True

        if event_type == QEvent.Type.Leave or (event_type == QEvent.Type.MouseMove and not shift_down):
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
            self.last_brush_stroke_point = None
        elif event_type != QEvent.Type.MouseMove or event.buttons() & (Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton):
            return False

        now = time.monotonic()
        if event_type == QEvent.Type.MouseMove and now - self.last_brush_event_time < (0.04 if stroke is not None else 0.02):
            return True
        self.last_brush_event_time = now

        point = self._pick_display_point(self._event_to_display(event.position()))
        if point is None:
            self.plotter.remove_actor("brush_cursor", render=True)
            self.last_brush_point = None
            self.last_brush_stroke_point = None
            return stroke is not None
        self.last_brush_point = point
        if stroke is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.shrink_flow_faces = None
            if self.smooth_mode.currentData() != "smooth" and not self.shrink_flow_timer.isActive():
                self.shrink_flow_timer.start()
            self._ensure_manual_spatial_index()
            selected = self._brush_face_ids(point, previous=self.last_brush_stroke_point)
            selected = selected[self.printable_editable_faces[selected]]
            self._apply_smooth_dab(selected, point)
            self.last_brush_stroke_point = point.copy()
        self._draw_brush_cursor(point)
        return stroke is not None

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
        mutable = self.live_smooth is not None and data is self.live_smooth.surface
        if mutable:
            return self._viewport_surface_points(np.asarray([screen_point]))[0]
        target = (self.mesh_actor, data, mutable)
        if (self.picker_target is None or self.picker_target[0] is not target[0]
                or self.picker_target[1] is not data or self.picker_target[2] != mutable):
            picker.InitializePickList()
            picker.AddPickList(self.mesh_actor)
            picker.RemoveAllLocators()
            if not mutable:
                locator = vtkStaticCellLocator()
                locator.SetDataSet(data)
                locator.BuildLocator()
                picker.AddLocator(locator)
            self.picker_target = target
        picker.Pick(
            float(screen_point[0]),
            float(screen_point[1]),
            0.0,
            self.plotter.renderer,
        )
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
            renderer = self.plotter.renderer
            renderer.SetWorldPoint(*center, 1.)
            renderer.WorldToDisplay()
            pixel = np.array(renderer.GetDisplayPoint()[:2])
            nearby = self._viewport_surface_points(pixel + np.array([[-4, 0], [4, 0], [0, -4], [0, 4]]))
            if all(hit is not None and np.linalg.norm(hit - center) < 2 for hit in nearby):
                normal = np.cross(nearby[1] - nearby[0], nearby[3] - nearby[2])
                size = np.linalg.norm(normal)
                if size > 1e-9 and abs(normal @ direction) / size > 0.2:
                    normal /= size
                    right = np.cross(screen_up, normal)
                    right /= max(np.linalg.norm(right), 1e-9)
                    screen_up = np.cross(normal, right)
        angles = np.linspace(0.0, 2.0 * np.pi, 65)[:-1]
        radius = self.brush_radius.value()
        points = center + radius * (
            np.cos(angles)[:, None] * right + np.sin(angles)[:, None] * screen_up
        )
        actor = self.plotter.renderer.actors.get("brush_cursor")
        color = "#087f8c" if self.edit_tool == "smooth" else "#ff7a00"
        if surface_cursor:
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
            mapper.SetScalarModeToUseCellFieldData()
            mapper.SelectColorArray(colors)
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
        depth_limit = min(2.0, max(0.6, radius * 0.45))
        search_radius = radius + depth_limit + self.max_face_radius + (live.offset_bound if live is not None else 0)
        selected_parts: list[np.ndarray] = []

        for sample in samples:
            candidates = np.asarray(
                self.display_face_tree.query_ball_point(sample, search_radius),
                dtype=np.int64,
            )
            if not len(candidates):
                continue
            candidates = candidates[self.active_face_mask[candidates]]
            if not len(candidates):
                continue
            triangles = vertices[self.edit_faces[candidates]]
            centers = triangles.mean(axis=1) if live is not None else self.display_face_centers[candidates]
            selected_parts.append(brush_patch(
                sample, direction, radius, centers, triangles, candidates, self.edit_face_neighbors, depth_limit,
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
        homogeneous = np.column_stack((
            self.display_face_centers, np.ones(len(self.display_face_centers))
        ))
        clip = homogeneous @ matrix.T
        divisor = clip[:, 3]
        valid = np.abs(divisor) > 1e-12
        projected = np.full((len(clip), 2), np.inf)
        projected[valid] = (clip[valid, :2] / divisor[valid, None] + 1.0) * 0.5
        projected[valid, 0] *= width
        projected[valid, 1] *= height
        polygon = np.asarray(self.lasso_screen_points)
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
        selected = np.flatnonzero(self.active_face_mask & valid & inside)
        selected = self._lasso_visible_faces(selected)
        self._clear_lasso_visuals(clear_points=True)
        self._mark_faces(selected, "Lasso")

    def _lasso_visible_faces(self, selected):
        if not len(selected) or not self.lasso_visible_only.isChecked():
            return selected
        camera = self.plotter.camera
        return visible_face_ids(self.display_vertices, self.edit_faces, self.active_face_mask, selected,
                                np.asarray(camera.position), np.asarray(camera.direction),
                                parallel=bool(camera.GetParallelProjection()))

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
        if self.pending_face_mask[face_ids].all():
            return
        self.pending_face_mask[face_ids] = True
        self.pending_face_mask &= self.active_face_mask
        self._draw_selection_preview(render=tool_name != "Brush")
        count = int(np.count_nonzero(self.pending_face_mask))
        if self.scan_edit_state is None:
            action = "לחץ Delete marked area בסיום."
        elif self._has_open_printable_draft():
            action = "לחץ Delete only בסיום."
        elif self.printable_editable_faces is not None and np.any(
            self.pending_face_mask & ~self.printable_editable_faces
        ):
            action = "הסימון נוגע בתחתית. Delete only ימחק אותו וישאיר פתח לעריכה."
        else:
            action = "בחר Delete only או Delete & fill."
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
            return
        cells = pv.CellArray.from_regular_cells(self.edit_faces[self.pending_face_mask])
        actor = self.plotter.renderer.actors.get("manual_selection_preview")
        if actor is None:
            overlay = pv.PolyData(self.edit_vertices, cells)
            actor = self.plotter.add_mesh(overlay, name="manual_selection_preview", pickable=False,
                                          color="#ef3340", opacity=0.92, smooth_shading=False,
                                          lighting=False, render=False)
        else:
            actor.mapper.dataset.SetPolys(cells)
        actor.mapper.SetResolveCoincidentTopologyToPolygonOffset()
        actor.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(0, -4)
        actor.user_matrix = self._rotation_transform()
        if render:
            self.plotter.render()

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
        self.pending_face_mask[:] = False
        self._remove_faces(selected, "Marked area")

    @Slot()
    def _find_and_fill_hole(self) -> None:
        from .printable_edit import find_printable_holes, find_touching_holes

        mesh = self._printable_target(include_draft=True)
        if mesh is None or self.busy or self.printable_edit_thread is not None:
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
            self.plotter.add_mesh(paths[0] if len(paths) == 1 else pv.merge(paths, merge_points=False),
                                  color="#ffbd29", name="hole_outline", line_width=6,
                                  pickable=False, lighting=False, reset_camera=False)

        dialog = QDialog(self)
        dialog.setWindowTitle("Find & fill hole")
        form = QFormLayout(dialog)
        form.addRow(QLabel("בחר פתח אחד או כמה. אפשר לבחור כמה עם Ctrl או Shift."))
        opening = QListWidget(dialog)
        opening.addItems(labels)
        opening.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        opening.itemSelectionChanged.connect(highlight)
        form.addRow("Opening", opening)
        method = QComboBox(dialog)
        method.addItem("Automatic", "fill_hole")
        method.addItem("Flat fill", "flat_fill_hole")
        form.addRow("Fill type", method)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        apply = buttons.button(QDialogButtonBox.StandardButton.Ok)
        apply.setText("Fill selected holes")
        opening.itemSelectionChanged.connect(lambda: apply.setEnabled(bool(opening.selectedIndexes())))
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        opening.setCurrentRow(0)
        try:
            accepted = dialog.exec() == QDialog.DialogCode.Accepted
        finally:
            self.plotter.remove_actor("hole_outline", render=True)
        if accepted:
            self._start_printable_edit([groups[row.row()] for row in opening.selectedIndexes()],
                                       smooth=False, operation=method.currentData())

    def _start_printable_edit(self, selected, *, smooth, engraving=None, smoothed_vertices=None, operation=None):
        from time import perf_counter

        target = self._printable_target(include_draft=operation is not None or smooth)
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
            if self.printable_edit_mesh is not None and operation not in {"fill_hole", "flat_fill_hole", "add_tooth", "remove_tooth"}:
                target = self.printable_edit_mesh
            options = None
            stages = {
                "delete_only": "Deleting marked triangles", "fill_hole": "Filling the selected hole",
                "flat_fill_hole": "Filling the selected hole · Flat fill",
                "add_tooth": "Attaching the library crown",
                "remove_tooth": "Removing the library crown",
                "add_volume": "Validating volume added with the brush",
            }
            stage = stages.get(operation, "Smoothing the brushed area" if smooth else "Closing the marked cut")
        self.printable_edit_timing = stage, perf_counter()
        self._on_progress(stage, 45)
        self.cleanup_status.setText(
            "חורט את השם ובודק את תקינות המודל…" if engraving is not None
            else "עורך את האזור המסומן ובודק את סגירת המודל…"
        )
        thread = QThread(self)
        worker = PrintableEditWorker(
            target, selected, smooth, smooth_strength=self.smooth_strength.value() / 100,
            brush_radius=self.brush_radius.value(), engraving=options, smoothed_vertices=smoothed_vertices,
            original_report=self.result.report if smoothed_vertices is not None else None, operation=operation,
            shrink_smooth=smooth and self.smooth_mode.currentData() != "smooth",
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
        self._set_printable_version(mesh, report, preview)
        operation = self.printable_edit_worker.operation if self.printable_edit_worker is not None else None
        if operation in {"add_tooth", "remove_tooth"}:
            status = "השן צורפה למודל." if operation == "add_tooth" else "השן שנוספה הוסרה והמשטח באזור שוחזר."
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
            self.cleanup_status.setText(status)
            self._archive_standalone_result()
            return
        peak = mesh.metadata.get("smoothing_peak_mm")
        status = "העריכה נשמרה במודל." if peak is None else f"ההחלקה בוצעה. השינוי המרבי במשטח: {peak:.2f} מ״מ."
        if mesh.metadata.get("smoothing_stroke_fraction"):
            status += " העוצמה הופחתה כדי למנוע חציה של דופן אחרת."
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
        if self.live_smooth is not None:
            self._restore_smooth_display()
            self.plotter.render()
        self._record_printable_edit(error)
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
        self.progress_text.setText("Printable edit could not be applied")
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
              and worker.operation not in {"add_tooth", "remove_tooth"}):
            box = QMessageBox(QMessageBox.Icon.Warning, "Printable model edit", error, parent=self)
            box.addButton(QMessageBox.StandardButton.Ok)
            save = box.addButton("שמור מקרה לבדיקה…", QMessageBox.ButtonRole.ActionRole)
            box.exec()
            if box.clickedButton() is save:
                path, _ = QFileDialog.getSaveFileName(self, "שמור רשת וסימון לבדיקה", "cut_repair_case.npz",
                                                      "Repair case (*.npz)")
                if path:
                    rings = ([ring for group in worker.selected for ring in group]
                             if worker.operation in {"fill_hole", "flat_fill_hole"} else [worker.selected])
                    try:
                        with open(path, "wb") as stream:
                            np.savez_compressed(stream, vertices=np.asarray(worker.mesh.vertices),
                                                faces=np.asarray(worker.mesh.faces), selection=np.concatenate(rings),
                                                lengths=np.asarray([len(ring) for ring in rings]),
                                                operation=worker.operation or "delete_fill",
                                                model_type=worker.mesh.metadata.get("model_type") or "")
                    except OSError as exc:
                        QMessageBox.warning(self, "Repair case", str(exc))
        elif self.edit_tool != "smooth":
            QMessageBox.warning(self, "Printable model edit", error)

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
        self._leave_printable_tools()
        self.preview_cache.pop(id(self.result.final_mesh), None)
        self.result.stages["Printable model"] = mesh
        self.result.auto_approved = False
        retained = {id(mesh), *(id(version) for version, _ in self.printable_undo + self.printable_redo)}
        if self.printable_baseline is not None:
            retained.add(id(self.printable_baseline[0]))
        self.engraving_sources = {key: value for key, value in self.engraving_sources.items() if key in retained}
        self.result.report = report
        if self.active_batch_review is not None:
            self.result.review_required = self.active_batch_review[1].review or mesh is not self.staged_review_mesh
        if preview is not None:
            self.preview_cache[id(mesh)] = preview
        self._set_busy(False)
        self._display_mesh(mesh, "Printable model")
        if keep_smooth:
            self._set_edit_tool("smooth")
        self._show_report(report, self.result.warnings)
        self.progress_text.setText(
            f"מודל פתוח · {report.boundary_edges:,} קצוות פתוחים · Find & fill hole" if report.boundary_edges
            else "המודל דורש תיקון" if mesh.metadata.get("printable_open_draft") or not report.watertight
            else "המודל סגור · ממתין לאישור" if self.result.review_required else "המודל סגור ומוכן לייצוא"
        )

    def _remove_faces(self, face_ids: np.ndarray, tool_name: str) -> None:
        if self.active_face_mask is None or not len(face_ids):
            self.cleanup_status.setText(f"{tool_name}: לא נמצא אזור למחיקה. נסה שוב.")
            return
        self.edit_undo.append(self.active_face_mask.copy())
        self.edit_undo = self.edit_undo[-20:]
        self.edit_redo.clear()
        self.active_face_mask[face_ids] = False
        island_count = self._remove_disconnected_islands()
        self._commit_manual_mesh()
        self.cleanup_status.setText(
            f"{tool_name}: נמחקו {len(face_ids):,} משולשים"
            + (f" ועוד {island_count:,} משולשי Island מנותקים." if island_count else ".")
        )

    def _remove_disconnected_islands(self) -> int:
        """Keep the dominant connected scan and discard floating face islands."""
        if (
            self.active_face_mask is None
            or self.edit_faces is None
            or self.edit_vertices is None
        ):
            return 0
        remaining_ids = np.flatnonzero(self.active_face_mask)
        if len(remaining_ids) < 2:
            return 0
        remaining_faces = self.edit_faces[remaining_ids]
        mesh = trimesh.Trimesh(
            vertices=self.edit_vertices,
            faces=remaining_faces,
            process=False,
        )
        components = trimesh.graph.connected_components(
            mesh.face_adjacency,
            nodes=np.arange(len(remaining_faces)),
            min_len=1,
        )
        if len(components) <= 1:
            return 0
        face_areas = trimesh.triangles.area(self.edit_vertices[remaining_faces])
        main_component = max(
            components,
            key=lambda component: float(np.sum(face_areas[np.asarray(component, dtype=np.int64)])),
        )
        keep_local = np.zeros(len(remaining_faces), dtype=bool)
        keep_local[np.asarray(main_component, dtype=np.int64)] = True
        island_ids = remaining_ids[~keep_local]
        self.active_face_mask[island_ids] = False
        return int(len(island_ids))

    def _commit_manual_mesh(self) -> None:
        if self.edit_vertices is None or self.edit_faces is None or self.active_face_mask is None:
            return
        edited = trimesh.Trimesh(
            vertices=self.edit_vertices,
            faces=self.edit_faces[self.active_face_mask],
            process=False,
        )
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
            self.failed_source_dirty = not bool(self.active_face_mask.all())
        else:
            self.active_batch_review = None
        self.export_button.setEnabled(False)
        self.approve_cut_button.hide()
        self.preview_cache.clear()
        self.process_preview_views.clear()
        self.file_label.setText(
            f"{self.source_path.name if self.source_path else 'Scan'}\n{len(edited.faces):,} triangles"
        )
        self._display_mesh(edited, "Loaded scan")

    @Slot()
    def _undo_manual_edit(self) -> None:
        if self.busy:
            return
        if self._printable_target(include_draft=True) is not None:
            if self.printable_undo:
                self.printable_redo.append((self.result.final_mesh, self.result.report))
                self._set_printable_version(*self.printable_undo.pop())
            return
        if not self.edit_undo:
            self.cleanup_status.setText("אין פעולת ניקוי לביטול.")
            return
        self.edit_redo.append(self.active_face_mask.copy())
        self.edit_redo = self.edit_redo[-20:]
        self.active_face_mask = self.edit_undo.pop()
        if self.pending_face_mask is not None:
            self.pending_face_mask[:] = False
        self._commit_manual_mesh()
        self.cleanup_status.setText(
            f"פעולת הניקוי האחרונה בוטלה. נותרו {len(self.edit_undo)} שלבי Undo."
        )

    @Slot()
    def _redo_manual_edit(self) -> None:
        if self.busy:
            return
        if self._printable_target(include_draft=True) is not None:
            if self.printable_redo:
                self.printable_undo.append((self.result.final_mesh, self.result.report))
                self._set_printable_version(*self.printable_redo.pop())
            return
        if not self.edit_redo:
            self.cleanup_status.setText("אין פעולת ניקוי לביצוע מחדש.")
            return
        self.edit_undo.append(self.active_face_mask.copy())
        self.edit_undo = self.edit_undo[-20:]
        self.active_face_mask = self.edit_redo.pop()
        if self.pending_face_mask is not None:
            self.pending_face_mask[:] = False
        self._commit_manual_mesh()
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
            self._set_printable_version(*self.printable_baseline)
            return
        if self.edit_faces is None:
            return
        self.edit_undo.clear()
        self.edit_redo.clear()
        self.active_face_mask = np.ones(len(self.edit_faces), dtype=bool)
        if self.pending_face_mask is not None:
            self.pending_face_mask[:] = False
        self._clear_lasso_visuals(clear_points=True)
        self._commit_manual_mesh()
        self.cleanup_status.setText("כל הניקוי הידני אופס.")

    @Slot()
    def open_stl(self) -> None:
        if self.busy:
            return
        start = str(self.source_path.parent) if self.source_path else ""
        path, _ = QFileDialog.getOpenFileName(
            self, "Open dental scan", start, "STL meshes (*.stl)"
        )
        if not path:
            return
        self.load_scan(path)

    @Slot()
    def open_printable_stl(self) -> None:
        if self.busy:
            return
        start = str(self.source_path.parent) if self.source_path else ""
        path, _ = QFileDialog.getOpenFileName(self, "Open printable STL for editing", start, "STL meshes (*.stl)")
        if path:
            self.load_scan(path, prepared=True)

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
        self.progress_text.setText("Loading STL")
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
        self.load_worker = LoadWorker(
            str(artifact), prepared=prepared or (batch_review is not None and not bool(batch_review[1].error)),
            diagnostic=diagnostic, catalog_entry=catalog_entry, model_type=model_type, engraving_base=engraving_base,
            allow_open=(prepared and batch_review is None and catalog_entry is None)
                       or bool(batch_review and batch_review[1].open_edit_draft),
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
        paths, _ = QFileDialog.getOpenFileNames(self, "Select STL files for batch", "", "STL meshes (*.stl)")
        if paths:
            self.start_batch(paths)

    @Slot()
    def open_batch_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select folder with STL scans")
        if not folder:
            return
        paths = sorted(path for path in Path(folder).iterdir() if path.is_file() and path.suffix.lower() == ".stl")
        if not paths:
            QMessageBox.information(self, "Batch", "There are no STL files in that folder.")
            return
        self.start_batch(paths)

    def start_batch(self, paths, *, destination=None, settings=None, watch_root=None, watch_jobs=None) -> None:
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
            watch_root=watch_root, watch_jobs=watch_jobs,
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
                                recent_reports=[*self._recent_batch_reports(), *watch_reports], skipped=skipped)
        dialog = QDialog(self)
        dialog.setWindowTitle("Open saved Batch")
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
        table.setHorizontalHeaderLabels(["Batch date", "First scan", "Models", "Ready", "Review", "Failed", "Exported"])
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.verticalHeader().hide()
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for row, (report, updated, run) in enumerate(entries):
            prepared = run.prepared_items
            values = (
                time.strftime("%d/%m/%Y  %H:%M", time.localtime(updated)),
                Path(run.items[0].source).name, len(run.items),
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
        delete = QPushButton("Delete Batch…")
        buttons.addWidget(delete)
        from_file = QPushButton("Open from file…")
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
        open_batch = QPushButton("Open Batch")
        open_batch.setDefault(True)
        cancel = QPushButton("Cancel")
        buttons.addWidget(cancel)
        buttons.addWidget(open_batch)
        layout.addLayout(buttons)
        cancel.clicked.connect(dialog.reject)
        open_batch.clicked.connect(dialog.accept)
        table.cellDoubleClicked.connect(dialog.accept)

        def update_selection():
            row = table.currentRow()
            selectable = 0 <= row < len(entries) and not table.isRowHidden(row)
            open_batch.setEnabled(selectable)
            delete.setEnabled(selectable and entries[row][0].parent.name.startswith("DentalBatch_"))

        def delete_selection():
            row = table.currentRow()
            if 0 <= row < len(entries) and self._delete_batch_entry(dialog, entries[row][0], entries[row][2]):
                entries.pop(row)
                table.removeRow(row)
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
        search.textChanged.connect(filter_entries)
        table.currentItemChanged.connect(update_selection)
        filter_entries("")
        if dialog.exec() and not self.busy and self.batch_thread is None:
            if pending_report is not None:
                self._load_saved_batch(pending_report, show=True)
            elif table.currentRow() >= 0:
                report, _, run = entries[table.currentRow()]
                self._activate_saved_batch(report, run, show=True)

    def _delete_batch_entry(self, parent, report, run):
        folder = run.folder

        def in_use():
            return (self.busy or self.batch_thread is not None or self.pending_batch_archives.get(folder)
                    or (self.retry_batch_entry is not None and self.retry_batch_entry[0].folder == folder))

        if in_use():
            QMessageBox.information(parent, "Delete Batch", "Wait for the current Batch operation to finish.")
            return False
        answer = QMessageBox.question(
            parent, "Delete Batch",
            f"Permanently delete this Batch and all files in its staging folder?\n\n{folder}\n\n"
            f"{len(run.items)} models · includes prepared STL, diagnostic STL, and engraving drafts.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes or in_use():
            return False
        try:
            delete_saved_batch(report)
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            QMessageBox.warning(parent, "Delete Batch", str(error))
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
        self.preview_cache.clear()
        self.process_preview_views.clear()
        for name in self.SCAN_TOOL_FIELDS:
            setattr(self, name, [] if name in {"edit_undo", "edit_redo"} else None)
        self.current_preview_mesh = None
        self.current_stage_name = ""
        self.stage_combo.clear()
        self.stage_combo.setEnabled(False)
        self.file_label.setText("No scan loaded")
        self.color_model.setEnabled(False)
        self._load_engraving_name()
        self._show_recognition_counts([])
        self._reset_engraving_placement()
        self.report_label.setText("Create a model to run printability checks.")
        self.progress_text.setText("")
        self.plotter.clear()
        self.plotter.render()

    def _load_saved_batch(self, report, *, show):
        try:
            run = BatchRun.from_report(report)
        except (OSError, RuntimeError, ValueError, TypeError) as error:
            if show:
                QMessageBox.warning(self, "Batch report", str(error))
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
        entries = saved_batches(reports_folder(), drafts=True)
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

    def _configure_watch(self):
        try:
            config = self.watch_queue.configuration(with_destination=True)
            settings = ModelSettings(**config[1]) if config else self._settings(batch=True)
        except Exception as error:
            QMessageBox.warning(self, "Folder watch", str(error))
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("Watch settings / הגדרות מעקב")
        dialog.resize(640, 650)
        layout = QVBoxLayout(dialog)
        paths = QFormLayout()
        layout.addLayout(paths)

        def directory_field(label, initial):
            row = QHBoxLayout()
            field = QLineEdit(str(initial))
            browse = QPushButton("Browse…")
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
        layout.addWidget(QLabel("הגדרות עיבוד לקבצים הבאים שייכנסו לתור"))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        panel = QWidget()
        form = QFormLayout(panel)
        scroll.setWidget(panel)
        layout.addWidget(scroll)
        fields = {}
        choices = {"model_type": ["Full Base", "Horseshoe", "Hollow"], "engraving_side": ["both", "left", "right"]}
        optional = {"model_height_mm", "trim_height_mm", "gingival_margin_mm", "engraving_height_mm"}
        for key, value in asdict(settings).items():
            if key in {"source_is_oriented", "local_margin_edits", "local_tooth_edits", "local_cut_strokes"}:
                continue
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
                    field.setPlaceholderText("Default")
            form.addRow(key.replace("_", " ").capitalize(), field)
            fields[key] = field

        copy_settings = QPushButton("Use current model settings / העתק הגדרות מהמסך הראשי")
        def copy_from_workspace():
            current = asdict(self._settings(batch=True))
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
                        values[key] = field.currentText()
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
                start_background()
            except Exception as error:
                QMessageBox.warning(dialog, "Folder watch", str(error))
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
            QMessageBox.warning(self, "Folder watch", str(error))
            return
        self.statusBar().showMessage("Folder watch stopped.")

    def _show_watch_status(self):
        try:
            config = self.watch_queue.configuration(with_destination=True)
            folder = str(config[0]) if config else "No folder configured"
        except Exception as error:
            QMessageBox.warning(self, "Folder watch", str(error))
            return
        try:
            startup = "Enabled" if startup_registered() else "Disabled"
        except OSError:
            startup = "Unable to read the Windows startup setting"
        destination = str(config[2]) if config else "—"
        QMessageBox.information(self, "Folder watch", f"Watch folder\n{folder}\n\nExport folder\n{destination}\n\nWindows sign-in startup: {startup}")

    def _resume_watch(self):
        try:
            config = self.watch_queue.configuration()
            if config:
                self.watch_queue.resume(config[0])
                self.watch_paused = False
        except Exception as error:
            QMessageBox.warning(self, "Folder watch", str(error))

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
            QMessageBox.information(self, "Build diagnostics", "Build a model first.")
            return
        report = {"models": [shareable_item(1, self.last_build_diagnostics)]}
        try:
            folder = Path(mkdtemp(prefix="Build_", dir=reports_folder()))
            path = folder / "build_diagnostics.json"
            path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
        except OSError as error:
            QMessageBox.warning(self, "Build diagnostics", str(error))

    @Slot(object, object)
    def _build_diagnostics(self, timer, error):
        self.last_build_diagnostics = BatchItem(
            str(self.source_path or ""), error=error, model_type=self.model_type.currentText(),
            elapsed_seconds=timer.elapsed_seconds, steps=timer.steps,
            recognition_triangles=recognition_triangle_counts(timer.steps),
        )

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

    def _show_catalog(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Model catalog")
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
        table.setHorizontalHeaderLabels(["Patient", "Scan date", "Jaw", "Clinic", "Processed", "Model", "Backup"])
        table.horizontalHeaderItem(1).setToolTip("היום שבו קובץ הסריקה נקלט בתיקייה. מחוץ למעקב משמש תאריך יצירת הקובץ.")
        table.horizontalHeaderItem(4).setToolTip("מועד שמירת המודל המאומת בקטלוג.")
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(table)
        buttons = QHBoxLayout()
        edit = QPushButton("Edit details…")
        open_model = QPushButton("Open model")
        restore = QPushButton("Restore STL…")
        delete = QPushButton("מחיקה מהקטלוג…")
        open_storage = QPushButton("Open storage folder")
        buttons.addWidget(open_model)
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

        def show_matches():
            rows[:] = filter_models(catalog_rows, search.text(), jaw_filter.currentData(), clinic_filter.currentData())
            model_count.setText(f"מוצגים {len(rows):,} מתוך {len(catalog_rows):,} מודלים")
            table.setRowCount(len(rows))
            for index, model in enumerate(rows):
                values = [model[key] or "" for key in ("patient", "scan_date", "jaw", "clinic", "processed_at", "model_type")]
                values.append(f"{model['packed_size'] / 1e6:.2f} MB")
                for column, value in enumerate(values):
                    table.setItem(index, column, QTableWidgetItem(value))
            if rows:
                table.selectRow(0)
            edit.setEnabled(bool(rows))
            restore.setEnabled(bool(rows))
            delete.setEnabled(bool(rows))
            open_model.setEnabled(bool(rows) and not self.busy)

        def refresh():
            catalog_rows[:] = self.catalog.models()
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

        def edit_details():
            if table.currentRow() < 0:
                return
            model = rows[table.currentRow()]
            editor = QDialog(dialog)
            editor.setWindowTitle("Catalog details")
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
            save = QPushButton("Save")
            save.clicked.connect(editor.accept)
            form.addRow(save)
            if editor.exec():
                try:
                    self.catalog.update(model["id"], patient.text(), date.text().strip() or None, jaw.currentData(), clinic.text())
                    refresh()
                except Exception as error:
                    QMessageBox.warning(dialog, "Catalog", str(error))

        def restore_stl():
            if table.currentRow() < 0:
                return
            model = rows[table.currentRow()]
            target, _ = QFileDialog.getSaveFileName(dialog, "Restore STL", model["filename"], "STL (*.stl)")
            if target:
                try:
                    self.catalog.restore(model, target)
                except Exception as error:
                    QMessageBox.warning(dialog, "Restore STL", str(error))
                else:
                    self.statusBar().showMessage(f"Restored {Path(target).name}")

        selected_model = None

        def delete_model():
            if table.currentRow() < 0:
                return
            model = rows[table.currentRow()]
            answer = QMessageBox.question(
                dialog, "מחיקה מהקטלוג",
                f"למחוק את הרשומה של {model['patient']}?\n{model['filename']}\n\n"
                "גיבוי הקטלוג יימחק אם זו הרשומה האחרונה שמשתמשת בו. "
                "קובצי המקור והייצוא יישארו במקומם.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
            )
            if answer == QMessageBox.StandardButton.Yes:
                try:
                    self.catalog.delete(model)
                except Exception as error:
                    QMessageBox.warning(dialog, "Catalog", str(error))
                refresh()

        def choose_model():
            nonlocal selected_model
            if not self.busy and table.currentRow() >= 0:
                selected_model = rows[table.currentRow()]
                dialog.accept()

        open_model.clicked.connect(choose_model)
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
            QMessageBox.warning(self, "Catalog", str(error))
            return
        if dialog.exec() and selected_model is not None:
            self.load_scan(selected_model["source"], prepared=True, catalog_entry=(self.catalog, selected_model))

    @Slot()
    def show_batch_results(self) -> None:
        run = self.batch_result
        if run is None or self.busy:
            return
        with run.lock:
            items = list(run.items)
            prepared = run.prepared_items
            browsable = run.browsable_items
        ready = [item for item in prepared if not item.review and not item.exported]
        review = [item for item in prepared if item.review]
        rebuilding = self.retry_batch_entry[1] if self.retry_batch_entry is not None else None
        failed = [item for item in items if item.error and item is not rebuilding]
        rebuilding_count = sum(item is rebuilding for item in items)
        box = QMessageBox(self)
        box.setWindowTitle("Batch results")
        box.setText(f"{len(ready)} ready · {len(review)} review · {len(failed)} failed · "
                    f"{sum(bool(item.exported) for item in items)} exported"
                    + (f" · {rebuilding_count} rebuilding" if rebuilding_count else ""))
        duration = f"\nBatch time: {run.elapsed_seconds:g} s" if run.elapsed_seconds is not None else ""
        box.setInformativeText(f"{run.overview_text()}\n\nReport folder\n{run.folder}\n\nExport folder\n{run.export_directory or run.folder.parent}{duration}")
        box.setDetailedText("\n".join(
            Path(item.source).name + "\n" + (item.error or "\n".join(item.notes) or "Ready")
            + (f"\nTooth recognition triangles: {format_recognition_triangles(item.completed_recognition_triangles)}"
               if item.completed_recognition_triangles else "")
            + (f"\nArchive: {item.catalog_error}" if item.catalog_error else "")
            + (f"\nTotal: {item.elapsed_seconds:g} s" if item.elapsed_seconds is not None else "")
            + "".join(f"\n  Retry: {outcome}" for outcome in item.diagnostics)
            + "".join(f"\n  {step['stage']}: {step['seconds']:g} s" for step in item.steps)
            for item in items
        ))
        export = box.addButton(f"Export {len(ready)} ready", QMessageBox.ButtonRole.AcceptRole) if ready else None
        inspect = box.addButton("Browse models and failures…", QMessageBox.ButtonRole.ActionRole) if browsable else None
        share = box.addButton("Save anonymous report…", QMessageBox.ButtonRole.ActionRole) if items else None
        open_folder = box.addButton("Open report folder", QMessageBox.ButtonRole.ActionRole)
        change_export = box.addButton("Change export folder…", QMessageBox.ButtonRole.ActionRole)
        unarchived = [item for item in prepared if not item.review and item.catalog_id is None]
        archive = box.addButton("Archive ready models", QMessageBox.ButtonRole.ActionRole) if unarchived else None
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()
        chosen = box.clickedButton()
        if chosen is change_export:
            folder = QFileDialog.getExistingDirectory(self, "Export folder for this Batch",
                                                      str(run.export_directory or run.folder.parent))
            if folder:
                try:
                    run.set_export_directory(folder)
                except (OSError, ValueError) as error:
                    QMessageBox.warning(self, "Batch export", str(error))
                else:
                    self.statusBar().showMessage(f"Batch export folder: {folder}")
            if self.batch_result is run:
                QTimer.singleShot(0, self.show_batch_results)
            return
        if chosen is open_folder:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(run.folder)))
            return
        if chosen is not None and chosen is share:
            try:
                (run.folder / "batch_diagnostics.json").write_text(
                    json.dumps(run.share_report(), ensure_ascii=False, indent=2), encoding="utf-8",
                )
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(run.folder)))
            except OSError as error:
                QMessageBox.warning(self, "Batch report", str(error))
            return
        if chosen is not None and chosen is archive:
            for item in unarchived:
                self._queue_archive(item, path=run.folder / item.artifact, run=run)
            self.statusBar().showMessage(f"Archiving {len(unarchived)} validated models.")
            return
        if chosen is not None and chosen is export:
            try:
                count, errors = run.export_ready()
            except OSError as exc:
                QMessageBox.critical(self, "Batch export", str(exc))
            else:
                if errors:
                    QMessageBox.warning(self, "Batch export", f"Exported {count}.\n" + "\n".join(errors))
                else:
                    self.statusBar().showMessage(f"Exported {count} STL files to {run.export_directory or run.folder.parent}")
                self._update_batch_navigation()
        elif chosen is not None and chosen is inspect:
            dialog = QDialog(self)
            dialog.setWindowTitle("Batch models")
            layout = QVBoxLayout(dialog)
            layout.addWidget(QLabel("Double-click a model to open it. Stage times are in seconds."))
            only_exceptions = QCheckBox("חריגים בלבד", dialog)
            only_exceptions.setChecked(self.batch_exceptions.isChecked())
            layout.addWidget(only_exceptions)
            table = QTableWidget(len(browsable), 10)
            table.setHorizontalHeaderLabels(["File", "Status", "Recognition", "Cut", "Base", "Hollow",
                                             "Engraving", "Other", "Total", "Failure / review notes"])
            table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
            for row, item in enumerate(browsable):
                totals = item.stage_totals
                cells = [Path(item.source).name, self._batch_item_status(item),
                         *(f"{totals[group]:.1f}" if group in totals else "—"
                           for group in ("Recognition", "Cut", "Base", "Hollow", "Engraving", "Other")),
                         f"{item.elapsed_seconds:.1f}" if item.elapsed_seconds is not None else "—",
                         item.error or "\n".join(item.notes)]
                for col, value in enumerate(cells):
                    cell = QTableWidgetItem(value.splitlines()[0] if value else "")
                    cell.setToolTip(value)
                    table.setItem(row, col, cell)
            table.resizeColumnsToContents()
            table.setColumnWidth(9, 340)
            table.selectRow(next((i for i, item in enumerate(browsable) if item.review or item.error), 0))
            table.cellDoubleClicked.connect(lambda *_: dialog.accept())
            layout.addWidget(table)
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Open | QDialogButtonBox.StandardButton.Cancel)
            buttons.accepted.connect(dialog.accept)
            buttons.rejected.connect(dialog.reject)
            layout.addWidget(buttons)
            def filter_rows(checked):
                for row, item in enumerate(browsable):
                    table.setRowHidden(row, bool(checked and not (item.review or item.error)))
                visible = [row for row in range(table.rowCount()) if not table.isRowHidden(row)]
                if visible and table.currentRow() not in visible:
                    table.selectRow(visible[0])
                buttons.button(QDialogButtonBox.StandardButton.Open).setEnabled(bool(visible))

            only_exceptions.toggled.connect(filter_rows)
            filter_rows(only_exceptions.isChecked())
            dialog.resize(1050, 460)
            if dialog.exec() and table.currentRow() >= 0:
                self.batch_exceptions.setChecked(only_exceptions.isChecked())
                self._update_batch_navigation()
                self._open_batch_model(run, browsable[table.currentRow()])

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

    def _update_batch_navigation(self) -> None:
        items, position = self._batch_model_position()
        self.batch_navigation.setVisible(bool(items))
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
                    self.stage_combo.setCurrentText("Printable model")
                return
            if self._has_unsaved_batch_edit():
                dialog = QMessageBox(self)
                dialog.setWindowTitle("Unsaved Batch edits")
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
        self.load_scan(item.source, batch_review=(run, item))

    def _save_active_batch_edit(self):
        if self.active_batch_review is None or self.busy:
            return False
        if self.pending_margin_edits or self.pending_tooth_edits or self.pending_cut_strokes:
            QMessageBox.information(self, "Batch draft", "לחץ החל תיקונים מקומיים לפני שמירת השינויים האלה במודל.")
            return False
        run, item = self.active_batch_review
        if self.failed_source_dirty and self.original_scan_mesh is not None:
            self.retry_drafts[run.folder, item.source] = (hash(self.original_scan_mesh), self.active_face_mask.copy())
            self.failed_source_dirty = False
            self.statusBar().showMessage("עריכת הסריקה נשמרה למשך ההפעלה הזו.")
        elif self.result is not None and self.result.final_mesh is not None:
            mesh = self.result.final_mesh
            try:
                stage_engraving_draft(run, item, mesh, self.engraving_sources.get(id(mesh)),
                                      notes=self.result.warnings, reuse_base=True, allow_open=True)
            except (OSError, ValueError, RuntimeError) as error:
                QMessageBox.warning(self, "Batch draft", str(error))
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
            self.stage_combo.setCurrentText("Loaded scan")
            self.stage_combo.blockSignals(False)
            self._restore_rebuild_draft()
            self.progress_text.setText("Original scan ready")
            if rebuild:
                self.create_model(batch_cut=rebuild == "batch_cut")
            return
        self._leave_printable_tools()
        self.pending_margin_edits.clear()
        self.pending_tooth_edits.clear()
        self.pending_cut_strokes.clear()
        self.failed_cut_mesh = None
        self.failed_source_dirty = False
        item = batch_review[1] if batch_review is not None else None
        if item is not None and item.error:
            self._show_batch_failure(batch_review, mesh=mesh, preview=preview)
            return
        if report is not None:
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
            self._on_complete(PipelineResult(
                stages={"Printable model": mesh}, report=report, warnings=warnings,
                review_required=item.review if item else False, engraving_source=base,
                auto_approved=item.auto_approved if item else False,
            ), archive=False)
            return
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
        self.stage_combo.addItem("Loaded scan")
        self.stage_combo.setEnabled(True)
        self.report_label.setText("Create a model to run printability checks.")
        self._display_mesh(mesh, "Loaded scan")
        self._set_busy(False)
        self.progress_text.setText("Scan ready")
        self.statusBar().showMessage(
            f"Loaded {path.name if path else 'scan'}"
        )

    @Slot(str)
    def _on_load_failed(self, error: str) -> None:
        if self.pending_batch_review is not None and self.pending_batch_review[1].error:
            batch_review, self.pending_batch_review = self.pending_batch_review, None
            self.pending_source_path = None
            self._show_batch_failure(batch_review, preview_error=error)
            return
        if self.loading_review_source:
            self.loading_review_source = False
            self.build_after_source_load = False
            self.stage_combo.setCurrentText("Last completed cut" if self.failed_cut_mesh is not None else "Printable model")
        self._set_busy(False)
        self.progress_text.setText("Load failed")
        self.statusBar().showMessage("Could not open scan")
        self.pending_source_path = None
        self.pending_batch_review = None
        QMessageBox.critical(self, "Could not open scan", error)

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
        self.stage_combo.addItem("Loaded scan")
        if mesh is not None and label != "Loaded scan":
            self.stage_combo.addItem(label)
        self.stage_combo.setCurrentText(label)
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
        self.progress_text.setText("Batch build failed")
        location = f"\n\nMagenta marker: {item.failure_location_reason}" if item.failure_location_reason else ""
        self.report_label.setText(item.error + location + (f"\n\nPreview unavailable: {preview_error}" if preview_error else ""))
        self.statusBar().showMessage("Batch build failed · see Model Check for the reason")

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
        original_hash, mask = draft
        if hash(self.source_mesh) != original_hash:
            self.retry_drafts.pop((run.folder, item.source), None)
            return
        self.active_face_mask = mask.copy()
        self._commit_manual_mesh()
    def _settings(self, *, batch=False) -> ModelSettings:
        return ModelSettings(
            model_type=self.model_type.currentText(),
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
        self.retry_steps = []
        cut_edit = bool(margin_edits or tooth_edits or cut_strokes or batch_cut)
        if self.retry_batch_entry is None and not cut_edit:
            self.active_batch_review = None
        elif self.retry_batch_entry is not None:
            run, item = self.retry_batch_entry
            key = run.folder, item.source
            if self.failed_source_dirty:
                self.retry_drafts[key] = (hash(self.original_scan_mesh), self.active_face_mask.copy())
            else:
                self.retry_drafts.pop(key, None)
        self.process_preview_views.clear()
        for name in ("Detected teeth", "Cut comparison"):
            index = self.stage_combo.findText(name)
            if index >= 0:
                self.stage_combo.removeItem(index)
        settings = self._settings()
        if batch_cut:
            stored = self.active_batch_review[0].settings
            if stored:
                settings = ModelSettings(**stored)
            settings = replace(settings, source_is_oriented=False)
        saved_recognition = None
        if margin_edits or tooth_edits or cut_strokes:
            previous = self.result.margin_edit_settings
            settings = replace(previous, local_margin_edits=(*previous.local_margin_edits, *margin_edits),
                               local_tooth_edits=(*previous.local_tooth_edits, *tooth_edits),
                               local_cut_strokes=(*previous.local_cut_strokes, *cut_strokes))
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
        self.worker.moveToThread(self.worker_thread)
        self.worker.saved_recognition = saved_recognition
        if saved_recognition is not None:
            self.worker.previous_cut = self.result
        if self.result is not None and self.result.final_mesh is not None:
            self.worker.attached_crowns = tuple(self.result.final_mesh.metadata.get("attached_crowns", ()))
        self.worker_thread.started.connect(self.worker.run)
        if self.retry_batch_entry is None:
            self.worker.progress.connect(self._on_progress)
            self.worker.diagnostics.connect(self._build_diagnostics)
            self.worker.process_preview.connect(self._on_process_preview)
            self.worker.complete.connect(self._on_complete)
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
        self.busy = busy
        self._update_batch_actions()
        self._update_batch_navigation()
        self.open_button.setEnabled(not busy)
        self.open_printable_button.setEnabled(not busy)
        self._update_create_button()
        failed = self.active_batch_review and self.active_batch_review[1].error
        self.create_button.setText("Rebuild repaired scan" if failed else "Create printable model")
        open_draft = self._has_open_printable_draft()
        can_export = not busy and self.result is not None and not self.result.review_required and not open_draft
        self.export_button.setEnabled(can_export)
        pending_engraving = bool(self.active_batch_review and self.active_batch_review[1].engraving_base)
        self.approve_cut_button.setText(
            "Approve model / אשר מודל" if pending_engraving else "Approve automatic cut / אשר חיתוך אוטומטי"
        )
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

    def _show_recognition_counts(self, counts):
        self.recognition_counts = list(counts)
        self.recognition_triangle_label.setText(
            f"{format_recognition_triangles(counts)} triangles" if counts else "—"
        )

    def _show_recognition_progress(self, message):
        count = recognition_triangle_count(message)
        if count is not None and count not in self.recognition_counts:
            self._show_recognition_counts([*self.recognition_counts, count])

    @Slot(str, object, object)
    def _on_process_preview(
        self, name: str, surface: pv.PolyData, outline: pv.PolyData | None
    ) -> None:
        self.process_preview_views[name] = (surface, outline)
        show_current = self.stage_combo.currentText() == name
        if self.stage_combo.findText(name) < 0:
            self.stage_combo.addItem(name)
        self.stage_combo.setEnabled(True)
        if show_current:
            self.show_stage(name)
        else:
            self.stage_combo.setCurrentText(name)

    @Slot(object)
    def _on_complete(self, result: PipelineResult, *, archive=True) -> None:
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
        if result.engraving_source is not None:
            self.engraving_sources[id(result.final_mesh)] = result.engraving_source
            if archive and self.staged_review_mesh is not result.final_mesh:
                self._stage_engraving_review(result.final_mesh, result.engraving_source)
        elif archive and self.active_batch_review is None and any(
            message.startswith("Name engraving — ") for message in result.diagnostics
        ):
            # Keep the finished base as a reopenable draft for an engraving-only retry.
            self._stage_engraving_review(result.final_mesh, result.final_mesh)
        self.printable_baseline = result.final_mesh, result.report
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
            self.stage_combo.addItem("Loaded scan")
        for name in result.stages:
            if name == "Trimmed":
                self.stage_combo.addItems(list(self.process_preview_views))
            self.stage_combo.addItem(name)
        stage = "Printable model"
        if result.review_required and not (engraved or engraving_error):
            if "Cut comparison" in self.process_preview_views:
                stage = "Cut comparison"
            elif "Trimmed" in result.stages:
                stage = "Trimmed"
        self.stage_combo.setCurrentText(stage)
        self.stage_combo.setEnabled(True)
        self.stage_combo.blockSignals(False)
        self.show_stage(stage)
        self._show_report(result.report, result.warnings)
        if self.active_batch_review is None and self.last_build_diagnostics is not None:
            self.last_build_diagnostics.notes = list(result.warnings)
            self.last_build_diagnostics.review = result.review_required
            self.last_build_diagnostics.diagnostics = list(result.diagnostics)
        self.statusBar().showMessage(self.progress_text.text())
        if archive:
            self._archive_standalone_result()

    @Slot()
    def _build_thread_finished(self):
        self.worker_thread = None
        self.worker = None
        self._update_create_button()
        self._update_reuse_recognition_control()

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
                    QMessageBox.warning(self, "Batch review", str(exc))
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
            self._set_busy(False)
            self.progress_text.setText("Approved")
            self.stage_combo.setCurrentText("Printable model")
            self.statusBar().showMessage("Automatic cut approved")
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
                if self.stage_combo.findText("Last completed cut") < 0:
                    self.stage_combo.addItem("Last completed cut")
            self.stage_combo.setCurrentText("Loaded scan")
            self.progress_text.setText("Rebuild failed")
            self.report_label.setText(error)
            self._update_edit_controls()
        self._update_batch_navigation()
        self.statusBar().showMessage(f"Rebuild failed · {Path(item.source).name} · See Batch results", 10000)

    @Slot(str)
    def _on_failed(self, error: str) -> None:
        last_step = self.progress_text.text()
        self._set_busy(False)
        self.progress_text.setText("Build failed")
        self.statusBar().showMessage("Could not create model")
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
        target = self._printable_target()
        if target is None or self.busy:
            return
        if self._tooth_editor is not None:
            self._tooth_editor.raise_()
            return
        self._tooth_pick = None
        self.plotter.remove_actor("tooth_anchors")
        library = Path(__file__).resolve().parents[1] / "Tooth Library STL"
        if not library.is_dir():
            folder = QFileDialog.getExistingDirectory(self, "Choose Tooth Library STL folder")
            if not folder:
                return
            library = Path(folder)
        paths = sorted(library.glob("*/*.stl"))
        if not paths:
            QMessageBox.warning(self, "Tooth library", "No STL crowns were found in the library subfolders.")
            return
        names = [f"{path.parent.name} / {path.stem}" for path in paths]
        choice, accepted = QInputDialog.getItem(self, "Tooth library", "Choose crown", names, 0, False)
        if not accepted:
            return
        from .tooth_library import load_crown

        try:
            crown = load_crown(paths[names.index(choice)])
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.warning(self, "Tooth library", str(error))
            return
        self._set_edit_tool(None)
        self.drag_engraving.setChecked(False)
        self.pick_engraving_position.setChecked(False)
        self._tooth_pick = target, crown, []
        self.statusBar().showMessage("Shift+שמאל לסימון השן הסמוכה הראשונה בצד הרווח. Shift+ימין מבטל.")

    def _remove_added_tooth(self):
        from .tooth_library import stored_crown

        mesh = self._printable_target()
        if mesh is None:
            return
        indices = [i for i, patch in enumerate(mesh.metadata.get("crown_overlaps", ())) if patch]
        if not indices:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Remove added tooth")
        form = QFormLayout(dialog)
        form.addRow(QLabel("בחר שן. הפעולה משחזרת את המשטח המקומי כפי שהיה לפני ההוספה."))
        choices = QComboBox()
        for index in indices:
            choices.addItem(f"Added tooth {index + 1}", index)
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
            self._tooth_pick = None
            self.plotter.remove_actor("tooth_anchors")
            return
        point = self._pick_display_point(self._event_to_display(position))
        if point is None:
            return
        anchors.append(point)
        self.plotter.add_points(np.asarray(anchors), color="#32d6e5", point_size=12,
                                pickable=False, reset_camera=False, name="tooth_anchors")
        if len(anchors) == 1:
            self.statusBar().showMessage("Shift+שמאל לסימון השן הסמוכה השנייה בצד הרווח.")
        elif len(anchors) == 2:
            self.statusBar().showMessage("Shift+שמאל לסימון הנקודה על החניכיים שבה יישב בסיס השן.")
        else:
            self._tooth_pick = None
            self._adjust_library_tooth(target, crown, anchors)

    def _adjust_library_tooth(self, target, crown, anchors):
        from .tooth_library import position_crown
        from .crown_gizmo import CrownGizmo

        width = np.linalg.norm((anchors[1] - anchors[0])[:2])
        if width < 0.5:
            self.plotter.remove_actor("tooth_anchors")
            QMessageBox.warning(self, "Tooth placement", "Choose two distinct points across the gap.")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Tooth placement / מיקום שן")
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._tooth_editor = dialog
        form = QFormLayout(dialog)
        mode = QComboBox()
        mode.addItems(["All", "Move", "Rotate", "Scale", "Hidden"])
        form.addRow("Gizmo", mode)
        instructions = QLabel("חצים להזזה, טבעות לסיבוב, קוביות לשינוי גודל בציר וכדור לבן לגודל אחיד.")
        instructions.setWordWrap(True)
        form.addRow(instructions)
        controls = []
        for label, value, minimum, maximum, step in (
            ("Scale (%)", np.clip(100 * width / crown.extents[0], 30, 180), 10, 250, 2),
            ("Scale X (%)", 100, 10, 250, 2), ("Scale Y (%)", 100, 10, 250, 2),
            ("Scale Z (%)", 100, 10, 250, 2),
            ("Tilt X (°)", 0, -180, 180, 5), ("Tilt Y (°)", 0, -180, 180, 5),
            ("Rotation Z (°)", 0, -180, 180, 5),
            ("Along gap (mm)", 0, -20, 20, 0.2), ("Across arch (mm)", 0, -20, 20, 0.2),
            ("Height (mm)", -0.8, -20, 20, 0.2),
        ):
            control = QDoubleSpinBox()
            control.setRange(minimum, maximum)
            control.setSingleStep(step)
            control.setValue(float(value))
            form.addRow(label, control)
            controls.append(control)

        flip = QPushButton("Flip 180°")
        mirror = QPushButton("Mirror")
        for button in (flip, mirror):
            button.setCheckable(True)
        form.addRow(flip, mirror)
        placed = actor = None

        def refresh_gizmo():
            self._crown_gizmo.mode = mode.currentText()
            self._crown_gizmo.draw()
            self.plotter.render()

        def update():
            nonlocal placed, actor
            values = [control.value() for control in controls]
            scale = values[0] * np.asarray(values[1:4]) / 10_000
            placed = position_crown(crown, anchors, scale, values[4:7], values[7:],
                                    flip=flip.isChecked(), mirror=mirror.isChecked())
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
        flip.toggled.connect(update)
        mirror.toggled.connect(update)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Attach tooth")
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
            self.plotter.remove_actor("tooth_insert_preview", render=False)
            self.plotter.remove_actor("tooth_anchors")
            if code == QDialog.DialogCode.Accepted and not self.busy and self._printable_target() is target:
                self._start_printable_edit((final, self.engraving_sources.get(id(target))),
                                           smooth=False, operation="add_tooth")

        dialog.finished.connect(finish)
        dialog.show()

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
        return pack_crowns(mesh.vertices[scores >= 0.5])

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

    def _apply_model_color(self):
        from .model_color import crown_mask, dental_rgb

        mesh = self.current_preview_mesh
        if mesh is None or self.mesh_actor is None:
            return
        mapper = self.mesh_actor.mapper
        enabled = self.color_model.isChecked() and self._has_model_color(mesh)
        if enabled:
            surface = mapper.dataset
            if "Dental RGB" not in surface.point_data:
                pts = np.asarray(surface.points)
                surface.point_data["Dental RGB"] = dental_rgb(pts, crown_mask(pts, mesh.metadata))
            mapper.SetScalarModeToUsePointFieldData()
            mapper.SelectColorArray("Dental RGB")
            mapper.SetColorModeToDirectScalars()
        mapper.SetScalarVisibility(bool(enabled))

    def _display_mesh(self, mesh: trimesh.Trimesh, name: str) -> None:
        if self._tooth_editor is not None:
            self._tooth_editor.reject()
        if name != self.current_stage_name and self.edit_tool is not None:
            self._set_edit_tool(None)
        if name != "Printable model" or self.current_preview_mesh is not mesh:
            self._leave_printable_tools()
        preserve_view = name in {"Trimmed", "Printable model"} and (
            self.current_stage_name in self.process_preview_views or self.current_stage_name == name == "Printable model"
        )
        camera = self.plotter.camera_position if preserve_view else None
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
        )
        self.mesh_actor.GetProperty().SetInterpolationToPhong()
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
            self.plotter.view_isometric()
            self.plotter.camera.zoom(1.15)
        else:
            self.plotter.camera_position = camera
        self._show_failure_markers()
        self._refresh_cut_line()
        self._draw_selection_preview()
        if self.live_engraving.isChecked():
            self._schedule_engraving_preview()
        self.plotter.render()

    def _display_process_preview(self, name: str) -> None:
        if self._tooth_editor is not None:
            self._tooth_editor.reject()
        self._leave_printable_tools()
        surface, outline = self.process_preview_views[name]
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

    @Slot()
    def export_stl(self) -> None:
        if self.busy or self.result is None or self.result.review_required:
            return
        if self._has_open_printable_draft():
            self.statusBar().showMessage("Close the holes before exporting the printable model.")
            return
        stem = f"{self.source_path.stem}_printable.stl" if self.source_path else "printable_model.stl"
        start = str((self.source_path.parent / stem) if self.source_path else stem)
        if self.active_batch_review:
            run, _ = self.active_batch_review
            start = str((run.export_directory or run.folder.parent) / stem)
        path, _ = QFileDialog.getSaveFileName(self, "Export printable model", start, "STL meshes (*.stl)")
        if not path:
            return
        try:
            DentalModelPipeline.export(self.result.final_mesh, path)
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        self.statusBar().showMessage(f"Exported {Path(path).name}")
        QMessageBox.information(self, "Export complete", f"Printable STL saved to:\n{path}")


def main() -> None:
    if sys.platform == "win32":
        from ctypes import windll

        windll.shell32.SetCurrentProcessExplicitAppUserModelID("OpenDentalTools.DentalModelBuilder")
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(str(Path(__file__).with_name("dental-model.ico"))))
    app.setApplicationName("Dental Model Builder")
    app.setOrganizationName("OpenDentalTools")
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLE)
    storage = data_root()
    storage.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(storage / "desktop.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        return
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
    WatchQueue(storage).recover()
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
