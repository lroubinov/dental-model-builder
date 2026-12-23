"""Explain a failed Batch model in plain language, with a picture of the place and a printable report."""
from __future__ import annotations

import html
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from . import __version__
from .help_texts import FAILURE_CAUSES, FAILURE_REPORT

# The first matching pattern wins, so specific messages come before general ones.
CAUSE_PATTERNS = (
    ("engraving", r"engraving"),
    ("recognition", r"tooth recognition|segmentation|distinguish a tooth|unmarked tooth"),
    ("fragment", r"separated from the main scan|separated a protected tooth"),
    ("hole", r"unexpected scan opening"),
    ("fold", r"overlaps itself when projected|seam|crossed|cut boundary is interrupted|cut edge"),
    ("cavity", r"hollow|cavity|openings at the base"),
    ("closed", r"closure validation|closed volume|watertight|did not preserve"),
    ("storage", r"could not save|access is denied|permission|no such file|failed to open|archive"),
)


def open_failures(run, rebuilding=None):
    """Models of this Batch that still have a failure. A successful rebuild clears it."""
    with run.lock:
        return [item for item in run.items if item.error and item is not rebuilding]


def case_folder(run, item):
    """The saved diagnosis copy of the model when there is one, otherwise the Batch folder."""
    for line in reversed(item.diagnostics):
        saved = re.match(r"Saved for diagnosis: (.+)", line)
        if saved and Path(saved[1]).is_dir():
            return Path(saved[1])
    return run.folder


def item_report(run, item):
    """The facts about a failed Batch model that the explanation needs."""
    saved_at = datetime.fromtimestamp(run.started_at).isoformat() if run.started_at else None
    return {"app_version": __version__, "saved_at": saved_at, "failure": item.error,
            "source_scan": {"name": Path(item.source).name}, "failure_points": item.failure_points,
            "failure_tooth": item.failure_tooth, "files": {"diagnostic_last_cut": item.failure_preview}}


def build_report(source, error, failure=None):
    """The same facts for a single build outside Batch. The cut stays in memory under "mesh"."""
    points = getattr(failure, "diagnostic_points", None)
    return {"app_version": __version__, "saved_at": datetime.now().isoformat(), "failure": str(error),
            "source_scan": {"name": Path(source).name}, "failure_points": [] if points is None else np.asarray(points).tolist(),
            "failure_tooth": getattr(failure, "diagnostic_tooth", None), "mesh": getattr(failure, "diagnostic_mesh", None)}


def failure_cause(report):
    """The cause named by the largest number of attempts; ties go to the last attempt."""
    text = str(report.get("failure") or "")
    lines = [line for line in text.splitlines() if line.startswith("•")] or [text]
    found = [next((name for name, pattern in CAUSE_PATTERNS if re.search(pattern, line, re.I)), "other") for line in lines]
    return max(reversed(found), key=found.count)


def _title(report):
    return Path(str((report.get("source_scan") or {}).get("name") or "?")).stem


def _saved_at(report):
    try:
        return datetime.fromisoformat(str(report.get("saved_at"))).strftime("%d.%m.%Y %H:%M")
    except ValueError:
        return ""


def case_title(report):
    return _title(report)


def report_html(report, language="en", *, image=None):
    """The report as simple HTML that both the window and the PDF can show."""
    language = "he" if language == "he" else "en"
    words, cause = FAILURE_REPORT[language], FAILURE_CAUSES[language][failure_cause(report)]
    side = ' dir="rtl" align="right"' if language == "he" else ""
    failure = str(report.get("failure") or "")
    attempts = max(1, sum(line.startswith("•") for line in failure.splitlines()))
    tooth = report.get("failure_tooth")
    parts = [f"<h2{side}>{html.escape(_title(report))}</h2>",
             *([f"<p{side}>{words['saved']}: {html.escape(_saved_at(report))}</p>"] if _saved_at(report) else []),
             f"<h3{side}>{words['what']}</h3><p{side}>{cause[0]}</p>"]
    if tooth:
        parts.append(f"<p{side}><b>{words['tooth']}: {int(tooth)}</b></p>")
    parts.append(f"<p{side}>{words['attempts']}: {attempts}</p>")
    if image:
        parts.append(f'<p align="center"><img src="{html.escape(str(image))}" width="440"></p><p{side}>{words["picture"]}</p>')
    else:
        parts.append(f"<p{side}>{words['no_picture']}</p>")
    parts.append(f"<h3{side}>{words['todo']}</h3><p{side}>{cause[1]}</p>")
    details = "<br>".join(html.escape(line) for line in failure.splitlines())
    parts.append(f'<h3{side}>{words["details"]}</h3><p dir="ltr" align="left"><small>{details}<br>'
                 f'Dental Model Builder {html.escape(str(report.get("app_version") or ""))}</small></p>')
    return "".join(parts)


def failure_picture(folder, report, *, size=620):
    """Top view of the last cut with a red ring at the failure, as an RGB array, or None without a location.

    Drawn without OpenGL so it cannot disturb the open 3D view.
    """
    import trimesh

    points = np.asarray(report.get("failure_points") or [], dtype=float)
    if points.ndim != 2 or points.shape[1:] != (3,) or not np.isfinite(points).all():
        return None
    mesh = report.get("mesh")
    if mesh is None:
        relative = (report.get("files") or {}).get("diagnostic_last_cut")
        if not relative or not (Path(folder) / relative).is_file():
            return None
        mesh = trimesh.load_mesh(Path(folder) / relative)
    triangles, normals = np.asarray(mesh.triangles), np.asarray(mesh.face_normals)
    low, high = mesh.bounds
    scale = (size - 60) / float(max(high[:2] - low[:2]))
    middle = (low + high)[:2] / 2

    def pixels(xy):
        return (xy - middle) * (scale, -scale) + size / 2

    # Several samples per triangle leave no gaps at this size.
    weights = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]], dtype=float)
    weights /= weights.sum(axis=1, keepdims=True)
    samples = np.einsum("sw,fwc->sfc", weights, triangles).reshape(-1, 3)
    light = np.array([-0.35, 0.45, 0.82])
    shade = np.tile(0.35 + 0.65 * np.abs(normals @ light), len(weights))
    column, row = np.floor(pixels(samples[:, :2])).astype(int).T
    order = np.argsort(samples[:, 2], kind="stable")
    picture = np.full((size, size, 3), 255, dtype=np.uint8)
    colors = (shade[order, None] * (236, 222, 196)).clip(0, 255).astype(np.uint8)
    for step_x, step_y in ((1, 1), (1, 0), (0, 1), (0, 0)):
        picture[(row[order] + step_y).clip(0, size - 1), (column[order] + step_x).clip(0, size - 1)] = colors
    marked = pixels(points[:, :2])
    center = (marked.min(axis=0) + marked.max(axis=0)) / 2
    radius = max(26.0, float(np.linalg.norm(marked - center, axis=1).max()) + 12)
    grid_y, grid_x = np.mgrid[:size, :size]
    ring = np.abs(np.hypot(grid_x - center[0], grid_y - center[1]) - radius) <= 3
    picture[ring] = (225, 20, 20)
    return picture


def picture_to_image(picture):
    from PySide6.QtGui import QImage

    height, width = picture.shape[:2]
    return QImage(np.ascontiguousarray(picture).data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()


def report_document(report, language, image=None):
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QTextDocument

    document = QTextDocument()
    if image is not None:
        document.addResource(QTextDocument.ResourceType.ImageResource, QUrl("failure.png"), image)
    document.setHtml(report_html(report, language, image="failure.png" if image is not None else None))
    return document


def save_report_pdf(document, path):
    """Write the report as an A4 PDF. Raises OSError when the file cannot be written."""
    from PySide6.QtCore import QMarginsF
    from PySide6.QtGui import QPageLayout, QPageSize, QPdfWriter

    path = Path(path)
    with path.open("ab"):
        pass
    writer = QPdfWriter(str(path))
    writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    writer.setPageMargins(QMarginsF(15, 15, 15, 15), QPageLayout.Unit.Millimeter)
    document.print_(writer)
    return path
