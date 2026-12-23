"""The Batch results window: one table of models, with the actions grouped by what they act on."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QMenu, QPlainTextEdit,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from .diagnostics import format_recognition_triangles
from .failure_report import failure_cause
from .help_texts import FAILURE_CAUSES
from .ui_language import tr

FAILED, REVIEW, DONE = QColor("#c8434a"), QColor("#b7791f"), QColor("#2f855a")


def item_details(item):
    """Everything recorded about one model, as shown in the details area."""
    lines = [Path(item.source).name, "", *(tr(line) for line in (item.error or "\n".join(item.notes) or "Ready").splitlines())]
    if item.catalog_error:
        lines.append(f"{tr('Archive error')}: {item.catalog_error}")
    lines.append("")
    if item.elapsed_seconds is not None:
        lines.append(f"{tr('Total')}: {item.elapsed_seconds:g} s")
    lines.extend(f"{tr(group)}: {seconds:.1f} s" for group, seconds in item.stage_totals.items())
    if item.completed_recognition_triangles:
        lines.append(f"{tr('Tooth recognition triangles')}: "
                     f"{format_recognition_triangles(item.completed_recognition_triangles)}")
    lines.extend(f"{tr('Retry')}: {outcome}" for outcome in item.diagnostics)
    lines.extend(f"{tr(step['stage'])}: {step['seconds']:g} s" for step in item.steps)
    return "\n".join(lines)


class BatchResultsDialog(QDialog):
    """`action` holds the chosen action after exec(), and `item` the model it applies to."""

    def __init__(self, parent, run, *, status, rebuilding=None, only_exceptions=False, can_resume=False, language="en"):
        super().__init__(parent)
        self.action = None
        self.item = None
        with run.lock:
            self.items = list(run.items)
            prepared = run.prepared_items
        ready = [item for item in prepared if not item.review and not item.exported]
        failed = [item for item in self.items if item.error and item is not rebuilding]
        self.setWindowTitle(tr("Batch results"))
        if language == "he":
            self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        summary = QHBoxLayout()
        summary.setSpacing(22)
        counts = [("Ready to export", len(ready), DONE),
                  ("Needs review", sum(item.review for item in prepared), REVIEW),
                  ("Failed", len(failed), FAILED),
                  ("Exported", sum(bool(item.exported) for item in self.items), None)]
        if rebuilding is not None and any(item is rebuilding for item in self.items):
            counts.append(("Rebuilding", 1, None))
        for name, count, color in counts:
            label = QLabel(f"{tr(name)}: {count}")
            tint = f"color: {color.name()};" if color is not None and count else ""
            label.setStyleSheet(f"font-size: 15px; font-weight: 700; {tint}")
            summary.addWidget(label)
        summary.addStretch(1)
        self.only_exceptions = QCheckBox("Only failures and reviews")
        summary.addWidget(self.only_exceptions)
        layout.addLayout(summary)

        self.table = QTableWidget(len(self.items), 4)
        self.table.setHorizontalHeaderLabels([tr(name) for name in ("File", "Status", "Seconds", "Failure / review notes")])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        for row, item in enumerate(self.items):
            notes = [tr(line) for line in (item.error or "\n".join(item.notes)).splitlines()]
            if item.error:
                notes.insert(0, FAILURE_CAUSES["he" if language == "he" else "en"][failure_cause({"failure": item.error})][0])
            values = (Path(item.source).name, tr(status(item)),
                      f"{item.elapsed_seconds:.0f}" if item.elapsed_seconds is not None else "—", notes[0] if notes else "")
            for column, value in enumerate(values):
                cell = QTableWidgetItem(value)
                cell.setToolTip("\n".join(notes) if column == 3 else value)
                if column == 1 and item is not rebuilding:
                    cell.setForeground(FAILED if item.error else REVIEW if item.review else DONE)
                self.table.setItem(row, column, cell)
        layout.addWidget(self.table, 3)

        model_row = QHBoxLayout()
        self.open_button = self._button("Open model", "open")
        self.report_button = self._button("Failure reason", "failure_report")
        self.details_button = QPushButton("Details")
        self.details_button.setCheckable(True)
        for button in (self.open_button, self.report_button, self.details_button):
            model_row.addWidget(button)
        model_row.addStretch(1)
        layout.addLayout(model_row)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.hide()
        self.details_button.toggled.connect(self.details.setVisible)
        layout.addWidget(self.details, 2)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        layout.addWidget(line)
        folders = QGridLayout()
        folders.setHorizontalSpacing(12)
        folders.setColumnStretch(1, 1)
        for row, (name, folder, text, action) in enumerate((
                ("Export folder", run.export_directory or run.folder.parent, "Change folder", "change_export"),
                ("Report folder", run.folder, "Open folder", "open_folder"))):
            folders.addWidget(QLabel(name), row, 0)
            path = QLabel()
            # Long paths keep their end, which names the folder. The tooltip shows all of it.
            path.setText(path.fontMetrics().elidedText(f"\u2066{folder}\u2069", Qt.TextElideMode.ElideMiddle, 520))
            path.setToolTip(str(folder))
            path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            folders.addWidget(path, row, 1)
            folders.addWidget(self._button(text, action), row, 2)
        layout.addLayout(folders)

        bottom = QHBoxLayout()
        self.more = QMenu(self)
        if any(not item.review and item.catalog_id is None for item in prepared):
            self.more.addAction(tr("Archive ready models"), lambda: self._finish("archive"))
        if self.items:
            self.more.addAction(tr("Save anonymous report…"), lambda: self._finish("share"))
        if self.more.actions():
            more_button = QPushButton("More actions")
            more_button.setMenu(self.more)
            bottom.addWidget(more_button)
        if can_resume:
            bottom.addWidget(self._button(f"Resume {len(run.pending_sources)} pending", "resume"))
        bottom.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        bottom.addWidget(close)
        self.export_button = None
        if ready:
            self.export_button = self._button(f"Export {len(ready)} ready", "export")
            self.export_button.setObjectName("primary")
            self.export_button.setDefault(True)
            bottom.addWidget(self.export_button)
        layout.addLayout(bottom)

        self.rebuilding = rebuilding
        self.table.currentCellChanged.connect(lambda *_: self._selection_changed())
        self.table.cellDoubleClicked.connect(lambda *_: self.open_button.isEnabled() and self._finish("open"))
        self.only_exceptions.toggled.connect(self._filter)
        self.table.setCurrentCell(next((row for row, item in enumerate(self.items) if item.error or item.review), 0), 0)
        self.only_exceptions.setChecked(only_exceptions)
        self._filter(only_exceptions)
        self.resize(940, 600)

    def showEvent(self, event):
        # The final style is known only now: no button may become narrower than its text.
        for button in self.findChildren(QPushButton):
            button.setMinimumWidth(button.sizeHint().width())
        super().showEvent(event)

    def _button(self, text, action):
        button = QPushButton(text)
        button.setAutoDefault(False)
        button.clicked.connect(lambda: self._finish(action))
        return button

    def _finish(self, action):
        self.action = action
        self.item = self.current_item()
        self.accept()

    def current_item(self):
        row = self.table.currentRow()
        return self.items[row] if 0 <= row < len(self.items) and not self.table.isRowHidden(row) else None

    def _selection_changed(self):
        item = self.current_item()
        usable = item is not None and item is not self.rebuilding
        self.open_button.setEnabled(bool(usable and (item.artifact or item.error)))
        self.report_button.setEnabled(bool(usable and item.error))
        self.details_button.setEnabled(item is not None)
        self.details.setPlainText(item_details(item) if item is not None else "")

    def _filter(self, checked):
        for row, item in enumerate(self.items):
            self.table.setRowHidden(row, bool(checked and not (item.review or item.error)))
        if self.current_item() is None:
            visible = [row for row in range(self.table.rowCount()) if not self.table.isRowHidden(row)]
            if visible:
                self.table.setCurrentCell(visible[0], 0)
        self._selection_changed()
