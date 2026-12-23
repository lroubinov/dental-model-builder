import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QPushButton

from dental_model_builder import batch, ui_language, ui_localize
from dental_model_builder.batch_results import BatchResultsDialog


@pytest.fixture(params=["he", "en"])
def language(request):
    app = QApplication.instance() or QApplication([])
    from dental_model_builder.gui import APP_STYLE

    previous = app.styleSheet()
    app.setStyleSheet(APP_STYLE)
    ui_localize.install()
    ui_language.set_language(request.param)
    yield request.param
    ui_language.set_language("en")
    app.setStyleSheet(previous)


def _dialog(tmp_path, language, **options):
    items = [batch.BatchItem("ready.stl", artifact="ready/a.stl"),
             batch.BatchItem("review.stl", artifact="review/b.stl", review=True, notes=["Check it"]),
             batch.BatchItem("failed.stl", error="The trim removed the whole scan.")]
    run = batch.BatchRun(tmp_path / ("long folder name " * 8), items, settings={"a": 1}, planned_sources=["pending.stl"])
    return BatchResultsDialog(None, run, status=lambda item: "Ready", language=language, **options)


def test_every_button_is_wide_enough_for_its_text(tmp_path, language):
    dialog = _dialog(tmp_path, language, can_resume=True)
    dialog.show()
    dialog.resize(dialog.minimumSizeHint())
    QApplication.processEvents()
    buttons = dialog.findChildren(QPushButton)
    assert len(buttons) >= 9
    for button in buttons:
        assert button.width() >= button.sizeHint().width(), button.text()
        assert button.fontMetrics().horizontalAdvance(button.text()) + 20 <= button.width(), button.text()
    dialog.close()


def test_actions_follow_the_selected_model_and_the_filter(tmp_path, language):
    dialog = _dialog(tmp_path, language)
    assert dialog.current_item().source == "review.stl" and not dialog.report_button.isEnabled()
    dialog.table.setCurrentCell(2, 0)
    assert dialog.report_button.isEnabled()
    dialog.table.setCurrentCell(0, 0)
    dialog.only_exceptions.setChecked(True)
    assert dialog.table.isRowHidden(0) and dialog.current_item().source == "review.stl"
    dialog.open_button.click()
    assert dialog.action == "open" and dialog.item.source == "review.stl"
