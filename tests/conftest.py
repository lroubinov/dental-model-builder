import pytest


@pytest.fixture(autouse=True)
def _isolated_failure_cases(tmp_path_factory, monkeypatch):
    """Tests must never write failed-model copies into the real local data folder."""
    from dental_model_builder import failure_cases

    root = tmp_path_factory.mktemp("failure-cases")
    monkeypatch.setattr(failure_cases, "failure_cases_folder", lambda *, create=True: root)


@pytest.fixture(scope="session", autouse=True)
def _widgets_application():
    """Older tests create a QGuiApplication, which cannot show widgets: always start a QApplication first."""
    from PySide6.QtWidgets import QApplication

    yield QApplication.instance() or QApplication([])
