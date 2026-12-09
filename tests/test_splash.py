from PySide6.QtWidgets import QApplication


def test_splash_draws_status_and_progress():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    if not isinstance(app, QApplication):
        import pytest

        pytest.skip("another test already created a non-widget application")
    from dental_model_builder.splash import StartupSplash

    splash = StartupSplash("9.9.9")
    low = splash.render_preview(10, "Loading").toImage()
    high = splash.render_preview(90, "Loading").toImage()
    assert low.size() == high.size() == splash.size()
    assert low != high  # the bar fills as progress grows
    splash.update_status("Working", 40)
    assert splash.status == "Working" and splash.target == 40
    splash.update_status("Earlier", 20)
    assert splash.target == 40  # the bar never moves backwards
    splash.close()
    assert app is not None
