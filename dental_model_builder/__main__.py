import sys

if __name__ == "__main__":
    # Show the splash screen before the heavy imports, so the user sees progress from the first moment.
    from PySide6.QtWidgets import QApplication

    from . import __version__
    from .splash import StartupSplash

    application = QApplication(sys.argv)
    background = "--background" in sys.argv
    splash = None if background else StartupSplash(__version__)
    if splash is not None:
        splash.start()

    class _Quiet:
        def update_status(self, *_args):
            pass

    if splash is None:
        splash = _Quiet()
    splash.update_status("Loading the 3D engine…", 10)
    from . import pipeline  # noqa: F401  (numpy, trimesh and the model builder)

    splash.update_status("Loading the interface…", 35)
    from .gui import main

    main(application, None if background else splash, background=background)
