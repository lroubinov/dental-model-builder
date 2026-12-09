import sys

if __name__ == "__main__":
    # Show the splash screen before the heavy imports, so the user sees progress from the first moment.
    from PySide6.QtWidgets import QApplication

    from . import __version__
    from .splash import StartupSplash

    application = QApplication(sys.argv)
    splash = StartupSplash(__version__)
    splash.start()
    splash.update_status("Loading the 3D engine…", 10)
    from . import pipeline  # noqa: F401  (numpy, trimesh and the model builder)

    splash.update_status("Loading the interface…", 35)
    from .gui import main

    main(application, splash)
