"""App-wide click feedback: a pressed look, a short flash and a busy cursor while a click is handled."""
from PySide6.QtCore import QEvent, QObject, QTimer, Qt
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QAbstractButton, QApplication

STYLE = """
QPushButton:pressed, QPushButton#primary:pressed, QPushButton#secondary:pressed, QToolButton:pressed,
QMessageBox QPushButton:pressed { background: #0b565e; color: #ffffff; padding-top: 2px; }
QPushButton[clicked="true"], QPushButton#primary[clicked="true"], QPushButton#secondary[clicked="true"],
QToolButton[clicked="true"], QMessageBox QPushButton[clicked="true"] { background: #f2b84b; color: #17324d; }
"""


class ClickFeedback(QObject):
    """Event filter for the whole application. A click shows a brief amber flash, and the busy cursor stays
    until the click handler returns, so a long action looks like work and not like a frozen window."""

    def __init__(self, app):
        super().__init__(app)
        self._busy = False
        app.installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.MouseButtonRelease and isinstance(watched, QAbstractButton):
            if (event.button() == Qt.MouseButton.LeftButton and watched.isEnabled()
                    and watched.rect().contains(event.position().toPoint())):
                self._flash(watched)
        return False

    def _flash(self, button):
        button.setProperty("clicked", True)
        self._repolish(button)
        if not self._busy:
            self._busy = True
            QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
            QTimer.singleShot(0, self._idle)
        QTimer.singleShot(220, lambda: self._unflash(button))

    def _idle(self):
        if self._busy:
            QApplication.restoreOverrideCursor()
            self._busy = False

    def _unflash(self, button):
        try:
            button.setProperty("clicked", False)
            self._repolish(button)
        except RuntimeError:
            pass

    @staticmethod
    def _repolish(button):
        style = button.style()
        style.unpolish(button)
        style.polish(button)
        button.update()
