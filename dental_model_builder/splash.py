"""Startup splash screen: the owner's artwork with a live status line and an animated progress bar."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QGuiApplication, QLinearGradient, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import QApplication, QWidget

ART = Path(__file__).with_name("assets") / "splash_art.png"
# Areas of the 1280 x 853 artwork that hold the baked-in "Initializing..." label and bar.
COVER = QRectF(84, 534, 484, 70)
BAR = QRectF(102, 586, 446, 13)
STATUS_POS = QPointF(102, 566)
VERSION_POS = QPointF(548, 566)
SCALE = 0.6  # the artwork is drawn at 60% so the splash is not oversized


def _artwork() -> QPixmap:
    pixmap = QPixmap(str(ART))
    if pixmap.isNull():
        pixmap = QPixmap(1280, 853)
        pixmap.fill(QColor("#0b1030"))
    image = pixmap.toImage()
    painter = QPainter(pixmap)
    # Repaint the baked label and bar from the background beside them so real text can replace them.
    for row in range(int(COVER.top()), int(COVER.bottom())):
        left = QColor(image.pixel(int(COVER.left() - 6), row))
        right = QColor(image.pixel(int(COVER.right() + 6), row))
        fill = QLinearGradient(COVER.left(), 0, COVER.right(), 0)
        fill.setColorAt(0, left)
        fill.setColorAt(1, right)
        painter.fillRect(QRectF(COVER.left(), row, COVER.width(), 1), fill)
    painter.end()
    return pixmap


class StartupSplash(QWidget):
    def __init__(self, version: str):
        super().__init__(None, Qt.WindowType.SplashScreen | Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.version = version
        self.art = _artwork()
        self.setFixedSize((self.art.size() * SCALE))
        self.target = 0.0
        self.shown_progress = 0.0
        self.status = "Starting…"
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            self.move(screen.availableGeometry().center() - self.rect().center())

    # --- public API -------------------------------------------------------------------------
    def start(self):
        self.show()
        self._timer.start()
        QApplication.processEvents()

    def update_status(self, text: str, percent: float):
        """Show what is being loaded and move the bar to `percent` (0-100)."""
        self.status = text
        self.target = max(self.target, min(100.0, float(percent)))
        self.update()
        QApplication.processEvents()

    def finish(self, window=None):
        self.status, self.target = "Ready", 100.0
        self.shown_progress = 100.0
        self.update()
        QApplication.processEvents()
        self._timer.stop()
        if window is not None:
            window.show()
        self.close()

    # --- drawing ----------------------------------------------------------------------------
    def _tick(self):
        # Ease toward the real progress and creep slightly past it so the bar never looks frozen.
        ceiling = min(99.0, self.target + 4.0) if self.target < 100 else 100.0
        step = (self.target - self.shown_progress) * 0.12 if self.shown_progress < self.target else 0.04
        self.shown_progress = min(ceiling, self.shown_progress + max(step, 0.0))
        self._phase = (self._phase + 0.02) % 1.0
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        self.paint_to(painter, self.shown_progress, self.status, self._phase)

    def paint_to(self, painter: QPainter, progress: float, status: str, phase: float = 0.3):
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        painter.scale(SCALE, SCALE)
        painter.drawPixmap(0, 0, self.art)
        painter.setPen(QColor("#d4d8f2"))
        painter.setFont(QFont("Segoe UI", 15))
        painter.drawText(STATUS_POS, status)
        track = QPainterPath()
        track.addRoundedRect(BAR, BAR.height() / 2, BAR.height() / 2)
        painter.fillPath(track, QColor(255, 255, 255, 38))
        filled = QRectF(BAR.left(), BAR.top(), max(BAR.height(), BAR.width() * progress / 100.0), BAR.height())
        gradient = QLinearGradient(BAR.left(), 0, BAR.right(), 0)
        gradient.setColorAt(0, QColor("#4a72f5"))
        gradient.setColorAt(1, QColor("#8a4df0"))
        fill = QPainterPath()
        fill.addRoundedRect(filled, BAR.height() / 2, BAR.height() / 2)
        painter.fillPath(fill, gradient)
        # A soft highlight sweeps along the filled part.
        painter.save()
        painter.setClipPath(fill)
        x = filled.left() + (filled.width() + 80) * phase - 80
        shine = QLinearGradient(x, 0, x + 80, 0)
        shine.setColorAt(0, QColor(255, 255, 255, 0))
        shine.setColorAt(0.5, QColor(255, 255, 255, 95))
        shine.setColorAt(1, QColor(255, 255, 255, 0))
        painter.fillRect(filled, shine)
        painter.restore()
        painter.setPen(QColor("#9aa3d6"))
        painter.setFont(QFont("Segoe UI", 11))
        painter.drawText(QRectF(VERSION_POS.x() - 140, VERSION_POS.y() - 16, 140, 22),
                         Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"Version {self.version}")

    def art_pixmap(self, width: int = 720) -> QPixmap:
        """The artwork alone (no progress label or bar), for the About window."""
        painter_pixmap = QPixmap(self.art)
        return painter_pixmap.scaledToWidth(width, Qt.TransformationMode.SmoothTransformation)

    def render_preview(self, progress: float, status: str) -> QPixmap:
        pixmap = QPixmap(self.size())
        painter = QPainter(pixmap)
        self.paint_to(painter, progress, status)
        painter.end()
        return pixmap
