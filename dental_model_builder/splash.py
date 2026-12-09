"""Startup splash artwork, drawn in code so no third-party image is used."""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap

SIZE = (720, 420)
SUMMARY = "Turns intraoral STL scans into printable dental models"
SUMMARY_HE = "הופך סריקות תוך־פה למודלים מוכנים להדפסה"


def _arch_path(center: QPointF, width: float, depth: float) -> QPainterPath:
    """A horseshoe-shaped dental arch curve."""
    path = QPainterPath()
    steps = 60
    for i in range(steps + 1):
        angle = math.pi * i / steps
        point = QPointF(center.x() - math.cos(angle) * width / 2, center.y() + math.sin(angle) * depth)
        path.moveTo(point) if i == 0 else path.lineTo(point)
    return path


def render_splash(version: str, *, size: tuple[int, int] = SIZE) -> QPixmap:
    width, height = size
    pixmap = QPixmap(width, height)
    painter = QPainter(pixmap)
    painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
    background = QLinearGradient(0, 0, width, height)
    background.setColorAt(0, QColor("#1f2a33"))
    background.setColorAt(1, QColor("#2f4650"))
    painter.fillRect(0, 0, width, height, background)

    # Concentric arches, each carrying a row of rounded "teeth".
    center = QPointF(width * 0.5, height * 0.10)
    for ring, (arch_width, depth, alpha) in enumerate(((440, 170, 255), (350, 132, 190), (260, 94, 130))):
        path = _arch_path(center, arch_width, depth)
        painter.setPen(QPen(QColor(120, 205, 200, alpha // 3), 1.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        count = 16 - ring * 3
        for i in range(count):
            t = i / (count - 1)
            angle = math.pi * t
            point = QPointF(center.x() - math.cos(angle) * arch_width / 2, center.y() + math.sin(angle) * depth)
            radius = 9.5 - ring * 1.6
            tooth = QRectF(point.x() - radius, point.y() - radius * 1.15, radius * 2, radius * 2.3)
            shade = QLinearGradient(tooth.topLeft(), tooth.bottomRight())
            shade.setColorAt(0, QColor(250, 252, 252, alpha))
            shade.setColorAt(1, QColor(176, 214, 214, alpha))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(shade))
            painter.drawRoundedRect(tooth, radius * 0.8, radius * 0.8)

    painter.setPen(QColor("#f4f8f9"))
    title = QFont("Segoe UI", 30)
    title.setWeight(QFont.Weight.DemiBold)
    painter.setFont(title)
    painter.drawText(QRectF(0, height * 0.66, width, 56), Qt.AlignmentFlag.AlignCenter, "Dental Model Builder")
    painter.setPen(QColor("#a9d6d3"))
    painter.setFont(QFont("Segoe UI", 12))
    painter.drawText(QRectF(0, height * 0.66 + 54, width, 24), Qt.AlignmentFlag.AlignCenter, SUMMARY)
    painter.drawText(QRectF(0, height * 0.66 + 78, width, 24), Qt.AlignmentFlag.AlignCenter, SUMMARY_HE)
    painter.setPen(QColor("#d6e6e5"))
    painter.setFont(QFont("Segoe UI", 10))
    painter.drawText(QRectF(0, height - 34, width - 20, 22), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                     f"Version {version}")
    painter.end()
    return pixmap
