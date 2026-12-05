"""Vector icons for the mesh editing dock."""

from PySide6.QtCore import QPointF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QToolButton


_tooth = ((8, 11), (6, 8), (6, 5), (8, 3), (12, 4), (15, 3), (18, 5),
          (18, 8), (16, 11), (15, 17), (13, 17), (12, 13), (11, 17), (9, 17), (8, 11))
_icons = {
    "brush": (((4, 21), (5, 16), (9, 14), (12, 17), (10, 20), (4, 21)),
              ((9, 14), (18, 4), (21, 4), (21, 7), (12, 17))),
    "lasso": (((8, 17), (4, 14), (4, 9), (8, 5), (15, 5), (20, 8), (20, 13), (16, 16),
               (10, 16), (7, 19), (9, 21), (12, 20)),),
    "clear": (((5, 5), (9, 5)), ((5, 5), (5, 9)), ((15, 5), (19, 5), (19, 9)),
              ((5, 15), (5, 19), (9, 19)), ((15, 19), (19, 19), (19, 15)), ((9, 15), (15, 9))),
    "smooth": (((3, 15), (6, 14), (9, 10), (12, 8), (15, 8), (18, 10), (21, 10)),
               ((3, 19), (8, 18), (12, 14), (16, 13), (21, 13))),
    "add": (((4, 18), (4, 9), (12, 5), (20, 9), (20, 18), (12, 22), (4, 18)),
            ((4, 9), (12, 13), (20, 9)), ((12, 13), (12, 22)), ((12, 1), (12, 8)), ((8, 4), (16, 4))),
    "cut": (((5, 7), (19, 7)), ((9, 7), (9, 4), (15, 4), (15, 7)),
            ((7, 7), (8, 20), (16, 20), (17, 7)), ((10, 10), (11, 17)), ((14, 10), (13, 17))),
    "cut_fill": (((5, 7), (19, 7)), ((7, 7), (8, 20), (16, 20), (17, 7)),
                ((9, 7), (9, 4), (15, 4), (15, 7)), ((9, 13), (11, 15), (15, 11))),
    "hole": (((8, 4), (16, 4), (20, 8), (20, 16), (16, 20), (8, 20), (4, 16), (4, 8), (8, 4)),
             ((8, 12), (11, 15), (16, 9))),
    "islands": (((3, 5), (10, 3), (15, 8), (12, 14), (5, 14), (3, 5)),
                ((16, 16), (22, 22)), ((22, 16), (16, 22))),
    "bracket": (((5, 8), (9, 8), (9, 5), (15, 5), (15, 8), (19, 8), (19, 16), (15, 16), (15, 19),
                 (9, 19), (9, 16), (5, 16), (5, 8)), ((5, 12), (19, 12))),
    "tooth_add": (_tooth, ((17, 19), (23, 19)), ((20, 16), (20, 22))),
    "tooth_remove": (_tooth, ((17, 19), (23, 19))),
    "support": (((4, 20), (20, 20), (18, 16), (6, 16), (4, 20)),
                ((7, 16), (8, 9), (11, 4), (14, 4), (16, 9), (17, 16))),
    "undo": (((9, 6), (4, 11), (9, 15)), ((4, 11), (15, 11), (19, 13), (20, 17), (18, 20))),
    "redo": (((15, 6), (20, 11), (15, 15)), ((20, 11), (9, 11), (5, 13), (4, 17), (6, 20))),
    "reset": (((5, 10), (6, 6), (10, 4), (15, 4), (19, 7), (20, 12), (19, 17),
               (15, 20), (10, 20), (6, 17)), ((4, 5), (5, 10), (10, 9))),
}


def mesh_tool_button(text, symbol):
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setWindow(0, 0, 28, 28)
    painter.translate(2, 2)
    painter.setPen(QPen(QColor("#e2e7ed"), 1.65, Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    for stroke in _icons[symbol]:
        painter.drawPolyline(QPolygonF([QPointF(*point) for point in stroke]))
    painter.end()
    button = QToolButton()
    button.setObjectName("mesh_tool")
    button.setText(text)
    button.setToolTip(text)
    button.setAccessibleName(text)
    button.setIcon(QIcon(pixmap))
    button.setIconSize(QSize(25, 25))
    button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
    return button
