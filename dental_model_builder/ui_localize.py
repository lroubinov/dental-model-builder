"""Route the text Qt widgets show through the interface language.

Every setter below remembers the original text on the widget, so a language change can redo it. Text that has no
translation passes through unchanged.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (QAbstractButton, QCheckBox, QComboBox, QDialog, QDockWidget, QFileDialog, QFormLayout, QGroupBox, QInputDialog,
                               QLabel, QLineEdit, QMessageBox, QPushButton, QRadioButton, QStatusBar, QWidget)

from .ui_language import tr

_installed = False
SOURCE_ROLE = Qt.ItemDataRole.UserRole + 501  # the untranslated text of a combo box item
_ORIGINALS = {}
_PROPS = {"setText": "_i18n_text", "setToolTip": "_i18n_tip", "setPlaceholderText": "_i18n_hint",
          "setWindowTitle": "_i18n_title", "setTitle": "_i18n_group"}


def _wrap(cls, name):
    original = getattr(cls, name)
    prop = _PROPS[name]
    _ORIGINALS[(cls, name)] = original

    def setter(self, text, *args, **kwargs):
        if isinstance(text, str):
            text = getattr(text, "source", text)
            self.setProperty(prop, str(text))
            text = tr(text)
        return original(self, text, *args, **kwargs)

    setattr(cls, name, setter)


def _wrap_constructor(cls):
    original = cls.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if args and isinstance(args[0], str) and args[0]:
            self.setText(args[0])  # the patched setter remembers and translates it

    cls.__init__ = init


def _wrap_title_constructor(cls, method):
    original = cls.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if args and isinstance(args[0], str) and args[0]:
            getattr(self, method)(args[0])

    cls.__init__ = init


def _wrap_messages():
    for name in ("information", "warning", "critical", "question"):
        original = getattr(QMessageBox, name)

        def make(original):
            def static(parent, title, text, *args, **kwargs):
                return original(parent, tr(title), tr(text), *args, **kwargs)
            return static

        setattr(QMessageBox, name, staticmethod(make(original)))


def _wrap_combo():
    add_item = QComboBox.addItem

    def addItem(self, *args, **kwargs):
        args = list(args)
        index = 1 if args and not isinstance(args[0], str) else 0
        source = args[index] if len(args) > index and isinstance(args[index], str) else None
        source = getattr(source, "source", source)
        if source:
            args[index] = tr(source)
        add_item(self, *args, **kwargs)
        if source:
            self.setItemData(self.count() - 1, source, SOURCE_ROLE)

    def addItems(self, texts):
        for text in texts:
            self.addItem(text)

    QComboBox.addItem = addItem
    QComboBox.addItems = addItems


def source_text(combo):
    """The untranslated text of the selected combo box item."""
    return combo.itemData(combo.currentIndex(), SOURCE_ROLE) or combo.currentText()


def _wrap_dialogs():
    for cls, names, positions in ((QInputDialog, ("getItem", "getInt", "getDouble", "getText"), (1, 2)),
                                  (QFileDialog, ("getSaveFileName", "getOpenFileName", "getOpenFileNames",
                                                 "getExistingDirectory"), (1,))):
        for name in names:
            original = getattr(cls, name)

            def make(original, positions):
                def static(*args, **kwargs):
                    args = list(args)
                    for position in positions:
                        if len(args) > position and isinstance(args[position], str):
                            args[position] = tr(args[position])
                    return original(*args, **kwargs)
                return static

            setattr(cls, name, staticmethod(make(original, positions)))
    for name in ("setText", "setInformativeText", "setDetailedText"):
        original = getattr(QMessageBox, name)

        def make_text(original):
            def setter(self, text):
                return original(self, tr(text) if isinstance(text, str) else text)
            return setter

        setattr(QMessageBox, name, make_text(original))
    add_row = QFormLayout.addRow

    def addRow(self, *args):
        if args and isinstance(args[0], str) and len(args) > 1:
            args = (QLabel(args[0]), *args[1:])
        return add_row(self, *args)

    QFormLayout.addRow = addRow


def install():
    global _installed
    if _installed:
        return
    _installed = True
    for cls, names in ((QLabel, ("setText", "setToolTip")), (QAbstractButton, ("setText", "setToolTip")),
                       (QLineEdit, ("setPlaceholderText",)), (QGroupBox, ("setTitle",)),
                       (QWidget, ("setToolTip", "setWindowTitle")), (QAction, ("setText", "setToolTip"))):
        for name in names:
            if (cls, name) not in _ORIGINALS and name in cls.__dict__:
                _wrap(cls, name)
    for cls in (QLabel, QPushButton, QCheckBox, QRadioButton, QAction):
        _wrap_constructor(cls)
    _wrap_title_constructor(QDockWidget, "setWindowTitle")
    _wrap_title_constructor(QGroupBox, "setTitle")
    status = QStatusBar.showMessage

    def show_message(self, text, *args, **kwargs):
        return status(self, tr(text), *args, **kwargs)

    QStatusBar.showMessage = show_message
    _wrap_messages()
    _wrap_combo()
    _wrap_dialogs()


def retranslate(root: QWidget) -> None:
    """Re-apply the remembered original text of every widget under `root` in the current language."""
    for action in root.findChildren(QAction):
        for name, prop in (("setText", "_i18n_text"), ("setToolTip", "_i18n_tip")):
            source = action.property(prop)
            original = _ORIGINALS.get((QAction, name))
            if isinstance(source, str) and original is not None:
                original(action, tr(source))
    for combo in root.findChildren(QComboBox):
        for position in range(combo.count()):
            source = combo.itemData(position, SOURCE_ROLE)
            if isinstance(source, str):
                combo.setItemText(position, tr(source))
    for widget in [root, *root.findChildren(QWidget)]:
        for name, prop in _PROPS.items():
            source = widget.property(prop)
            original = _ORIGINALS.get((type(widget), name))
            if original is None:
                for cls in type(widget).__mro__:
                    original = _ORIGINALS.get((cls, name))
                    if original:
                        break
            if isinstance(source, str) and original is not None:
                original(widget, tr(source))
