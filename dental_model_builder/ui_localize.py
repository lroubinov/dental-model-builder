"""Route the text Qt widgets show through the interface language.

Every setter below remembers the original text on the widget, so a language change can redo it. Text that has no
translation passes through unchanged.
"""
from __future__ import annotations

from PySide6.QtGui import QAction
from PySide6.QtWidgets import (QAbstractButton, QCheckBox, QDialog, QFormLayout, QGroupBox, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QRadioButton, QStatusBar, QWidget)

from .ui_language import tr

_installed = False
_ORIGINALS = {}
_PROPS = {"setText": "_i18n_text", "setToolTip": "_i18n_tip", "setPlaceholderText": "_i18n_hint",
          "setWindowTitle": "_i18n_title", "setTitle": "_i18n_group"}


def _wrap(cls, name):
    original = getattr(cls, name)
    prop = _PROPS[name]
    _ORIGINALS[(cls, name)] = original

    def setter(self, text, *args, **kwargs):
        if isinstance(text, str):
            self.setProperty(prop, text)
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


def _wrap_messages():
    for name in ("information", "warning", "critical", "question"):
        original = getattr(QMessageBox, name)

        def make(original):
            def static(parent, title, text, *args, **kwargs):
                return original(parent, tr(title), tr(text), *args, **kwargs)
            return static

        setattr(QMessageBox, name, staticmethod(make(original)))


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
    status = QStatusBar.showMessage

    def show_message(self, text, *args, **kwargs):
        return status(self, tr(text), *args, **kwargs)

    QStatusBar.showMessage = show_message
    _wrap_messages()


def retranslate(root: QWidget) -> None:
    """Re-apply the remembered original text of every widget under `root` in the current language."""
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
