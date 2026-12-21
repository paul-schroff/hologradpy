"""The beam profiler's dark appearance."""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Generator
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import Path

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui

# The folder of the window's style sheet and its icons.
_LOOK = Path(__file__).with_name("style")


def _dark_palette():
    """Return the window's dark palette."""
    role = QtGui.QPalette.ColorRole
    text = QtGui.QColor(230, 230, 230)
    # Qt works out the shades of the edges from the button's and the window's
    # colours.
    palette = QtGui.QPalette(
        QtGui.QColor(48, 48, 48), QtGui.QColor(30, 30, 30)
    )
    for name, colour in (
        (role.WindowText, text),
        (role.Text, text),
        (role.ButtonText, text),
        (role.ToolTipText, text),
        (role.ToolTipBase, QtGui.QColor(48, 48, 48)),
        (role.Base, QtGui.QColor(18, 18, 18)),
        (role.Highlight, QtGui.QColor(110, 110, 115)),
        (role.HighlightedText, QtGui.QColor(255, 255, 255)),
    ):
        palette.setColor(name, colour)
    greyed = QtGui.QColor(120, 120, 120)
    for name in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(QtGui.QPalette.ColorGroup.Disabled, name, greyed)
    return palette


@contextmanager
def _dark_look() -> Generator[None, None, None]:
    """Draw every window of the Qt application dark and rounded until the block
    ends.
    """
    app = pg.mkQApp()
    style = app.style()
    # A QApplication always has a style.
    assert style is not None
    style_name, palette = style.objectName(), app.palette()
    font, sheet = app.font(), app.styleSheet()
    QtCore.QDir.setSearchPaths("profiler", [str(_LOOK)])
    app.setStyle("Fusion")
    app.setPalette(_dark_palette())
    app.setFont(QtGui.QFont("Segoe UI", 9))
    app.setStyleSheet((_LOOK / "style.qss").read_text(encoding="utf-8"))
    try:
        yield
    finally:
        app.setStyleSheet(sheet)
        app.setFont(font)
        app.setStyle(style_name)
        app.setPalette(palette)


def _taskbar_icon_filter(widget):
    """Return a filter of the application's native events that sends the shown
    window ``widget`` its icon again once Windows has made its taskbar button.
    """
    # Called only on Windows.
    assert sys.platform == "win32"
    window = int(widget.winId())
    button_made = ctypes.windll.user32.RegisterWindowMessageW(
        "TaskbarButtonCreated"
    )

    class TaskbarIcon(QtCore.QAbstractNativeEventFilter):
        def nativeEventFilter(self, eventType, message):
            if eventType == b"windows_generic_MSG":
                msg = wintypes.MSG.from_address(int(message))
                if msg.message == button_made and msg.hWnd == window:
                    widget.setWindowIcon(widget.windowIcon())
            return False, 0

    return TaskbarIcon()
