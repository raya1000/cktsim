"""What the schematic window and the netlist window share."""

from __future__ import annotations

from PySide6.QtCore import QElapsedTimer, QRectF, Qt
from PySide6.QtWidgets import QApplication, QProgressDialog
from schemcap import __version__ as editor_version
from schemcap.ui.items import JunctionItem, WirePreviewItem

from .. import __date__, __version__

APP_NAME = "Circuit Simulator"
WINDOW_NAME = f"{APP_NAME} {__version__}"  # what title bars show after the file name
ABOUT = (
    f"<b>{APP_NAME} (cktsim)</b><br>Revision {__version__}<br>Revision date: {__date__}"
    f"<br>Editor: schemcap {editor_version}"
    "<p>Developed by Ray Anderson WB6TPU with assistance from Claude.ai<br>"
    "Copyright (C) 2026 Raymond E. Anderson</p>"
    "<p>Free software under the GNU GPL, version 3 or later, with no warranty.<br>"
    '<a href="https://github.com/raya1000/cktsim">Source code</a></p>')


def drawn_areas(scene) -> list[QRectF]:
    """The places that the parts, wires and texts of a schematic take up."""
    return [item.sceneBoundingRect() for item in scene.items()
            if item.isVisible() and not isinstance(item, (JunctionItem, WirePreviewItem)) and not getattr(item, "ghost", False)]


class Progress:
    """A progress window with a Cancel button, for runs that take more than half a second."""

    def __init__(self, parent):
        self.dialog = QProgressDialog("Simulating…", "Cancel", 0, 1000, parent)
        self.dialog.setWindowModality(Qt.WindowModal)  # the circuit must not change during a run
        self.dialog.setMinimumDuration(500)
        self.clock = QElapsedTimer()
        self.clock.start()

    def __enter__(self):
        return self

    def __call__(self, done: float) -> bool:
        if self.clock.elapsed() > 100:
            self.clock.restart()
            self.dialog.setValue(min(999, int(1000 * done)))
            QApplication.processEvents()
        return not self.dialog.wasCanceled()

    def __exit__(self, *_exc):
        self.dialog.close()
        self.dialog.deleteLater()
