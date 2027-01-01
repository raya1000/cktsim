"""File > Import Design: a .schx file from the RF Filter Designer or the Diplexer, added to the open schematic."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QCheckBox, QFileDialog, QLabel, QMessageBox
from schemcap.core.model import Schematic
from schemcap.ui.main_window import FILE_FILTER

from ..core.design_import import add_design, fit, ports_of, read_design
from ..core.directives import is_directive
from ..core.errors import SimulationError
from .common import APP_NAME
from .wizard import Wizard, WizardDialog


class ImportDialog(WizardDialog):
    """A picture of the design, what will change in it, and whether its RF ports come along."""

    PREVIEW = 640, 260

    def __init__(self, design: Schematic, library, others: Schematic, parent=None):
        super().__init__("Import Design", library, others, parent)
        self.design = design
        name = QLabel(design.title)
        name.setWordWrap(True)
        self.ports = QCheckBox("Include the RF ports")
        self.ports.setToolTip("Leave them out to wire the design into a circuit that has its own ports or sources")
        self.ports.setEnabled(bool(ports_of(design, library)))
        self.ports.setChecked(self.ports.isEnabled() and not ports_of(others, library))
        self.form.addRow("Design", name)
        self.form.addRow(self.ports)
        self.ports.toggled.connect(self._update)
        self._update()

    def _update(self, *_args) -> None:
        try:
            fitted = fit(self.design, self.others, self.library, self.ports.isChecked())
        except SimulationError as exc:
            self.show_problem(str(exc))
            return
        count = sum(self.library.get(c.symbol_id).is_element and not is_directive(c, self.library)
                    for c in fitted.drawing.components.values())
        self.show_circuit(fitted.drawing, "\n".join([f"{count} parts.", *fitted.notes]))


class DesignImport(Wizard):
    NAME = "Design"
    ADD = staticmethod(add_design)

    def __init__(self, window):
        super().__init__(window, "&Import Design…", "Add a filter or diplexer design (.schx) to this schematic", "Ctrl+I")

    def start(self) -> bool:
        done = super().start()
        if done:
            self.window.results.clear()  # they are from before the design was added
        return done

    def dialog(self) -> ImportDialog | None:
        window = self.window
        window.directives._apply()  # take in a line typed within the last moment
        window.directives._timer.stop()  # while it runs, the panel would not show the design's title and model files
        start = str(Path(window.doc.path).parent) if window.doc.path else ""
        path, _ = QFileDialog.getOpenFileName(window, "Import Design", window.settings.value("importDir", start), FILE_FILTER)
        if not path:
            return None
        try:
            design = read_design(path, window.library)
        except SimulationError as exc:
            QMessageBox.critical(window, APP_NAME, str(exc))
            return None
        window.settings.setValue("importDir", str(Path(path).parent))
        window.palette.rebuild()  # the file can bring symbols along
        return ImportDialog(design, window.library, window.doc.schematic, window)
