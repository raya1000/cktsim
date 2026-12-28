"""schemcap's editor window with the simulator built in."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QElapsedTimer, Qt
from PySide6.QtWidgets import QApplication, QMessageBox, QProgressDialog
from schemcap import __version__ as editor_version
from schemcap.core.modes import CKTSIM, GENERAL, SymbolMode
from schemcap.core.netlist import build_circuit
from schemcap.ui.main_window import APP_NAME as EDITOR_NAME
from schemcap.ui.main_window import MainWindow
from schemcap.ui.scene import PLACE

from .. import __date__, __version__
from ..core.analysis import simulate
from ..core.devices import PARTS
from ..core.errors import SimulationError
from ..core.port_numbers import follow_references, match_number, references
from ..core.transient import Cancelled
from ..library import add_symbols
from .results import ResultsPanel

APP_NAME = "Circuit Simulator"


class SimulatorWindow(MainWindow):
    MODE_KEY = "cktsim/symbolMode"  # the settings are shared with schemcap, which has its own choice
    DEFAULT_MODE = CKTSIM.id

    def __init__(self, library, path: str | None = None, **kwargs):
        super().__init__(add_symbols(library), path, **kwargs)
        self.results = ResultsPanel()
        self.results_dock = self._add_dock("Results", self.results, Qt.BottomDockWidgetArea)
        self.tabifyDockWidget(self.issues_dock, self.results_dock)  # side by side, the plots would be too narrow
        self.results_dock.hide()
        self.act_simulate.setStatusTip("Run the analysis in the Simulation panel and plot the results")
        self.act_sim_python.setVisible(False)  # schemcap's setting for its external simulator
        self._number_rf_ports()

    def _number_rf_ports(self) -> None:
        """Make each RF port's number follow its reference, in every edit and in the outline shown while placing."""
        edit, update_ghost = self.doc.edit, self.scene._update_ghost

        def numbered_edit(description, fn):
            def run(sch):
                parts, before = sch.components, references(sch)
                result = fn(sch)
                if sch.components is parts:  # else a whole saved sheet was restored: keep its numbers
                    follow_references(sch, before, self.library)
                return result
            return edit(description, run)

        def numbered_ghost():
            if self.scene._ghost:
                match_number(self.scene._ghost.comp, self.library)
            update_ghost()

        self.doc.edit, self.scene._update_ghost = numbered_edit, numbered_ghost
        self.scene.modeChanged.connect(lambda mode: self.scene._update_ghost() if mode == PLACE else None)

    def symbol_modes(self) -> tuple[SymbolMode, ...]:
        """What "Symbols for" offers: the parts this version can simulate, or every symbol."""
        return SymbolMode(CKTSIM.id, CKTSIM.name, frozenset(PARTS)), GENERAL

    def setWindowTitle(self, title: str) -> None:  # noqa: N802 (Qt name)
        super().setWindowTitle(title.replace(EDITOR_NAME, APP_NAME))

    def reload_library(self) -> None:
        super().reload_library()  # reads schemcap's and the user's symbols only
        add_symbols(self.library)
        self.palette.rebuild()

    def show_about(self) -> None:
        QMessageBox.about(self, f"About {APP_NAME}", (
            f"<b>{APP_NAME} (cktsim)</b><br>Revision {__version__}<br>Revision date: {__date__}"
            f"<br>Editor: schemcap {editor_version}"
            "<p>Developed by Ray Anderson WB6TPU with assistance from Claude.ai<br>"
            "Copyright (C) 2026 Raymond E. Anderson</p>"
            "<p>Free software under the GNU GPL, version 3 or later, with no warranty.<br>"
            '<a href="https://github.com/raya1000/cktsim">Source code</a></p>'))

    def simulate(self) -> bool:
        """Replaces schemcap's Simulate (F9), which starts a separate program."""
        self.directives._apply()  # take in an .ac line typed within the last moment
        issues = self.run_checks()
        errors = [i for i in issues if i.severity == "error"]
        try:
            if errors:
                raise SimulationError("Fix these first: " + " ".join(i.message for i in errors))
            folder = Path(self.doc.path).parent if self.doc.path else None
            circuit = build_circuit(self.doc.schematic, self.library)
            with _Progress(self) as progress:
                result = simulate(circuit, folder, progress)
        except (SimulationError, Cancelled) as exc:
            self.results.show_error(str(exc) or "The simulation was stopped.")
            ok = False
        else:
            if issues:
                result.notes.insert(0, f"{len(issues)} warning{'s' * (len(issues) > 1)}: see the Checks tab.")
            self.results.show_results(result, self.doc.schematic.title)
            ok = True
        self.results_dock.show()
        self.results_dock.raise_()
        return ok


class _Progress:
    """A progress window with a Cancel button, for runs that take more than half a second."""

    def __init__(self, parent):
        self.dialog = QProgressDialog("Simulating…", "Cancel", 0, 1000, parent)
        self.dialog.setWindowModality(Qt.WindowModal)  # the schematic must not change during a run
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
