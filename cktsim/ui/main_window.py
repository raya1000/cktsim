"""schemcap's editor window with the simulator built in."""

from __future__ import annotations

from PySide6.QtCore import Qt
from schemcap.core.netlist import build_circuit
from schemcap.ui.main_window import APP_NAME as EDITOR_NAME
from schemcap.ui.main_window import MainWindow

from ..core.analysis import run_ac
from ..core.errors import SimulationError
from ..library import add_symbols
from .results import ResultsPanel

APP_NAME = "Circuit Simulator"


class SimulatorWindow(MainWindow):
    def __init__(self, library, path: str | None = None, **kwargs):
        super().__init__(add_symbols(library), path, **kwargs)
        self.results = ResultsPanel()
        self.results_dock = self._add_dock("Results", self.results, Qt.BottomDockWidgetArea)
        self.results_dock.hide()
        self.act_simulate.setStatusTip("Run the analysis in the Simulation panel and plot the results")
        self.act_sim_python.setVisible(False)  # schemcap's setting for its external simulator

    def setWindowTitle(self, title: str) -> None:  # noqa: N802 (Qt name)
        super().setWindowTitle(title.replace(EDITOR_NAME, APP_NAME))

    def reload_library(self) -> None:
        super().reload_library()  # reads schemcap's and the user's symbols only
        add_symbols(self.library)
        self.palette.rebuild()

    def simulate(self) -> bool:
        """Replaces schemcap's Simulate (F9), which starts a separate program."""
        self.directives._apply()  # take in an .ac line typed within the last moment
        errors = [i for i in self.run_checks() if i.severity == "error"]
        try:
            if errors:
                raise SimulationError("Fix these first: " + " ".join(i.message for i in errors))
            result = run_ac(build_circuit(self.doc.schematic, self.library))
        except SimulationError as exc:
            self.results.show_error(str(exc))
            ok = False
        else:
            self.results.show_result(result)
            ok = True
        self.results_dock.show()
        self.results_dock.raise_()
        return ok
