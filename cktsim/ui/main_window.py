"""schemcap's editor window with the simulator built in."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDockWidget, QFileDialog, QListWidgetItem, QMenu, QMessageBox
from schemcap.core.modes import CKTSIM, GENERAL, SymbolMode
from schemcap.core.netlist import Issue, build_circuit
from schemcap.core.writers import TemplateError, get_writer
from schemcap.ui.main_window import APP_NAME as EDITOR_NAME
from schemcap.ui.main_window import MainWindow
from schemcap.ui.scene import PLACE

from ..core.analysis import simulate
from ..core.devices import PARTS
from ..core.errors import Cancelled, SimulationError
from ..core.expressions import ExpressionError
from ..core.mega import meg_directives, meg_props
from ..core.parameters import BRACES, Parameters
from ..core.port_numbers import follow_references, match_number, references
from ..core.spice_out import with_ideal_lines
from ..library import add_symbols
from .common import ABOUT, APP_NAME, Progress
from .netlist_window import FILE_FILTER as NETLIST_FILTER
from .netlist_window import is_netlist, show_netlist
from .node_names import NodeNames
from .results import ResultsPanel


class SimulatorWindow(MainWindow):
    MODE_KEY = "cktsim/symbolMode"  # the settings are shared with schemcap, which has its own choice
    DEFAULT_MODE = CKTSIM.id
    NODE_NAMES_KEY = "cktsim/nodeNames"

    def __init__(self, library, path: str | None = None, **kwargs):
        super().__init__(add_symbols(library), path, **kwargs)
        self.results = ResultsPanel()
        self.results_dock = self._add_dock("Results", self.results, Qt.BottomDockWidgetArea)
        self.tabifyDockWidget(self.issues_dock, self.results_dock)  # side by side, the plots would be too narrow
        self.results_dock.hide()
        self.act_simulate.setStatusTip("Run the analysis in the Simulation panel and plot the results")
        self.act_sim_python.setVisible(False)  # schemcap's setting for its external simulator
        self.act_open_netlist = self._action("Open SPICE &Netlist…", self.open_netlist, "Ctrl+Shift+O",
                                             "Simulate a .cir file directly, in a window of its own")
        self.recent_menu.parentWidget().insertAction(self.recent_menu.menuAction(), self.act_open_netlist)
        self.node_names = NodeNames(self.scene)
        self.act_node_names = self._action("&Node Names", self.show_node_names, "N",
                                           "Show the netlist's node names on the schematic", checkable=True)
        view_menu = next(m for m in self.menuBar().findChildren(QMenu) if self.act_fit in m.actions())
        panels = self.findChild(QDockWidget, "Symbols").toggleViewAction()
        view_menu.insertAction(panels, self.act_node_names)
        view_menu.insertSeparator(panels)
        self.act_node_names.setChecked(self.settings.value(self.NODE_NAMES_KEY, False, type=bool))
        self.node_names.set_on(self.act_node_names.isChecked())
        self._number_rf_ports()
        self._allow_expressions()

    def show_node_names(self, on: bool) -> None:
        """Draw the names that the netlist and the results use, on screen and in exported images."""
        self.node_names.set_on(on)
        self.settings.setValue(self.NODE_NAMES_KEY, on)

    def open_netlist(self) -> None:
        start = str(Path(self.doc.path).parent) if self.doc.path else self.settings.value("lastDir", str(Path.home()))
        path, _ = QFileDialog.getOpenFileName(self, "Open SPICE Netlist", start, NETLIST_FILTER)
        if path:
            show_netlist(path)

    def open_path(self, path: str) -> bool:
        """A netlist chosen in the Open window gets its own window, and the schematic stays."""
        return show_netlist(path) is not None if is_netlist(path) else super().open_path(path)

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

    def _allow_expressions(self) -> None:
        """An expression such as {Ra} is not marked as a mistake while it is typed; Run Checks says if it cannot be used."""
        validate = self.props._validate
        self.props._validate = lambda box, text: validate(box, BRACES.sub("1", text))

    def run_checks(self) -> list:
        """schemcap's checks, with the values of expressions in their places."""
        drawn, found, parts = self.doc.schematic, [], {}
        try:
            parameters = Parameters(drawn.directives)
        except SimulationError as exc:
            found.append(Issue("error", str(exc)))
            parameters = None
        for comp in drawn.components.values():
            try:
                props = parameters.props(comp.props) if parameters else {k: BRACES.sub("1", v) for k, v in comp.props.items()}
            except ExpressionError as exc:
                found.append(Issue("error", f"{comp.refdes}: {exc}.", (comp.x, comp.y), (comp.id,)))
                props = {k: BRACES.sub("1", v) for k, v in comp.props.items()}
            parts[comp.id] = replace(comp, props=props)
        self.doc.schematic = replace(drawn, components=parts)
        try:
            issues = super().run_checks()
        finally:
            self.doc.schematic = drawn
        if found and not issues:
            self.issues.clear()  # it says that there are no problems
        for row, issue in enumerate(found):
            item = QListWidgetItem("⛔ " + issue.message)
            item.setData(Qt.UserRole, (issue.location, issue.item_ids))
            self.issues.insertItem(row, item)
        return found + issues

    def _netlist_text(self, writer_id: str) -> str | None:
        """Shown and exported netlists say Meg, because M is milli to every program that reads them."""
        drawn = self.doc.schematic
        self.doc.schematic = replace(drawn, directives=meg_directives(drawn.directives), components={
            i: replace(c, props=meg_props(c.props)) for i, c in drawn.components.items()})
        try:
            if writer_id != "spice":
                return super()._netlist_text(writer_id)
            return get_writer(writer_id).write(with_ideal_lines(build_circuit(self.doc.schematic, self.library)))
        except TemplateError as exc:
            QMessageBox.critical(self, APP_NAME, f"Netlist error: {exc}")
            return None
        finally:
            self.doc.schematic = drawn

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
        QMessageBox.about(self, f"About {APP_NAME}", ABOUT)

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
            with Progress(self) as progress:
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
