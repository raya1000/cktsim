"""schemcap's editor window with the simulator built in."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDockWidget, QFileDialog, QListWidgetItem, QMenu, QMessageBox, QTabWidget, QToolBar
from schemcap.core.modes import CKTSIM, GENERAL, SymbolMode
from schemcap.core.netlist import Issue, build_circuit
from schemcap.core.refdes import annotate
from schemcap.core.writers import TemplateError, get_writer
from schemcap.ui.main_window import APP_NAME as EDITOR_NAME
from schemcap.ui.main_window import MainWindow
from schemcap.ui.scene import PLACE

from ..core.analysis import simulate
from ..core.blocks import TYPE as BLOCK
from ..core.blocks import flat, take_in_blocks, with_subcircuits
from ..core.devices import PARTS
from ..core.directives import SYMBOL as DIRECTIVE
from ..core.directives import collected, line_of, placed, problem
from ..core.errors import Cancelled, SimulationError
from ..core.expressions import ExpressionError
from ..core.mega import meg_directives, meg_props
from ..core.parameters import BRACES, Parameters
from ..core.port_numbers import follow_references, match_number, references
from ..core.spice_out import with_ideal_lines
from ..library import add_symbols
from .attenuator import AttenuatorWizard
from .blocks import Blocks
from .bom import show_bom
from .common import ABOUT, APP_NAME, WINDOW_NAME, Progress
from .design_import import DesignImport
from .directives import Directives
from .filters import FilterWizard
from .lines import LineWizard
from .netlist_window import FILE_FILTER as NETLIST_FILTER
from .netlist_window import is_netlist, show_netlist
from .node_names import NodeNames
from .results import ResultsPanel
from .standardize import choose_standard_values
from .touchstone_file import add_file_button


class SimulatorWindow(MainWindow):
    MODE_KEY = "cktsim/symbolMode"  # the settings are shared with schemcap, which has its own choice
    DEFAULT_MODE = CKTSIM.id
    NODE_NAMES_KEY = "cktsim/nodeNames"

    def __init__(self, library, path: str | None = None, **kwargs):
        super().__init__(add_symbols(library), path, **kwargs)
        self.results = ResultsPanel()
        self.pages = QTabWidget()
        self.pages.setDocumentMode(True)
        self.pages.addTab(self.takeCentralWidget(), "Schematic")  # taken first: Qt deletes one that is replaced
        self.pages.addTab(self.results, "Results")
        self.setCentralWidget(self.pages)
        self.act_simulate.setStatusTip("Run the analysis directives and plot them in the Results tab")
        self.act_sim_python.setVisible(False)  # schemcap's setting for its external simulator
        self.act_open_netlist = self._action("Open SPICE &Netlist…", self.open_netlist, "Ctrl+Shift+O",
                                             "Simulate a .cir file directly, in a window of its own")
        self.recent_menu.parentWidget().insertAction(self.recent_menu.menuAction(), self.act_open_netlist)
        self.design_import = DesignImport(self)
        self.recent_menu.parentWidget().insertAction(self.recent_menu.menuAction(), self.design_import.action)
        self.node_names = NodeNames(self.scene)
        self.act_node_names = self._action("&Node Names", self.show_node_names, "N",
                                           "Show the netlist's node names on the schematic", checkable=True)
        view_menu = next(m for m in self.menuBar().findChildren(QMenu) if self.act_fit in m.actions())
        panels = self.findChild(QDockWidget, "Symbols").toggleViewAction()
        view_menu.insertAction(panels, self.act_node_names)
        view_menu.insertSeparator(panels)
        self.act_schematic_page = self._action("&Schematic Tab", self.show_schematic, "Ctrl+1", "Show the schematic")
        self.act_results_page = self._action("&Results Tab", self.show_results, "Ctrl+2", "Show the simulation results")
        view_menu.insertActions(panels, [self.act_schematic_page, self.act_results_page])
        view_menu.insertSeparator(panels)
        self.act_node_names.setChecked(self.settings.value(self.NODE_NAMES_KEY, False, type=bool))
        self.node_names.set_on(self.act_node_names.isChecked())
        self.act_directive = self._action("&Analysis Directive…", lambda: self._choose_symbol(DIRECTIVE), "S",
                                          "Click on the schematic to add a line that says what to simulate")
        place_menu = next(m for m in self.menuBar().findChildren(QMenu) if self.act_ground in m.actions())
        place_menu.insertAction(self.act_ground, self.act_directive)
        self.findChild(QToolBar, "Main").insertAction(self.act_rotate, self.act_directive)
        self.attenuator, self.filter = AttenuatorWizard(self), FilterWizard(self)
        self.line_wizard = LineWizard(self)
        simulate_menu = next(m for m in self.menuBar().findChildren(QMenu) if self.act_simulate in m.actions())
        self.tools_menu = QMenu("&Tools", self)
        self.tools_menu.addActions([self.attenuator.action, self.filter.action, self.line_wizard.action])
        self.act_bom = self._action("&Bill of Materials…", lambda: show_bom(self), None,
                                    "List the parts with their values and references, as text or a .csv file")
        self.act_standard_values = self._action("&Standard Values…", lambda: choose_standard_values(self), None,
                                                "Round all resistors, inductors and capacitors to standard values, except those you exempt")
        self.tools_menu.addSeparator()
        self.tools_menu.addActions([self.act_standard_values, self.act_bom])
        self.menuBar().insertMenu(simulate_menu.menuAction(), self.tools_menu)
        self._number_rf_ports()
        self.placed_directives = Directives(self)
        self._allow_expressions()
        add_file_button(self.props, self.settings)
        self.blocks = Blocks(self)
        self._follow_pages()

    def show_schematic(self) -> None:
        self.pages.setCurrentWidget(self.view)

    def show_results(self) -> None:
        self.pages.setCurrentWidget(self.results)

    def _follow_pages(self) -> None:
        """Keys such as Delete and R must not change a drawing that is out of sight behind the results."""
        drawing = (self.act_cut, self.act_copy, self.act_paste, self.act_dup, self.act_delete, self.act_select_all,
                   self.act_rotate, self.act_mirror, self.act_annotate, self.act_select, self.act_wire, self.act_note, self.act_directive,
                   self.act_ground, self.act_label, self.act_resistor, self.act_capacitor, self.act_zoom_in,
                   self.act_zoom_out, self.act_fit, self.act_node_names)

        def update():
            seen = self.pages.currentWidget() is self.view
            for act in drawing:
                act.setEnabled(seen)
            self.act_edit_note.setEnabled(seen and len(self.scene.selected_ids()[2]) == 1)

        self.pages.currentChanged.connect(update)
        self.scene.selectionIdsChanged.connect(update)  # schemcap enables Edit Text for a selected comment
        replace_drawing = self.doc.replace

        def show_new_drawing(*args, **kwargs):
            replace_drawing(*args, **kwargs)
            self.results.clear()  # they belong to the old drawing
            self.show_schematic()

        self.doc.replace = show_new_drawing  # for New, Open, Open Recent, a block's circuit and a restored drawing

    def _choose_symbol(self, sid: str) -> None:
        self.show_schematic()
        super()._choose_symbol(sid)

    def _goto_issue(self, item: QListWidgetItem) -> None:
        if item.data(Qt.UserRole):
            self.show_schematic()
        super()._goto_issue(item)

    def annotate(self) -> None:
        """Without counting the directives, which have no reference."""
        changes = self.doc.edit("Annotate", lambda s: annotate(s, self.library)) or {}
        count = sum(not self.placed_directives.is_directive(cid) for cid in changes)
        self.statusBar().showMessage(f"Annotate: {count} parts renumbered", 4000)

    def _edit_component(self, cid: str) -> None:
        if self.placed_directives.is_directive(cid):
            self.placed_directives.edit(cid)
        else:
            super()._edit_component(cid)
            add_file_button(self._prop_dialog.panel, self.settings)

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
        if is_netlist(path):
            return show_netlist(path) is not None
        take_in_blocks(path, self.library)
        return super().open_path(path)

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
                if self.scene._place_symbol == DIRECTIVE:
                    self.scene._ghost.comp.refdes = ""
            update_ghost()

        self.doc.edit, self.scene._update_ghost = numbered_edit, numbered_ghost
        self.scene.modeChanged.connect(lambda mode: self.scene._update_ghost() if mode == PLACE else None)

    def _allow_expressions(self) -> None:
        """An expression such as {Ra} is not marked as a mistake while it is typed; Run Checks says if it cannot be used."""
        validate = self.props._validate
        self.props._validate = lambda box, text: validate(box, BRACES.sub("1", text))

    def run_checks(self) -> list:
        """schemcap's checks, with the values of expressions in their places."""
        whole, found, parts = self.doc.schematic, [], {}
        for comp in placed(whole, self.library):
            if wrong := problem(line_of(comp)):
                found.append(Issue("error", wrong, (comp.x, comp.y), (comp.id,)))
        drawn = collected(whole, self.library, [i for issue in found for i in issue.item_ids])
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
            self.doc.schematic = whole
        if found and not issues:
            self.issues.clear()  # it says that there are no problems
        for row, issue in enumerate(found):
            item = QListWidgetItem("⛔ " + issue.message)
            item.setData(Qt.UserRole, (issue.location, issue.item_ids))
            self.issues.insertItem(row, item)
        return found + issues

    def _netlist_text(self, writer_id: str) -> str | None:
        """Shown and exported netlists say Meg, because M is milli to every program that reads them."""
        whole = self.doc.schematic
        drawn = collected(whole, self.library)
        self.doc.schematic = replace(drawn, directives=meg_directives(drawn.directives), components={
            i: replace(c, props=meg_props(c.props)) for i, c in drawn.components.items()})
        try:
            circuit = build_circuit(self.doc.schematic, self.library)
            circuit = with_subcircuits(with_ideal_lines(circuit)) if writer_id == "spice" else flat(circuit)
            return get_writer(writer_id).write(circuit)
        except (TemplateError, SimulationError) as exc:
            QMessageBox.critical(self, APP_NAME, f"Netlist error: {exc}")
            return None
        finally:
            self.doc.schematic = whole

    def symbol_modes(self) -> tuple[SymbolMode, ...]:
        """What "Symbols for" offers: the parts this version can simulate, or every symbol."""
        return SymbolMode(CKTSIM.id, CKTSIM.name, frozenset([*PARTS, DIRECTIVE, BLOCK])), GENERAL

    def setWindowTitle(self, title: str) -> None:  # noqa: N802 (Qt name)
        super().setWindowTitle(title.replace(EDITOR_NAME, WINDOW_NAME))

    def reload_library(self) -> None:
        super().reload_library()  # reads schemcap's and the user's symbols only
        add_symbols(self.library)
        self.palette.rebuild()

    def show_about(self) -> None:
        QMessageBox.about(self, f"About {APP_NAME}", ABOUT)

    def simulate(self) -> bool:
        """Replaces schemcap's Simulate (F9), which starts a separate program."""
        self.directives._apply()  # take in an .ac line typed within the last moment
        checks_hidden = self.issues_dock.isHidden()
        issues = self.run_checks()
        if checks_hidden and not issues:
            self.issues_dock.hide()  # it would only take room from the plots
        errors = [i for i in issues if i.severity == "error"]
        try:
            if errors:
                raise SimulationError("Fix these first: " + " ".join(i.message for i in errors))
            folder = Path(self.doc.path).parent if self.doc.path else None
            circuit = build_circuit(collected(self.doc.schematic, self.library), self.library)
            with Progress(self) as progress:
                result = simulate(circuit, folder, progress)
        except (SimulationError, Cancelled) as exc:
            self.results.show_error(str(exc) or "The simulation was stopped.")
            ok = False
        else:
            if issues:
                result.notes.insert(0, f"{len(issues)} warning{'s' * (len(issues) > 1)}: see the Checks panel.")
            self.results.show_results(result, self.doc.schematic.title)
            ok = True
        self.show_results()
        return ok
