"""The microstrip line wizard in the Tools menu."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit
from schemcap.core.model import Schematic

from ..core import microstrip as core
from ..core.attenuator import read_impedance
from ..core.directives import collected
from ..core.errors import SimulationError
from ..core.expressions import ExpressionError
from ..core.filters import read_frequency
from ..core.parameters import Parameters
from .filters import in_hertz
from .wizard import Wizard, WizardDialog, choice

TOO_FAR = "These dimensions are far outside what the formulas can handle. Check their units."
NEW = ""  # in the list of substrates
UNITS = tuple((unit, unit.replace("u", "µ")) for unit in core.UNITS)
WORKED_OUT = "color: #1a5fb4; font-style: italic;"
SUBSTRATE = (("t", "Metal thickness T"), ("rho", "Metal resistivity (Ω·m)"), ("er", "Relative permittivity εr"),
             ("h", "Substrate height H"), ("tand", "Loss tangent tan δ"))
RESULTS = (("permittivity", "Effective εr"), ("conductor", "Conductor loss"), ("dielectric", "Dielectric loss"),
           ("skin", "Skin depth"), ("mode", "Single mode up to"), ("lossy", "Simulated, with loss"))


class MicrostripDialog(WizardDialog):
    """A line's width and impedance, and its length and angle. Of each two, the one typed last gives the other."""

    PREVIEW = 760, 130

    def __init__(self, library, others: Schematic, parent=None):
        super().__init__("Microstrip Line Wizard", library, others, parent)
        self.there = {c.refdes: c.props for c in others.components.values() if c.symbol_id == "msubstrate"}
        self.substrate = choice([*((ref, f"{ref}, on the schematic") for ref in self.there), (NEW, "New substrate")])
        self.substrate.setToolTip("Use a substrate that is on the schematic, or place a new one with the line")
        self.boxes = {key: QLineEdit() for key, _label in SUBSTRATE}
        self.new = {**library.get("msubstrate").default_props(), "t": "35um", "h": "1mm"}
        self.frequency = QLineEdit("1G")
        self.unit = choice(UNITS)
        self.unit.setToolTip("For the lengths that are worked out, and for those you type without a unit")
        self.last_unit = self.unit.currentData()
        self.width, self.impedance = QLineEdit(), QLineEdit("50")
        self.length, self.angle = QLineEdit(), QLineEdit("90")
        self.results = {key: QLabel() for key, _label in RESULTS}
        self.given = [self.impedance, self.angle]  # the other of each two is worked out

        board, line, found = (QGroupBox(title) for title in ("Substrate", "Line", "Results"))
        forms = {box: QFormLayout(box) for box in (board, line, found)}
        forms[board].addRow("Use", self.substrate)
        for key, label in SUBSTRATE:
            forms[board].addRow(label, self.boxes[key])
        for label, box in (("Frequency (Hz)", self.frequency), ("Lengths in", self.unit), ("Width W", self.width),
                           ("Impedance Z0 (Ω)", self.impedance), ("Length L", self.length), ("Angle (degrees)", self.angle)):
            forms[line].addRow(label, box)
        for key, label in RESULTS:
            self.results[key].setTextInteractionFlags(Qt.TextSelectableByMouse)
            forms[found].addRow(label, self.results[key])
        self.results["lossy"].setToolTip("The metal's loss adds a little inductance, so the simulated line has slightly more of both")
        self.results["mode"].setToolTip("Above this frequency other waves can travel along the line, which the formulas do not know")
        found.setMinimumWidth(found.fontMetrics().horizontalAdvance("Simulated, with loss  50.630 Ω, 1205.2°") + 50)
        room = found.fontMetrics().horizontalAdvance("0.0000000mm") + 20
        for box in (*self.boxes.values(), self.frequency, self.width, self.impedance, self.length, self.angle):
            box.setMinimumWidth(room)
        columns = QHBoxLayout()
        for group in (board, line, found):
            columns.addWidget(group)
        self.form.addRow(columns)
        self.setMinimumWidth(max(self.minimumWidth(), columns.minimumSize().width() + 40))  # fonts differ in size

        self._show_substrate()
        self.substrate.currentIndexChanged.connect(self._other_substrate)
        self.unit.currentIndexChanged.connect(self._other_unit)
        for box in (*self.boxes.values(), self.frequency):
            box.textEdited.connect(self._update)
        for n, pair in enumerate(((self.width, self.impedance), (self.length, self.angle))):
            for box in pair:  # textEdited is for typing only, not for setText
                box.textEdited.connect(lambda _text, n=n, box=box: self._type(n, box))
        self._update()
        self.impedance.setFocus()
        self.impedance.selectAll()

    # -- what the user changes
    def _type(self, pair: int, box: QLineEdit) -> None:
        self.given[pair] = box
        self._update()

    def _other_unit(self) -> None:
        """Lengths typed without a unit keep the one they had."""
        for box in (self.boxes["t"], self.boxes["h"], self.width, self.length):
            if box.text().strip():
                box.setText(core.with_unit(box.text(), self.last_unit))
        self.last_unit = self.unit.currentData()
        self._update()

    def _other_substrate(self) -> None:
        if self.boxes["er"].isEnabled():
            self.new = self._typed()
        self._show_substrate()
        self._update()

    def _show_substrate(self) -> None:
        name = self.substrate.currentData()
        props = self.new if name == NEW else self._values(self.there[name])
        for key, box in self.boxes.items():
            box.setText(props.get(key) or "")
            box.setEnabled(name == NEW)

    def _values(self, props: dict[str, str]) -> dict[str, str]:
        """With numbers in the place of expressions, where they have any."""
        try:
            return Parameters(collected(self.others, self.library).directives).props(props)
        except (ExpressionError, SimulationError):
            return props

    def _typed(self) -> dict[str, str]:
        unit = self.last_unit
        return {key: core.with_unit(box.text(), unit if key in ("t", "h") else "") for key, box in self.boxes.items()}

    # -- what follows from it
    def _update(self, *_args) -> None:
        for box in (self.width, self.impedance, self.length, self.angle):
            given = box in self.given
            box.setStyleSheet("" if given else WORKED_OUT)
            box.setToolTip("" if given else "Worked out. Type a value here to set it instead.")
        try:
            found = self._work_out()
        except (ArithmeticError, ValueError) as exc:  # a SimulationError is a ValueError
            for box in (self.width, self.impedance, self.length, self.angle):
                if box not in self.given:
                    box.clear()
            for label in self.results.values():
                label.setText("–")
            self.show_problem(str(exc) if isinstance(exc, SimulationError) else TOO_FAR)
            return
        self._show_results(found)
        name = self.substrate.currentData()
        unit = self.last_unit
        self.show_circuit(core.drawn(core.with_unit(self.width.text(), unit), core.with_unit(self.length.text(), unit),
                                     self._typed() if name == NEW else name, self.library, self.others), self._about(found))

    def _work_out(self) -> core.Line:
        unit, text = self.last_unit, {key: box.text() for key, box in self.boxes.items()}
        board = core.Board(core.read_number(text["er"], "permittivity", 1),
                           core.read_length(text["h"], "substrate height", unit),
                           core.read_length(text["t"], "metal thickness", unit, zero=True),
                           core.read_number(text["tand"], "loss tangent", 0), core.read_number(text["rho"], "resistivity", 0))
        hz = read_frequency(self.frequency.text())
        if self.width not in self.given:  # the simulator gets the rounded width, so the results are for that one too
            self.width.setText(core.written(core.width_for(board, read_impedance(self.impedance.text()), hz), unit))
        width = core.read_length(self.width.text(), "width", unit)
        if self.length not in self.given:
            self.length.setText(core.written(core.length_for(board, width, core.read_angle(self.angle.text()), hz), unit))
        found = core.line(board, width, core.read_length(self.length.text(), "length", unit, core.LONGEST), hz)
        if self.impedance not in self.given:
            self.impedance.setText(f"{found.impedance:.6g}")
        if self.angle not in self.given:
            self.angle.setText(f"{found.angle:.6g}")
        return found

    def _show_results(self, found: core.Line) -> None:
        for key, text in (("permittivity", f"{found.permittivity:.5g}"), ("conductor", f"{found.conductor_loss:.4g} dB"),
                          ("dielectric", f"{found.dielectric_loss:.4g} dB"),
                          ("skin", core.written(found.skin_depth, self.last_unit).replace("u", "µ")),
                          ("mode", in_hertz(found.one_mode_up_to)),
                          ("lossy", f"{found.lossy_impedance:.5g} Ω, {found.lossy_angle:.5g}°")):
            self.results[key].setText(text)

    def _about(self, found: core.Line) -> str:
        text = (f"{found.impedance:.5g} Ω and {found.angle:.5g}° at {in_hertz(found.hz)}. "
                "Type a width to get the impedance, or an impedance to get the width. Length and angle work the same way.")
        if outside := found.outside():
            text += f" Less exact: the formulas are used outside their range ({'; '.join(outside)})."
        if found.hz > found.one_mode_up_to:
            text += " At this frequency other waves can travel along the line too, so do not rely on these results."
        return text


class MicrostripWizard(Wizard):
    """Asks for the line and puts it on the schematic, with its substrate if that is new."""

    DIALOG = MicrostripDialog
    NAME = "Microstrip line"

    def __init__(self, window):
        super().__init__(window, "&Microstrip Line Wizard…", "Work out a microstrip line's width or impedance and place it on the schematic")
