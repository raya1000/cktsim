"""The transmission line wizard in the Tools menu: microstrip and stripline, single and coupled."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit
from schemcap.core.model import Schematic

from ..core import lines as core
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
KINDS = ((core.MICROSTRIP, "Microstrip"), (core.COUPLED_MICROSTRIP, "Coupled microstrip"),
         (core.STRIPLINE, "Stripline"), (core.COUPLED_STRIPLINE, "Coupled stripline"))
UNITS = tuple((unit, unit.replace("u", "µ")) for unit in core.UNITS)
WORKED_OUT = "color: #1a5fb4; font-style: italic;"
SUBSTRATE = (("t", "Metal thickness T"), ("rho", "Metal resistivity (Ω·m)"), ("er", "Relative permittivity εr"),
             ("h", "Substrate height H"), ("b", "Distance between planes B"), ("h1", "Lower plane to strip H1"),
             ("tand", "Loss tangent tan δ"))
LENGTHS = "t", "h", "b", "h1"
RESULTS = (("differential", "Differential impedance"), ("common", "Common impedance"), ("coupling", "Coupling at 90°"),
           ("permittivity", "Effective εr"), ("conductor", "Conductor loss"), ("dielectric", "Dielectric loss"),
           ("skin", "Skin depth"), ("mode", "Single mode up to"), ("lossy_z", "Simulated impedance"),
           ("lossy_angle", "Simulated angle"))
OF_A_PAIR = "differential", "common", "coupling"


class LineDialog(WizardDialog):
    """A line's dimensions and what they give, either of which can be typed.

    ``given`` has the boxes that count, the last typed one last: one for the cross-section of a single line, two
    for that of a pair, and one for the length. The others are worked out.
    """

    PREVIEW = 760, 130

    def __init__(self, library, others: Schematic, parent=None):
        super().__init__("Transmission Line Wizard", library, others, parent)
        self.kind = choice([(n, text) for n, (_kind, text) in enumerate(KINDS)])
        self.substrate = choice([])
        self.substrate.setToolTip("Use a substrate that is on the schematic, or place a new one with the line")
        self.boxes = {key: QLineEdit() for key, _label in SUBSTRATE}
        self.boxes["h1"].setPlaceholderText("midway")
        self.new = {"msubstrate": {**library.get("msubstrate").default_props(), "t": "35um", "h": "1mm"},
                    "ssubstrate": library.get("ssubstrate").default_props()}
        self.shown: tuple[str, str] | None = None  # the substrate whose values are in the boxes: its symbol and name
        self.frequency = QLineEdit("1G")
        self.unit = choice(UNITS)
        self.unit.setToolTip("For the lengths that are worked out, and for those you type without a unit")
        self.last_unit = self.unit.currentData()
        self.width, self.impedance = QLineEdit(), QLineEdit("50")
        self.pair_width, self.gap, self.even, self.odd = QLineEdit(), QLineEdit(), QLineEdit("60"), QLineEdit("40")
        self.length, self.angle = QLineEdit(), QLineEdit("90")
        self.single, self.pair = (self.width, self.impedance), (self.pair_width, self.gap, self.even, self.odd)
        self.along = self.length, self.angle
        self.given = {self.single: [self.impedance], self.pair: [self.even, self.odd], self.along: [self.angle]}
        self.results = {key: QLabel() for key, _label in RESULTS}

        self.form.addRow("Line type", self.kind)
        board, line, found = (QGroupBox(title) for title in ("Substrate", "Line", "Results"))
        self.board_form, self.line_form, self.found_form = (QFormLayout(box) for box in (board, line, found))
        self.board_form.addRow("Use", self.substrate)
        for key, label in SUBSTRATE:
            self.board_form.addRow(label, self.boxes[key])
        typed = (("Frequency (Hz)", self.frequency), ("Width W", self.width), ("Impedance Z0 (Ω)", self.impedance),
                 ("Width W", self.pair_width), ("Spacing S", self.gap), ("Even impedance (Ω)", self.even),
                 ("Odd impedance (Ω)", self.odd), ("Length L", self.length), ("Angle (degrees)", self.angle))
        for label, box in typed:
            self.line_form.addRow(label, box)
        self.line_form.insertRow(1, "Lengths in", self.unit)
        for key, label in RESULTS:
            self.results[key].setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.found_form.addRow(label, self.results[key])
        for key in ("lossy_z", "lossy_angle"):
            self.results[key].setToolTip("The metal's loss adds a little inductance, so the simulated line has slightly more of both")
        self.results["mode"].setToolTip("Above this frequency other waves can travel along the line, which the formulas do not know")
        self.results["differential"].setToolTip("Between the two strips: twice the odd impedance")
        self.results["common"].setToolTip("Of the two strips together: half the even impedance")
        self.results["coupling"].setToolTip("Of a coupler made of this pair, where it is a quarter wave long")
        metrics = found.fontMetrics()
        found.setMinimumWidth(metrics.horizontalAdvance("Differential impedance  even 0.00000, odd 0.00000 dB") + 50)
        for box in (*self.boxes.values(), *(box for _label, box in typed)):
            box.setMinimumWidth(metrics.horizontalAdvance("0.0000000mm") + 20)
        columns = QHBoxLayout()
        for group in (board, line, found):
            columns.addWidget(group)
        self.form.addRow(columns)
        self.setMinimumWidth(max(self.minimumWidth(), columns.minimumSize().width() + 40))  # fonts differ in size

        self._other_kind()
        self.kind.currentIndexChanged.connect(self._other_kind)
        self.substrate.currentIndexChanged.connect(self._other_substrate)
        self.unit.currentIndexChanged.connect(self._other_unit)
        for box in (*self.boxes.values(), self.frequency):
            box.textEdited.connect(self._update)
        for group in self.given:
            for box in group:  # textEdited is for typing only, not for setText
                box.textEdited.connect(lambda _text, group=group, box=box: self._type(group, box))
        self.impedance.setFocus()
        self.impedance.selectAll()

    @property
    def line_kind(self) -> core.Kind:
        return KINDS[self.kind.currentData()][0]

    # -- what the user changes
    def _type(self, group: tuple[QLineEdit, ...], box: QLineEdit) -> None:
        given = self.given[group]
        if box in given:
            given.remove(box)
        else:
            del given[0]  # the one typed longest ago
        given.append(box)
        self._update()

    def _other_unit(self) -> None:
        """Lengths typed without a unit keep the one they had."""
        for box in (*(self.boxes[key] for key in LENGTHS), self.width, self.pair_width, self.gap, self.length):
            if box.text().strip():
                box.setText(core.with_unit(box.text(), self.last_unit))
        self.last_unit = self.unit.currentData()
        self._update()

    def _other_kind(self) -> None:
        kind = self.line_kind
        symbol = kind.substrate
        if self.shown is None or self.shown[0] != symbol:
            self._keep_new_substrate()
            there = {c.refdes: c.props for c in self.others.components.values() if c.symbol_id == symbol}
            self.there = there
            self.substrate.blockSignals(True)
            self.substrate.clear()
            for ref in there:
                self.substrate.addItem(f"{ref}, on the schematic", ref)
            self.substrate.addItem("New substrate", NEW)
            self.substrate.blockSignals(False)
            self._show_substrate()
        for key, box in self.boxes.items():
            self.board_form.setRowVisible(box, key in self.new[symbol] and not (key == "h1" and kind.coupled))
        for box in self.single:
            self.line_form.setRowVisible(box, not kind.coupled)
        for box in self.pair:
            self.line_form.setRowVisible(box, kind.coupled)
        for key, label in self.results.items():
            self.found_form.setRowVisible(label, not kind.coupled if key == "mode" else kind.coupled or key not in OF_A_PAIR)
        self._update()

    def _other_substrate(self) -> None:
        self._keep_new_substrate()
        self._show_substrate()
        self._update()

    def _keep_new_substrate(self) -> None:
        if self.shown and self.shown[1] == NEW:
            self.new[self.shown[0]] = self._typed(self.shown[0])

    def _show_substrate(self) -> None:
        symbol, name = self.shown = self.line_kind.substrate, self.substrate.currentData()
        props = self.new[symbol] if name == NEW else self._values(self.there[name])
        for key, box in self.boxes.items():
            box.setText(props.get(key) or "")
            box.setEnabled(name == NEW)

    def _values(self, props: dict[str, str]) -> dict[str, str]:
        """With numbers in the place of expressions, where they have any."""
        try:
            return Parameters(collected(self.others, self.library).directives).props(props)
        except (ExpressionError, SimulationError):
            return props

    def _typed(self, symbol: str) -> dict[str, str]:
        return {key: core.with_unit(self.boxes[key].text(), self.last_unit if key in LENGTHS else "") for key in self.new[symbol]}

    # -- what follows from it
    def _update(self, *_args) -> None:
        kind = self.line_kind
        for group, given in self.given.items():
            for box in group:
                box.setStyleSheet("" if box in given else WORKED_OUT)
                box.setToolTip("" if box in given else "Worked out. Type a value here to set it instead.")
        try:
            found = self._work_out(kind)
        except (ArithmeticError, ValueError) as exc:  # a SimulationError is a ValueError
            for group in (self.pair if kind.coupled else self.single, self.along):
                for box in group:
                    if box not in self.given[group]:
                        box.clear()
            for label in self.results.values():
                label.setText("–")
            self.show_problem(str(exc) if isinstance(exc, SimulationError) else TOO_FAR)
            return
        self._show_results(found)
        sizes = {"w": self.pair_width if kind.coupled else self.width, "l": self.length}
        if kind.coupled:
            sizes["s"] = self.gap
        name = self.substrate.currentData()
        board = name
        if name == NEW:
            board = self._typed(kind.substrate)
            if kind == core.COUPLED_STRIPLINE:
                board["h1"] = ""
        self.show_circuit(core.drawn(kind, {key: core.with_unit(box.text(), self.last_unit) for key, box in sizes.items()},
                                     board, self.library, self.others), self._about(found))

    def _board(self, kind: core.Kind) -> core.Board:
        unit, text = self.last_unit, {key: box.text() for key, box in self.boxes.items()}
        height = (core.read_length(text["b"], "distance between the planes", unit) if kind.strip
                  else core.read_length(text["h"], "substrate height", unit))
        hidden = kind.coupled and self.substrate.currentData() == NEW  # typed for a single line; a pair is midway
        below = core.read_length(text["h1"], "distance to the lower plane", unit) if kind.strip and text["h1"].strip() and not hidden else None
        return core.Board(core.read_number(text["er"], "permittivity", 1), height,
                          core.read_length(text["t"], "metal thickness", unit, zero=True),
                          core.read_number(text["tand"], "loss tangent", 0), core.read_number(text["rho"], "resistivity", 0),
                          kind.strip, below)

    def _work_out(self, kind: core.Kind) -> core.Line:
        """The simulator gets the rounded lengths, so the results are for those too."""
        unit, board, hz = self.last_unit, self._board(kind), read_frequency(self.frequency.text())
        if kind.coupled:
            width_box, gap = self.pair_width, self._work_out_pair(board, hz)
        else:
            width_box, gap = self.width, None
            if self.impedance in self.given[self.single]:
                self.width.setText(core.written(core.width_for(board, read_impedance(self.impedance.text()), hz), unit))
        width = core.read_length(width_box.text(), "width", unit)
        if self.angle in self.given[self.along]:
            self.length.setText(core.written(core.length_for(board, width, gap, core.read_angle(self.angle.text()), hz), unit))
        found = core.line(board, width, gap, core.read_length(self.length.text(), "length", unit, core.LONGEST), hz)
        shown = zip((self.even, self.odd) if kind.coupled else (self.impedance,), found.modes, strict=True)
        for box, value in (*((box, mode.impedance) for box, mode in shown), (self.angle, found.angle)):
            if not any(box in given for given in self.given.values()):
                box.setText(f"{value:.6g}")
        return found

    def _work_out_pair(self, board: core.Board, hz: float) -> float:
        """Fills in the width and the spacing where they are not given. Returns the spacing."""
        given = self.given[self.pair]
        wanted = {}
        for key, box, name in (("width", self.pair_width, "width"), ("gap", self.gap, "spacing")):
            if box in given:
                wanted[key] = core.read_length(box.text(), name, self.last_unit)
        for key, box in (("even", self.even), ("odd", self.odd)):
            if box in given:
                wanted[key] = read_impedance(box.text())
        for box, meters in zip((self.pair_width, self.gap), core.pair_for(board, hz, **wanted), strict=True):
            if box not in given:
                box.setText(core.written(meters, self.last_unit))
        return core.read_length(self.gap.text(), "spacing", self.last_unit)

    def _show_results(self, found: core.Line) -> None:
        def each(form: str, value, unit: str) -> str:
            texts = [format(value(mode), form) for mode in found.modes]
            return (texts[0] if len(texts) == 1 else f"even {texts[0]}, odd {texts[1]}") + unit
        texts = {"permittivity": each(".5g", lambda m: m.permittivity, ""),
                 "conductor": each(".4g", lambda m: m.conductor_loss, " dB"),
                 "dielectric": each(".4g", lambda m: m.dielectric_loss, " dB"),
                 "skin": core.written(found.skin_depth, self.last_unit).replace("u", "µ"),
                 "mode": in_hertz(found.one_mode_up_to),
                 "lossy_z": each(".5g", lambda m: m.lossy_impedance, " Ω"),
                 "lossy_angle": each(".5g", lambda m: m.lossy_angle, "°")}
        if found.gap is not None:
            even, odd = (m.impedance for m in found.modes)
            texts |= {"differential": f"{2 * odd:.5g} Ω", "common": f"{even / 2:.5g} Ω", "coupling": f"{found.coupling:.4g} dB"}
        for key, text in texts.items():
            self.results[key].setText(text)

    def _about(self, found: core.Line) -> str:
        if found.gap is None:
            text = (f"{found.modes[0].impedance:.5g} Ω and {found.angle:.5g}° at {in_hertz(found.hz)}. "
                    "Type a width to get the impedance, or an impedance to get the width. Length and angle work the same way.")
        else:
            even, odd = (m.impedance for m in found.modes)
            text = (f"{even:.5g} Ω even, {odd:.5g} Ω odd and {found.angle:.5g}° at {in_hertz(found.hz)}. "
                    "Of width, spacing and the two impedances, the two you typed last give the other two.")
        if outside := found.outside():
            text += f" Less exact: the formulas are used outside their range ({'; '.join(outside)})."
        if found.gap is None and found.hz > found.one_mode_up_to:
            text += " At this frequency other waves can travel along the line too, so do not rely on these results."
        return text


class LineWizard(Wizard):
    """Asks for the line and puts it on the schematic, with its substrate if that is new."""

    DIALOG = LineDialog
    NAME = "Transmission line"

    def __init__(self, window):
        super().__init__(window, "&Transmission Line Wizard…",
                         "Work out the dimensions or impedance of a microstrip or stripline, single or coupled, and place it on the schematic")
