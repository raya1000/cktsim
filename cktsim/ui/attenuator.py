"""The attenuator wizard in the Tools menu."""

from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QLineEdit
from schemcap.core.model import Schematic

from ..core import attenuator as core
from ..core.errors import SimulationError
from .wizard import Wizard, WizardDialog

TOPOLOGIES = ((core.PI, "Pi: shunt, series, shunt"), (core.T, "T: series, shunt, series"), (core.L, "L: series and shunt"))
SIDES = ((core.INPUT, "Input"), (core.OUTPUT, "Output"))
VALUES = ((core.EXACT, "Exact"), (core.ONE_PERCENT, "Standard 1% (E96)"), (core.FIVE_PERCENT, "Standard 5% (E24)"))


class AttenuatorDialog(WizardDialog):
    """Attenuation, impedance and topology, and the circuit that they give."""

    def __init__(self, library, others: Schematic, parent=None):
        super().__init__("Attenuator Wizard", library, others, parent)
        self.db = QLineEdit("10")
        self.impedance = QLineEdit("50")
        self.topology = QComboBox()
        for key, text in TOPOLOGIES:
            self.topology.addItem(text, key)
        self.matched = QComboBox()
        for key, text in SIDES:
            self.matched.addItem(text, key)
        self.matched.setToolTip("An L attenuator has the impedance on one side only")
        self.values = QComboBox()
        for key, text in VALUES:
            self.values.addItem(text, key)
        self.values.setToolTip("Standard values are the nearest ones that are sold with this tolerance")
        self.form.addRow("Attenuation (dB)", self.db)
        self.form.addRow("Impedance (Ω)", self.impedance)
        self.form.addRow("Topology", self.topology)
        self.form.addRow("Matched side", self.matched)
        self.form.addRow("Resistor values", self.values)
        for box in (self.db, self.impedance):
            box.textChanged.connect(self._update)
        for box in (self.topology, self.matched, self.values):
            box.currentIndexChanged.connect(self._update)
        self._update()
        self.db.setFocus()
        self.db.selectAll()

    def _update(self, *_args) -> None:
        topology, matched = self.topology.currentData(), self.matched.currentData()
        self.form.setRowVisible(self.matched, topology == core.L)
        try:
            found = core.design(core.read_db(self.db.text()), core.read_impedance(self.impedance.text()), topology, matched,
                                self.values.currentData())
        except SimulationError as exc:
            self.show_problem(str(exc))
        else:
            self.show_circuit(core.drawn(found, self.library, self.others), self._about(found, matched))

    def _about(self, found: core.Attenuator, matched: str) -> str:
        z = f"{found.impedance:.6g} Ω"
        if self.values.currentData() != core.EXACT:
            return (f"These values give {found.loss():.4g} dB between {z} and {z}. With {z} on the other side, the input looks like "
                    f"{found.looks_like(core.INPUT):.4g} Ω and the output like {found.looks_like(core.OUTPUT):.4g} Ω.")
        if found.topology != core.L:
            return f"{found.db:g} dB between {z} and {z}. Both sides are matched."
        other = core.OUTPUT if matched == core.INPUT else core.INPUT
        return (f"{found.db:g} dB between {z} and {z}. Only the {matched} is matched: with {z} on the {matched}, "
                f"the {other} looks like {found.looks_like(other):.4g} Ω.")


class AttenuatorWizard(Wizard):
    """Asks for the attenuator and puts its parts on the schematic."""

    DIALOG = AttenuatorDialog
    NAME = "Attenuator"

    def __init__(self, window):
        super().__init__(window, "Attenuator &Wizard…", "Work out a pi, T or L attenuator and place its resistors on the schematic")
