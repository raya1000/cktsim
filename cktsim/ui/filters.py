"""The filter wizard in the Tools menu."""

from __future__ import annotations

from PySide6.QtWidgets import QLineEdit, QSpinBox
from schemcap.core.model import Schematic

from ..core import filters as core
from ..core.attenuator import PI, T, read_impedance
from ..core.errors import SimulationError
from ..core.standard_values import EXACT
from .wizard import Wizard, WizardDialog, choice, choice_of_values

RESPONSES = ((core.LOWPASS, "Lowpass"), (core.HIGHPASS, "Highpass"), (core.BANDPASS, "Bandpass"), (core.BANDSTOP, "Bandstop"))
KINDS = ((core.BUTTERWORTH, "Butterworth"), (core.CHEBYSHEV, "Chebyshev"))
TOPOLOGIES = ((PI, "Pi: starts with a branch to ground"), (T, "T: starts with a series branch"))
FAR_OFF = 3.0  # dB more loss in the passband than wanted
UNITS = (1e12, "THz"), (1e9, "GHz"), (1e6, "MHz"), (1e3, "kHz"), (1.0, "Hz")


def in_hertz(hz: float) -> str:
    size, unit = next((u for u in UNITS if hz >= u[0] * 0.99999), UNITS[-1])
    return f"{hz / size:.5g} {unit}"


def both(frequencies: tuple[float, ...]) -> str:
    return " and ".join(in_hertz(hz) for hz in frequencies)


class FilterDialog(WizardDialog):
    """Response, frequencies, impedance, order and topology, and the circuit that they give."""

    PREVIEW = 640, 260

    def __init__(self, library, others: Schematic, parent=None):
        super().__init__("Filter Wizard", library, others, parent)

        self.response, self.kind, self.topology = choice(RESPONSES), choice(KINDS), choice(TOPOLOGIES)
        self.values = choice_of_values()
        self.ripple = QLineEdit("0.5")
        self.ripple.setToolTip("How much the loss varies in the passband")
        self.cutoff, self.lower, self.upper = QLineEdit("10M"), QLineEdit("9M"), QLineEdit("11M")
        self.impedance = QLineEdit("50")
        self.order = QSpinBox()
        self.order.setRange(1, core.MAX_ORDER)
        self.order.setValue(3)
        self.order.setToolTip("The number of branches. Each is one part, or an inductor and a capacitor in a bandpass or bandstop filter.")
        for label, box in (("Response", self.response), ("Type", self.kind), ("Ripple (dB)", self.ripple),
                           ("Cutoff frequency (Hz)", self.cutoff), ("Lower frequency (Hz)", self.lower),
                           ("Upper frequency (Hz)", self.upper), ("Impedance (Ω)", self.impedance),
                           ("Order", self.order), ("Topology", self.topology), ("Part values", self.values)):
            self.form.addRow(label, box)
        for box in (self.ripple, self.cutoff, self.lower, self.upper, self.impedance):
            box.textChanged.connect(self._update)
        for box in (self.response, self.kind, self.topology, self.values):
            box.currentIndexChanged.connect(self._update)
        self.order.valueChanged.connect(self._update)
        self._update()
        self.response.setFocus()

    def _update(self, *_args) -> None:
        response, kind = self.response.currentData(), self.kind.currentData()
        band, rippled = response in core.BANDS, kind == core.CHEBYSHEV
        for box, seen in ((self.ripple, rippled), (self.cutoff, not band), (self.lower, band), (self.upper, band)):
            self.form.setRowVisible(box, seen)
        try:
            hz = ((core.read_frequency(self.lower.text(), "lower frequency"), core.read_frequency(self.upper.text(), "upper frequency"))
                  if band else (core.read_frequency(self.cutoff.text(), "cutoff frequency"),))
            ripple = core.read_ripple(self.ripple.text()) if rippled else 0.0
            found = core.design(response, kind, self.topology.currentData(), self.order.value(), hz,
                                read_impedance(self.impedance.text()), ripple, self.values.currentData())
        except SimulationError as exc:
            self.show_problem(str(exc))
        else:
            self.show_circuit(core.drawn(found, self.library, self.others), self._about(found, ripple))

    def _about(self, found: core.Filter, ripple: float) -> str:
        if self.values.currentData() != EXACT:
            text = self._about_rounded(found, ripple)
        elif ripple:
            edges = core.moved_edges(found.response, found.hz, core.three_db_edge(len(found.branches), ripple))
            text = f"The {ripple:g} dB ripple ends at {both(found.hz)}. The loss is 3 dB at {both(edges)}."
        else:
            text = f"The loss is 3 dB at {both(found.hz)}."
        if found.response in core.BANDS and self.values.currentData() == EXACT:
            text += f" The center is {in_hertz(found.center())}."
        z, load = f"{found.impedance:.6g} Ω", f"{found.load:.4g} Ω"
        if abs(found.load / found.impedance - 1) < 1e-9:
            return f"{text} For a source and a load of {z}."
        return (f"{text} For a source of {z} on the left and a load of {load} on the right: a Chebyshev filter of even order "
                f"needs a different load. Choose an odd order for {z} on both sides.")

    def _about_rounded(self, found: core.Filter, ripple: float) -> str:
        edges, worst = core.measured(found, ripple)
        exact = core.moved_edges(found.response, found.hz, core.three_db_edge(len(found.branches), ripple) if ripple else 1.0)
        wanted = ripple or 3.01
        text = f"With these values the loss is 3 dB at {both(edges)}, instead of {both(exact)}. " if edges else ""
        text += f"In the passband you typed, the loss is up to {worst:.3g} dB, instead of {wanted:.3g} dB."
        if worst > wanted + FAR_OFF:
            text += " That is far off. Choose closer or exact values, or a lower order."
        return text


class FilterWizard(Wizard):
    """Asks for the filter and puts its parts on the schematic."""

    DIALOG = FilterDialog
    NAME = "Filter"

    def __init__(self, window):
        super().__init__(window, "&Filter Wizard…", "Work out an LC filter and place its inductors and capacitors on the schematic")
