"""Run an analysis on a schemcap circuit. No Qt here."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from schemcap.core.netlist import GROUND, Circuit
from schemcap.core.values import parse_value

from .devices import PARTS, couple_inductors, part_type
from .errors import SimulationError
from .mna import System

MAX_POINTS = 1_000_000


@dataclass
class ACSweep:
    kind: str  # "dec", "oct" or "lin"
    points: int  # per decade, per octave, or in total
    start: float
    stop: float

    def frequencies(self) -> np.ndarray:
        if self.kind == "lin":
            return np.linspace(self.start, self.stop, self.points)
        # as ngspice does: when the range is not a whole number of steps, stretch them to end on the stop frequency
        base = 10.0 if self.kind == "dec" else 2.0
        steps = math.floor(self.points * math.log(self.stop / self.start, base) + 1e-9)
        if self.stop > self.start:
            steps = max(steps, 1)
        return np.geomspace(self.start, self.stop, steps + 1)


@dataclass
class ACResult:
    freqs: np.ndarray
    voltages: dict[str, np.ndarray]  # net name -> complex phasor at each frequency
    currents: dict[str, np.ndarray]  # branch name (a refdes, or a refdes and a pin) -> complex current into that pin


def parse_ac(directives: str) -> ACSweep:
    """Read the ``.ac`` line, for example ``.ac dec 20 10 1Meg``."""
    lines = [ln.split() for ln in directives.splitlines() if ln.split()[:1] and ln.split()[0].lower() == ".ac"]
    if not lines:
        raise SimulationError("There is no .ac line in the Simulation panel. Add one, such as: .ac dec 20 10 1Meg")
    if len(lines) > 1:
        raise SimulationError("There is more than one .ac line in the Simulation panel. Keep one.")
    words = lines[0]
    bad = SimulationError(f"Could not read '{' '.join(words)}'. Write it as: .ac dec 20 10 1Meg")
    if len(words) != 5 or words[1].lower() not in ("dec", "oct", "lin"):
        raise bad
    points, start, stop = (parse_value(w) for w in words[2:])
    if points is None or start is None or stop is None or points != int(points) or points < 1:
        raise bad
    kind = words[1].lower()
    if start < 0 or stop < start or (kind != "lin" and start == 0):
        raise SimulationError("The .ac frequencies must be positive, with the stop frequency not below the start.")
    decades = points if kind == "lin" else points * math.log2(stop / start)
    if decades > MAX_POINTS:
        raise SimulationError(f"The .ac line asks for more than {MAX_POINTS:,} points.")
    return ACSweep(kind, int(points), start, stop)


def _check_supported(circuit: Circuit) -> None:
    unknown = [f"{e.refdes} ({part_type(e)})" for e in circuit.elements if part_type(e) not in PARTS]
    if unknown:
        raise SimulationError("These parts are not supported yet: " + ", ".join(unknown))


def _check_grounded(circuit: Circuit) -> None:
    """Every net with a part on it needs some path to ground, or its voltage is undefined.

    Each part type says which of its pins it ties together. A group of nets
    driven only by controlled current sources can still have a definite
    voltage (a gyrator does this), so those are left to the solver to judge.
    """
    if GROUND not in circuit.nets:
        raise SimulationError("The circuit has no ground symbol.")
    group: dict[str, str] = {}

    def find(net: str) -> str:
        while group.setdefault(net, net) != net:
            net = group[net]
        return net

    current_driven = set()
    for el in circuit.elements:
        nets = [net for _n, _name, net in sorted(el.pins)]
        for net in nets:
            find(net)
        for tie in PARTS[part_type(el)].ties:
            first, *rest = (GROUND if pin == 0 else nets[pin - 1] for pin in tie)
            for other in rest:
                group[find(other)] = find(first)
        if part_type(el) in ("vccs", "cccs"):
            current_driven.update(nets[:2])
    settled = {find(GROUND)} | {find(net) for net in current_driven}
    floating = sorted(net for net in group if find(net) not in settled)
    if floating:
        raise SimulationError("These nets have no path to ground: " + ", ".join(floating))


def run_ac(circuit: Circuit, sweep: ACSweep | None = None) -> ACResult:
    sweep = sweep or parse_ac(circuit.directives)
    _check_supported(circuit)
    _check_grounded(circuit)
    used = sorted({net for e in circuit.elements for _n, _name, net in e.pins})
    system = System(used, GROUND)
    for el in circuit.elements:
        PARTS[part_type(el)].stamp(el, system)
    couple_inductors(circuit.elements, system)
    freqs = sweep.frequencies()
    x = system.solve(freqs)
    n = len(system.nets)
    return ACResult(freqs,
                    {net: x[:, i] for i, net in enumerate(system.nets)},
                    {ref: x[:, n + i] for i, ref in enumerate(system.branches)})
