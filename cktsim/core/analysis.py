"""Run an analysis on a schemcap circuit. No Qt here."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from schemcap.core.netlist import GROUND, Circuit
from schemcap.core.values import parse_value

from .dc import operating_point
from .devices import PARTS, SEMICONDUCTORS, couple_inductors, part_type
from .errors import SimulationError
from .mna import GROUND as GROUND_ROW
from .mna import Port, System
from .models import load_models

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


@dataclass
class SParameters:
    freqs: np.ndarray
    ports: list[int]
    z0: list[float]
    values: np.ndarray  # [frequency, row, column]: S21 is values[:, 1, 0] when the ports are 1 and 2


@dataclass
class OperatingPoint:
    voltages: dict[str, float]
    currents: dict[str, float]
    devices: dict[str, dict[str, float]]  # refdes -> its currents and voltages, such as IC and VCE


@dataclass
class Results:
    ac: ACResult | None = None
    op: OperatingPoint | None = None
    s: SParameters | None = None
    notes: list[str] = field(default_factory=list)  # things the user should know about the result


def _has(directives: str, word: str) -> bool:
    return any(line.split()[0].lower() == word for line in directives.splitlines() if line.split())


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


def _check_grounded(circuit: Circuit, dc: bool = False) -> None:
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
        kind = PARTS[part_type(el)]
        for tie in kind.dc_ties if dc else kind.ties:
            first, *rest = (GROUND if pin == 0 else nets[pin - 1] for pin in tie)
            for other in rest:
                group[find(other)] = find(first)
        if part_type(el) in ("vccs", "cccs"):
            current_driven.update(nets[:2])
    settled = {find(GROUND)} | {find(net) for net in current_driven}
    floating = sorted(net for net in group if find(net) not in settled)
    if floating:
        raise SimulationError(f"These nets have no {'DC ' if dc else ''}path to ground: " + ", ".join(floating))


def _build(circuit: Circuit, folder: Path | None) -> System:
    _check_supported(circuit)
    _check_grounded(circuit)
    system = System(sorted({net for e in circuit.elements for _n, _name, net in e.pins}), GROUND)
    system.models = load_models(circuit.model_files, circuit.directives, folder)
    for el in circuit.elements:
        PARTS[part_type(el)].stamp(el, system)
    couple_inductors(circuit.elements, system)
    return system


def _notes(circuit: Circuit, system: System) -> list[str]:
    notes = {}
    for el in circuit.elements:
        if part_type(el) in SEMICONDUCTORS:
            model = system.models.lookup(el.props.get("model", ""))
            if model.ignored:
                notes[model.name] = f"Model {model.name}: these parameters are not used: {', '.join(model.ignored)}."
    return list(notes.values())


def simulate(circuit: Circuit, folder: Path | None = None) -> Results:
    """Run what the Simulation panel asks for. Model files are looked up in ``folder``."""
    wants_ac, wants_op = _has(circuit.directives, ".ac"), _has(circuit.directives, ".op")
    sweep = parse_ac(circuit.directives) if wants_ac or not wants_op else None
    return _run(circuit, sweep, wants_op, folder)


def run_ac(circuit: Circuit, sweep: ACSweep | None = None, folder: Path | None = None) -> ACResult:
    return _run(circuit, sweep or parse_ac(circuit.directives), False, folder).ac


def _run(circuit: Circuit, sweep: ACSweep | None, wants_op: bool, folder: Path | None) -> Results:
    system = _build(circuit, folder)
    results = Results(notes=_notes(circuit, system))
    # a linear circuit has the same AC behavior at any bias, so it needs no DC path to ground
    if wants_op or system.devices:
        _check_grounded(circuit, dc=True)
        x, controls = operating_point(system)
        results.op = OperatingPoint({net: float(x[i]) for i, net in enumerate(system.nets)},
                                    {name: float(x[row]) for name, row in system.currents().items()},
                                    {d.refdes: {k: float(v) for k, v in d.bias(u).items()}
                                     for d, u in zip(system.devices, controls, strict=True)})
        for dev, u in zip(system.devices, controls, strict=True):
            system.add_matrix(system.add_g, dev.nodes, dev.linearized(u)[1] @ dev.control)
            system.add_matrix(system.add_c, dev.nodes, dev.capacitance(u))
    if sweep:
        freqs = sweep.frequencies()
        ports, problem = _numbered_ports(system)
        if problem:
            results.notes.append(problem)
        # one case for each port: a 1 V source behind it, and every other source at zero
        drive = np.zeros((system.size, len(ports)))
        for case, port in enumerate(ports.values()):
            drive[port.row, case] = 1
        x = system.solve(freqs, drive)
        results.ac = ACResult(freqs, {net: x[:, i, 0] for i, net in enumerate(system.nets)},
                              {name: x[:, row, 0] for name, row in system.currents().items()})
        if ports:
            results.s = _s_parameters(freqs, ports, x[:, :, 1:])
    return results


def _numbered_ports(system: System) -> tuple[dict[int, Port], str]:
    """The RF ports in order of their numbers, or why there can be no S-parameters."""
    ports: dict[int, Port] = {}
    for port in system.ports:
        number = int(port.number) if port.number.isdigit() else 0
        if number < 1:
            return {}, f"No S-parameters: {port.refdes} needs a port number of 1 or more."
        if number in ports:
            return {}, f"No S-parameters: {ports[number].refdes} and {port.refdes} are both port {number}."
        ports[number] = port
    return dict(sorted(ports.items())), ""


def _s_parameters(freqs: np.ndarray, ports: dict[int, Port], x: np.ndarray) -> SParameters:
    """With 1 V behind port j, S(i,j) = 2 V(i) sqrt(Z0j / Z0i), less 1 when i = j."""
    values = np.empty((len(freqs), len(ports), len(ports)), complex)
    for i, port in enumerate(ports.values()):
        volts = sum(sign * x[:, node, :] for node, sign in ((port.plus, 1), (port.minus, -1)) if node != GROUND_ROW)
        for j, driven in enumerate(ports.values()):
            values[:, i, j] = 2 * volts[:, j] * math.sqrt(driven.z0 / port.z0) - (i == j)
    return SParameters(freqs, list(ports), [p.z0 for p in ports.values()], values)
