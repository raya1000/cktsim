"""Run an analysis on a schemcap circuit. No Qt here."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from itertools import product
from pathlib import Path

import numpy as np
from schemcap.core.netlist import GROUND, Circuit
from schemcap.core.values import parse_value

from ..library import standard_pins
from .blocks import expand, is_block
from .dc import operating_point
from .dc import sweep as sweep_dc
from .devices import (
    NETLIST_PARTS,
    SUBSTRATES,
    WITH_MODEL,
    couple_inductors,
    find_part,
    parasitics,
    part_type,
    touchstone_file,
)
from .errors import Cancelled, SimulationError
from .global_q import with_global_q
from .mna import GROUND as GROUND_ROW
from .mna import Port, System
from .models import load_models
from .parameters import Parameters
from .rational import fit
from .sweeps import SEPARATOR, parse_dc, parse_steps, with_part
from .transient import TranSpan
from .transient import run as run_transient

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
class TranResult:
    times: np.ndarray
    voltages: dict[str, np.ndarray]
    currents: dict[str, np.ndarray]  # branch name, or a device's current such as "IC(Q1)" -> amperes


@dataclass
class DCResult:
    source: str  # the swept one
    unit: str  # "V" or "A"
    values: np.ndarray  # rising
    voltages: dict[str, np.ndarray]  # with a second swept source, a curve for each of its values: "OUT @ V2=5"
    currents: dict[str, np.ndarray]


@dataclass
class Results:
    dc: DCResult | None = None
    ac: ACResult | None = None
    op: OperatingPoint | None = None
    s: SParameters | None = None
    tran: TranResult | None = None
    notes: list[str] = field(default_factory=list)  # things the user should know about the result
    # With .step, the results of each run and what it was run with, such as "R1=1k". The curves of all runs are
    # then together in ac, tran and dc, as "OUT @ R1=1k"; op and s are found here only.
    runs: list[tuple[str, Results]] = field(default_factory=list)


def _has(directives: str, word: str) -> bool:
    return any(line.split()[0].lower() == word for line in directives.splitlines() if line.split())


def parse_ac(directives: str) -> ACSweep:
    """Read the ``.ac`` line, for example ``.ac dec 20 10 1Meg``."""
    lines = [ln.split() for ln in directives.splitlines() if ln.split()[:1] and ln.split()[0].lower() == ".ac"]
    if not lines:
        raise SimulationError("There is no .ac line in the Simulation panel. Add one, such as: .ac dec 20 10 1Meg")
    if len(lines) > 1:
        raise SimulationError("There is more than one .ac line. Keep one.")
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


def parse_tran(directives: str) -> tuple[TranSpan, float]:
    """Read the ``.tran`` line: ``.tran [step] stop [start [longest step]] [uic]``.

    Returns the span and the printing step. That step does not limit the time
    step, which is chosen for accuracy; it only sets the edges of pulses that have none.
    """
    lines = [ln.split() for ln in directives.splitlines() if ln.split() and ln.split()[0].lower() == ".tran"]
    if len(lines) > 1:
        raise SimulationError("There is more than one .tran line. Keep one.")
    words = lines[0][1:]
    uic = bool(words) and words[-1].lower() == "uic"
    values = [parse_value(w) for w in (words[:-1] if uic else words)]
    if not 1 <= len(values) <= 4 or None in values:
        raise SimulationError(f"Could not read '{' '.join(lines[0])}'. Write it as: .tran 1u 10m")
    if len(values) == 1:
        values.insert(0, 0.0)
    step, stop, start, longest = (values + [0.0, 0.0])[:4]
    if min(step, start, longest) < 0 or stop <= start:
        raise SimulationError("The .tran times must be positive, with the stop time after the start.")
    return TranSpan(stop, start, longest or math.inf, uic), step or stop / 1000


def _check_supported(circuit: Circuit) -> None:
    unknown = [f"{e.refdes} ({part_type(e)})" for e in circuit.elements if find_part(e) is None]
    if unknown:
        raise SimulationError("These parts are not supported yet: " + ", ".join(unknown))
    for el in circuit.elements:  # a custom symbol may name a part type and have other pins
        kind = part_type(el)
        if kind in NETLIST_PARTS:
            continue
        expected = standard_pins()[kind]
        if {number for number, _name, _net in el.pins} != expected:
            raise SimulationError(
                f"{el.refdes}: its symbol simulates as {kind}, so its pins must be numbered "
                f"{', '.join(map(str, sorted(expected)))}. Change the pins, or \"Simulate as\", in the symbol editor.")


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
        kind = find_part(el)
        for tie in kind.dc_ties if dc else kind.ties:
            first, *rest = (GROUND if pin == 0 else nets[pin - 1] for pin in tie)
            for other in rest:
                group[find(other)] = find(first)
        if part_type(el) in ("vccs", "cccs", "linear_current"):
            current_driven.update(nets[:2])
    settled = {find(GROUND)} | {find(net) for net in current_driven}
    floating = sorted(net for net in group if find(net) not in settled)
    if floating:
        raise SimulationError(f"These nets have no {'DC ' if dc else ''}path to ground: " + ", ".join(floating))


def _natural(net: str) -> list:
    """Sorts net 2 before net 10, and the nets inside a netlist's subcircuits last."""
    return [":" in net] + [int(word) if word.isdecimal() else word for word in re.split(r"([0-9]+)", net)]


def _build(circuit: Circuit, folder: Path | None, default_edge: float = 1e-9,
           models: Iterable[tuple[str, str, float]] = (), in_time: bool = False) -> System:
    """The circuit's equations. ``models`` has (model, parameter, value) changes to its models."""
    circuit = with_global_q(circuit)
    _check_supported(circuit)
    _check_grounded(circuit)
    system = System(sorted({net for e in circuit.elements for _n, _name, net in e.pins}, key=_natural), GROUND)
    system.default_edge = default_edge
    system.in_time = in_time
    system.folder = folder or Path()
    system.models = load_models(circuit.model_files, circuit.directives, folder)
    for change in models:
        system.models.change(*change)
    system.substrates = {e.refdes.lower(): e for e in circuit.elements if part_type(e) in SUBSTRATES}
    # the sources that name a voltage source for its current come last, when those sources are in place
    for el in sorted(circuit.elements, key=lambda e: bool(e.props.get("sources"))):
        find_part(el).stamp(el, system)
    couple_inductors(circuit.elements, system)
    return system


def _notes(circuit: Circuit, system: System) -> list[str]:
    notes = {}
    for el in circuit.elements:
        if part_type(el) in WITH_MODEL:
            model = system.models.lookup(el.props.get("model", ""))
            if model.ignored:
                notes[model.name] = f"Model {model.name}: these parameters are not used: {', '.join(model.ignored)}."
    return list(notes.values()) + [f"{p.refdes}: {', '.join(p.outside)}. The result is less accurate there."
                                   for p in system.planar if p.outside] + system.notes


def _still_notes(system: System, only=None) -> list[str]:
    """Files of measured data seldom start at 0 Hz."""
    return [f"{p.refdes}: {p.file} starts at {_hertz(p.span[0])}. Below that the part is taken as {p.below}." if p.below else
            f"{p.refdes}: {p.file} starts at {_hertz(p.span[0])}. At DC the real part of its first values is used, "
            "which may be far from the truth." for p in system.measured if p.span[0] > 0 and only in (None, p)]


def _model_notes(system: System) -> list[str]:
    """What transient analysis makes of S-parameters."""
    notes = []
    for p in system.measured:
        model, (low, high) = fit(p.network), p.span
        where = f"below {_hertz(low)} and above {_hertz(high)}" if low and not p.below else f"above {_hertz(high)}"
        notes.append(f"{p.refdes}: transient analysis uses a model with {model.order} poles, within {max(model.error, 1e-6):.1g} of the "
                     f"S-parameters in {p.file}. It is a guess {where}.")
        if p.below:
            notes += _still_notes(system, p)
    return notes


def _hertz(f: float) -> str:
    size, unit = next(((s, u) for s, u in ((1e9, "GHz"), (1e6, "MHz"), (1e3, "kHz")) if f >= s), (1.0, "Hz"))
    return f"{f / size:.6g} {unit}"


Progress = Callable[[float], bool]


def simulate(circuit: Circuit, folder: Path | None = None, progress: Progress | None = None,
             with_params: Callable[[dict[str, float]], Circuit] | None = None) -> Results:
    """Run what the Simulation panel asks for. Model files are looked up in ``folder``.

    ``progress`` is called with the fraction done; returning False stops the run, which raises :class:`Cancelled`.
    ``with_params`` gives a netlist's circuit for other values of its parameters. A schematic's are worked out here.
    """
    if with_params is None:
        drawn = circuit
        circuit = Parameters(drawn.directives).apply(drawn)

        def with_params(params: dict[str, float]) -> Circuit:
            return Parameters(drawn.directives, params).apply(drawn)

    steps = parse_steps(circuit.directives)
    if not steps:
        return _simulate(expand(circuit), folder, progress)
    count = math.prod(len(s.values) for s in steps)
    runs = []
    for n, values in enumerate(product(*(s.values for s in steps))):
        label = ", ".join(s.label(v) for s, v in zip(steps, values, strict=True))
        if progress and not progress(n / count):
            raise Cancelled
        try:
            changes = list(zip(steps, values, strict=True))
            params = {s.target: v for s, v in changes if s.kind == "param"}
            changed = with_params(params) if params else circuit
            parts = [(s.target, v) for s, v in changes if s.kind == "part"]
            on_blocks = [c for c in parts if is_block(changed, c[0])]  # a block's values, before its parts take its place
            for target, v in on_blocks:
                changed = with_part(changed, target, v)
            changed = expand(changed)
            for target, v in (c for c in parts if c not in on_blocks):
                changed = with_part(changed, target, v)
            models = [(s.target, s.key, v) for s, v in changes if s.kind == "model"]
            part_done = (lambda done, n=n: progress((n + done) / count)) if progress else None
            runs.append((label, _simulate(changed, folder, part_done, models)))
        except SimulationError as exc:
            raise SimulationError(f"With {label}: {exc}") from exc
    return _together(runs)


def _together(runs: list[tuple[str, Results]]) -> Results:
    """The curves of all steps side by side."""
    first = runs[0][1]
    out = Results(notes=list(dict.fromkeys(note for _label, r in runs for note in r.notes)), runs=runs)

    def curves(results: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        # the same net in every run, then the next net
        names = dict.fromkeys(name for table in results for name in table)
        return {name + (", " if SEPARATOR in name else SEPARATOR) + label: table[name]
                for name in names for (label, _r), table in zip(runs, results, strict=True) if name in table}

    for kind, axis in (("ac", "freqs"), ("dc", "values")):
        parts = [getattr(r, kind) for _label, r in runs]
        if parts[0] is None:
            continue
        x = getattr(parts[0], axis)
        if any(not np.array_equal(getattr(p, axis), x) for p in parts):
            raise SimulationError(f"The .{kind} line must cover the same range in every step.")
        setattr(out, kind, replace(parts[0], voltages=curves([p.voltages for p in parts]),
                                   currents=curves([_named(p.currents) for p in parts])))
    if first.tran:
        # each run chose its own time points; straight lines between them are what a plot draws anyway
        times = np.unique(np.concatenate([r.tran.times for _label, r in runs]))

        def on_all(tran: TranResult, table: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            return {name: np.interp(times, tran.times, y, left=np.nan, right=np.nan) for name, y in table.items()}

        out.tran = TranResult(times, curves([on_all(r.tran, r.tran.voltages) for _label, r in runs]),
                              curves([on_all(r.tran, _named(r.tran.currents)) for _label, r in runs]))
    return out


def _named(currents: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """I(V1) for a branch; a device's current, such as IC(Q1), has its name already."""
    return {name if "(" in name else f"I({name})": i for name, i in currents.items()}


def _simulate(circuit: Circuit, folder: Path | None, progress: Progress | None,
              models: list[tuple[str, str, float]] = ()) -> Results:
    wants_ac, wants_op, wants_tran, wants_dc = (_has(circuit.directives, w) for w in (".ac", ".op", ".tran", ".dc"))
    if not (wants_ac or wants_op or wants_tran or wants_dc):
        raise SimulationError("The schematic does not say what to run. Choose Place > Analysis Directive, or type a line in "
                              "the Simulation panel, such as .ac dec 20 10 1Meg for a frequency response.")
    tran = parse_tran(circuit.directives) if wants_tran else None
    results = Results()
    if wants_ac or wants_op:
        results = _run(circuit, parse_ac(circuit.directives) if wants_ac else None, wants_op, folder, models)
    share = 0.5 if tran and wants_dc else 1.0
    if wants_dc:
        results.dc, notes = _dc_sweep(circuit, folder, (lambda done: progress(share * done)) if progress else None, models)
        results.notes = list(dict.fromkeys(results.notes + notes))
    if tran:
        later = (lambda done: progress(1 - share + share * done)) if progress else None
        results.tran, notes = _transient(circuit, *tran, folder, later, models)
        results.notes = list(dict.fromkeys(results.notes + notes))
    return results


def _dc_sweep(circuit: Circuit, folder: Path | None, progress, models=()) -> tuple[DCResult, list[str]]:
    sweeps = parse_dc(circuit.directives)
    system = _build(circuit, folder, models=models)
    _check_grounded(circuit, dc=True)
    known = {name.lower(): name for name in system.levels}
    names = []
    for s in sweeps:
        if s.target.lower() not in known:
            part = next((e.refdes for e in circuit.elements if e.refdes.lower() == s.target.lower()), "")
            raise SimulationError(f"The .dc line sweeps {s.target}, but " + (
                f"{part} is not a voltage or current source. To change a part, use .step, such as: .step {part} list 1k 2k"
                if part else "there is no source with that name."))
        names.append(known[s.target.lower()])
    inner, outer = sweeps[0], sweeps[1:]
    voltages: dict[str, np.ndarray] = {}
    currents: dict[str, np.ndarray] = {}
    # the outer sources change slowest; each curve goes through the whole inner sweep
    cases = [tuple(reversed(case)) for case in product(*(s.values for s in reversed(outer)))]
    table = [[value, *case] for case in cases for value in inner.values]
    states, bias = sweep_dc(system, [(name, [row[i] for row in table]) for i, name in enumerate(names)], progress)
    order = np.argsort(inner.values, kind="stable")
    count = len(inner.values)
    for n, case in enumerate(cases):
        where = slice(n * count, (n + 1) * count)
        label = ", ".join(replace(s, target=name).label(v) for s, name, v in zip(outer, names[1:], case, strict=True))
        suffix = SEPARATOR + label if label else ""
        here = states[where][order]
        voltages.update({net + suffix: here[:, i] for i, net in enumerate(system.nets)})
        amps = {name: here[:, row] for name, row in system.currents().items()}
        amps.update(_device_currents(system, [bias[where][i] for i in order]))
        currents.update({name + suffix: i for name, i in _named(amps).items()})

    def by_net(curves: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        size = len(curves) // len(cases)
        items = list(curves.items())
        return dict(items[n * size + i] for i in range(size) for n in range(len(cases)))

    return (DCResult(names[0], system.levels[names[0]][0], np.array(inner.values)[order], by_net(voltages), by_net(currents)),
            _notes(circuit, system) + _still_notes(system))


def _device_currents(system: System, bias: list[list[np.ndarray]]) -> dict[str, np.ndarray]:
    """Each device's currents, such as IC(Q1), from its control voltages at every point."""
    currents = {}
    for i, dev in enumerate(system.devices):
        table = [dev.bias(controls[i]) for controls in bias]
        for name in table[0]:
            if name.startswith("I"):
                currents[f"{name}({dev.refdes})"] = np.array([row[name] for row in table])
    return currents


def _transient(circuit: Circuit, span: TranSpan, step: float, folder: Path | None, progress,
               models=()) -> tuple[TranResult, list[str]]:
    system = _build(circuit, folder, step, models, in_time=True)
    notes = _notes(circuit, system) + _model_notes(system)
    if not span.use_initial:
        _check_grounded(circuit, dc=True)
        ignored = [e.refdes for e in circuit.elements if e.props.get("ic", "").strip()]
        if ignored:
            notes.append(f"The initial values of {', '.join(ignored)} were not used. Add uic to the end of the .tran line "
                         "to start from them.")
    lossless = [e.refdes for e in circuit.elements if e.props.get("q", "").strip() and not touchstone_file(e) and parasitics(e).loss]
    if lossless:
        notes.append(f"{', '.join(lossless)}: transient analysis leaves out the loss of a Q that has no frequency. "
                     "Type the frequency where the Q holds to include it.")
    joins = [p.refdes for p in system.planar if p.join]
    if len(joins) < len(system.planar):
        notes.append(f"{', '.join(p.refdes for p in system.planar if not p.join)}: transient analysis leaves out the loss of "
                     "microstrip and stripline, and how they change with frequency.")
    if joins:
        notes.append(f"{', '.join(joins)}: transient analysis treats bends, tees and crosses as plain connections.")
    times, states, bias = run_transient(system, span, progress)
    keep = times >= span.start
    currents = {name: states[keep, row] for name, row in system.currents().items()}
    currents.update(_device_currents(system, [b for b, k in zip(bias, keep, strict=True) if k]))
    return TranResult(times[keep], {net: states[keep, i] for i, net in enumerate(system.nets)}, currents), notes


def run_ac(circuit: Circuit, sweep: ACSweep | None = None, folder: Path | None = None) -> ACResult:
    return _run(circuit, sweep or parse_ac(circuit.directives), False, folder).ac


def _run(circuit: Circuit, sweep: ACSweep | None, wants_op: bool, folder: Path | None, models=()) -> Results:
    system = _build(circuit, folder, models=models)
    results = Results(notes=_notes(circuit, system))
    # a linear circuit has the same AC behavior at any bias, so it needs no DC path to ground
    if wants_op or system.devices:
        _check_grounded(circuit, dc=True)
        results.notes += _still_notes(system)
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
        high = [p for p in system.planar if freqs[-1] > p.highest * (1 + 1e-9)]
        if high:
            results.notes.append(f"{', '.join(p.refdes for p in high)}: the microstrip formulas were made for frequencies "
                                 f"up to {min(p.highest for p in high) / 1e9:.3g} GHz at this height.")
        for p in system.measured:
            low, high = p.span
            if p.below:
                if freqs[0] < low * (1 - 1e-9) and not (wants_op or system.devices):  # else it is said already
                    results.notes += _still_notes(system, p)
                if freqs[-1] > high * (1 + 1e-9):
                    results.notes.append(f"{p.refdes}: {p.file} ends at {_hertz(high)}. Above that its last values are used, so the result "
                                         "there is a guess.")
            elif freqs[0] < low * (1 - 1e-9) or freqs[-1] > high * (1 + 1e-9):
                results.notes.append(f"{p.refdes}: {p.file} covers {_hertz(low)} to {_hertz(high)}. Outside that range its first or last "
                                     "values are used, so the result there is a guess.")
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
