"""What each schemcap part type adds to the equations.

To support a new part, write a stamp function and register it with
:func:`part` under the part's type name (the ``type`` in schemcap's
circuit-format.md). ``ties`` lists the groups of pins, by number, whose
voltages the part ties to each other; 0 means ground. It is used to find nets
with no path to ground. ``dc_ties`` is the same at DC, where it differs.
"""

from __future__ import annotations

import cmath
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
from schemcap.core.netlist import Element
from schemcap.core.values import parse_value

from . import junctions
from .errors import SimulationError
from .mna import GROUND, Port, System
from .planar import LIGHT, Microstrip, Shape, Stripline, series_and_shunt
from .rational import fit
from .semiconductors import Bipolar, Diode, Geometry, Jfet, Mosfet, Switch, SwitchLaw
from .touchstone import Network, ports_in, read_network
from .two_terminal import described
from .waves import Constant, Exponential, FrequencyModulated, PiecewiseLinear, Sine, pulse


@dataclass(frozen=True)
class Part:
    stamp: Callable[[Element, System], None]
    ties: tuple[tuple[int, ...], ...]
    dc_ties: tuple[tuple[int, ...], ...]


PARTS: dict[str, Part] = {}
NETLIST_PARTS: dict[str, Part] = {}  # parts that only a SPICE netlist can ask for: they have no symbol


def part(*types: str, ties: tuple[tuple[int, ...], ...] = ((1, 2),), dc_ties: tuple[tuple[int, ...], ...] | None = None,
         table: dict[str, Part] = PARTS):
    def register(fn):
        for t in types:
            table[t] = Part(fn, ties, ties if dc_ties is None else dc_ties)
        return fn
    return register


def part_type(el: Element) -> str:
    return el.netlist.get("type") or el.symbol_id


def find_part(el: Element) -> Part | None:
    kind = part_type(el)
    return PARTS.get(kind) or NETLIST_PARTS.get(kind)


def number(el: Element, key: str, default: float | None = None) -> float:
    text = (el.props.get(key) or "").strip()
    if not text and default is not None:
        return default
    value = parse_value(text)
    if value is None:
        raise SimulationError(f"{el.refdes}: {key} '{text}' is not a number.")
    return value


def positive(el: Element, key: str) -> float:
    value = number(el, key)
    if value <= 0:
        raise SimulationError(f"{el.refdes}: {key} must be greater than zero.")
    return value


def nodes(el: Element, system: System) -> list[int]:
    return [system.node(net) for _num, _name, net in sorted(el.pins)]


# -- building blocks -------------------------------------------------------------
def _capacitance(s: System, a: int, b: int, farads: float) -> None:
    for row, col, sign in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
        s.add_c(row, col, sign * farads)


def _resistance(s: System, el: Element, a: int, b: int, ohms: float) -> None:
    if ohms == 0:
        raise SimulationError(f"{el.refdes}: a resistance is zero. Use a wire instead.")
    s.add_conductance(a, b, 1 / ohms)


def _voltage(s: System, name: str, a: int, b: int, ac: float = 0.0, dc: float = 0.0, wave=None) -> int:
    """V(a) - V(b) = the source value. Returns the branch, for adding control terms to its row."""
    i = s.branch(name)
    s.add_branch_kcl(i, a, b)
    s.add_b(i, ac)
    s.add_source(i, dc, wave or Constant(dc))
    return i


def _inductance(s: System, name: str, a: int, b: int, henries: float) -> int:
    i = _voltage(s, name, a, b)
    s.add_c(i, i, -henries)  # V(a) - V(b) - jwL I = 0
    return i


def _mutual(s: System, i: int, j: int, henries: float) -> None:
    s.add_c(i, j, -henries)
    s.add_c(j, i, -henries)


# -- basic parts -----------------------------------------------------------------
@part("resistor")
def resistor(el: Element, s: System) -> None:
    if touchstone_file(el):
        _part_from_file(el, s, "R")
        return
    _resistance(s, el, *nodes(el, s), number(el, "value"))


@dataclass(frozen=True)
class Parasitics:
    """What is in series with an ideal capacitor or inductor."""

    ohms: float = 0.0
    henries: float = 0.0
    loss: float = 0.0  # 1 / Q for a Q that is the same at every frequency, else zero


def parasitics(el: Element) -> Parasitics:
    """From ESR and ESL, or from Q in the place of ESR. Empty settings are zero, and an empty Q is no loss.

    Q is the reactance of the part's value over its series resistance. When the frequency where it
    holds is given, that makes a fixed resistance.
    """
    ohms, henries = number(el, "esr", 0.0), number(el, "esl", 0.0)
    for key, value in (("ESR", ohms), ("ESL", henries)):
        if value < 0:
            raise SimulationError(f"{el.refdes}: {key} must not be negative.")
    if not el.props.get("q", "").strip():
        return Parasitics(ohms, henries)
    q = positive(el, "q")
    if ohms:
        raise SimulationError(f"{el.refdes}: ESR and Q are both set. They say the same thing, so clear one of them.")
    if not el.props.get("fq", "").strip():
        return Parasitics(0.0, henries, 1 / q)
    x = 2 * math.pi * positive(el, "fq") * positive(el, "value")
    return Parasitics(x / q if part_type(el) == "inductor" else 1 / (x * q), henries)


@part("capacitor", "capacitor_pol", dc_ties=())
def capacitor(el: Element, s: System) -> None:
    if touchstone_file(el):
        _part_from_file(el, s, "C")
        return
    a, b = nodes(el, s)
    farads = number(el, "value")
    extra = parasitics(el)
    if extra != Parasitics():
        i = _inductance(s, el.refdes, a, b, extra.henries)
        s.add_g(i, i, -extra.ohms)
        # the voltage v across the capacitance is an extra unknown: jw C v = I
        v = s.internal(f"{el.refdes} inside")
        s.add_g(i, v, -1.0)
        s.add_g(v, i, -1.0)
        s.add_c(v, v, farads)
        if extra.loss:  # v is then also across the loss, 1 / (wCQ): jw C v = (1 + j/Q) I, which holds at 0 Hz too
            s.add_varying(v, i, lambda freqs: np.full(len(freqs), -1j * extra.loss))
        s.start_charge[v] = farads * number(el, "ic", 0.0)
        return
    _capacitance(s, a, b, farads)
    for row, sign in ((a, 1), (b, -1)):
        s.start_charge[row] = s.start_charge.get(row, 0.0) + sign * farads * number(el, "ic", 0.0)


@part("inductor")
def inductor(el: Element, s: System) -> None:
    if touchstone_file(el):
        _part_from_file(el, s, "L")
        return
    henries, extra = number(el, "value"), parasitics(el)
    i = _inductance(s, el.refdes, *nodes(el, s), henries + extra.henries)
    if extra.ohms:
        s.add_g(i, i, -extra.ohms)
    if extra.loss:
        s.add_varying(i, i, lambda freqs: -2 * np.pi * freqs * henries * extra.loss)
    s.start_current[i] = number(el, "ic", 0.0)


@part("potentiometer", ties=((1, 2, 3),))
def potentiometer(el: Element, s: System) -> None:
    top, bottom, wiper = nodes(el, s)
    # a wiper at the end of its travel is a zero-ohm half, so allow it as a short
    for name, a, b, key in (("top", top, wiper, "r_top"), ("bottom", wiper, bottom, "r_bottom")):
        ohms = number(el, key)
        if ohms == 0:
            _voltage(s, f"{el.refdes} {name}", a, b)
        else:
            _resistance(s, el, a, b, ohms)


@part("switch")
def switch(el: Element, s: System) -> None:
    _resistance(s, el, *nodes(el, s), number(el, "roff" if el.props.get("state") == "open" else "ron"))


@part("crystal", dc_ties=())
def crystal(el: Element, s: System) -> None:
    """Rm, Lm and Cm in series, with Cp across them."""
    a, b = nodes(el, s)
    _capacitance(s, a, b, number(el, "cp"))
    i = _inductance(s, el.refdes, a, b, positive(el, "lm"))
    s.add_g(i, i, -number(el, "rm"))
    # the voltage v across Cm is an extra unknown: I = jw Cm v
    v = s.branch(f"{el.refdes} motional voltage")
    s.add_g(i, v, -1.0)
    s.add_g(v, i, 1.0)
    s.add_c(v, v, -positive(el, "cm"))


# -- sources ---------------------------------------------------------------------
def _points(el: Element) -> list[tuple[float, float]]:
    numbers = [parse_value(w) for w in el.props.get("points", "").replace(",", " ").split()]
    times = numbers[::2]
    if len(numbers) < 2 or len(numbers) % 2 or None in numbers or any(b <= a for a, b in pairwise(times)):
        raise SimulationError(f"{el.refdes}: could not read the points. Write time and value pairs with rising times, "
                              "such as: 0 0 1m 1")
    return list(zip(times, numbers[1::2], strict=True))


def waveform(el: Element, default_edge: float) -> tuple[float, Constant]:
    """A source's DC level for the operating point, and its waveform.

    The DC level of a sine is its offset, whatever the phase; of a pulse or a
    list of points, the first value. ``default_edge`` replaces a pulse edge of zero.

    A netlist's source names its waveform in ``waveform``, and its DC level in ``dc``. Without a DC level it
    has the value its waveform takes at time zero, as in SPICE.
    """
    kind = el.props.get("waveform")
    if not kind:
        return _waveform(el, part_type(el), default_edge)
    _level, wave = _waveform(el, kind, default_edge)
    return number(el, "dc", wave(0.0)), wave


def _waveform(el: Element, kind: str, default_edge: float) -> tuple[float, Constant]:
    if kind == "vsin":
        offset = number(el, "offset", 0.0)
        return offset, Sine(offset, number(el, "amplitude", 0.0), number(el, "freq", 0.0), number(el, "phase", 0.0),
                            number(el, "td", 0.0), number(el, "damping", 0.0))
    if kind == "vpulse":
        v1 = number(el, "v1", 0.0)
        rise, fall = (number(el, key, 0.0) or default_edge for key in ("tr", "tf"))
        return v1, pulse(v1, number(el, "v2", 0.0), number(el, "td", 0.0), rise, fall,
                         number(el, "pw", math.inf), number(el, "per", math.inf) or math.inf)
    if kind == "vpwl":
        points = _points(el)
        return points[0][1], PiecewiseLinear(points, delay=number(el, "td", 0.0))
    if kind == "exp":
        v1, rise_at = number(el, "v1"), number(el, "td1", 0.0)
        return v1, Exponential(v1, number(el, "v2"), rise_at, number(el, "tau1", 0.0) or default_edge,
                               number(el, "td2", rise_at + default_edge), number(el, "tau2", 0.0) or default_edge)
    if kind == "sffm":
        offset = number(el, "offset")
        return offset, FrequencyModulated(offset, number(el, "amplitude"), number(el, "freq"), number(el, "index"),
                                          number(el, "signal"))
    level = number(el, "value")
    return level, Constant(level)


def _ac(el: Element) -> complex:
    """The AC magnitude, with the phase that a netlist can give."""
    return cmath.rect(number(el, "ac", 0.0), math.radians(number(el, "ac_phase", 0.0)))


@part("vdc", "vsin", "vpulse", "vpwl")
def voltage_source(el: Element, s: System) -> None:
    dc, wave = waveform(el, s.default_edge)
    row = _voltage(s, el.refdes, *nodes(el, s), _ac(el), dc, wave)
    s.levels[el.refdes] = ("V", dc, [(row, 1.0)])


@part("idc", ties=())  # an ideal current source does not fix a voltage
def current_source(el: Element, s: System) -> None:
    a, b = nodes(el, s)  # current flows from pin 1 through the source to pin 2, as in SPICE
    ac, (dc, wave) = _ac(el), waveform(el, s.default_edge)
    s.levels[el.refdes] = ("A", dc, [(row, sign) for row, sign in ((a, -1.0), (b, 1.0)) if row != GROUND])
    for node, sign in ((a, -1), (b, 1)):
        s.add_b(node, sign * ac)
        s.add_source(node, dc, wave, sign)


@part("rfport")
def rf_port(el: Element, s: System) -> None:
    """A source with the port's AC magnitude behind the port impedance."""
    i = _voltage(s, el.refdes, *nodes(el, s), _ac(el))
    z0 = positive(el, "z0")
    s.add_g(i, i, -z0)
    s.ports.append(Port(el.refdes, el.props.get("num", "").strip(), z0, *nodes(el, s), i))


@part("vcvs")
def vcvs(el: Element, s: System) -> None:
    a, b, ca, cb = nodes(el, s)
    gain = number(el, "gain")
    i = _voltage(s, el.refdes, a, b)
    s.add_g(i, ca, -gain)
    s.add_g(i, cb, gain)


@part("vccs", ties=())
def vccs(el: Element, s: System) -> None:
    a, b, ca, cb = nodes(el, s)
    gm = number(el, "gm")
    for row, col, sign in ((a, ca, 1), (a, cb, -1), (b, ca, -1), (b, cb, 1)):
        s.add_g(row, col, sign * gm)


@part("ccvs", ties=((1, 2), (3, 4)))
def ccvs(el: Element, s: System) -> None:
    a, b, ca, cb = nodes(el, s)
    control = _voltage(s, f"{el.refdes} control", ca, cb)
    i = _voltage(s, el.refdes, a, b)
    s.add_g(i, control, -number(el, "transres"))


@part("cccs", ties=((3, 4),))
def cccs(el: Element, s: System) -> None:
    a, b, ca, cb = nodes(el, s)
    control = _voltage(s, f"{el.refdes} control", ca, cb)
    gain = number(el, "gain")
    s.add_g(a, control, gain)
    s.add_g(b, control, -gain)


def _controls(el: Element, s: System) -> list[tuple[int, float]]:
    """What sets a netlist's controlled source, as (unknown, gain) pairs.

    ``gains`` has a number for each controlling voltage (pins 3-4, 5-6 and so on), or for each voltage
    source in ``sources`` whose current controls it.
    """
    gains = [float(g) for g in el.props["gains"].split()]
    sources = el.props.get("sources", "").split()
    if sources:
        return [(s.branch_row(name), gain) for name, gain in zip(sources, gains, strict=True)]
    pins = nodes(el, s)[2:]
    return [pair for plus, minus, gain in zip(pins[::2], pins[1::2], gains, strict=True)
            for pair in ((plus, gain), (minus, -gain))]


@part("linear_voltage", table=NETLIST_PARTS)
def linear_voltage(el: Element, s: System) -> None:
    """SPICE's E and H: a constant plus a sum of gains times voltages, or currents."""
    a, b = nodes(el, s)[:2]
    i = _voltage(s, el.refdes, a, b, dc=number(el, "constant", 0.0))
    for unknown, gain in _controls(el, s):
        s.add_g(i, unknown, -gain)


@part("linear_current", ties=(), table=NETLIST_PARTS)
def linear_current(el: Element, s: System) -> None:
    """SPICE's G and F: the same as a current, from pin 1 through the source to pin 2."""
    constant = number(el, "constant", 0.0)
    for node, sign in zip(nodes(el, s)[:2], (1, -1), strict=True):
        s.add_dc(node, -sign * constant)
        for unknown, gain in _controls(el, s):
            s.add_g(node, unknown, sign * gain)


@part("opamp", ties=((3, 0),))
def opamp(el: Element, s: System) -> None:
    plus, minus, out = nodes(el, s)
    gain = number(el, "gain")
    i = _voltage(s, el.refdes, out, GROUND)
    s.add_g(i, plus, -gain)
    s.add_g(i, minus, gain)


@part("opamp_diff", ties=((3, 4, 0),))
def opamp_diff(el: Element, s: System) -> None:
    """Each output moves by half the gain, in opposite directions, about the common-mode level."""
    plus, minus, out_p, out_n = nodes(el, s)
    half = number(el, "gain") / 2
    for name, out, gain in (("out+", out_p, half), ("out-", out_n, -half)):
        i = _voltage(s, f"{el.refdes} {name}", out, GROUND, dc=number(el, "vocm", 0.0))
        s.add_g(i, plus, -gain)
        s.add_g(i, minus, gain)


# -- transformers and coupled inductors --------------------------------------------
@part("transformer", ties=((1, 2), (3, 4)))
def transformer(el: Element, s: System) -> None:
    p1, p2, s1, s2 = nodes(el, s)
    lp, ls, k = positive(el, "lp"), positive(el, "ls"), number(el, "k")
    if abs(k) > 1:
        raise SimulationError(f"{el.refdes}: the coupling factor must be between -1 and 1.")
    _mutual(s, _inductance(s, f"{el.refdes} primary", p1, p2, lp),
            _inductance(s, f"{el.refdes} secondary", s1, s2, ls), k * math.sqrt(lp * ls))


@part("ideal_xfmr", ties=((1, 2), (3, 4)))
def ideal_transformer(el: Element, s: System) -> None:
    """V(secondary) = n V(primary); I(primary) = -n I(secondary)."""
    p1, p2, s1, s2 = nodes(el, s)
    n = number(el, "n")
    i = _voltage(s, f"{el.refdes} secondary", s1, s2)
    s.add_g(i, p1, -n)
    s.add_g(i, p2, n)
    s.add_g(p1, i, -n)
    s.add_g(p2, i, n)


@part("coupling", ties=())
def coupling(_el: Element, _s: System) -> None:
    """Has no pins; :func:`couple_inductors` adds it once every inductor is in place."""


def couple_inductors(elements: list[Element], s: System) -> None:
    coils = {e.refdes.upper(): e for e in elements if part_type(e) == "inductor"}
    factors: dict[tuple[str, str], float] = {}
    for el in elements:
        if part_type(el) != "coupling":
            continue
        names = el.props.get("inductors", "").replace(",", " ").upper().split()
        missing = [n for n in names if n not in coils]
        if missing:
            raise SimulationError(f"{el.refdes}: there is no inductor called {', '.join(missing)}.")
        if len(names) < 2 or len(set(names)) < len(names):
            raise SimulationError(f"{el.refdes}: name two or more different inductors, such as: L1 L2")
        for name in names:
            if touchstone_file(coils[name]):
                raise SimulationError(f"{el.refdes}: {name} has a Touchstone file, which says nothing about its coupling to other coils. "
                                      "Clear the file, or take it out of the coupling.")
        k = number(el, "k")
        for a, b in combinations(sorted(names), 2):
            if (a, b) in factors:
                raise SimulationError(f"{el.refdes}: {a} and {b} are already coupled by another part.")
            factors[a, b] = k
    if not factors:
        return
    used = sorted({n for pair in factors for n in pair})
    matrix = np.eye(len(used))
    for (a, b), k in factors.items():
        i, j = used.index(a), used.index(b)
        matrix[i, j] = matrix[j, i] = k
    # otherwise the coils could deliver more energy than was put in
    if np.linalg.eigvalsh(matrix)[0] < -1e-9:
        raise SimulationError(f"No real set of coils can have these coupling factors between {', '.join(used)}. "
                              "Each must be between -1 and 1, and coils that both couple tightly to a third "
                              "must also couple to each other.")
    for (a, b), k in factors.items():
        m = k * math.sqrt(positive(coils[a], "value") * positive(coils[b], "value"))
        _mutual(s, s.branch_row(coils[a].refdes), s.branch_row(coils[b].refdes), m)


# -- transmission lines ------------------------------------------------------------
def _arrives(s: System, row: int, here, there, z0: float, delay: float, add=None) -> None:
    """V - z0 I at one end equals V + z0 I at the other end, ``delay`` earlier.

    Each end is (voltage terms, current terms), as (unknown, factor) pairs. ``add`` is
    :meth:`System.add_delayed`, or :meth:`System.add_still` to leave AC analysis out.
    """
    add = add or s.add_delayed
    (v, i), (v_far, i_far) = here, there
    for col, factor in v:
        add(row, col, factor, 0.0)
    for col, factor in i:
        add(row, col, -z0 * factor, 0.0)
    for col, factor in v_far:
        add(row, col, -factor, delay)
    for col, factor in i_far:
        add(row, col, -z0 * factor, delay)


def _port_current(s: System, name: str, a: int, b: int) -> int:
    """A current unknown entering at ``a`` and leaving at ``b``; its row is still empty."""
    i = s.branch(name)
    s.add_g(a, i, 1.0)
    s.add_g(b, i, -1.0)
    return i


@part("tline", ties=((1, 2), (3, 4)), dc_ties=((1, 3), (2, 4)))
def transmission_line(el: Element, s: System) -> None:
    a, a_ref, b, b_ref = nodes(el, s)
    z0, delay = positive(el, "z0"), number(el, "td")
    i, j = _port_current(s, f"{el.refdes} in", a, a_ref), _port_current(s, f"{el.refdes} out", b, b_ref)
    near = [(a, 1.0), (a_ref, -1.0)], [(i, 1.0)]
    far = [(b, 1.0), (b_ref, -1.0)], [(j, 1.0)]
    _arrives(s, i, near, far, z0, delay)
    _arrives(s, j, far, near, z0, delay)


def _stub(el: Element, s: System, reflection: float) -> None:
    """The wave returns after two trips, reflected by an open (+1) or a short (-1)."""
    (a,) = nodes(el, s)
    z0, delay = positive(el, "z0"), 2 * number(el, "td")
    i = _port_current(s, el.refdes, a, GROUND)
    _arrives(s, i, ([(a, 1.0)], [(i, 1.0)]), ([(a, reflection)], [(i, reflection)]), z0, delay)


@part("stub_open", ties=((1, 0),), dc_ties=())
def stub_open(el: Element, s: System) -> None:
    _stub(el, s, 1.0)


@part("stub_short", ties=((1, 0),))
def stub_short(el: Element, s: System) -> None:
    _stub(el, s, -1.0)


@part("coupled_lines", ties=((1, 2, 3, 4, 0),), dc_ties=((1, 2), (3, 4)))
def coupled_lines(el: Element, s: System) -> None:
    """Lines 1-2 and 3-4 over a common ground, as an even and an odd mode with equal delay."""
    pins = nodes(el, s)
    delay = number(el, "length") / 360 / positive(el, "freq")
    i1, i2, i3, i4 = (_port_current(s, f"{el.refdes} pin {n}", node, GROUND) for n, node in enumerate(pins, 1))
    p1, p2, p3, p4 = pins
    for sign, z0, row_near, row_far in ((1.0, positive(el, "z0e"), i1, i2), (-1.0, positive(el, "z0o"), i3, i4)):
        near = [(p1, 1.0), (p3, sign)], [(i1, 1.0), (i3, sign)]
        far = [(p2, 1.0), (p4, sign)], [(i2, 1.0), (i4, sign)]
        _arrives(s, row_near, near, far, z0, delay)
        _arrives(s, row_far, far, near, z0, delay)


# -- microstrip and stripline --------------------------------------------------------
_UNIT = re.compile(r"\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)\s*(cm|in|inch|inches)\s*", re.IGNORECASE)
_METERS = {"cm": 0.01, "in": 0.0254, "inch": 0.0254, "inches": 0.0254}
SUBSTRATES = {"msubstrate": "microstrip", "ssubstrate": "stripline"}


def meters(text: str) -> float | None:
    """Elsewhere units are ignored, but here 1cm and 0.5in must not be read as meters."""
    found = _UNIT.fullmatch(text)
    return float(found[1]) * _METERS[found[2].lower()] if found else parse_value(text)


def length(el: Element, key: str, most: float = 0.1) -> float:
    """A length in meters."""
    value = meters((el.props.get(key) or "").strip())
    if value is None:
        value = number(el, key)  # which says what is wrong
    if value > most:
        raise SimulationError(f"{el.refdes}: {key} is {value:g} meters. Lengths need a unit, such as 3mm, 20mil or 35um.")
    if value < 0:
        raise SimulationError(f"{el.refdes}: {key} must not be negative.")
    return value


def _size(el: Element, key: str, most: float = 0.1) -> float:
    value = length(el, key, most)
    if value == 0:
        raise SimulationError(f"{el.refdes}: {key} must be greater than zero.")
    return value


@dataclass(frozen=True)
class Planar:
    """What the notes say about a microstrip or stripline part."""
    refdes: str
    outside: list[str]  # the dimensions outside the range of the formulas
    highest: float  # the frequency up to which they were made
    join: bool = False  # it is a plain connection in transient analysis


@dataclass(frozen=True)
class PlanarLine:
    refdes: str
    shape: Shape
    length: float
    resistivity: float = 0.0
    tand: float = 0.0


def _substrate(el: Element, s: System, kind: str) -> Element:
    name = (el.props.get("subst") or "").strip()
    found = s.substrates.get(name.lower())
    if found is None:
        raise SimulationError(f"{el.refdes}: there is no substrate called '{name}'. Place a {SUBSTRATES[kind]} substrate, and "
                              "type its name as the part's Substrate.")
    if part_type(found) != kind:
        raise SimulationError(f"{el.refdes} needs a {SUBSTRATES[kind]} substrate, and {found.refdes} is a "
                              f"{SUBSTRATES[part_type(found)]} substrate.")
    return found


def _material(el: Element) -> dict[str, float]:
    er, tand, rho = number(el, "er"), number(el, "tand", 0.0), number(el, "rho", 0.0)
    if er < 1:
        raise SimulationError(f"{el.refdes}: er must be 1 or more.")
    if min(tand, rho) < 0:
        raise SimulationError(f"{el.refdes}: tand and rho must not be negative.")
    return {"er": er, "tand": tand, "rho": rho}


def planar_line(el: Element, s: System) -> PlanarLine:
    """The dimensions of a microstrip or stripline part, or pair of lines, and of its substrate."""
    kind = part_type(el)
    width, long = _size(el, "w"), _size(el, "l", most=10)
    gap = _size(el, "s") if kind in ("mcoupled", "scoupled") else None
    if kind == "microstrip":  # it has its own permittivity and height, and no loss or metal thickness
        shape = Microstrip(width, _material(el)["er"], 0.0, height=_size(el, "h"))
        return PlanarLine(el.refdes, shape, long)
    below = _substrate(el, s, "msubstrate" if kind in ("mline", "mcoupled") else "ssubstrate")
    material, thickness = _material(below), length(below, "t")
    if kind in ("mline", "mcoupled"):
        shape = Microstrip(width, material["er"], thickness, gap, _size(below, "h"))
    else:
        spacing = _size(below, "b")
        low = _size(below, "h1") if (below.props.get("h1") or "").strip() else None
        if (low or 0.0) + thickness >= spacing:
            raise SimulationError(f"{below.refdes}: the strip does not fit between the planes. Check b, t and h1.")
        shape = Stripline(width, material["er"], thickness, gap, spacing, low)
        if gap is not None and shape.off_center:
            raise SimulationError(f"{el.refdes}: coupled striplines must lie midway between the planes. Leave h1 of "
                                  f"{below.refdes} blank.")
    return PlanarLine(el.refdes, shape, long, material["rho"], material["tand"])


class _Waves:
    """What the two ends of a lossy line do to each other, for each mode, at each frequency.

    With sums and differences of the ends' voltages and currents, no term grows without limit: not at 0 Hz,
    where a line with resistance has no finite impedance, nor at half a wavelength, nor with a very high loss.
    """

    def __init__(self, line: PlanarLine, length: Callable[[np.ndarray], np.ndarray] | None = None):
        """``length`` is for a line whose length changes with frequency."""
        self.line = line
        self.length = length or (lambda _freqs: line.length)
        self.freqs = None
        self.terms: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def term(self, mode: int, which: int, factor: float) -> Callable[[np.ndarray], np.ndarray]:
        def values(freqs: np.ndarray) -> np.ndarray:
            if self.freqs is not freqs:
                self.freqs, self.terms = freqs, [self._terms(*both, self.length(freqs)) for both in series_and_shunt(
                    self.line.shape, freqs, self.line.resistivity, self.line.tand)]
            return factor * self.terms[mode][which]
        return values

    @staticmethod
    def _terms(series: np.ndarray, shunt: np.ndarray, length: float | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        travel = np.sqrt(series * shunt) * length
        still = travel == 0
        share = np.where(still, 1.0, -np.expm1(-travel) / np.where(still, 1.0, travel)) * length
        return 1 + np.exp(-travel), series * share, shunt * share


def _planar(s: System, line: PlanarLine, modes: list[tuple[int, int, tuple, tuple]],
            length: Callable[[np.ndarray], np.ndarray] | None = None) -> None:
    """``modes`` has the two rows to fill, and the near and far end as in :func:`_arrives`.

    With a ``length`` for each frequency, in AC analysis, the line's own length counts in the others.
    """
    waves = _Waves(line, length)
    for n, (mode, (row, other, near, far)) in enumerate(zip(line.shape.modes(), modes, strict=True)):
        delay = line.length * math.sqrt(mode.permittivity) / LIGHT
        _arrives(s, row, near, far, mode.z, delay, s.add_still)
        _arrives(s, other, far, near, mode.z, delay, s.add_still)
        for end, sign in ((near, 1.0), (far, -1.0)):
            for col, factor in end[0]:  # voltages
                s.add_varying(row, col, waves.term(n, 2, factor))
                s.add_varying(other, col, waves.term(n, 0, sign * factor))
            for col, factor in end[1]:  # currents
                s.add_varying(row, col, waves.term(n, 0, -factor))
                s.add_varying(other, col, waves.term(n, 1, -sign * factor))


@part("microstrip", "mline", "sline", ties=((1, 2, 0),), dc_ties=((1, 2),))
def planar_single(el: Element, s: System) -> None:
    a, b = nodes(el, s)
    line = planar_line(el, s)
    s.planar.append(Planar(el.refdes, line.shape.outside(), line.shape.highest))
    _planar_two_port(s, line, el.refdes, a, b)


def _planar_two_port(s: System, line: PlanarLine, name: str, a: int, b: int, length=None) -> None:
    i, j = _port_current(s, f"{name} in", a, GROUND), _port_current(s, f"{name} out", b, GROUND)
    _planar(s, line, [(i, j, ([(a, 1.0)], [(i, 1.0)]), ([(b, 1.0)], [(j, 1.0)]))], length)


@part("mcoupled", "scoupled", ties=((1, 2, 3, 4, 0),), dc_ties=((1, 2), (3, 4)))
def planar_pair(el: Element, s: System) -> None:
    """Lines 1-2 and 4-3."""
    pins = nodes(el, s)
    amps = [_port_current(s, f"{el.refdes} pin {n}", node, GROUND) for n, node in enumerate(pins, 1)]
    p1, p2, p3, p4 = pins
    i1, i2, i3, i4 = amps
    line = planar_line(el, s)
    s.planar.append(Planar(el.refdes, line.shape.outside(), line.shape.highest))
    _planar(s, line, [
        (row, other, ([(p1, 1.0), (p4, sign)], [(i1, 1.0), (i4, sign)]), ([(p2, 1.0), (p3, sign)], [(i2, 1.0), (i3, sign)]))
        for sign, row, other in ((1.0, i1, i2), (-1.0, i4, i3))])


@part(*SUBSTRATES, ties=())
def substrate(el: Element, s: System) -> None:
    """Has no pins; the lines look it up by name."""


# -- microstrip junctions ---------------------------------------------------------------
def junction_shapes(el: Element, s: System, *keys: str) -> list[Microstrip]:
    """A line of each of the part's widths, on its substrate."""
    below = _substrate(el, s, "msubstrate")
    er, thickness, height = _material(below)["er"], length(below, "t"), _size(below, "h")
    return [Microstrip(_size(el, key), er, thickness, height=height) for key in keys]


def _tell(el: Element, s: System, found: junctions.Junction, join: bool = False) -> None:
    s.planar.append(Planar(el.refdes, found.outside, found.highest, join))


def _ac_capacitance(s: System, a: int, farads: float) -> None:
    s.add_varying(a, a, lambda freqs: 2j * np.pi * freqs * farads)


def _ac_inductance(s: System, name: str, a: int, b: int, henries: float) -> None:
    """In AC analysis only; elsewhere a connection. The junctions' negative values would be unstable in time."""
    i = _voltage(s, name, a, b)
    s.add_varying(i, i, lambda freqs: -2j * np.pi * freqs * henries)


@part("mopen", ties=((1, 0),), dc_ties=())
def microstrip_open(el: Element, s: System) -> None:
    (a,) = nodes(el, s)
    (line,) = junction_shapes(el, s, "w")
    _tell(el, s, junctions.Junction(line.outside()))
    _capacitance(s, a, GROUND, junctions.open_end(line))


@part("mgap", ties=((1, 2, 0),), dc_ties=())
def microstrip_gap(el: Element, s: System) -> None:
    a, b = nodes(el, s)
    found = junctions.gap(*junction_shapes(el, s, "w1", "w2"), _size(el, "s"))
    _tell(el, s, found)
    _capacitance(s, a, b, found.across)
    for node, farads in zip((a, b), found.ends, strict=True):
        _capacitance(s, node, GROUND, farads)


@part("mstep", ties=((1, 2, 0),), dc_ties=((1, 2),))
def microstrip_step(el: Element, s: System) -> None:
    found = junctions.step(*junction_shapes(el, s, "w1", "w2"))
    _tell(el, s, found)
    middle = s.internal(f"{el.refdes} middle")
    for n, (node, henries) in enumerate(zip(nodes(el, s), found.arms, strict=True), 1):
        _inductance(s, f"{el.refdes} pin {n}", node, middle, henries)
    _capacitance(s, middle, GROUND, found.shunt)


@part("mbend", "mmbend", ties=((1, 2, 0),), dc_ties=((1, 2),))
def microstrip_bend(el: Element, s: System) -> None:
    found = junctions.bend(*junction_shapes(el, s, "w"), mitered=part_type(el) == "mmbend")
    _tell(el, s, found, join=True)
    middle = s.internal(f"{el.refdes} middle")
    for n, (node, henries) in enumerate(zip(nodes(el, s), found.arms, strict=True), 1):
        _ac_inductance(s, f"{el.refdes} pin {n}", node, middle, henries)
    _ac_capacitance(s, middle, found.shunt)


@part("mtee", ties=((1, 2, 3, 0),), dc_ties=((1, 2, 3),))
def microstrip_tee(el: Element, s: System) -> None:
    shapes = junction_shapes(el, s, "w1", "w2", "w3")
    found = junctions.tee(*shapes)
    _tell(el, s, found, join=True)
    material = _material(_substrate(el, s, "msubstrate"))
    middle = s.internal(f"{el.refdes} middle")
    s.add_varying(middle, middle, lambda freqs: 1j * found.at(freqs)[2])
    for n, (node, shape) in enumerate(zip(nodes(el, s), shapes, strict=True)):
        name = f"{el.refdes} pin {n + 1}"
        inside = s.internal(f"{name} inside") if n < 2 else middle
        line = PlanarLine(el.refdes, shape, 0.0, material["rho"], material["tand"])
        _planar_two_port(s, line, name, node, inside, lambda freqs, n=n: found.at(freqs)[0][n])
        if n < 2:  # a transformer: turns * V(inside) = V(middle), and the current into the middle is I / turns
            i = s.branch(f"{name} transformer")
            s.add_g(inside, i, 1.0)
            s.add_g(i, middle, -1.0)
            for add, turns in ((s.add_varying, lambda freqs, n=n: found.at(freqs)[1][n]), (s.add_still, 1.0)):
                add(i, inside, turns)
            s.add_varying(middle, i, lambda freqs, n=n: -1 / found.at(freqs)[1][n])
            s.add_still(middle, i, -1.0)


@part("mcross", ties=((1, 2, 3, 4, 0),), dc_ties=((1, 2, 3, 4),))
def microstrip_cross(el: Element, s: System) -> None:
    shapes = junction_shapes(el, s, "w1", "w2", "w3", "w4")
    found = junctions.cross([shape.width for shape in shapes], shapes[0].er, shapes[0].height)
    _tell(el, s, found, join=True)
    middles = [s.internal(f"{el.refdes} middle {n}") for n in (1, 2)]
    for n, node in enumerate(nodes(el, s)):
        _ac_inductance(s, f"{el.refdes} pin {n + 1}", node, middles[n % 2], found.arms[n])
        _ac_capacitance(s, node, found.ends[n])
    _ac_inductance(s, f"{el.refdes} middle", *middles, found.middle)


def radial_stub(el: Element, s: System) -> junctions.RadialStub:
    material = _material(_substrate(el, s, "msubstrate"))
    inner, outer, angle = _size(el, "ri"), _size(el, "ro"), positive(el, "alpha")
    if outer <= inner:
        raise SimulationError(f"{el.refdes}: the outer radius must be larger than the inner one.")
    if angle >= 360:
        raise SimulationError(f"{el.refdes}: the angle must be less than 360 degrees.")
    (line,) = junction_shapes(el, s, "ro")
    return junctions.radial_stub(line, inner, outer, math.radians(angle), material["rho"], material["tand"])


@part("mrstub", ties=((1, 0),), dc_ties=())
def microstrip_radial_stub(el: Element, s: System) -> None:
    (a,) = nodes(el, s)
    found = radial_stub(el, s)
    _tell(el, s, found)
    # in AC analysis its admittance; elsewhere an inductance and a capacitance in series, with v between them
    i, v = _port_current(s, el.refdes, a, GROUND), s.internal(f"{el.refdes} inside")
    s.add_varying(i, i, lambda freqs: np.full(len(freqs), -1.0))
    s.add_varying(i, a, found.admittance)
    s.add_varying(v, v, lambda freqs: np.ones(len(freqs)))
    s.add_still(i, a, 1.0)
    s.add_still(i, v, -1.0)
    s.add_still_c(i, i, -found.series)
    s.add_still(v, i, -1.0)
    s.add_still_c(v, v, found.shunt)


# -- measured parts --------------------------------------------------------------------
MOST_PORTS = 8  # of schemcap's symbols
WORST_FIT = 0.1


@dataclass(frozen=True)
class Measured:
    """What the notes say about a part with a Touchstone file."""
    refdes: str
    file: str
    network: Network  # what is simulated
    span: tuple[float, float]  # the file's frequencies
    below: str = ""  # what the part is at lower ones, when that is known


def touchstone_file(el: Element) -> str:
    return el.props.get("file", "").strip().strip('"')


def _network(el: Element, s: System, name: str, count: int) -> Network:
    try:
        return read_network(_path(s, name), count)
    except SimulationError as exc:
        raise SimulationError(f"{el.refdes}: {exc}") from exc


def _path(s: System, name: str) -> Path:
    return (s.folder / name.replace("\\", "/")).expanduser()


def s_parameter_part(el: Element, s: System) -> None:
    """Ports 1 to N against a common reference, the last pin, as a Touchstone file describes them.

    The wave that leaves port i is the sum of S(i,j) times the wave that enters port j. With voltages and
    currents that is V(i) - z(i) I(i) = sum of S(i,j) sqrt(z(i) / z(j)) (V(j) + z(j) I(j)), which
    holds for every S, where Y- or Z-parameters may not exist.
    """
    *pins, common = nodes(el, s)
    count = len(pins)
    name = touchstone_file(el)
    if not name:
        raise SimulationError(f"{el.refdes}: choose its Touchstone file (.s{count}p).")
    network = _network(el, s, name, count)
    typed = positive(el, "z0") if el.props.get("z0", "").strip() else None
    z0 = np.array(network.z0 or [typed or 50.0] * count)
    if typed and np.any(z0 != typed):
        s.notes.append(f"{el.refdes}: {Path(name).name} has a reference impedance of "
                       f"{', '.join(f'{z:g}' for z in dict.fromkeys(z0))} Ω. That is used, and not the {typed:g} Ω of the part.")
    s.measured.append(Measured(el.refdes, Path(name).name, network, (network.freqs[0], network.freqs[-1])))
    _waves(el, s, network, z0, pins, common)


def _part_from_file(el: Element, s: System, kind: str) -> None:
    """A resistor, inductor or capacitor with a Touchstone file, which :mod:`two_terminal` prepares: one port from pin 1 to pin 2, or a port at each pin against ground."""
    name = touchstone_file(el)
    try:
        count = ports_in(_path(s, name))
    except SimulationError as exc:
        raise SimulationError(f"{el.refdes}: {exc}") from exc
    if count not in (1, 2):
        raise SimulationError(f"{el.refdes}: {Path(name).name} has the data of {count} ports. A part with two pins takes a .s1p or .s2p file.")
    network = _network(el, s, name, count)
    span = (network.freqs[0], network.freqs[-1])
    if network.z0 is None:
        network = _at_50_ohms(network)
    found = described(network, kind, positive(el, "value") if kind != "R" else None)
    file = Path(name).name
    s.measured.append(Measured(el.refdes, file, found.network, span, found.below))
    if found.to_ground:
        s.notes.append(f"{el.refdes}: {file} was measured with the part from a line to ground. The part itself is taken from it, and is used "
                       "between the two pins.")
    unused = [label for key, label in (("esr", "ESR"), ("esl", "ESL"), ("q", "Q"), ("ic", "the initial current" if kind == "L" else ""))
              if label and el.props.get(key, "").strip()]
    if unused:
        s.notes.append(f"{el.refdes}: {' and '.join(unused)} {'are' if len(unused) > 1 else 'is'} not used, because the part has a Touchstone file.")
    a, b = nodes(el, s)
    if found.farads:
        inside = s.internal(f"{el.refdes} inside")
        _capacitance(s, a, inside, found.farads)
        charge = found.farads * number(el, "ic", 0.0)
        s.start_charge[inside] = -charge
        if a != GROUND:
            s.start_charge[a] = s.start_charge.get(a, 0.0) + charge
        a = inside
    elif kind == "C" and number(el, "ic", 0.0):
        s.notes.append(f"{el.refdes}: the initial voltage is not used, because the capacitance is part of the data in {file}.")
    pins, common = ([a], b) if len(found.network.z0) == 1 else ([a, b], GROUND)
    _waves(el, s, found.network, np.array(found.network.z0), pins, common)


@lru_cache(maxsize=16)
def _at_50_ohms(network: Network) -> Network:
    return replace(network, z0=(50.0,) * network.values.shape[1])


def _waves(el: Element, s: System, network: Network, z0: np.ndarray, pins: list[int], common: int) -> None:
    count = len(pins)
    ends = [(node, common) for node in pins]
    amps = [_port_current(s, el.refdes if count == 1 else f"{el.refdes} pin {n}", node, common) for n, node in enumerate(pins, 1)]
    if s.in_time:
        _waves_in_time(el, s, network, z0, ends, amps)
        return
    cache: dict[str, np.ndarray] = {}

    def waves(freqs: np.ndarray) -> np.ndarray:
        if cache.get("freqs") is not freqs:
            cache.update(freqs=freqs, waves=network.at(freqs) * np.sqrt(np.divide.outer(z0, z0)))
        return cache["waves"]

    still = waves(np.zeros(1))[0].real
    for i, row in enumerate(amps):
        for j, (pin, amp) in enumerate(zip(pins, amps, strict=True)):
            own = float(i == j)
            s.add_varying(row, pin, lambda f, i=i, j=j, own=own: own - waves(f)[:, i, j])
            s.add_varying(row, common, lambda f, i=i, j=j, own=own: waves(f)[:, i, j] - own)
            s.add_varying(row, amp, lambda f, i=i, j=j, own=own: -z0[j] * (own + waves(f)[:, i, j]))
            s.add_still(row, pin, own - still[i, j])
            s.add_still(row, common, still[i, j] - own)
            s.add_still(row, amp, -z0[j] * (own + still[i, j]))


def _waves_in_time(el: Element, s: System, network: Network, z0: np.ndarray, ends: list[tuple[int, int]], amps: list[int]) -> None:
    """The same equations with the model of :mod:`rational`, whose states follow the wave V(j) + z(j) I(j) at their port."""
    model = fit(network)
    if model.error > WORST_FIT:
        raise SimulationError(f"{el.refdes}: transient analysis needs a model in time of the file's S-parameters, and the best one is off by "
                              f"{model.error:.2g}. The file may have too few frequencies, or data that no real part can have.")
    scale = np.sqrt(np.divide.outer(z0, z0))
    speeds = np.abs(model.a).max(axis=1, initial=0.0)  # each row is divided by its own, so that all are in volts
    waves = [((plus, 1.0), (minus, -1.0), (amp, z)) for (plus, minus), amp, z in zip(ends, amps, z0, strict=True)]
    for j, wave in enumerate(waves):
        states = [s.state(f"{el.refdes} state {j + 1}.{k + 1}") for k in range(model.order)]
        for k, row in enumerate(states):
            s.add_c(row, row, 1 / speeds[k])
            for m in np.flatnonzero(model.a[k]):
                s.add_g(row, states[m], -model.a[k, m] / speeds[k])
            for col, factor in wave:
                s.add_g(row, col, -factor * model.b[k] / speeds[k])
        for i, out in enumerate(amps):
            for k, row in enumerate(states):
                s.add_g(out, row, -scale[i, j] * model.c[i, j, k])
            for col, factor in wave:
                s.add_g(out, col, -scale[i, j] * model.d[i, j] * factor)
    for (plus, minus), amp, z in zip(ends, amps, z0, strict=True):
        for col, factor in ((plus, 1.0), (minus, -1.0), (amp, -z)):
            s.add_g(amp, col, factor)


for _count in range(1, MOST_PORTS + 1):
    part(f"sparam{_count}", ties=(tuple(range(1, _count + 2)),))(s_parameter_part)


# -- semiconductors ------------------------------------------------------------------
def _model(el: Element, s: System, kind: str):
    """The part's model. A netlist can ask for ``area`` such devices in parallel."""
    return s.models.find(el.refdes, el.props.get("model", ""), kind).scaled(number(el, "area", 1.0))


@part("diode", "zener", "led", "varactor", "pin_diode")
def diode(el: Element, s: System) -> None:
    s.devices.append(Diode(el.refdes, _model(el, s, "D"), s, *nodes(el, s)))


@part("diode_bridge", ties=((1, 2, 3, 4),))
def diode_bridge(el: Element, s: System) -> None:
    ac1, plus, ac2, minus = nodes(el, s)
    model = _model(el, s, "D")
    for n, (a, k) in enumerate(((ac1, plus), (minus, ac2), (minus, ac1), (ac2, plus)), 1):
        s.devices.append(Diode(f"{el.refdes} diode {n}", model, s, a, k))


@part("npn", "pnp", ties=((1, 2, 3),))
def bipolar(el: Element, s: System) -> None:
    s.devices.append(Bipolar(el.refdes, _model(el, s, part_type(el).upper()), s, *nodes(el, s)))


@part("nmos", "pmos", ties=((1, 3),))  # the gate is insulated
def mosfet(el: Element, s: System) -> None:
    s.devices.append(Mosfet(el.refdes, _model(el, s, part_type(el).upper()), s, *nodes(el, s)))


@part("njf", "pjf", ties=((1, 2, 3),))
def jfet(el: Element, s: System) -> None:
    s.devices.append(Jfet(el.refdes, _model(el, s, part_type(el).upper()), s, *nodes(el, s)))


@part("bipolar_with_substrate", ties=((1, 2, 3),), table=NETLIST_PARTS)
def bipolar_with_substrate(el: Element, s: System) -> None:
    s.devices.append(Bipolar(el.refdes, _model(el, s, el.props["kind"]), s, *nodes(el, s)))


@part("mosfet_with_body", ties=((1, 3, 4),), table=NETLIST_PARTS)
def mosfet_with_body(el: Element, s: System) -> None:
    size = Geometry(**{key: number(el, key) for key in ("width", "length", "drain_area", "source_area", "drain_edge",
                                                        "source_edge", "drain_squares", "source_squares") if key in el.props})
    s.devices.append(Mosfet(el.refdes, _model(el, s, el.props["kind"]), s, *nodes(el, s), size))


# -- controlled switches -----------------------------------------------------------------
def _drawn_law(el: Element) -> SwitchLaw:
    middle, half = number(el, "threshold"), number(el, "hysteresis", 0.0)
    if half < 0:
        raise SimulationError(f"{el.refdes}: the hysteresis must not be negative.")
    return SwitchLaw(number(el, "ron"), number(el, "roff"), middle + half, middle - half)


@part("switch_v")
def voltage_switch(el: Element, s: System) -> None:
    a, b, *control = nodes(el, s)
    s.devices.append(Switch(el.refdes, _drawn_law(el), s, a, b, tuple(control), el.props.get("start") == "on"))


@part("switch_i", ties=((1, 2), (3, 4)))
def current_switch(el: Element, s: System) -> None:
    a, b, *control = nodes(el, s)
    sense = _voltage(s, f"{el.refdes} control", *control)
    s.devices.append(Switch(el.refdes, _drawn_law(el), s, a, b, (sense,), el.props.get("start") == "on"))


@part("switch_with_model", table=NETLIST_PARTS)
def switch_with_model(el: Element, s: System) -> None:
    """SPICE's S, controlled by pins 3 and 4, and W, controlled by the current in the source it names."""
    a, b, *control = nodes(el, s)
    if not control:
        control = [s.branch_row(el.props["sources"])]
    law = SwitchLaw.from_model(_model(el, s, el.props["kind"]))
    s.devices.append(Switch(el.refdes, law, s, a, b, tuple(control), el.props.get("start") == "on"))


WITH_MODEL = {t for t, p in (PARTS | NETLIST_PARTS).items() if p.stamp in (diode, diode_bridge, bipolar, mosfet, jfet,
                                                                              bipolar_with_substrate, mosfet_with_body, switch_with_model)}
