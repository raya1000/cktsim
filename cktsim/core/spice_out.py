"""What an exported SPICE netlist has in the place of parts that SPICE does not know: microstrip, stripline, and L and C with loss."""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import pairwise
from types import SimpleNamespace

from schemcap.core.netlist import Circuit
from schemcap.core.values import parse_value

from . import junctions
from .devices import (
    SUBSTRATES,
    junction_shapes,
    length,
    parasitics,
    part_type,
    planar_line,
    radial_stub,
    touchstone_file,
)
from .errors import SimulationError
from .global_q import WORD as GLOBAL_Q
from .global_q import with_global_q
from .parameters import BRACES, Parameters
from .planar import LIGHT
from .sweeps import lines_of

SINGLE = ("microstrip", "mline", "sline")
JOINS = {"mbend": 2, "mmbend": 2, "mtee": 3, "mcross": 4}  # with their number of pins
JUNCTIONS = ("mopen", "mgap", "mstep", "mrstub", *JOINS)
PLANAR = (*SINGLE, *SUBSTRATES, *JUNCTIONS)
REACTIVE = ("capacitor", "capacitor_pol", "inductor")


def _written(el) -> bool:
    """Whether the part needs other lines than its symbol has."""
    return part_type(el) in PLANAR or part_type(el) in (*REACTIVE, "resistor") and any(
        el.props.get(k, "").strip() for k in ("esr", "esl", "q", "file"))


def _term(text: str) -> str:
    """A setting as part of an expression."""
    text = text.strip()
    return "(" + BRACES.sub(lambda m: f"({m.group()[1:-1]})", text) + ")" if "{" in text else repr(parse_value(text))


def _with_parasitics(el, known) -> str:
    """The part, then its resistance and inductance in series. Expressions stay, so that the netlist's parameters still work."""
    extra = parasitics(known)
    inductor, notes, series = part_type(el) == "inductor", [], []
    if extra.loss:
        notes = ["* {refdes}: SPICE has no loss with the same Q at every frequency, so it is left out."]
    elif el.props.get("q", "").strip():
        terms = [el.props[k] for k in ("fq", "value", "q")]
        fq, value, q = map(_term, terms)
        ohms = f"6.283185307179586*{fq}*{value}/{q}" if inductor else f"1/(6.283185307179586*{fq}*{value}*{q})"
        series.append(("R{refdes}_esr", f"{{{ohms}}}" if any("{" in t for t in terms) else f"{extra.ohms:.9g}"))
    elif extra.ohms or "{" in el.props.get("esr", ""):
        series.append(("R{refdes}_esr", "{esr}"))
    if extra.henries or "{" in el.props.get("esl", ""):
        series.append(("L{refdes}_esl", "{esl}"))
    inner = [f"{{refdes}}_{n}" for n in range(1, len(series) + 1)]
    ends = ["{n1}", *inner, "{n2}"]
    lines = ["{refdes} " + f"{ends[0]} {ends[1]} " + "{value}[ IC={ic}]"]
    lines += [f"{name} {a} {b} {value}" for (name, value), (a, b) in zip(series, pairwise(ends[1:]), strict=True)]
    return "\n".join(notes + lines)


def _junction(el, place) -> str:
    """The junctions are the capacitors and inductors that they are like at low frequency."""
    kind = part_type(el)
    if kind in JOINS:
        return "\n".join(["* {refdes}: a microstrip junction, written as a plain connection",
                          *(f"V{{refdes}}_{n} {{n1}} {{n{n}}} 0" for n in range(2, JOINS[kind] + 1))])
    if kind == "mopen":
        return f"C{{refdes}} {{n1}} 0 {junctions.open_end(*junction_shapes(el, place, 'w')):.6g}"
    if kind == "mrstub":
        stub = radial_stub(el, place)
        return f"L{{refdes}} {{n1}} {{refdes}}_in {stub.series:.6g}\nC{{refdes}} {{refdes}}_in 0 {stub.shunt:.6g}"
    shapes = junction_shapes(el, place, "w1", "w2")
    if kind == "mgap":
        gap = junctions.gap(*shapes, length(el, "s"))
        return (f"C{{refdes}}_1 {{n1}} 0 {gap.ends[0]:.6g}\nC{{refdes}}_2 {{n2}} 0 {gap.ends[1]:.6g}\n"
                f"C{{refdes}} {{n1}} {{n2}} {gap.across:.6g}")
    step = junctions.step(*shapes)
    if not step.shunt:
        return "V{refdes} {n1} {n2} 0"
    return (f"L{{refdes}}_1 {{n1}} {{refdes}}_in {step.arms[0]:.6g}\nL{{refdes}}_2 {{refdes}}_in {{n2}} {step.arms[1]:.6g}\n"
            f"C{{refdes}} {{refdes}}_in 0 {step.shunt:.6g}")


def with_ideal_lines(circuit: Circuit) -> Circuit:
    """Single lines become ideal ones with the same impedance and delay at low frequency, and microstrip junctions simple parts.

    Capacitors and inductors with ESR, ESL or Q become parts in series. A .globalq line becomes a comment, and is handed on
    to the blocks, whose circuits :mod:`blocks` writes.
    """
    if lines_of(circuit.directives, GLOBAL_Q):
        numbers = lines_of(Parameters(circuit.directives).apply(replace(circuit, elements=[])).directives, GLOBAL_Q)
        circuit = with_global_q(circuit)
        circuit = replace(circuit, directives="\n".join(
            f"* in the parts above: {ln.strip()}" if ln.lower().split()[:1] == [GLOBAL_Q] else ln for ln in circuit.directives.splitlines()),
            elements=[replace(e, netlist={**e.netlist, "global_q": "\n".join(numbers)}) if part_type(e) == "block" else e
                      for e in circuit.elements])
    if not any(map(_written, circuit.elements)):
        return circuit
    try:
        known = {e.refdes: e for e in Parameters(circuit.directives).apply(circuit).elements}
    except SimulationError:  # F9 and Run Checks say what is wrong with an expression
        return circuit
    place = SimpleNamespace(substrates={e.refdes.lower(): e for e in known.values() if part_type(e) in SUBSTRATES})

    def template(el) -> str | None:
        if part_type(el) in SUBSTRATES:
            return "* {refdes}: a substrate. The parts that name it are worked out."
        try:
            if touchstone_file(el):
                return ("* {refdes}: SPICE cannot read its Touchstone file, so it has its plain value here.\n{refdes} {n1} {n2} {value}"
                        + ("" if part_type(el) == "resistor" else "[ IC={ic}]"))
            if part_type(el) in REACTIVE:
                return _with_parasitics(el, known[el.refdes])
            if part_type(el) in JUNCTIONS:
                return _junction(known[el.refdes], place)
            line = planar_line(known[el.refdes], place)
        except SimulationError as exc:
            return f"* {exc}".replace("{", "(").replace("}", ")")
        (mode,) = line.shape.modes()
        delay = line.length * math.sqrt(mode.permittivity) / LIGHT
        return ("* {refdes} is a " + ("stripline" if part_type(el) == "sline" else "microstrip")
                + ", written as an ideal line without its loss\n"
                + f"{{refdes}} {{n1}} 0 {{n2}} 0 Z0={mode.z:.6g} TD={delay:.6g}")

    return replace(circuit, elements=[
        replace(e, netlist={**e.netlist, "spice": template(e)}) if _written(e) else e
        for e in circuit.elements])
