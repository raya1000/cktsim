"""What an exported SPICE netlist has in the place of microstrip and stripline parts, which SPICE does not know."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

from schemcap.core.netlist import Circuit

from . import junctions
from .devices import SUBSTRATES, junction_shapes, length, part_type, planar_line, radial_stub
from .errors import SimulationError
from .parameters import Parameters
from .planar import LIGHT

SINGLE = ("microstrip", "mline", "sline")
JOINS = {"mbend": 2, "mmbend": 2, "mtee": 3, "mcross": 4}  # with their number of pins
JUNCTIONS = ("mopen", "mgap", "mstep", "mrstub", *JOINS)
WRITTEN = (*SINGLE, *SUBSTRATES, *JUNCTIONS)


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
    """Single lines become ideal ones with the same impedance and delay at low frequency, and microstrip junctions simple parts."""
    if not any(part_type(e) in WRITTEN for e in circuit.elements):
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
        replace(e, netlist={**e.netlist, "spice": template(e)}) if part_type(e) in WRITTEN else e
        for e in circuit.elements])
