"""What an exported SPICE netlist has in the place of microstrip and stripline parts, which SPICE does not know."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

from schemcap.core.netlist import Circuit

from .devices import SUBSTRATES, part_type, planar_line
from .errors import SimulationError
from .parameters import Parameters
from .planar import LIGHT

SINGLE = ("microstrip", "mline", "sline")


def with_ideal_lines(circuit: Circuit) -> Circuit:
    """Single lines become ideal ones with the same impedance and delay at low frequency."""
    if not any(part_type(e) in (*SINGLE, *SUBSTRATES) for e in circuit.elements):
        return circuit
    try:
        known = {e.refdes: e for e in Parameters(circuit.directives).apply(circuit).elements}
    except SimulationError:  # F9 and Run Checks say what is wrong with an expression
        return circuit
    place = SimpleNamespace(substrates={e.refdes.lower(): e for e in known.values() if part_type(e) in SUBSTRATES})

    def template(el) -> str | None:
        if part_type(el) in SUBSTRATES:
            return "* {refdes}: a substrate. The lines that name it are worked out."
        try:
            line = planar_line(known[el.refdes], place)
        except SimulationError as exc:
            return f"* {exc}".replace("{", "(").replace("}", ")")
        (mode,) = line.shape.modes()
        delay = line.length * math.sqrt(mode.permittivity) / LIGHT
        return ("* {refdes} is a " + ("stripline" if part_type(el) == "sline" else "microstrip")
                + ", written as an ideal line without its loss\n"
                + f"{{refdes}} {{n1}} 0 {{n2}} 0 Z0={mode.z:.6g} TD={delay:.6g}")

    return replace(circuit, elements=[
        replace(e, netlist={**e.netlist, "spice": template(e)}) if part_type(e) in (*SINGLE, *SUBSTRATES) else e
        for e in circuit.elements])
