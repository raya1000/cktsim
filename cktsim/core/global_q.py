"""``.globalq C 200 10Meg``: one Q, at one frequency, for every capacitor or every inductor of the design.

It fills in the settings of the parts that have neither an ESR, a Q nor a Touchstone file of their own, so
:func:`cktsim.core.devices.parasitics` needs to know nothing about it. SPICE has no such line.
"""

from __future__ import annotations

from dataclasses import replace

from schemcap.core.netlist import Circuit, Element
from schemcap.core.values import parse_value

from .devices import part_type
from .errors import SimulationError
from .parameters import words_of
from .spice import GLOBAL_Q as WORD
from .sweeps import lines_of

KINDS = {"C": ("capacitor", "capacitor_pol"), "L": ("inductor",)}


def parse_global_q(directives: str) -> dict[str, tuple[str, str]]:
    """The Q and its frequency for "C" and "L", as typed: they may be expressions that are not worked out yet."""
    found: dict[str, tuple[str, str]] = {}
    for line in lines_of(directives, WORD):
        words = words_of(line)[1:]
        if len(words) != 3 or words[0].upper() not in KINDS:
            raise SimulationError(f"Could not read '{line}'. Write it as: {WORD} C 200 10Meg, or {WORD} L 50 10Meg")
        kind = words[0].upper()
        for name, text in zip(("Q", "frequency"), words[1:], strict=True):
            value = parse_value(text)
            if "{" not in text and (value is None or value <= 0):
                raise SimulationError(f"'{line}': the {name} must be a number greater than zero.")
        if kind in found:
            raise SimulationError(f"There is more than one {WORD} {kind} line. Keep one.")
        found[kind] = (words[1], words[2])
    return found


def with_global_q(circuit: Circuit) -> Circuit:
    settings = {t: found for kind, found in parse_global_q(circuit.directives).items() for t in KINDS[kind]}
    if not settings:
        return circuit

    def filled(el: Element) -> Element:
        found, value = settings.get(part_type(el)), parse_value(el.props.get("value", ""))
        if not found or any(el.props.get(key, "").strip() for key in ("esr", "q", "file")) or value is not None and value <= 0:
            return el
        return replace(el, props={**el.props, "q": found[0], "fq": found[1]})

    return replace(circuit, elements=[filled(e) for e in circuit.elements])
