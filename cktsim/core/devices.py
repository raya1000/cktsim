"""What each schemcap part type adds to the equations.

To support a new part, write a stamp function and register it under the
part's type name (the ``type`` in schemcap's circuit-format.md).
"""

from __future__ import annotations

from collections.abc import Callable

from schemcap.core.netlist import Element
from schemcap.core.values import parse_value

from .errors import SimulationError
from .mna import System

STAMPS: dict[str, Callable[[Element, System], None]] = {}


def stamps(*types: str):
    def register(fn):
        for t in types:
            STAMPS[t] = fn
        return fn
    return register


def part_type(el: Element) -> str:
    return el.netlist.get("type") or el.symbol_id


def number(el: Element, key: str, default: float | None = None) -> float:
    text = (el.props.get(key) or "").strip()
    if not text and default is not None:
        return default
    value = parse_value(text)
    if value is None:
        raise SimulationError(f"{el.refdes}: {key} '{text}' is not a number.")
    return value


def nodes(el: Element, system: System) -> list[int]:
    return [system.node(net) for _num, _name, net in sorted(el.pins)]


@stamps("resistor")
def resistor(el: Element, s: System) -> None:
    a, b = nodes(el, s)
    r = number(el, "value")
    if r == 0:
        raise SimulationError(f"{el.refdes}: the resistance is zero. Use a wire instead.")
    for row, col, sign in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
        s.add_g(row, col, sign / r)


@stamps("capacitor", "capacitor_pol")
def capacitor(el: Element, s: System) -> None:
    a, b = nodes(el, s)
    c = number(el, "value")
    for row, col, sign in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
        s.add_c(row, col, sign * c)


@stamps("inductor")
def inductor(el: Element, s: System) -> None:
    a, b = nodes(el, s)
    i = s.branch(el.refdes)
    s.add_branch_kcl(i, a, b)
    s.add_c(i, i, -number(el, "value"))  # V(a) - V(b) - jwL I = 0


@stamps("vdc", "vsin", "vpulse", "vpwl")
def voltage_source(el: Element, s: System) -> None:
    a, b = nodes(el, s)
    i = s.branch(el.refdes)
    s.add_branch_kcl(i, a, b)
    s.add_b(i, number(el, "ac", 0.0))


@stamps("idc")
def current_source(el: Element, s: System) -> None:
    a, b = nodes(el, s)  # current flows from pin 1 through the source to pin 2, as in SPICE
    value = number(el, "ac", 0.0)
    s.add_b(a, -value)
    s.add_b(b, value)
