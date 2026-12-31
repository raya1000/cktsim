"""Resistive attenuators: the values for a wanted attenuation and impedance, and the parts drawn as a schematic.

With K the voltage ratio 10^(dB/20) and Z the impedance on both sides, where "shunt" is a resistor to ground:

    pi  shunt Z (K+1)/(K-1), series Z (K^2-1)/(2K), shunt as the first
    T   series Z (K-1)/(K+1), shunt 2 Z K/(K^2-1), series as the first
    L   series Z (K-1)/K on the matched side, then shunt Z/(K-1)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace

from schemcap.core.edits import add_wire_path
from schemcap.core.model import Component, Schematic, SymbolSource, new_id
from schemcap.core.refdes import next_refdes
from schemcap.core.values import format_value, parse_value

from .errors import SimulationError
from .mega import meg

PI, T, L = "pi", "t", "l"
INPUT, OUTPUT = "input", "output"
SERIES, SHUNT = "series", "shunt"
DB_RANGE = 0.01, 120.0
OHM_RANGE = 1e-3, 1e9
PITCH = 60  # between the middles of neighbouring parts
_DB = re.compile(r"([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)\s*(?:db)?", re.IGNORECASE)


@dataclass(frozen=True)
class Attenuator:
    """The resistors from input to output, each with how it is connected."""

    db: float
    impedance: float
    topology: str
    resistors: tuple[tuple[str, float], ...]
    unmatched: float | None = None  # what the other side of an L looks like, with the matched one terminated


def read_db(text: str) -> float:
    found = _DB.fullmatch(text.strip())
    if not text.strip():
        raise SimulationError("Type the attenuation in dB.")
    if not found:
        raise SimulationError(f"The attenuation '{text.strip()}' is not a number of dB.")
    db = float(found[1])
    if not DB_RANGE[0] <= db <= DB_RANGE[1]:
        raise SimulationError(f"The attenuation must be from {DB_RANGE[0]:g} to {DB_RANGE[1]:g} dB, as a positive number.")
    return db


def read_impedance(text: str) -> float:
    if not text.strip():
        raise SimulationError("Type the impedance in ohms.")
    ohms = parse_value(meg("".join(text.split())))
    if ohms is None:
        raise SimulationError(f"The impedance '{text.strip()}' is not a number of ohms.")
    if not OHM_RANGE[0] <= ohms <= OHM_RANGE[1]:
        raise SimulationError("The impedance must be from 1m to 1G ohms.")
    return ohms


def design(db: float, impedance: float, topology: str, matched: str = INPUT) -> Attenuator:
    """``matched`` is the side of an L that has the impedance. The other topologies have it on both sides."""
    z, k = impedance, 10 ** (db / 20)
    less = math.expm1(db / 20 * math.log(10))  # K-1, exact for small attenuations too
    unmatched = None
    if topology == PI:
        shunt = SHUNT, z * (k + 1) / less
        parts = shunt, (SERIES, z * less * (k + 1) / (2 * k)), shunt
    elif topology == T:
        series = SERIES, z * less / (k + 1)
        parts = series, (SHUNT, 2 * z * k / (less * (k + 1))), series
    else:
        parts = (SERIES, z * less / k), (SHUNT, z / less)
        unmatched = z * (2 * k - 1) / (2 * k * less + 1)
        if matched == OUTPUT:
            parts = parts[::-1]
    return Attenuator(db, z, topology, parts, unmatched)


def drawn(attenuator: Attenuator, symbols: SymbolSource, others: Schematic) -> Schematic:
    """The attenuator as a drawing of its own, with references that are free in ``others``."""
    sch, reserved = Schematic(), set()

    def place(kind: str, x: int, y: int, **settings) -> None:
        sym = symbols.get(kind)
        ref = next_refdes(others, sym.ref_prefix, reserved) if sym.is_element else ""
        reserved.add(ref)
        sch.add_component(Component(kind, x, y, ref, **settings))

    x, start = 0, -PITCH // 2  # where the line on top has got to
    for how, ohms in attenuator.resistors:
        props = {"value": format_value(ohms)}
        if how == SERIES:
            add_wire_path(sch, [(start, 0), (x, 0)], symbols)
            place("resistor", x + PITCH // 2, 0, rotation=270, props=props)
            x = start = x + PITCH
        else:
            x += PITCH // 2
            place("resistor", x, PITCH // 2, props=props)
            place("ground", x, PITCH)
            add_wire_path(sch, [(start, 0), (x, 0)], symbols)  # a wire connects to a pin only at its end
            start = x
            x += PITCH // 2
    add_wire_path(sch, [(start, 0), (x + PITCH // 2, 0)], symbols)
    return sch


def add_drawing(sch: Schematic, drawing: Schematic, dx: int, dy: int) -> tuple[list[str], list[str]]:
    """Put the parts and wires into a schematic. Returns their ids."""
    parts = [sch.add_component(replace(c, id=new_id(), x=c.x + dx, y=c.y + dy, props=dict(c.props)))
             for c in drawing.components.values()]
    wires = [sch.add_wire(replace(w, id=new_id(), x1=w.x1 + dx, y1=w.y1 + dy, x2=w.x2 + dx, y2=w.y2 + dy))
             for w in drawing.wires.values()]
    return [c.id for c in parts], [w.id for w in wires]
