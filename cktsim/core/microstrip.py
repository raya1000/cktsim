"""The microstrip wizard's calculations: impedance from width and width from impedance, and the line drawn as a schematic.

They use the same formulas as the simulator, in :mod:`cktsim.core.planar`. The impedance and the angle are those
of the line without loss at the wanted frequency, which is what is usually meant by them. With the metal's loss the
fields go a little into the metal, so the simulated line has slightly more of both: see ``Line.lossy_impedance``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
from schemcap.core.model import Schematic, SymbolSource
from schemcap.core.values import parse_value
from scipy.optimize import brentq

from .devices import meters
from .drawing import Drawing
from .errors import SimulationError
from .mega import meg
from .planar import LIGHT, MU0, Microstrip, series_and_shunt

UNITS = {"mm": 1e-3, "mil": 25.4e-6, "um": 1e-6, "in": 25.4e-3}  # as they are written in a schematic
SHAPES = 0.01, 100.0  # width / height that the formulas were made for
MOST = 0.1  # meters, for everything but the line's length: more is refused by the simulator too
LONGEST = 10.0
_PLAIN = re.compile(r"(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?", re.IGNORECASE)
_DEGREES = re.compile(rf"({_PLAIN.pattern})\s*(?:°|deg|degrees?)?", re.IGNORECASE)


@dataclass(frozen=True)
class Board:
    """What the substrate symbol holds. Lengths in meters, resistivity in ohm meters."""
    er: float
    height: float
    thickness: float
    tand: float
    resistivity: float

    def strip(self, width: float) -> Microstrip:
        return Microstrip(width, self.er, self.thickness, None, self.height)


@dataclass(frozen=True)
class Line:
    board: Board
    width: float
    length: float
    hz: float
    impedance: float
    permittivity: float  # effective
    conductor_loss: float  # dB, for the whole length
    dielectric_loss: float
    lossy_impedance: float  # with the metal's inner inductance, as in the simulation
    lossy_angle: float

    @property
    def angle(self) -> float:
        return 360 * self.length * self.hz * math.sqrt(self.permittivity) / LIGHT

    @property
    def skin_depth(self) -> float:
        return math.sqrt(self.board.resistivity / (math.pi * self.hz * MU0))

    @property
    def one_mode_up_to(self) -> float:
        """The frequency where a wave across the strip or along the substrate can start."""
        across = LIGHT / (math.sqrt(self.board.er) * (2 * self.width + 0.8 * self.board.height))
        along = LIGHT / (4 * self.board.height * math.sqrt(self.board.er - 1)) if self.board.er > 1 else math.inf
        return min(across, along)

    def outside(self) -> list[str]:
        """What is outside the range of the formulas."""
        shape = self.board.strip(self.width)
        return shape.outside() + ([f"they were made for frequencies up to {shape.highest / 1e9:.3g} GHz here"]
                                  if self.hz > shape.highest else [])


# -- reading what is typed -------------------------------------------------------------
def with_unit(text: str, unit: str) -> str:
    """A typed length as a schematic needs it: with a unit, in letters that SPICE knows, and without spaces."""
    text = "".join(text.split()).replace("µ", "u").replace("μ", "u")
    return text + unit if _PLAIN.fullmatch(text) else text


def read_length(text: str, name: str, unit: str, most: float = MOST, zero: bool = False) -> float:
    """In meters. A number alone is in ``unit``."""
    if not text.strip():
        raise SimulationError(f"Type the {name}.")
    value = meters(with_unit(text, unit))
    if value is None:
        raise SimulationError(f"The {name} '{text.strip()}' is not a length, such as 3mm, 20mil or 35um.")
    if value < 0 or (value == 0 and not zero):
        raise SimulationError(f"The {name} must {'not be negative' if zero else 'be greater than zero'}.")
    if value > most:
        raise SimulationError(f"The {name} is {value:.4g} meters. It can be {most:g} meters at most.")
    return value


def read_number(text: str, name: str, least: float) -> float:
    if not text.strip():
        raise SimulationError(f"Type the {name}.")
    value = parse_value(meg("".join(text.split())))
    if value is None:
        raise SimulationError(f"The {name} '{text.strip()}' is not a number.")
    if value < least:
        raise SimulationError(f"The {name} must {'not be negative' if least == 0 else f'be {least:g} or more'}.")
    return value


def read_angle(text: str) -> float:
    if not text.strip():
        raise SimulationError("Type the angle in degrees.")
    found = _DEGREES.fullmatch(text.strip())
    if not found or not float(found[1]):
        raise SimulationError(f"The angle '{text.strip()}' is not a number of degrees above zero.")
    return float(found[1])


def written(meters: float, unit: str) -> str:
    """A length as it is typed into a schematic."""
    return f"{float(f'{meters / UNITS[unit]:.5g}'):.10g}{unit}"


# -- the line --------------------------------------------------------------------------
def _at(board: Board, width: float, hz: float) -> tuple[float, float]:
    """Impedance and effective permittivity."""
    ((z, e),) = board.strip(width).with_frequency(np.array([hz]))
    return float(z[0]), float(e[0])


def width_for(board: Board, ohms: float, hz: float) -> float:
    narrow, wide = SHAPES[0] * board.height, min(SHAPES[1] * board.height, MOST)
    high, low = (_at(board, w, hz)[0] for w in (narrow, wide))
    if not low <= ohms <= high:
        raise SimulationError(f"No width gives {ohms:.4g} Ω here. This substrate can have from {low:.3g} to {high:.3g} Ω.")
    return math.exp(brentq(lambda x: _at(board, math.exp(x), hz)[0] - ohms, math.log(narrow), math.log(wide), xtol=1e-10))


def length_for(board: Board, width: float, degrees: float, hz: float) -> float:
    length = degrees / 360 * LIGHT / (hz * math.sqrt(_at(board, width, hz)[1]))
    if length > LONGEST:
        raise SimulationError(f"That angle needs a line of {length:.4g} meters. It can be {LONGEST:g} meters at most.")
    return length


def line(board: Board, width: float, length: float, hz: float) -> Line:
    z, permittivity = _at(board, width, hz)

    def parts(resistivity: float, tand: float) -> tuple[complex, complex]:
        """The loss and phase over the whole length, and the impedance."""
        ((series, shunt),) = series_and_shunt(board.strip(width), np.array([hz]), resistivity, tand)
        return complex(np.sqrt(series * shunt)[0]) * length, complex(np.sqrt(series / shunt)[0])

    db = 20 / math.log(10)
    travel, seen = parts(board.resistivity, board.tand)
    return Line(board, width, length, hz, z, permittivity, parts(board.resistivity, 0.0)[0].real * db,
                parts(0.0, board.tand)[0].real * db, abs(seen), math.degrees(travel.imag))


def drawn(width: str, length: str, substrate: str | dict[str, str], symbols: SymbolSource, others: Schematic) -> Schematic:
    """The line as a drawing of its own. ``substrate`` is the name of one that is there, or the settings of a new one."""
    drawing = Drawing(symbols, others)
    if not isinstance(substrate, str):
        substrate = drawing.place("msubstrate", 200, 0, props=substrate)
    drawing.place("mline", 0, 0, props={"subst": substrate, "w": width, "l": length})
    return drawing.sch
