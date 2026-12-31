"""The transmission line wizard's calculations for microstrip and stripline, single and coupled: impedance from
dimensions and dimensions from impedance, and the line drawn as a schematic.

They use the same formulas as the simulator, in :mod:`cktsim.core.planar`. The impedance and the angle are those
of the line without loss at the wanted frequency, which is what is usually meant by them. With the metal's loss the
fields go a little into the metal, so the simulated line has slightly more of both: see ``Mode.lossy_impedance``.

A coupled pair has an even mode, with the same voltage on both strips, and an odd one, with opposite voltages.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from schemcap.core.model import Schematic, SymbolSource
from schemcap.core.values import parse_value
from scipy.optimize import brentq

from .devices import meters
from .drawing import Drawing
from .errors import SimulationError
from .mega import meg
from .planar import LIGHT, MU0, Microstrip, Shape, Stripline, series_and_shunt

UNITS = {"mm": 1e-3, "mil": 25.4e-6, "um": 1e-6, "in": 25.4e-3}  # as they are written in a schematic
WIDTHS = 0.01, 100.0  # where to look for a width, over the substrate's height
PAIR_WIDTHS, GAPS = (0.05, 10.0), (0.02, 10.0)  # and for those of a pair. Outside the formulas' range the user is told.
MOST = 0.1  # meters, for everything but the line's length: more is refused by the simulator too
LONGEST = 10.0
_PLAIN = re.compile(r"(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?", re.IGNORECASE)
_DEGREES = re.compile(rf"({_PLAIN.pattern})\s*(?:°|deg|degrees?)?", re.IGNORECASE)


@dataclass(frozen=True)
class Kind:
    """A type of line, with the symbols that it is made of."""
    symbol: str
    substrate: str

    @property
    def coupled(self) -> bool:
        return self.symbol in ("mcoupled", "scoupled")

    @property
    def strip(self) -> bool:
        return self.substrate == "ssubstrate"


MICROSTRIP, COUPLED_MICROSTRIP = Kind("mline", "msubstrate"), Kind("mcoupled", "msubstrate")
STRIPLINE, COUPLED_STRIPLINE = Kind("sline", "ssubstrate"), Kind("scoupled", "ssubstrate")


@dataclass(frozen=True)
class Board:
    """What the substrate symbol holds. Lengths in meters, resistivity in ohm meters."""
    er: float
    height: float  # for stripline, the distance between the planes
    thickness: float
    tand: float
    resistivity: float
    strip: bool = False
    below: float | None = None  # for stripline, from the lower plane to the strip. None is midway.

    def __post_init__(self):
        if self.strip and (self.below or 0.0) + self.thickness >= self.height:
            raise SimulationError("The strip does not fit between the planes.")

    def shape(self, width: float, gap: float | None = None) -> Shape:
        if not self.strip:
            return Microstrip(width, self.er, self.thickness, gap, self.height)
        shape = Stripline(width, self.er, self.thickness, gap, self.height, self.below)
        if gap is not None and shape.off_center:
            raise SimulationError("Coupled striplines must lie midway between the planes. Choose a substrate whose h1 is blank.")
        return shape


@dataclass(frozen=True)
class Mode:
    impedance: float
    permittivity: float  # effective
    conductor_loss: float  # dB, for the whole length
    dielectric_loss: float
    lossy_impedance: float  # with the metal's inner inductance, as in the simulation
    lossy_angle: float


@dataclass(frozen=True)
class Line:
    board: Board
    width: float
    gap: float | None
    length: float
    hz: float
    modes: tuple[Mode, ...]  # one, or the even and the odd one

    @property
    def angle(self) -> float:
        """The mean of the modes' angles."""
        return 360 * self.length * self.hz * _slowness([m.permittivity for m in self.modes]) / LIGHT

    @property
    def coupling(self) -> float:
        """In dB, of a quarter-wave coupler made of this pair."""
        even, odd = (m.impedance for m in self.modes)
        return 20 * math.log10(abs(even - odd) / (even + odd)) if even != odd else -math.inf

    @property
    def skin_depth(self) -> float:
        return math.sqrt(self.board.resistivity / (math.pi * self.hz * MU0))

    @property
    def one_mode_up_to(self) -> float:
        """The frequency where another wave can start: across a single strip, or along a microstrip's substrate."""
        board = self.board
        if board.strip:
            return LIGHT / (math.sqrt(board.er) * (2 * self.width + math.pi / 2 * board.height))
        across = LIGHT / (math.sqrt(board.er) * (2 * self.width + 0.8 * board.height))
        along = LIGHT / (4 * board.height * math.sqrt(board.er - 1)) if board.er > 1 else math.inf
        return min(across, along)

    def outside(self) -> list[str]:
        """What is outside the range of the formulas."""
        shape = self.board.shape(self.width, self.gap)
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
def _at(board: Board, width: float, gap: float | None, hz: float) -> list[tuple[float, float]]:
    """Each mode's impedance and effective permittivity."""
    shape = board.shape(width, gap)
    try:
        return [(float(z[0]), float(e[0])) for z, e in shape.with_frequency(np.array([hz]))]
    except TypeError as exc:  # a power of a negative number is complex
        raise ArithmeticError("the formulas fail here") from exc


def _slowness(permittivities: list[float]) -> float:
    return sum(map(math.sqrt, permittivities)) / len(permittivities)


def _crossing(f: Callable[[float], float], low: float, high: float) -> float:
    """Where ``f``, which only rises or only falls, is zero. The nearer end if it is not zero in between."""
    at_low, at_high = f(low), f(high)
    if at_low * at_high > 0:
        return low if abs(at_low) < abs(at_high) else high
    return math.exp(brentq(lambda x: f(math.exp(x)), math.log(low), math.log(high), xtol=1e-10))


def _limits(board: Board, limits: tuple[float, float]) -> tuple[float, float]:
    return limits[0] * board.height, min(limits[1] * board.height, MOST)


def width_for(board: Board, ohms: float, hz: float) -> float:
    """The width of a single line."""
    ends = _limits(board, WIDTHS)
    high, low = (_at(board, w, None, hz)[0][0] for w in ends)
    if not low <= ohms <= high:
        raise SimulationError(f"No width gives {ohms:.4g} Ω here. This substrate can have from {low:.3g} to {high:.3g} Ω.")
    return _crossing(lambda w: _at(board, w, None, hz)[0][0] - ohms, *ends)


def pair_for(board: Board, hz: float, width: float | None = None, gap: float | None = None,
             even: float | None = None, odd: float | None = None) -> tuple[float, float]:
    """The width and spacing of a coupled pair, from any two of the four."""
    if even is not None and odd is not None and even <= odd:
        raise SimulationError("The even impedance must be higher than the odd one.")
    widths, gaps = _limits(board, PAIR_WIDTHS), _limits(board, GAPS)

    def off(w: float, s: float, mode: int, ohms: float) -> float:
        return _at(board, w, s, hz)[mode][0] - ohms

    if width is not None and gap is not None:
        return width, gap
    if even is not None and odd is not None:
        def fitting(s: float) -> float:
            """The width that gives the odd impedance."""
            return _crossing(lambda w: off(w, s, 1, odd), *widths)
        gap = _crossing(lambda s: off(fitting(s), s, 0, even), *gaps)
        width, what, wanted = fitting(gap), "width and spacing give", [(0, even), (1, odd)]
    else:
        mode, ohms = (0, even) if odd is None else (1, odd)
        wanted = [(mode, ohms)]
        if gap is None:
            gap, what = _crossing(lambda s: off(width, s, mode, ohms), *gaps), "spacing gives"
        else:
            width, what = _crossing(lambda w: off(w, gap, mode, ohms), *widths), "width gives"
    if any(abs(off(width, gap, mode, ohms)) > 1e-6 * ohms for mode, ohms in wanted):
        names = " and ".join(f"{ohms:.4g} Ω {('even', 'odd')[mode]}" for mode, ohms in wanted)
        nearest = _at(board, width, gap, hz)
        raise SimulationError(f"No {what} {names} here. The nearest is "
                              + " and ".join(f"{nearest[mode][0]:.3g} Ω {('even', 'odd')[mode]}" for mode, _ohms in wanted) + ".")
    return width, gap


def length_for(board: Board, width: float, gap: float | None, degrees: float, hz: float) -> float:
    length = degrees / 360 * LIGHT / (hz * _slowness([e for _z, e in _at(board, width, gap, hz)]))
    if length > LONGEST:
        raise SimulationError(f"That angle needs a line of {length:.4g} meters. It can be {LONGEST:g} meters at most.")
    return length


def line(board: Board, width: float, gap: float | None, length: float, hz: float) -> Line:
    def parts(resistivity: float, tand: float) -> list[tuple[complex, complex]]:
        """For each mode, the loss and phase over the whole length, and the impedance."""
        return [(complex(np.sqrt(series * shunt)[0]) * length, complex(np.sqrt(series / shunt)[0]))
                for series, shunt in series_and_shunt(board.shape(width, gap), np.array([hz]), resistivity, tand)]

    db = 20 / math.log(10)
    modes = tuple(Mode(z, e, metal[0].real * db, dielectric[0].real * db, abs(seen), math.degrees(travel.imag))
                  for (z, e), metal, dielectric, (travel, seen) in zip(
                      _at(board, width, gap, hz), parts(board.resistivity, 0.0), parts(0.0, board.tand),
                      parts(board.resistivity, board.tand), strict=True))
    if not all(math.isfinite(x) and x >= 0 for m in modes for x in vars(m).values()):
        raise ArithmeticError("the formulas fail here")
    return Line(board, width, gap, length, hz, modes)


def drawn(kind: Kind, sizes: dict[str, str], substrate: str | dict[str, str], symbols: SymbolSource, others: Schematic) -> Schematic:
    """The line as a drawing of its own. ``substrate`` is the name of one that is there, or the settings of a new one."""
    drawing = Drawing(symbols, others)
    if not isinstance(substrate, str):
        substrate = drawing.place(kind.substrate, 200, 0, props=substrate)
    drawing.place(kind.symbol, 0, 0, props={"subst": substrate, **sizes})
    return drawing.sch
