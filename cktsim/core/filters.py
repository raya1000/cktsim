"""LC ladder filters: the values for a wanted response, and the parts drawn as a schematic.

The lowpass prototype has the values g1 to gn between a 1 ohm source and a load, with the edge of its passband at
1 rad/s. For Butterworth the edge is where the loss is 3.01 dB. For Chebyshev it is where the loss last equals the ripple.
With Z the impedance, w the edge, B = w2 - w1 and w0^2 = w1 w2, each g becomes a branch:

                in series                              to ground
    lowpass     L = g Z/w                              C = g/(w Z)
    highpass    C = 1/(g w Z)                          L = Z/(g w)
    bandpass    L = g Z/B in series with a C           C = g/(B Z) parallel to an L
    bandstop    C = 1/(g B Z) parallel to an L         L = Z/(g B) in series with a C

where the second part of a pair makes it resonate at w0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from schemcap.core.model import Schematic, SymbolSource
from schemcap.core.values import format_value, parse_value

from .attenuator import PI, SERIES, SHUNT
from .drawing import Drawing
from .errors import SimulationError
from .mega import meg

LOWPASS, HIGHPASS, BANDPASS, BANDSTOP = "lowpass", "highpass", "bandpass", "bandstop"
BANDS = BANDPASS, BANDSTOP
BUTTERWORTH, CHEBYSHEV = "butterworth", "chebyshev"
MAX_ORDER = 10
HZ_RANGE = 1.0, 1e12
RIPPLE_RANGE = 0.001, 3.0
NARROWEST = 1e-3  # the bandwidth as a part of the lower edge
PART = 60  # between the pins of a part
PAIR = 90  # between two parts side by side
STUB = 30  # the wire at each end, and beside a branch to ground


@dataclass(frozen=True)
class Branch:
    """One part, or an inductor and a capacitor that resonate."""

    how: str
    henries: float = 0.0
    farads: float = 0.0
    parallel: bool = False


@dataclass(frozen=True)
class Filter:
    """The branches from input to output. A lowpass or highpass filter has one frequency, the others two."""

    response: str
    hz: tuple[float, ...]
    impedance: float
    load: float
    branches: tuple[Branch, ...]

    def center(self) -> float:
        return math.sqrt(self.hz[0] * self.hz[-1])


def _number(text: str, name: str, unit: str) -> float:
    if not text.strip():
        raise SimulationError(f"Type the {name} in {unit}.")
    value = parse_value(meg("".join(text.split())))
    if value is None:
        raise SimulationError(f"The {name} '{text.strip()}' is not a number of {unit}.")
    return value


def read_frequency(text: str, name: str = "frequency") -> float:
    hz = _number(text, name, "Hz")
    if not HZ_RANGE[0] <= hz <= HZ_RANGE[1]:
        raise SimulationError(f"The {name} must be from 1 Hz to 1 THz. A capital M is mega, and a small m is milli.")
    return hz


def read_ripple(text: str) -> float:
    db = _number(text, "ripple", "dB")
    if not RIPPLE_RANGE[0] <= db <= RIPPLE_RANGE[1]:
        raise SimulationError(f"The ripple must be from {RIPPLE_RANGE[0]:g} to {RIPPLE_RANGE[1]:g} dB.")
    return db


def prototype(kind: str, order: int, ripple: float = 0.5) -> list[float]:
    """The values g1 to gn, and then the load that belongs to them."""
    a = [2 * math.sin((2 * k - 1) * math.pi / (2 * order)) for k in range(1, order + 1)]
    if kind == BUTTERWORTH:
        return [*a, 1.0]
    beta = -math.log(math.tanh(ripple * math.log(10) / 40))
    gamma = math.sinh(beta / (2 * order))
    g = [a[0] / gamma]
    for k in range(1, order):
        g.append(a[k - 1] * a[k] / ((gamma ** 2 + math.sin(k * math.pi / order) ** 2) * g[-1]))
    return [*g, 1.0 if order % 2 else math.tanh(beta / 4) ** -2]


def three_db_edge(order: int, ripple: float) -> float:
    """Where a Chebyshev prototype has lost 3.01 dB, in rad/s."""
    return math.cosh(math.acosh(1 / math.sqrt(10 ** (ripple / 10) - 1)) / order)


def moved_edges(response: str, hz: tuple[float, ...], edge: float) -> tuple[float, ...]:
    """The frequencies of a filter that correspond to ``edge`` rad/s of its prototype."""
    if response == LOWPASS:
        return (hz[0] * edge,)
    if response == HIGHPASS:
        return (hz[0] / edge,)
    half = (hz[1] - hz[0]) / 2 * (edge if response == BANDPASS else 1 / edge)
    middle = math.hypot(half, math.sqrt(hz[0] * hz[1]))
    return hz[0] * hz[1] / (middle + half), middle + half


def _branch(response: str, how: str, g: float, hz: tuple[float, ...], z: float) -> Branch:
    if how == SHUNT:
        z = 1 / z  # and L and C change places
    if response in BANDS:
        w0, width = 2 * math.pi * math.sqrt(hz[0] * hz[1]), 2 * math.pi * (hz[1] - hz[0])
        if response == BANDPASS:
            along = g * z / width
            across = 1 / (w0 ** 2 * along)
        else:
            across = 1 / (g * z * width)
            along = 1 / (w0 ** 2 * across)
    else:
        w = 2 * math.pi * hz[0]
        along, across = (g * z / w, 0.0) if response == LOWPASS else (0.0, 1 / (g * w * z))
    if how == SERIES:
        return Branch(how, along, across, parallel=response == BANDSTOP)
    return Branch(how, across, along, parallel=response == BANDPASS)


def design(response: str, kind: str, topology: str, order: int, hz: tuple[float, ...], impedance: float,
           ripple: float = 0.5) -> Filter:
    """A pi starts with a branch to ground and a T with one in series. The source has the impedance."""
    if not 1 <= order <= MAX_ORDER:
        raise SimulationError(f"The order must be from 1 to {MAX_ORDER}.")
    if response in BANDS and hz[1] < hz[0] * (1 + NARROWEST):
        raise SimulationError("The upper frequency must be above the lower one, by at least 0.1%.")
    *g, end = prototype(kind, order, ripple)
    first, second = (SHUNT, SERIES) if topology == PI else (SERIES, SHUNT)
    ways = [second if k % 2 else first for k in range(order)]
    # the last value is a resistance after a branch to ground and a conductance after one in series
    load = impedance * end if ways[-1] == SHUNT else impedance / end
    return Filter(response, hz, impedance, load,
                  tuple(_branch(response, how, value, hz, impedance) for how, value in zip(ways, g, strict=True)))


def drawn(found: Filter, symbols: SymbolSource, others: Schematic) -> Schematic:
    """The filter as a drawing of its own, with references that are free in ``others``."""
    drawing = Drawing(symbols, others)
    x, start = 0, -STUB  # where the line on top has got to
    for branch in found.branches:
        parts = [(kind, {"value": format_value(value)}) for kind, value in
                 (("inductor", branch.henries), ("capacitor", branch.farads)) if value]
        if branch.how == SERIES:
            drawing.wire((start, 0), (x, 0))
            if branch.parallel:
                for n, (kind, props) in enumerate(parts):
                    drawing.place(kind, x + PART // 2, -PART * n, rotation=270, props=props)
                for side in (x, x + PART):
                    drawing.wire((side, 0), (side, -PART))
                x += PART
            else:
                for n, (kind, props) in enumerate(parts):
                    if n:
                        drawing.wire((x, 0), (x + STUB, 0))
                        x += STUB
                    drawing.place(kind, x + PART // 2, 0, rotation=270, props=props)
                    x += PART
            start = x
            continue
        x += STUB
        first, bottom = x, 0
        for n, (kind, props) in enumerate(parts):
            if n and branch.parallel:
                x += PAIR
                bottom = 0
            drawing.place(kind, x, bottom + PART // 2, props=props)
            bottom += PART
        drawing.place("ground", first, bottom)
        drawing.wire((start, 0), (first, 0))
        if x > first:
            drawing.wire((first, 0), (x, 0))
            drawing.wire((first, bottom), (x, bottom))
        start = x
        x += PAIR - STUB  # room for the values
    drawing.wire((start, 0), (x + STUB, 0))
    return drawing.sch
