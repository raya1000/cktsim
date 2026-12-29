"""Microstrip junctions as small equivalent circuits, in closed form. All values are in SI units.

* Open end: Kirschning, Jansen and Koster (1981).
* Gap: Kirschning, Jansen and Koster (1983).
* Bends: Kirschning, Jansen and Koster (1983).
* Tee: Hammerstad (1981).
* Cross: Garg and Bahl (1978), made for a permittivity of 9.9. For another one, the capacitance is split into that
  of the crossing's area, which follows the permittivity, and the rest, which follows ``permittivity + 3.1``.
* Step in width: fitted here to numerical solutions, because the published capacitance is up to twofold off and the published
  inductance is for one width only.
* Radial stub: a line that gets wider, with an open end. The published formula leaves out the field at the edges,
  which is most of the capacitance of a small stub.

The fits come from the numerical solutions in ``tests/flat_metal.py``, and the tests compare all of these with it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from .planar import ETA, LIGHT, Microstrip, _outside, series_and_shunt

EPS0 = 1 / (ETA * LIGHT)


@dataclass(frozen=True)
class Junction:
    outside: list[str] = field(default_factory=list)
    highest: float = math.inf


# -- open end, gap and step --------------------------------------------------------------
def open_end(line: Microstrip) -> float:
    """The capacitance of the field beyond the end of a line."""
    u, er, (mode,) = line.width / line.height, line.er, line.modes()
    e = mode.permittivity
    q1 = 0.434907 * (e**0.81 + 0.26) / (e**0.81 - 0.189) * (u**0.8544 + 0.236) / (u**0.8544 + 0.87)
    q2 = 1 + u**0.371 / (2.358 * er + 1)
    q3 = 1 + 0.5274 * math.atan(0.084 * u ** (1.9413 / q2)) / e**0.9236
    q4 = 1 + 0.0377 * math.atan(0.067 * u**1.456) * (6 - 5 * math.exp(0.036 * (1 - er)))
    q5 = 1 - 0.218 * math.exp(-7.5 * u)
    return q1 * q3 * q5 / q4 * line.height * mode.c / LIGHT


@dataclass(frozen=True)
class Gap(Junction):
    across: float = 0.0
    ends: tuple[float, float] = (0.0, 0.0)  # to ground


def gap(line: Microstrip, other: Microstrip, s: float) -> Gap:
    if other.width < line.width:
        found = gap(other, line, s)
        return replace(found, ends=found.ends[::-1])
    h = line.height
    u, wider, g = line.width / h, other.width / line.width, s / h
    q1 = 0.04598 * (0.03 + u ** (1.23 / (1 + 0.12 * (wider - 1) ** 0.9))) * (0.272 + 0.07 * line.er)
    q2 = 0.107 * (u + 9) * g**3.23 + 2.09 * g**1.05 * (1.5 + 0.3 * u) / (1 + 0.6 * u)
    q3, q4 = (math.exp(-0.5978 * wider**p) - 0.55 for p in (1.35, -1.35))
    across = 5e-10 * h * math.exp(-1.86 * g) * q1 * (1 + 4.19 * (1 - math.exp(-0.785 * math.sqrt(1 / u) * wider)))
    return Gap(_outside("width 1 / height", line.width / h, 0.1, 3) + _outside("width 2 / height", other.width / h, 0.1, 3)
               + _outside("the ratio of the widths", wider, 1, 3) + _outside("spacing / height", g, 0.2, math.inf)
               + _outside("the permittivity", line.er, 6, 13),
               across=across, ends=(open_end(line) * (q2 + q3) / (q2 + 1), open_end(other) * (q2 + q4) / (q2 + 1)))


@dataclass(frozen=True)
class Star(Junction):
    """An inductance from each pin to a common point, and a capacitance from there to ground."""
    arms: tuple[float, ...] = ()
    shunt: float = 0.0


def step(line: Microstrip, other: Microstrip) -> Star:
    wide, narrow = (line, other) if line.width >= other.width else (other, line)
    u, ratio = wide.width / wide.height, wide.width / narrow.width
    found = (_outside("the larger width / height", u, 0.4, 6) + _outside("the ratio of the widths", ratio, 1, 7)
             + _outside("the permittivity", line.er, 2.2, 10))
    if ratio == 1:
        return Star(found, arms=(0.0, 0.0))
    log, change = math.log(u), 1 - 1 / ratio
    shunt = open_end(wide) * 0.335 * line.er**0.103 * u**0.4 * change ** (1.83 - 0.16 * log)
    series = 38.7e-9 * wide.height * u**0.91 * change ** (1.78 + 0.075 * log)
    # shared as the inductance per length of the two lines
    first, second = (1 / shape.modes()[0].a for shape in (line, other))
    return Star(found, arms=(series * first / (first + second), series * second / (first + second)), shunt=shunt)


# -- bends ---------------------------------------------------------------------------------
def bend(line: Microstrip, mitered: bool) -> Star:
    h, er, u = line.height, line.er, line.width / line.height
    if mitered:  # half of the diagonal is cut off
        shunt = (3.93 * er + 0.62) * u + 7.6 * er + 3.8
        series = 440 * (1 - 1.062 * math.exp(-0.177 * u**0.947))
    else:
        shunt = (10.35 * er + 2.5) * u + 2.6 * er + 5.64
        series = 220 * (1 - 1.35 * math.exp(-0.18 * u**1.39))
    return Star(_outside("width / height", u, 0.2, 6) + _outside("the permittivity", er, 2.36, 10.4), 12e6 / h,
                arms=(series * 1e-9 * h,) * 2, shunt=shunt * 1e-12 * line.width)


# -- tee -------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Tee(Junction):
    """At each frequency: the length of line in each arm, the two main arms' turns ratios and the shunt susceptance.

    The arms are measured from the edges of the junction inwards, and a length can be negative.
    """
    at: Callable[[np.ndarray], tuple[list[np.ndarray], list[np.ndarray], np.ndarray]] = None


def tee(first: Microstrip, second: Microstrip, branch: Microstrip) -> Tee:
    h, er = first.height, first.er
    cutoff = [0.4e6 * shape.modes()[0].z / h for shape in (first, second)]  # of the first higher mode

    def at(freqs: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
        (za, ea), (zb, eb), (z3, e3) = (shape.with_frequency(freqs)[0] for shape in (first, second, branch))
        plates_a, plates_b, plates_3 = (ETA * h / (z * np.sqrt(e)) for z, e in ((za, ea), (zb, eb), (z3, e3)))
        fa, fb = (freqs * h / (0.4e6 * z) for z in (za, zb))
        r, q = np.sqrt(za * zb) / z3, fa * fb
        inset = [0.055 * plates_3 * z / z3 * (1 - 2 * z / z3 * f**2) for z, f in ((za, fa), (zb, fb))]
        side = np.sqrt(plates_a * plates_b) * (0.5 - r * (0.05 + 0.7 * np.exp(-1.6 * r) + 0.25 * r * q - 0.17 * np.log(r)))
        # far above the range, the squares of the ratios would become negative
        turns = [np.sqrt(np.maximum(1 - np.pi * f**2 * ((z / z3) ** 2 / 12 + (0.5 - side / plates) ** 2), 0.01))
                 for z, f, plates in ((za, fa, plates_a), (zb, fb, plates_b))]
        shunt = (5.5 * np.sqrt(plates_a * plates_b * np.sqrt(ea * eb)) * freqs / LIGHT * (er + 2) / er / z3 / (turns[0] * turns[1])
                 * np.sqrt(np.abs(inset[0] * inset[1])) / plates_3
                 * (1 + 0.9 * np.log(r) + 4.5 * r * q - 4.4 * np.exp(-1.3 * r) - 20 * (z3 / ETA) ** 2))
        return [branch.width / 2 - inset[0], branch.width / 2 - inset[1], max(first.width, second.width) / 2 - side], turns, shunt

    return Tee([], 0.4 * min(cutoff), at=at)


# -- cross ------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Cross(Junction):
    """A capacitance at each pin, an inductance from each to the middle of its line, and one between the middles."""
    ends: tuple[float, ...] = ()
    arms: tuple[float, ...] = ()
    middle: float = 0.0


def cross(widths: list[float], er: float, h: float) -> Cross:
    """``widths`` goes around the crossing, so that the first and third arm are one line."""
    u = [w / h for w in widths]
    across, along = (u[0] + u[2]) / 2, (u[1] + u[3]) / 2

    def end(a: float, b: float) -> float:
        x = math.log10(a) * (86.6 * b - 30.9 * math.sqrt(b) + 367) + b**3 + 74 * b + 130
        whole = 1e-12 * a * h * (0.25 * x * a ** (-1 / 3) - 60 + 0.5 / b - 0.375 * a * (1 - b))
        area = 9.9 * EPS0 * a * b * h / 4
        return area * er / 9.9 + (whole - area) * (er + 3.1) / (9.9 + 3.1)

    def arm(a: float, b: float) -> float:
        return 1e-9 * h * ((165.6 * b + 31.2 * math.sqrt(b) - 11.8 * b * b) * a - 32 * b + 3) * a**-1.5

    found = [note for n, v in enumerate(u, 1) for note in _outside(f"width {n} / height", v, 0.3, 3)]
    if max(u[0], u[2]) > 1.01 * min(u[0], u[2]) or max(u[1], u[3]) > 1.01 * min(u[1], u[3]):
        found.append("opposite arms have different widths, and the formulas were made for equal ones")
    others = [along, across, along, across]
    return Cross(found, ends=tuple(map(end, u, others)), arms=tuple(map(arm, u, others)),
                 middle=1e-9 * h * (5 * along * math.cos(math.pi / 2 * (1.5 - across)) - (1 + 7 / across) / along - 337.5))


# -- radial stub --------------------------------------------------------------------------------
@dataclass(frozen=True)
class RadialStub(Junction):
    """``series`` and ``shunt`` are the inductance and capacitance that it is like below its first resonance."""
    series: float = 0.0
    shunt: float = 0.0
    admittance: Callable[[np.ndarray], np.ndarray] = None


SECTIONS = 24


def radial_stub(line: Microstrip, inner: float, outer: float, angle: float, resistivity: float, tand: float) -> RadialStub:
    """``line`` gives the substrate; its width is not used. ``angle`` is in radians."""
    edges = np.geomspace(inner, outer, SECTIONS + 1)
    pieces = [(replace(line, width=angle * math.sqrt(a * b)), b - a) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    rim = replace(line, width=angle * outer)
    end = open_end(rim)

    shunt, series = end, 0.0
    for shape, length in reversed(pieces):
        (mode,) = shape.modes()
        series += length / (mode.a * LIGHT) * (shunt + length * mode.c / LIGHT / 2) ** 2
        shunt += length * mode.c / LIGHT

    def admittance(freqs: np.ndarray) -> np.ndarray:
        # as the voltage and current at the pin for 1 V at the rim, which stay finite at every frequency
        v, i = np.ones(len(freqs), complex), 2j * np.pi * freqs * end
        for shape, length in reversed(pieces):
            ((z, y),) = series_and_shunt(shape, freqs, resistivity, tand)
            travel = np.sqrt(z * y) * length
            still = travel == 0
            share = np.where(still, 1.0, np.sinh(travel) / np.where(still, 1.0, travel)) * length
            v, i = np.cosh(travel) * v + z * share * i, np.cosh(travel) * i + y * share * v
        return i / v

    return RadialStub(rim.outside(), rim.highest, series=series / shunt**2, shunt=shunt, admittance=admittance)
