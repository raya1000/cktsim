"""Microstrip and stripline: impedance, delay and loss from dimensions, in closed form.

A line's :class:`Shape` gives its modes: one, or an even and an odd one for a coupled pair. Each
:class:`Mode` is described by two capacitances per length, with the dielectric and with air in its place,
times the speed of light. Both are admittances. The impedance is ``1 / sqrt(c * a)`` and the effective
permittivity ``c / a``. All lengths are in meters.

* Microstrip: Hammerstad and Jensen (1980), with their correction for metal thickness.
* Coupled microstrip: Kirschning and Jansen (1984) for thin metal.
* How microstrip changes with frequency: Kirschning and Jansen for the permittivity (1982, 1984) and for the
  impedance of a single line (Jansen and Kirschning 1983). The even mode follows the single line, and the odd
  mode's impedance stays as it is. Up to 10 GHz mm that is within 1.5 % of their longer formulas for a pair.
* Stripline: Wheeler (1978). Coupled stripline: Cohn (1955).
* Conductor loss: Wheeler's incremental inductance rule (1942), applied to these same formulas.

The corrections for the metal thickness of coupled microstrip and for strips off center were fitted to numerical
solutions of the cross-section. ``tests/cross_section.py`` has such a solution, and the tests compare with it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import ellipk

LIGHT = 299792458.0
MU0 = 4e-7 * math.pi
ETA = MU0 * LIGHT


@dataclass(frozen=True)
class Mode:
    c: float  # with the dielectric
    a: float  # with air

    @property
    def z(self) -> float:
        return 1 / math.sqrt(self.c * self.a)

    @property
    def permittivity(self) -> float:
        return self.c / self.a


def _mode(z: float, permittivity: float) -> Mode:
    return Mode(math.sqrt(permittivity) / z, 1 / (z * math.sqrt(permittivity)))


@dataclass(frozen=True)
class Shape:
    width: float
    er: float
    thickness: float
    gap: float | None = None  # between the strips of a coupled pair

    def modes(self) -> list[Mode]:
        raise NotImplementedError

    def recessed(self, depth: float) -> Shape:
        """With every metal surface moved back by ``depth``."""
        raise NotImplementedError

    def with_frequency(self, freqs: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Each mode's impedance and effective permittivity at each frequency, without loss."""
        same = np.ones(len(freqs))
        return [(m.z * same, m.permittivity * same) for m in self.modes()]

    def outside(self) -> list[str]:
        """The dimensions that are outside the range the formulas were made for."""
        return []

    @property
    def highest(self) -> float:
        """The frequency up to which the formulas were made."""
        return math.inf

    def _strips_recessed(self, depth: float) -> dict[str, float | None]:
        return {"width": self.width - 2 * depth, "thickness": self.thickness - 2 * depth,
                "gap": None if self.gap is None else self.gap + 2 * depth}


def _outside(name: str, value: float, low: float, high: float) -> list[str]:
    if low * (1 - 1e-9) <= value <= high * (1 + 1e-9):
        return []
    return [f"{name} is {value:.3g}, outside {low:g} to {high:g}"]


# -- microstrip ------------------------------------------------------------------------
def _air_impedance(u: float) -> float:
    f = 6 + (2 * math.pi - 6) * math.exp(-((30.666 / u) ** 0.7528))
    return ETA / (2 * math.pi) * math.log(f / u + math.sqrt(1 + (2 / u) ** 2))


def _permittivity(u: float, er: float) -> float:
    a = 1 + math.log((u**4 + (u / 52) ** 2) / (u**4 + 0.432)) / 49 + math.log(1 + (u / 18.1) ** 3) / 18.7
    b = 0.564 * ((er - 0.9) / (er + 3)) ** 0.053
    return (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u) ** (-a * b)


def _single(u: float, t: float, er: float) -> Mode:
    """``u`` is the width and ``t`` the thickness, both over the height."""
    wider = t / math.pi * math.log(1 + 4 * math.e / t * math.tanh(math.sqrt(6.517 * u)) ** 2) if t else 0.0
    in_air, in_dielectric = u + wider, u + wider * (1 + 1 / math.cosh(math.sqrt(er - 1))) / 2
    air = _air_impedance(in_air)
    return Mode(_permittivity(in_dielectric, er) * air / _air_impedance(in_dielectric) ** 2, 1 / air)


def _thin_pair(u: float, g: float, er: float) -> tuple[Mode, Mode]:
    """Even and odd mode of a coupled pair without metal thickness. ``g`` is the gap over the height."""
    exp, log = math.exp, math.log
    e = _permittivity(u, er)
    z = _air_impedance(u) / math.sqrt(e)
    e_even = _permittivity(u * (20 + g * g) / (10 + g * g) + g * exp(-g), er)
    ao = 0.7287 * (e - (er + 1) / 2) * (1 - exp(-0.179 * u))
    bo = 0.747 * er / (0.15 + er)
    co = bo - (bo - 0.207) * exp(-0.414 * u)
    do = 0.593 + 0.694 * exp(-0.562 * u)
    e_odd = ((er + 1) / 2 + ao - e) * exp(-co * g**do) + e
    q1 = 0.8695 * u**0.194
    q2 = 1 + 0.7519 * g + 0.189 * g**2.31
    q3 = 0.1975 + (16.6 + (8.4 / g) ** 6) ** -0.387 - log(g**-10 + 3.4**-10) / 241
    q4 = 2 * q1 / q2 / (exp(-g) * u**q3 + (2 - exp(-g)) * u**-q3)
    q5 = 1.794 + 1.14 * log(1 + 0.638 / (g + 0.517 * g**2.43))
    q6 = 0.2305 - log(g**-10 + 5.8**-10) / 281.3 + log(1 + 0.598 * g**1.154) / 5.1
    q7 = (10 + 190 * g * g) / (1 + 82.3 * g**3)
    q8 = exp(-6.5 - 0.95 * log(g) - (g / 0.15) ** 5)
    q9 = log(q7) * (q8 + 1 / 16.5)
    q10 = q4 - q5 / q2 * exp(log(u) * q6 * u**-q9)
    scale = z * math.sqrt(e)
    return (_mode(scale / math.sqrt(e_even) / (1 - scale / ETA * q4), e_even),
            _mode(scale / math.sqrt(e_odd) / (1 - scale / ETA * q10), e_odd))


def _impedance_rise(u: float, fn: np.ndarray, er: float, still: float, e: np.ndarray) -> np.ndarray:
    """The impedance of a single line over its value at low frequency. ``fn`` is in GHz mm."""
    exp = math.exp
    r1 = 0.03891 * er**1.4
    r2 = 0.267 * min(u, 10.0) ** 7
    r3 = 4.766 * exp(-3.228 * u**0.641)
    r4 = 0.016 + (0.0514 * er) ** 4.524
    r5 = (fn / 28.843) ** 12
    r7 = 1.206 - 0.3144 * exp(-r1) * (1 - exp(-r2))
    r8 = 1 + 1.275 * (1 - np.exp(-0.004625 * r3 * er**1.674 * (fn / 18.365) ** 2.745))
    r9 = (5.086 * r4 * r5 / (0.3838 + 0.386 * r4) * exp(-min(22.2 * u**1.92, 700)) / (1 + 1.2992 * r5)
          * (er - 1) ** 6 / (1 + 10 * (er - 1) ** 6))
    r10 = 0.00044 * er**2.136 + 0.0184
    r11 = (fn / 19.47) ** 6 / (1 + 0.0962 * (fn / 19.47) ** 6)
    r12 = 1 / (1 + 0.00245 * u * u)
    r13 = 0.9408 * e**r8 - 0.9603
    r14 = (0.9408 - r9) * still**r8 - 0.9603
    r15 = 0.707 * r10 * (fn / 12.3) ** 1.097
    r16 = 1 + 0.0503 * er**2 * r11 * (1 - exp(-min((u / 15) ** 6, 700)))
    r17 = r7 * (1 - 1.1241 * r12 / r16 * np.exp(-0.026 * fn**1.15656 - r15))
    # with a permittivity close to 1 both sides pass through zero, and there is nothing to correct
    return np.where((r13 > 0) & (r14 > 0.02), np.abs(r13 / np.where(r14 > 0.02, r14, 1)) ** r17, 1.0)


@dataclass(frozen=True)
class Microstrip(Shape):
    height: float = 0.0

    def modes(self) -> list[Mode]:
        u, t = self.width / self.height, self.thickness / self.height
        if self.gap is None:
            return [_single(u, t, self.er)]
        g = self.gap / self.height
        even, odd = _thin_pair(u, g, self.er)
        thick, thin = _single(u, t, self.er), _single(u, 0.0, self.er)
        c, a = thick.c - thin.c, thick.a - thin.a
        # thick strips face each other across the gap: in the odd mode there is a zero-volt wall halfway
        shared, wall = 1 - 0.55 * math.exp(-0.3 * g), 2 * t / g / ETA
        return [Mode(even.c + shared * c, even.a + shared * a), Mode(odd.c + c + wall, odd.a + a + wall)]

    def recessed(self, depth: float) -> Microstrip:
        return replace(self, height=self.height + 2 * depth, **self._strips_recessed(depth))

    def with_frequency(self, freqs: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        u, er, modes = self.width / self.height, self.er, self.modes()
        if er <= 1:
            return super().with_frequency(freqs)
        fn = freqs * self.height * 1e-6  # GHz mm
        p1 = 0.27488 + (0.6315 + 0.525 / (1 + 0.0157 * fn) ** 20) * u - 0.065683 * math.exp(-8.7513 * u)
        p2 = 0.33622 * (1 - math.exp(-0.03442 * er))
        p3 = 0.0363 * math.exp(-4.6 * u) * (1 - np.exp(-((fn / 38.7) ** 4.97)))
        p4 = 1 + 2.751 * (1 - math.exp(-((er / 15.916) ** 8)))

        def permittivity(mode: Mode, x: np.ndarray) -> np.ndarray:
            return er - (er - mode.permittivity) / (1 + p1 * p2 * x**1.5763)

        alone = (0.1844 + p3 * p4) * fn
        single = modes[0] if self.gap is None else replace(self, gap=None).modes()[0]
        rise = _impedance_rise(u, fn, er, single.permittivity, permittivity(single, alone))
        if self.gap is None:
            return [(single.z * rise, permittivity(single, alone))]
        g = self.gap / self.height
        p5 = 0.334 * math.exp(-3.3 * (er / 15) ** 3) + 0.746
        p6 = p5 * np.exp(-((fn / 18) ** 0.368))
        p7 = 1 + 4.069 * p6 * g**0.479 * math.exp(-1.347 * g**0.595 - 0.17 * g**2.5)
        p8 = 0.7168 * (1 + 1.076 / (1 + 0.0576 * (er - 1)))
        p9 = p8 - 0.7913 * (1 - np.exp(-((fn / 20) ** 1.424))) * math.atan(2.481 * (er / 8) ** 0.946)
        p10 = 0.242 * (er - 1) ** 0.55
        p11 = 0.6366 * (np.exp(-0.3401 * fn) - 1) * math.atan(1.263 * (u / 3) ** 1.629)
        p12 = p9 + (1 - p9) / (1 + 1.183 * u**1.376)
        p13 = 1.695 * p10 / (0.414 + 1.605 * p10)
        p14 = 0.8928 + 0.1072 * (1 - np.exp(-0.42 * (fn / 20) ** 3.215))
        p15 = np.abs(1 - 0.8928 * (1 + p11) * p12 * math.exp(-p13 * g**1.092) / p14)
        even, odd = modes
        return [(even.z * rise, permittivity(even, (0.1844 * p7 + p3 * p4) * fn)),
                (np.full(len(fn), odd.z), permittivity(odd, alone * p15))]

    @property
    def highest(self) -> float:
        return (39e6 if self.gap is None else 25e6) / self.height

    def outside(self) -> list[str]:
        u = self.width / self.height
        if self.gap is None:
            return _outside("width / height", u, 0.01, 100) + _outside("the permittivity", self.er, 1, 128)
        return (_outside("width / height", u, 0.1, 10) + _outside("spacing / height", self.gap / self.height, 0.1, 10)
                + _outside("the permittivity", self.er, 1, 18))


# -- stripline -------------------------------------------------------------------------
def _centered(w: float, t: float) -> float:
    """Impedance in air of a strip midway between planes at distance 1."""
    wider = 0.0
    if t:
        x = t / (1 - t)
        m = 2 / (1 + 2 / 3 * x)
        wider = x / math.pi * (1 - 0.5 * math.log((t / (2 - t)) ** 2 + (0.0796 * t / (w + 1.1 * t)) ** m))
    q = 8 / math.pi / (w / (1 - t) + wider)
    return ETA / (4 * math.pi) * math.log(1 + q / 2 * (q + math.sqrt(q * q + 6.27)))


def _thin_centered(w: float) -> float:
    return ETA / 4 * ellipk(1 / math.cosh(math.pi * w / 2) ** 2) / ellipk(math.tanh(math.pi * w / 2) ** 2)


def _fringe(t: float) -> float:
    if not t:
        return 2 * math.log(2) / math.pi
    x = 1 / (1 - t)
    return (2 * x * math.log(x + 1) - (x - 1) * math.log(x * x - 1)) / math.pi


@dataclass(frozen=True)
class Stripline(Shape):
    spacing: float = 0.0  # between the planes
    below: float | None = None  # from the lower plane to the strip; None is midway

    @property
    def low(self) -> float:
        return (self.spacing - self.thickness) / 2 if self.below is None else self.below

    @property
    def off_center(self) -> bool:
        return abs(2 * self.low + self.thickness - self.spacing) > 1e-3 * self.spacing

    def modes(self) -> list[Mode]:
        w, t = self.width / self.spacing, self.thickness / self.spacing
        if self.gap is None:
            airs = [1 / self._impedance(w, t)]
        else:
            airs = self._pair(w, t, self.gap / self.spacing)
        return [Mode(self.er * a, a) for a in airs]

    def _impedance(self, w: float, t: float) -> float:
        if not self.off_center:
            return _centered(w, t)
        # A narrow strip is like one midway between closer planes. A wide one is two plate capacitors.
        low = self.low / self.spacing
        high = 1 - t - low
        near = math.sin(math.pi * (low + t / 2))
        plates = 1 / low + 1 / high - 4 / (near - t)
        close = min(low, high)
        return 1 / (1 / _centered(w / near, t / near) + plates * w * (1 - 1.7 * close / (w + close)) / ETA)

    @staticmethod
    def _pair(w: float, t: float, s: float) -> list[float]:
        near, far = math.tanh(math.pi * w / 2), math.tanh(math.pi * (w + s) / 2)
        even, odd = (4 / ETA * ellipk(k * k) / ellipk(1 - k * k) for k in (near * far, near / far))
        thin, thick = 1 / _thin_centered(w), 1 / _centered(w, t)
        grown = _fringe(t) / _fringe(0.0)
        # Cohn has two corrections for the odd mode: strips that face each other closely, and strips far apart
        close = odd + thick - thin - 2 / ETA * (_fringe(t) - _fringe(0.0)) + 2 * t / s / ETA
        return [thick - grown * (thin - even), max(close, thick + grown * (odd - thin))]

    def recessed(self, depth: float) -> Stripline:
        below = None if self.below is None else self.below + 2 * depth
        return replace(self, spacing=self.spacing + 2 * depth, below=below, **self._strips_recessed(depth))

    def outside(self) -> list[str]:
        found = _outside("metal thickness / plane spacing", self.thickness / self.spacing, 0, 0.2 if self.gap is None else 0.1)
        if self.gap is not None:
            found += _outside("width / plane spacing", self.width / self.spacing, 0.2, math.inf)
        elif self.off_center:
            low, high = sorted((self.low, self.spacing - self.thickness - self.low))
            found += _outside("the distance to the nearer plane / plane spacing", low / self.spacing, 0.1, 0.5)
        return found


# -- the line at each frequency --------------------------------------------------------
def series_and_shunt(shape: Shape, freqs: np.ndarray, resistivity: float = 0.0, tand: float = 0.0
                     ) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each mode's impedance and admittance per meter, whose ratio and product give the line's behavior."""
    w = 2 * np.pi * freqs
    out = []
    for (z, e), spread in zip(shape.with_frequency(freqs), _spreads(shape, resistivity), strict=True):
        filled = shape.er * (e - 1) / (e * (shape.er - 1)) if shape.er > 1 else np.ones(len(freqs))
        series = 1j * w * z * np.sqrt(e) / LIGHT
        shunt = 1j * w * np.sqrt(e) / (z * LIGHT) * (1 - 1j * filled * tand)
        if resistivity:
            skin = np.sqrt(np.pi * freqs * MU0 * resistivity) * spread
            # with thin metal or at low frequency the current fills the strip
            area = shape.width * shape.thickness
            even_current = resistivity / area if area else 0.0
            series = series + np.sqrt(even_current**2 + 2j * skin**2)
        out.append((series, shunt))
    return out


def _spreads(shape: Shape, resistivity: float) -> list[float]:
    """Resistance per meter of each mode for one ohm of skin resistance."""
    if not resistivity:
        return [0.0] * len(shape.modes())
    if not shape.thickness:  # the loss of an edge without thickness has no limit, so give it some
        shape = replace(shape, thickness=1e-3 * shape.width)
    step = 1e-3 * min(shape.thickness, shape.width, shape.gap or math.inf)
    more, less = shape.recessed(step).modes(), shape.recessed(-step).modes()
    return [(1 / a.a - 1 / b.a) / (2 * step) / ETA for a, b in zip(more, less, strict=True)]
