"""A resistor, inductor or capacitor that a Touchstone file describes.

Makers give these parts as a ``.s1p`` file, from one end to the other, or as a ``.s2p`` file with a port at each end
and ground as the common reference. A ``.s2p`` file can also come from a part that was measured from a line to ground.
That is the same part, so it is turned into the one-port it contains.

Such a file seldom starts at 0 Hz, but the kind of part says how it goes on below: a capacitor blocks DC, and an inductor
becomes its resistance. Within the file's frequencies the result is the file's data.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .touchstone import Network

LOWEST = 1e-3  # how far below its corner frequency a part is the same as at DC
RATIO = 1.4  # between the frequencies that are added below the file's
SHORT = 1e-6  # ohms, in the place of zero
FAINT = 1e-3  # of the reference impedance
OWN = " (the part's own value)"


@dataclass(frozen=True, eq=False)
class Described:
    network: Network  # from 0 Hz
    farads: float = 0.0  # of a capacitor in series with the first port, which the network leaves out
    below: str = ""  # what the part is below the file's frequencies
    to_ground: bool = False  # it was measured as a part from a line to ground


def _from_y(y: np.ndarray, z0: np.ndarray) -> np.ndarray:
    """S-parameters from Y-parameters."""
    y, eye = y * np.sqrt(np.outer(z0, z0)), np.eye(len(z0))
    return (eye - y) @ np.linalg.inv(eye + y)


def _series(values: np.ndarray, z0: np.ndarray) -> np.ndarray:
    """The impedance from one end of the part to the other."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if len(z0) == 1:
            s = values[:, 0, 0]
            return z0[0] * (1 + s) / (1 - s)
        (a, b), (c, d) = values.transpose(1, 2, 0)
        return np.sqrt(z0[0] * z0[1]) * ((1 + a) * (1 + d) - b * c) / (2 * c)


def _is_to_ground(values: np.ndarray) -> bool:
    """A part in line has S11 + S21 = 1, and one from the line to ground S21 - S11 = 1."""
    a, c = values[:, 0, 0], values[:, 1, 0]
    return np.linalg.norm(1 + a - c) < 0.2 * np.linalg.norm(1 - a - c)


def _one_port(values: np.ndarray) -> np.ndarray:
    """The reflection of a part that a two-port has from its line to ground: that of Z21."""
    (a, b), (c, d) = values.transpose(1, 2, 0)
    y = (1 - a) * (1 - d) - b * c
    return ((2 * c - y) / (2 * c + y))[:, None, None]


def _without_series(values: np.ndarray, z0: np.ndarray, ohms: np.ndarray) -> np.ndarray:
    """What is left when an impedance in series with the first port is taken away."""
    root, eye = np.sqrt(z0)[:, None], np.eye(len(z0))
    volts, amps = root * (eye + values), (eye - values) / root
    volts[:, 0, :] -= ohms[:, None] * amps[:, 0, :]
    return ((volts / root - amps * root) @ np.linalg.inv(volts / root + amps * root))


def _text(number: float, unit: str) -> str:
    number = float(f"{number:.3g}")
    for size, letter in ((1e6, "M"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "u"), (1e-9, "n"), (1e-12, "p")):
        if number >= size:
            return f"{number / size:.3g} {letter}{unit}"
    return f"{number / 1e-12:.3g} p{unit}" if number else f"0 {unit}"


def _arms(values: np.ndarray, z0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The admittance from end to end, and those from each end to ground, which a one-port has none of."""
    if len(z0) == 1:
        return 1 / _series(values, z0), np.zeros((len(values), 0))
    eye = np.eye(2)
    y = (eye - values) @ np.linalg.inv(eye + values) / np.sqrt(np.outer(z0, z0))
    return -y[:, 1, 0], y.sum(axis=2)


def _joined(across: np.ndarray, ends: np.ndarray, z0: np.ndarray) -> np.ndarray:
    """The S-parameters of those admittances."""
    if len(z0) == 1:
        return _from_y(across[:, None, None], z0)
    y = across[:, None, None] * np.array([[1, -1], [-1, 1]], complex)
    for i in range(2):
        y[:, i, i] += ends[:, i]
    return _from_y(y, z0)


def _between(freqs: np.ndarray, values: np.ndarray, z0: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """With more frequencies where the file's first ones are far apart, as they are in a sweep with equal steps.

    The S-parameters can turn a lot from one to the next there. The impedance of an inductor and the admittance of
    a capacitor do not, so a straight line between two of them is right.
    """
    wide = np.flatnonzero(freqs[1:] > RATIO * freqs[:-1])
    wide = wide[wide == np.arange(len(wide))]  # the first steps only
    if not len(wide):
        return freqs, values
    last = len(wide)
    across, ends = _arms(values[:last + 1], z0)
    if not (np.all(np.isfinite(across)) and np.all(across)):
        return freqs, values
    more = np.concatenate([np.geomspace(a, b, int(np.ceil(np.log(b / a) / np.log(RATIO))) + 1)[1:-1]
                           for a, b in zip(freqs[:last], freqs[1:last + 1], strict=True)])
    line = 1 / np.interp(more, freqs[:last + 1], 1 / across) if kind == "L" else np.interp(more, freqs[:last + 1], across)
    sides = np.array([np.interp(more, freqs[:last + 1], e) for e in ends.T]).T.reshape(len(more), -1)
    order = np.argsort(np.append(freqs, more))
    return np.append(freqs, more)[order], np.concatenate([values, _joined(line, sides, z0)])[order]


def _resistance(w: np.ndarray, ohms: np.ndarray) -> tuple[float, float]:
    """An inductor's resistance at DC, and what times w**2 makes it that of the first frequency, where the core's loss is in it too."""
    few = w <= 2 * w[0]
    first = at_dc = max(ohms[0], 0.0)
    if few.sum() > 2:
        x = w[few] / w[0]
        at_dc = np.linalg.lstsq(np.column_stack([x**-2, np.ones(len(x))]), ohms[few] / x**2, rcond=None)[0][0]
        at_dc = float(np.clip(at_dc, 0.0, first))
    return at_dc, (first - at_dc) / w[0]**2


@lru_cache(maxsize=64)  # the model in time is kept for each network, so the same file must give the same one
def described(network: Network, kind: str, value: float | None) -> Described:
    """``kind`` is R, L or C. ``value`` is the part's own, for a file that starts too high to show it."""
    freqs, values, z0 = network.freqs, network.values, np.array(network.z0)
    to_ground = len(z0) == 2 and _is_to_ground(values)
    if to_ground:
        values, z0 = _one_port(values), np.array([np.sqrt(z0[0] * z0[1])])
    if freqs[0] == 0 and kind == "C" and len(freqs) > 1:
        freqs, values = freqs[1:], values[1:]  # it blocks DC in any case, and has no finite impedance there

    def result(freqs, values, below, farads=0.0) -> Described:
        return Described(Network(freqs, values, tuple(z0)), farads, below, to_ground)

    def from_zero(values) -> tuple[np.ndarray, np.ndarray]:
        return np.append(0.0, freqs), np.concatenate([values[:1].real, values])

    if freqs[0] == 0:
        return result(freqs, values, "")
    w = 2 * np.pi * freqs
    first = _series(values[:1], z0)[0]
    if kind == "R" or not np.isfinite(first):
        return result(*from_zero(values), f"a resistance of {_text(max(first.real, 0.0), 'Ω')}" if np.isfinite(first) else "an open circuit")
    ohms, x = max(first.real, 0.0), first.imag
    shows = x < 0 if kind == "C" else x > 0
    total = z0.sum() if len(z0) == 2 else z0[0]
    if kind == "C":
        # where the file hardly shows the capacitance, noise and rounding would decide it
        shows = shows and (-x > FAINT * total or value is None)
        farads = -1 / (w[0] * x) if shows else value
        if shows and len(freqs) > 2:  # without the part's own inductance
            few, z = w[:5], _series(values[:5], z0).imag
            table = np.column_stack([-1 / few, few])
            upside_down = np.linalg.lstsq(table * few[:, None], z * few, rcond=None)[0][0]
            if farads / 2 < 1 / upside_down < 2 * farads:
                farads = 1 / upside_down
        if not shows or 1 / (w[0] * farads) < total:  # the file does not show how it comes to block
            rest = _without_series(values, z0, 1 / (1j * w * farads))
            return result(*from_zero(rest), f"a capacitance of {_text(farads, 'F')}{'' if shows else OWN}", farads)
        farads = -1 / (w[0] * x)  # so that it joins the data
        corner, below = 1 / (total * farads), f"a capacitance of {_text(farads, 'F')}"
    else:
        henries = x / w[0] if shows else value
        ohms, rise = _resistance(w, _series(values, z0).real) if shows else (0.0, 0.0)
        corner = total / henries
        below = f"an inductance of {_text(henries, 'H')}{'' if shows else OWN} with {_text(ohms, 'Ω')}"
    start = min(w[0], corner) * LOWEST
    more = np.geomspace(start, w[0], int(np.ceil(np.log(w[0] / start) / np.log(RATIO))) + 1)[:-1]
    more = np.append(0.0, more)
    across, ends = _arms(values[:1], z0)
    if kind == "C":
        series = 1j * more * farads / (1 + 1j * more * farads * ohms)
    else:
        series = 1 / (ohms + rise * more**2 + SHORT + 1j * more * henries)
        if not shows:  # the capacitance across it that makes it join the data
            series += 1j * more * max((across[0].imag + 1 / (w[0] * henries)) / w[0], 0.0)
    low = _joined(series, 1j * np.outer(more / w[0], ends[0].imag), z0)
    freqs, values = _between(freqs, values, z0, kind) if shows else (freqs, values)
    return result(np.append(more / (2 * np.pi), freqs), np.concatenate([low, values]), below)
