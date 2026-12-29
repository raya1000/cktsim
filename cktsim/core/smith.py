"""The geometry of the Smith chart, on the plane of the reflection coefficient. No Qt here."""

from __future__ import annotations

import numpy as np

GRID = (0.2, 0.5, 1.0, 2.0, 5.0)  # the normalized resistances and reactances with a line
SMOOTH = 4.0  # degrees between the points of a drawn curve


def reflection(z: np.ndarray | complex) -> np.ndarray | complex:
    """The reflection coefficient of an impedance that is divided by Z0."""
    return (z - 1) / (z + 1)


def impedance(gamma: complex, z0: float) -> complex | None:
    """The impedance that reflects ``gamma``, or None for an open circuit."""
    return None if abs(1 - gamma) < 1e-9 else z0 * (1 + gamma) / (1 - gamma)


def resistance_circle(r: float) -> np.ndarray:
    """Every impedance with this resistance. The one for 0 is the rim of the chart."""
    return (r + np.exp(1j * np.linspace(0, 2 * np.pi, 361))) / (1 + r)


def reactance_arc(x: float) -> np.ndarray:
    """Every impedance with this reactance and a resistance from zero up, from the rim to the open circuit."""
    t = np.linspace(0, 1, 181)[:-1]
    return np.append(reflection(np.hypot(1, x) * t / (1 - t) + 1j * x), 1)


def trace(pos: np.ndarray, db: np.ndarray, degrees: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A curve's positions along the frequency axis and its reflection coefficients, with points added to make it smooth.

    Between simulated points the magnitude in dB and the phase follow straight lines, as in the other plots, so
    every plot and marker gives the same value. A lossless load stays on the rim.
    """
    parts = np.clip(np.ceil(np.abs(np.diff(degrees)) / SMOOTH), 1, 90).astype(int)
    first = np.repeat(np.cumsum(parts) - parts, parts)
    index = np.append(np.repeat(np.arange(len(parts)), parts) + (np.arange(parts.sum()) - first) / np.repeat(parts, parts), len(parts))
    at, db, degrees = (np.interp(index, np.arange(len(pos)), v) for v in (pos, db, degrees))
    return at, polar(db, degrees)


def polar(db, degrees):
    return 10 ** (db / 20) * np.exp(1j * np.radians(degrees))


def nearest(at: np.ndarray, gamma: np.ndarray, point: complex) -> tuple[float, float]:
    """The position on a trace that is closest to a point of the chart, and its distance."""
    if len(at) == 1:
        return float(at[0]), float(abs(gamma[0] - point))
    step = np.diff(gamma)
    length = np.abs(step) ** 2
    along = np.clip(((point - gamma[:-1]) * step.conj()).real / np.where(length > 0, length, 1), 0, 1)
    away = np.abs(gamma[:-1] + along * step - point)
    i = int(np.argmin(away))
    return float(at[i] + along[i] * (at[i + 1] - at[i])), float(away[i])
