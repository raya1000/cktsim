"""Where a plot marker goes: at a frequency or time, or where a curve reaches a level. No Qt here."""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np
from schemcap.core.values import parse_value


class MarkerError(ValueError):
    """Why a marker cannot be placed."""


def crossings(pos: np.ndarray, y: np.ndarray, level: float) -> np.ndarray:
    """Every position where the line drawn through the points passes the level."""
    above = y >= level
    i = np.flatnonzero(above[1:] != above[:-1])
    return pos[i] + (pos[i + 1] - pos[i]) * (level - y[i]) / (y[i + 1] - y[i])


def _number(text: str) -> float:
    # M alone is milli, as everywhere in SPICE, but nobody writes MHz for millihertz
    value = parse_value(re.sub(r"M(?=Hz$)", "Meg", text.replace(" ", "")))
    if value is None:
        raise MarkerError(f"Could not read '{text.strip()}'")
    return value


def _find_curve(name: str, names: list[str]) -> str:
    same = [n for n in names if n == name] or [n for n in names if n.lower() == name.lower()]
    if len(same) != 1:
        raise MarkerError(f"There is no curve '{name}'")
    return same[0]


def marker_position(text: str, pos: np.ndarray, names: list[str], curve: Callable[[str], np.ndarray], log: bool) -> float:
    """Read ``1k`` (a frequency or time) or ``OUT=-3:2`` (the second place where OUT reaches -3).

    ``pos`` and the result are positions along the axis: the logarithm of the frequency on a log axis.
    ``curve`` gives the plotted values of one of the ``names``.
    """
    name, is_level, rest = text.rpartition("=")
    if not is_level:
        value = _number(text)
        at = np.log10(value) if log and value > 0 else -np.inf if log else value
        slack = 5e-6 * (1 if log else abs(pos[-1]))  # the ends themselves count, also when rounded to 6 digits
        if not pos[0] - slack <= at <= pos[-1] + slack:
            milli = re.search(r"[0-9.]M$", text.strip())
            raise MarkerError("Outside the simulated range" + (" (M is milli, Meg is mega)" if milli else ""))
        return float(np.clip(at, pos[0], pos[-1]))
    name = _find_curve(name.strip(), names)
    level, has_count, count = rest.partition(":")
    if has_count and not (count.strip().isdecimal() and int(count) > 0):
        raise MarkerError(f"Could not read ':{count}'. Write :2 for the second place")
    n = int(count) if has_count else 1
    found = crossings(pos, curve(name), _number(level))
    if n > len(found):
        times = {0: "never", 1: "only once"}.get(len(found), f"only {len(found)} times")
        raise MarkerError(f"{name} crosses {level.strip()} {times}")
    return float(found[n - 1])
