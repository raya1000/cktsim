"""The DC operating point, by Newton iteration."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.sparse import csc_matrix, identity
from scipy.sparse.linalg import MatrixRankWarning, splu

from .errors import Cancelled, SimulationError
from .mna import GROUND, System
from .semiconductors import Switch

ITERATIONS = 150
RELATIVE, ABSOLUTE = 1e-9, 1e-10  # far below what is shown; the last Newton steps are cheap


class _NoSolution(Exception):
    pass


def _solve(matrix, rhs: np.ndarray) -> np.ndarray:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            x = splu(matrix.tocsc()).solve(rhs)
    except (RuntimeError, MatrixRankWarning) as exc:
        raise _NoSolution from exc
    if not np.all(np.isfinite(x)):
        raise _NoSolution
    return x


def _newton(system: System, matrix, rhs: np.ndarray, controls: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Solve from a starting guess of each device's control voltages."""
    x = None
    for _ in range(ITERATIONS):
        rows, cols, vals = [], [], []
        b = rhs.copy()
        for dev, u in zip(system.devices, controls, strict=True):
            current, slope = dev.linearized(u)
            g = slope @ dev.control
            offset = slope @ u - current
            for i, row in enumerate(dev.nodes):
                if row == GROUND:
                    continue
                b[row] += offset[i]
                for j, col in enumerate(dev.nodes):
                    if col != GROUND:
                        rows.append(row)
                        cols.append(col)
                        vals.append(g[i, j])
        new = _solve(matrix + csc_matrix((vals, (rows, cols)), shape=matrix.shape), b)
        wanted = [dev.controls(new) for dev in system.devices]
        limited = [dev.limit(w, u) for dev, w, u in zip(system.devices, wanted, controls, strict=True)]
        settled = x is not None and np.all(np.abs(new - x) <= RELATIVE * np.maximum(np.abs(new), np.abs(x)) + ABSOLUTE)
        if settled and all(np.array_equal(w, m) for w, m in zip(wanted, limited, strict=True)):
            return new, limited
        x, controls = new, limited
    raise _NoSolution


def _shunt_steps(system: System, matrix, rhs, start):
    """Tie every node to ground through a conductance, then take it away in stages."""
    nodes = np.zeros(system.size)
    nodes[:len(system.nets)] = 1
    nodes[system.internal_rows] = 1
    ties = identity(system.size, format="csc").multiply(nodes).tocsc()
    controls = start
    for exponent in range(-2, -13, -1):
        _x, controls = _newton(system, matrix + 10.0**exponent * ties, rhs, controls)
    return _newton(system, matrix, rhs, controls)


def _source_steps(system: System, matrix, rhs, start):
    """Raise every source from zero, in smaller steps where it is difficult."""
    x, controls = _newton(system, matrix, 0 * rhs, start)
    level, step = 0.0, 0.1
    while level < 1:
        target = min(1.0, level + step)
        try:
            x, controls = _newton(system, matrix, target * rhs, controls)
        except _NoSolution:
            step /= 4
            if step < 1e-5:
                raise
            continue
        level, step = target, step * 1.5
    return x, controls


def switches(system: System) -> list[tuple[int, Switch]]:
    return [(i, dev) for i, dev in enumerate(system.devices) if isinstance(dev, Switch)]


def settle(system: System, solve, may_be_unstable: bool = False):
    """Call ``solve`` until every switch is in the state that its solution asks for.

    A relaxation oscillator has no such states. With ``may_be_unstable`` its switches then stay as they were,
    and a transient analysis can start from there.
    """
    every = switches(system)
    before = [dev.closed for _i, dev in every]
    for attempt in range(3 * len(every) + 10):
        x, controls, *more = solve()
        wrong = [dev for i, dev in every if dev.wants_change(controls[i])]
        if not wrong:
            return x, controls, *more
        for dev in wrong if attempt < len(every) + 5 else wrong[:1]:  # all together may chase each other round
            dev.flip()
    if may_be_unstable:
        for (_i, dev), closed in zip(every, before, strict=True):
            dev.closed = closed
        return solve()
    raise SimulationError(f"{wrong[0].refdes} has no stable state: closing it makes it open, and opening it makes it close. "
                          "Give it hysteresis.")


def operating_point(system: System, at_start: bool = False) -> tuple[np.ndarray, list[np.ndarray]]:
    """Every unknown at DC, and the control voltages of each nonlinear device.

    With ``at_start`` the sources have the values their waveforms take at time zero.
    """
    matrix, rhs = system.dc_equations()
    if at_start:
        rhs = system.time_equations()[2]
        for row, factor, wave in system.waves:
            rhs[row] += factor * wave(0.0)
    return settle(system, lambda: _solve_dc(system, matrix, rhs), may_be_unstable=at_start)


def sweep(system: System, sources: list[tuple[str, list[float]]], progress=None):
    """Every unknown, and each device's control voltages, as the sources take each row of values in turn.

    Each point starts from the last one: that is quicker, and a circuit with memory follows its history.
    """
    matrix, rhs = system.dc_equations()
    points = list(zip(*(values for _name, values in sources), strict=True))
    states, bias = [], []
    for n, values in enumerate(points):
        if progress and n % 20 == 0 and not progress(n / len(points)):
            raise Cancelled
        b = rhs.copy()
        for (name, _all), value in zip(sources, values, strict=True):
            _unit, usual, rows = system.levels[name]
            for row, factor in rows:
                b[row] += factor * (value - usual)
        near = bias[-1] if bias else None
        try:
            x, controls = settle(system, lambda b=b, near=near: _solve_dc(system, matrix, b, near))
        except SimulationError as exc:
            at = ", ".join(f"{name}={value:g}" for (name, _all), value in zip(sources, values, strict=True))
            raise SimulationError(f"At {at}: {exc}") from exc
        states.append(x)
        bias.append(controls)
    return np.array(states), bias


def _solve_dc(system: System, matrix, rhs: np.ndarray, near: list[np.ndarray] | None = None):
    if near is not None:
        try:
            return _newton(system, matrix, rhs, near)
        except _NoSolution:
            pass
    start = [dev.start() for dev in system.devices]
    for method in (_newton, _shunt_steps, _source_steps):
        try:
            return method(system, matrix, rhs, start)
        except _NoSolution:
            continue
    raise SimulationError("Could not find a DC operating point. Check the bias: look for voltage sources or "
                          "inductors in a loop, op-amps without feedback, and very large or small values.")
