"""Transient analysis: the circuit's response in time.

At each time point the equations are ``G x + dq/dt + i(x) + D x(t - T) = b(t)``.
The charges (and coil fluxes) are ``q = C x`` plus those of the nonlinear devices.
``dq/dt`` comes from the trapezoidal rule, or from backward Euler for the
first step after a corner in a source, where the trapezoidal rule would ring.

The time step follows the estimated error in q, lands exactly on every
corner, and is never longer than the shortest line delay, so what arrives from
the far end of a line has always been worked out already.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import LinAlgError, LinAlgWarning, lu_factor, lu_solve

from .dc import operating_point, settle, switches
from .errors import Cancelled, SimulationError
from .mna import GROUND, System

RELATIVE = 1e-4  # allowed error per step, relative to the charge or its rate of change
CURRENT, VOLTAGE = 1e-10, 1e-6  # rates of change that do not matter: node rows (A), branch rows (V)
CHARGE = 1e-15
ITERATIONS = 40
SWITCHING = 1e-5  # how closely the moment a switch changes is found, relative to the longest step
MAX_FLIPS = 200  # of one switch within a longest step
FAINT = 3e-3  # corners this small, compared with the sharpest one, get no time point of their own
POINTS_PER_RUN, POINTS_PER_PERIOD = 200, 50
MAX_STEPS = 2_000_000


@dataclass
class TranSpan:
    stop: float
    start: float = 0.0  # results before this are not kept
    max_step: float = math.inf
    use_initial: bool = False  # "uic": start from the parts' initial values, not from the operating point


class _NoSolution(Exception):
    pass


class _Lines:
    """The delayed terms of transmission lines, looked up in the solution so far."""

    def __init__(self, terms: list[tuple[int, int, float, float]], size: int):
        self.size = size
        self.groups = []
        for delay in sorted({t[3] for t in terms}):
            matrix = np.zeros((size, size))
            for row, col, value, t in terms:
                if t == delay:
                    matrix[row, col] += value
            rows = np.flatnonzero(matrix.any(axis=1))
            self.groups.append((delay, rows, matrix[rows]))
        self.shortest = self.groups[0][0] if self.groups else math.inf
        self.sharpest = 0.0  # the largest change of slope so far

    def arriving(self, t: float, times: list[float], states: list[np.ndarray], corners: set[int]) -> np.ndarray:
        out = np.zeros(self.size)
        for delay, rows, matrix in self.groups:
            out[rows] += matrix @ _look_up(t - delay, times, states, corners)
        return out

    def echoes(self, k: int, times: list[float], states: list[np.ndarray]) -> list[float]:
        """When a corner at time point ``k`` arrives at the far ends of the lines it really shows on."""
        found = []
        for delay, _rows, matrix in self.groups:
            wave = [matrix @ states[i] for i in (k - 1, k, k + 1)]
            before = (wave[1] - wave[0]) / (times[k] - times[k - 1])
            after = (wave[2] - wave[1]) / (times[k + 1] - times[k])
            size = np.max(np.abs(wave[1])) + 1e-3
            bend = np.max(np.abs(after - before))
            self.sharpest = max(self.sharpest, bend)
            # in a chain of lines the echoes of echoes multiply, so the faint ones are left to the step control
            if bend > max(FAINT * self.sharpest, 1e-3 * (np.max(np.abs(before) + np.abs(after)) + size / delay)):
                found.append(times[k] + delay)
        return found


def _look_up(t: float, times: list[float], states: list[np.ndarray], corners: set[int]) -> np.ndarray:
    if t <= times[0]:
        return states[0]
    i = min(bisect_right(times, t), len(times) - 1)  # between points i-1 and i
    t0, t1 = times[i - 1], times[i]
    a = (t - t0) / (t1 - t0)
    straight = (1 - a) * states[i - 1] + a * states[i]
    # a parabola through a neighbour too, unless there is a corner between them
    j = i - 2 if i >= 2 and i - 1 not in corners else i + 1 if i + 1 < len(times) and i not in corners else None
    if j is None or not 0 < a < 1:
        return straight
    tj = times[j]
    bend = ((states[j] - states[i - 1]) / (tj - t0) - (states[i] - states[i - 1]) / (t1 - t0)) / (tj - t1)
    return straight + bend * (t - t0) * (t - t1)


class _Stepper:
    def __init__(self, system: System):
        self.system = system
        self.g, self.c, self.constant, delayed = system.time_equations()
        self.lines = _Lines(delayed, system.size)
        # all devices together: their nodes one after another, and likewise their control voltages
        nodes = [n for dev in system.devices for n in dev.nodes]
        self.keep = [i for i, n in enumerate(nodes) if n != GROUND]
        self.rows = [nodes[i] for i in self.keep]
        self.parts = []  # per device: where its nodes and its control voltages are
        node = control = 0
        for dev in system.devices:
            self.parts.append((slice(node, node + len(dev.nodes)), slice(control, control + len(dev.control))))
            node, control = node + len(dev.nodes), control + len(dev.control)
        self.control = np.zeros((control, system.size))  # control voltages from the unknowns
        for dev, (_n, where) in zip(system.devices, self.parts, strict=True):
            for column, row in zip(dev.control.T, dev.nodes, strict=True):
                if row != GROUND:
                    self.control[where, row] += column
        self._factors: dict[float, tuple] = {}

    def sources(self, t: float) -> np.ndarray:
        b = self.constant.copy()
        for row, factor, wave in self.system.waves:
            b[row] += factor * wave(t)
        return b

    def charge(self, x: np.ndarray, device_charges: list[np.ndarray]) -> np.ndarray:
        q = self.c @ x
        if device_charges:
            np.add.at(q, self.rows, np.concatenate(device_charges)[self.keep])
        return q

    def solve(self, rate: float, rhs: np.ndarray, x: np.ndarray, controls, charges):
        """One time point, with dq/dt = rate * q + (terms already in ``rhs``)."""
        if not self.system.devices:
            return self._linear(rate, rhs), controls, charges
        base = self.g + rate * self.c
        devices = self.system.devices
        before = [dev.remember(u, q) for dev, u, q in zip(devices, controls, charges, strict=True)]
        for _ in range(ITERATIONS):
            matrix, b = base.copy(), rhs.copy()
            slopes = np.zeros((self.parts[-1][0].stop, len(self.control)))
            offsets = np.zeros(len(slopes))
            for dev, u, old, (n, c) in zip(devices, controls, before, self.parts, strict=True):
                current, slope = dev.linearized(u)
                charge, c_slope = dev.stored(u, old)
                slopes[n, c] = slope = slope + rate * c_slope
                offsets[n] = slope @ u - current - rate * charge
            np.add.at(b, self.rows, offsets[self.keep])
            np.add.at(matrix, self.rows, (slopes @ self.control)[self.keep])
            try:
                new = np.linalg.solve(matrix, b)
            except np.linalg.LinAlgError as exc:
                raise _NoSolution from exc
            if not np.all(np.isfinite(new)):
                raise _NoSolution
            every = self.control @ new
            wanted = [every[c] for _n, c in self.parts]
            limited = [dev.limit(w, u) for dev, w, u in zip(devices, wanted, controls, strict=True)]
            settled = np.all(np.abs(new - x) <= 1e-6 * np.maximum(np.abs(new), np.abs(x)) + 1e-9)
            x, controls = new, limited
            if settled and all(np.array_equal(w, m) for w, m in zip(wanted, limited, strict=True)):
                return x, controls, [dev.stored(u, old)[0] for dev, u, old in
                                     zip(devices, controls, before, strict=True)]
        raise _NoSolution

    def _linear(self, rate: float, rhs: np.ndarray) -> np.ndarray:
        if rate not in self._factors:
            if len(self._factors) > 40:
                self._factors.clear()
            try:
                self._factors[rate] = lu_factor(self.g + rate * self.c)
            except (LinAlgError, LinAlgWarning) as exc:
                raise _NoSolution from exc
        x = lu_solve(self._factors[rate], rhs)
        if not np.all(np.isfinite(x)):
            raise _NoSolution
        return x


def _start(system: System, st: _Stepper, span: TranSpan, tiny: float):
    """State at time zero: unknowns, device controls, device charges, q and dq/dt."""
    if not span.use_initial:
        x, controls = operating_point(system, at_start=True)
        charges = [dev.stored(u)[0] for dev, u in zip(system.devices, controls, strict=True)]
        return x, controls, charges, st.charge(x, charges), np.zeros(system.size)
    coils = np.zeros(system.size)
    for row, amps in system.start_current.items():
        coils[row] = amps
    q = st.c @ coils
    for row, charge in system.start_charge.items():
        if row != GROUND:
            q[row] += charge
    controls = [0 * dev.start() for dev in system.devices]
    charges = [dev.stored(u)[0] for dev, u in zip(system.devices, controls, strict=True)]
    # a vanishingly short step finds the voltages and currents that go with these charges
    try:
        x, controls, charges = settle(system, lambda: st.solve(1 / tiny, st.sources(0.0) + q / tiny, coils, controls, charges),
                                      may_be_unstable=True)
    except _NoSolution as exc:
        raise SimulationError("Could not start from the initial values. Check for capacitors in parallel with a "
                              "voltage source, or with each other, that have different initial voltages.") from exc
    return x, controls, charges, st.charge(x, charges), np.zeros(system.size)


def _step_factor(system: System, h: float, order: int, times, qs, q, rate) -> float:
    """How much longer (or shorter) the step could be for the allowed error."""
    ts, points = [*times, times[-1] + h], [*qs, q]
    count = min(len(points), order + 2)
    if count < 3:
        return 2.0  # nothing to compare with yet
    order = count - 2
    table, ts = points[-count:], ts[-count:]
    for level in range(1, count):  # divided differences
        table = [(b - a) / (ts[i + level] - ts[i]) for i, (a, b) in enumerate(zip(table, table[1:], strict=False))]
    error = np.abs(table[0]) * (h**2 if order == 1 else h**3 / 2)
    small = np.full(system.size, VOLTAGE)
    small[:len(system.nets)] = CURRENT
    small[system.internal_rows] = CURRENT
    allowed = np.maximum(h * (RELATIVE * np.abs(rate) + small),
                         RELATIVE * np.maximum(np.maximum(np.abs(q), np.abs(qs[-1])), CHARGE))
    worst = np.max(error / allowed)
    return min(2.0, 0.9 * worst ** (-1 / (order + 1))) if worst > 0 else 2.0


def run(system: System, span: TranSpan, progress: Callable[[float], bool] | None = None):
    """Returns the times, the unknowns at each time, and each device's control voltages at each time.

    ``progress`` is called with the fraction done; when it returns False the run stops with :class:`Cancelled`.
    """
    st = _Stepper(system)
    fastest = min((wave.fastest for _r, _f, wave in system.waves), default=math.inf)
    longest = min(span.max_step, (span.stop - span.start) / POINTS_PER_RUN, fastest / POINTS_PER_PERIOD, st.lines.shortest)
    if span.stop / longest > MAX_STEPS:
        why = ("a transmission line has a very short delay" if longest == st.lines.shortest
               else "a source has a very high frequency" if longest < span.max_step else "the maximum step is very short")
        raise SimulationError(f"This would take more than {MAX_STEPS:,} time steps, because {why} compared with the "
                              "length of the run. Shorten the run.")
    shortest = 1e-9 * longest
    x, controls, charges, q, rate = _start(system, st, span, shortest)
    times, states, bias = [0.0], [x], [controls]
    qs, since = [q], [0.0]  # since the last corner, for the error estimate
    corners: set[int] = {0}
    echoes: list[float] = []
    pending: int | None = 0  # a corner whose echoes are still to be worked out
    t, h, order = 0.0, 1e-3 * longest, 1
    changing = switches(system)
    flips: list[tuple[float, str]] = []

    def next_corner() -> float:
        ahead = [wave.next_break(t) for _r, _f, wave in system.waves] + [e for e in echoes if e > t + shortest]
        return min([span.stop, *ahead])

    corner = next_corner()
    while t < span.stop:
        if progress and len(times) % 20 == 0 and not progress(t / span.stop):
            raise Cancelled
        left = corner - t
        h = min(h, longest)
        if h >= left * (1 - 1e-9):
            h, new_t = left, corner
        else:
            h = min(h, left / 2) if h > left / 2 else h
            new_t = t + h
        scale = order / h
        rhs = st.sources(new_t) + scale * q + (rate if order == 2 else 0) - st.lines.arriving(new_t, times, states, corners)
        try:
            new_x, new_controls, new_charges = st.solve(scale, rhs, x, controls, charges)
        except _NoSolution:
            h, order = h / 8, 1
            qs, since = [q], [t]
            if h < shortest:
                raise SimulationError(f"The transient analysis got stuck at {t:.4g} s: no solution was found even with a "
                                      "very short time step. Look for switching with no capacitance or resistance "
                                      "to slow it down.") from None
            continue
        flipped = [(i, dev) for i, dev in changing if dev.wants_change(new_controls[i])]
        if flipped and h > SWITCHING * longest:
            # try again with a step that ends just after the first switch reaches its threshold
            moves = [(dev.threshold() - controls[i][1], new_controls[i][1] - controls[i][1]) for i, dev in flipped]
            reached = min(needed / made if made else 0.0 for needed, made in moves)
            h = max(min(h * max(reached, 0.0) + SWITCHING * longest / 2, h * 0.9), shortest)
            continue
        new_q = st.charge(new_x, new_charges)
        new_rate = scale * (new_q - q) - (rate if order == 2 else 0)
        factor = _step_factor(system, h, order, since, qs, new_q, new_rate)
        if factor < 0.7 and h > 10 * shortest:
            h *= max(factor, 0.1)
            continue
        t, x, controls, charges, q, rate = new_t, new_x, new_controls, new_charges, new_q, new_rate
        times.append(t)
        states.append(x)
        bias.append(controls)
        if pending is not None and pending > 0:
            echoes = [e for e in echoes if e > t] + st.lines.echoes(pending, times, states)
        elif pending == 0:  # a source may start with a slope
            echoes += [delay for delay, _r, _m in st.lines.groups]
        pending = None
        for _i, dev in flipped:
            dev.flip()
            flips = [f for f in flips if f[0] > t - longest] + [(t, dev.refdes)]
            if len(flips) > MAX_FLIPS * len(changing):
                raise SimulationError(f"{dev.refdes} switches on and off without end at {t:.4g} s. Give it hysteresis, or "
                                      "add capacitance where its control comes from.")
        if t == corner or flipped:
            pending = len(times) - 1
            corners.add(pending)
            corner = next_corner()
            qs, since, order = [q], [t], 1
            h = max(shortest, min(h, 1e-3 * longest, 0.05 * (corner - t)))
        else:
            qs, since = [*qs[-2:], q], [*since[-2:], t]
            order = 2
            h *= factor
            corner = next_corner() if echoes else corner
    return np.array(times), np.array(states), bias
