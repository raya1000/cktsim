"""Source waveforms: a value at any time, and the times where the slope jumps."""

from __future__ import annotations

import math
from bisect import bisect_right


class Constant:
    fastest = math.inf  # the shortest period to resolve

    def __init__(self, level: float):
        self.level = level

    def __call__(self, t: float) -> float:
        return self.level

    def next_break(self, t: float) -> float:
        """The first break later than ``t``."""
        return math.inf


class Sine(Constant):
    """Until ``delay`` it holds its starting value; ``damping`` is the rate of decay after that, in 1/s."""

    def __init__(self, offset: float, amplitude: float, freq: float, phase_deg: float = 0.0, delay: float = 0.0,
                 damping: float = 0.0):
        self.offset, self.amplitude, self.w, self.phase = offset, amplitude, 2 * math.pi * freq, math.radians(phase_deg)
        self.delay, self.damping = delay, damping
        self.fastest = 1 / freq if freq > 0 and amplitude else math.inf

    def __call__(self, t: float) -> float:
        t = max(0.0, t - self.delay) if self.delay else t
        decay = math.exp(-self.damping * t) if self.damping else 1.0
        return self.offset + self.amplitude * math.sin(self.w * t + self.phase) * decay

    def next_break(self, t: float) -> float:
        return self.delay if t < self.delay else math.inf


class FrequencyModulated(Constant):
    """SPICE's SFFM: a sine whose phase swings by ``index`` radians at the ``signal`` frequency."""

    def __init__(self, offset: float, amplitude: float, carrier: float, index: float, signal: float):
        self.offset, self.amplitude, self.index = offset, amplitude, index
        self.wc, self.ws = 2 * math.pi * carrier, 2 * math.pi * signal
        highest = abs(carrier) + abs(index * signal)
        self.fastest = 1 / highest if highest and amplitude else math.inf

    def __call__(self, t: float) -> float:
        return self.offset + self.amplitude * math.sin(self.wc * t + self.index * math.sin(self.ws * t))


class Exponential(Constant):
    """SPICE's EXP: from ``v1`` towards ``v2`` after ``rise_at``, and back again after ``fall_at``."""

    CURVE = (0, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.4, 2, 2.7, 3.5, 5, 7, 10)  # time constants; points that show the bend

    def __init__(self, v1: float, v2: float, rise_at: float, rise_tau: float, fall_at: float, fall_tau: float):
        self.v1, self.swing = v1, v2 - v1
        self.steps = ((rise_at, rise_tau, 1), (fall_at, fall_tau, -1))
        self.breaks = sorted({at + k * tau for at, tau, _sign in self.steps for k in self.CURVE})

    def __call__(self, t: float) -> float:
        return self.v1 + self.swing * sum(sign * -math.expm1((at - t) / tau) for at, tau, sign in self.steps if t > at)

    def next_break(self, t: float) -> float:
        i = bisect_right(self.breaks, t + 1e-12 * abs(t))
        return self.breaks[i] if i < len(self.breaks) else math.inf


class PiecewiseLinear(Constant):
    def __init__(self, points: list[tuple[float, float]], period: float = math.inf, delay: float = 0.0):
        """``points`` repeat every ``period``, starting at ``delay``. The first value holds before that."""
        self.times, self.values = [p[0] for p in points], [p[1] for p in points]
        self.period, self.delay = period, delay

    def __call__(self, t: float) -> float:
        t -= self.delay
        if t > 0 and self.period < math.inf:
            t -= self.period * math.floor(t / self.period)
        i = bisect_right(self.times, t)
        if i == 0:
            return self.values[0]
        if i == len(self.times):
            return self.values[-1]
        t0, t1, v0, v1 = self.times[i - 1], self.times[i], self.values[i - 1], self.values[i]
        return v0 + (v1 - v0) * (t - t0) / (t1 - t0)

    def next_break(self, t: float) -> float:
        cycle = max(0, math.floor((t - self.delay) / self.period)) if self.period < math.inf else 0
        close = 1e-12 * max(abs(t), self.times[-1])  # so rounding cannot return the same break twice
        for c in (cycle, cycle + 1):
            start = self.delay + (c * self.period if c else 0.0)
            for corner in self.times:
                if start + corner > t + close:
                    return start + corner
            if self.period == math.inf:
                break
        return math.inf


def pulse(v1: float, v2: float, delay: float, rise: float, fall: float, width: float, period: float) -> PiecewiseLinear:
    corners = [(0.0, v1), (rise, v2), (rise + width, v2), (rise + width + fall, v1)]
    points = [corners[0]]
    for t, v in corners[1:]:
        if t > points[-1][0]:
            points.append((t, v))
    return PiecewiseLinear(points, period if period > points[-1][0] else math.inf, delay)
