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
    def __init__(self, offset: float, amplitude: float, freq: float, phase_deg: float = 0.0):
        self.offset, self.amplitude, self.w, self.phase = offset, amplitude, 2 * math.pi * freq, math.radians(phase_deg)
        self.fastest = 1 / freq if freq > 0 and amplitude else math.inf

    def __call__(self, t: float) -> float:
        return self.offset + self.amplitude * math.sin(self.w * t + self.phase)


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
