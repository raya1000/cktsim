"""Numerical reference for microstrip junctions: the static capacitance and inductance of flat metal shapes.

A shape is a list of rectangles (x0, x1, y0, y1), or of cells from :func:`fan`, on a grounded substrate of height 1.
The capacitance comes from the charge that gives every cell 1 V. The inductance comes from the sheet current with the
least magnetic energy, written with a stream function so that it never piles up charge. Both use the potential of a
uniform cell, and its images in the ground plane and the substrate.

:func:`extra` takes the arms away, up to the reference planes, and leaves what a junction adds.
"""

from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import csr_matrix

EPS0, MU0 = 8.8541878128e-12, 4e-7 * np.pi
TINY = 1e-7


def _edges(points, fine, coarse):
    out = [points[0]]
    for a, b in zip(points[:-1], points[1:], strict=True):
        half, step, marks = (b - a) / 2, min(fine, (b - a) / 2), [0.0]
        while marks[-1] + step < half:
            marks.append(marks[-1] + step)
            step = min(1.6 * step, coarse)
        marks = np.array(marks) / marks[-1] * half if len(marks) > 1 else np.array([0, half])
        out += [*(a + marks[1:]), *(b - marks[:-1])[::-1]]
    return np.array(out)


def mesh(shape, xs=(), ys=(), fine=0.04, coarse=0.4):
    """Cells that get smaller towards every edge in the shape, and towards the extra lines ``xs`` and ``ys``."""
    x, y = (_edges(sorted({round(v, 9) for r in shape for v in r[i:i + 2]} | set(more)), fine, coarse)
            for i, more in ((0, xs), (2, ys)))
    x0, y0 = np.meshgrid(x[:-1], y[:-1])
    x1, y1 = np.meshgrid(x[1:], y[1:])
    cells = np.stack([x0, x1, y0, y1], -1).reshape(-1, 4)
    mx, my = cells[:, :2].mean(1), cells[:, 2:].mean(1)
    return cells[np.any([(mx > a) & (mx < b) & (my > c) & (my < d) for a, b, c, d in shape], axis=0)]


def _potential(u, v, du, dv):
    """Of a uniform rectangle of size du by dv, at u, v from its center."""
    def corner(p, q):
        return p * np.arcsinh(q / np.abs(p)) + q * np.arcsinh(p / np.abs(q))
    a, b, c, d = u + du / 2, u - du / 2, v + dv / 2, v - dv / 2
    return corner(a, c) - corner(b, c) - corner(a, d) + corner(b, d)


def _images(er, distance):
    k, n = (er - 1) / (er + 1), np.arange(1, 400)
    grid = np.concatenate([np.linspace(0, 10, 400), np.linspace(10.2, 90, 400)])
    sums = np.cumsum((1 + k) * (-k) ** (n - 1) / np.sqrt(grid[:, None] ** 2 + 4 * n**2), axis=1)
    return CubicSpline(grid, (sums[:, -1] + sums[:, -2]) / 2)(distance)


def _charges(x, y, du, dv, turn, er, volts):
    dx, dy = x[:, None] - x, y[:, None] - y
    u, v = dx * np.cos(turn) + dy * np.sin(turn), dy * np.cos(turn) - dx * np.sin(turn)
    matrix = _potential(u, v, du * (1 + TINY), dv * (1 + TINY)) - _images(er, np.hypot(dx, dy)) * du * dv
    return np.linalg.solve(matrix / (2 * np.pi * EPS0 * (er + 1)), volts) * (du * dv)[:, None]


def capacitance(shape, er, split=None, **size):
    """With ``split``, the 2 by 2 matrix of the metal left and right of that x."""
    c = mesh(shape, **size)
    x, y = c[:, :2].mean(1), c[:, 2:].mean(1)
    sides = np.ones((len(c), 1)) if split is None else np.stack([x < split, x > split], 1).astype(float)
    total = sides.T @ _charges(x, y, c[:, 1] - c[:, 0], c[:, 3] - c[:, 2], 0.0, er, sides)
    return total[0, 0] if split is None else total


def fan(inner, outer, angle, er, cells=24):
    """The capacitance of a sector."""
    spread = (1 - np.cos(np.linspace(0, np.pi, cells + 1))) / 2
    r, t = inner + (outer - inner) * spread, angle * spread
    rr, tt = np.meshgrid((r[1:] + r[:-1]) / 2, (t[1:] + t[:-1]) / 2)
    dr, dt = np.meshgrid(np.diff(r), np.diff(t))
    rr, tt, dr, dt = (a.ravel() for a in (rr, tt, dr, dt))
    return _charges(rr * np.cos(tt), rr * np.sin(tt), dr, rr * dt, tt, er, np.ones((len(rr), 1))).sum()


def inductance(shape, side, **size):
    """The energy matrix, twice over, for the stream function on each side of the metal.

    ``side`` gives the number of the side that an edge point lies on, or -1 where the current goes in or out.
    A current is the difference between two sides.
    """
    c = mesh(shape, **size)
    x, y, dx, dy = c[:, :2].mean(1), c[:, 2:].mean(1), c[:, 1] - c[:, 0], c[:, 3] - c[:, 2]
    u, v, area = x[:, None] - x, y[:, None] - y, dx * dy
    energy = (_potential(u, v, dx, dy) - area / np.sqrt(u**2 + v**2 + 4)) * area[:, None] * MU0 / (4 * np.pi)
    energy = (energy + energy.T) / 2
    number: dict = {}
    corners = np.array([[number.setdefault((round(p, 7), round(q, 7)), len(number)) for q in (c0, c1) for p in (a, b)]
                        for a, b, c0, c1 in c])
    count, where = np.bincount(corners.ravel()), (np.tile(np.arange(len(c)), 4), corners.T.ravel())
    matrix = 0
    for slopes in ((-1 / dy, -1 / dy, 1 / dy, 1 / dy), (1 / dx, -1 / dx, 1 / dx, -1 / dx)):
        k = csr_matrix((np.concatenate(slopes) / 2, where), (len(c), len(count)))
        matrix = matrix + k.T @ (k.T @ energy).T
    sides = np.array([side(p, q) if count[i] < 4 else -1 for (p, q), i in number.items()])
    fixed, free = sides >= 0, sides < 0
    psi = (sides[:, None] == np.arange(sides.max() + 1)).astype(float)
    inner = matrix[np.ix_(free, free)]
    inner = inner + np.eye(len(inner)) * 1e-9 * np.trace(inner) / len(inner)
    psi[free] = -np.linalg.solve(inner, matrix[np.ix_(free, fixed)] @ psi[fixed])
    return psi.T @ matrix @ psi


@lru_cache
def line(w, er=None):
    """Per length, and what one open end adds: capacitance, or without ``er`` inductance."""
    def total(long):
        shape = [(0, long, 0, w)]
        return capacitance(shape, er) if er else inductance(shape, lambda _x, y: 0 if y < TINY else 1 if y > w - TINY else -1)[1, 1]
    short, long = total(8), total(14)
    each = (long - short) / 6
    return each, (short - 8 * each) / 2


def arm(w, length, er=None):
    each, end = line(w, er)
    return each * length + end


def without_tail(solve):
    """The arms' ends disturb the junction by an amount that goes with 1 / length."""
    return 2 * solve(10) - solve(5)
