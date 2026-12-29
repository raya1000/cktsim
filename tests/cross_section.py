"""A numerical solution of the cross-section of microstrip and stripline, as a reference for the closed forms.

The charge on flat panels along the strips' surfaces is found by the method of moments. The planes and the
dielectric are images of the charge, so only the strips have panels. Lengths are relative to the height or
the plane spacing. Results are ``(c, a)`` for each mode, as in :mod:`cktsim.core.planar`.
"""

import numpy as np

ETA = 376.730313668


def _side(x0, y0, x1, y1, n):
    at = (1 - np.cos(np.linspace(0, np.pi, n + 1))) / 2  # finer towards the corners
    x, y = x0 + (x1 - x0) * at, y0 + (y1 - y0) * at
    return np.column_stack([x[:-1], y[:-1], x[1:], y[1:]])


def _strip(x, y, w, t, n):
    if not t:
        return _side(x, y, x + w, y, n)
    m = max(10, n // 3)
    return np.vstack([_side(x, y, x + w, y, n), _side(x + w, y, x + w, y + t, m),
                      _side(x + w, y + t, x, y + t, n), _side(x, y + t, x, y, m)])


def _potential(panels, images):
    """At each panel's middle, from a unit charge density on each panel and its (factor, shift, sign) images."""
    x0, y0, x1, y1 = panels.T
    length, mx, my = np.hypot(x1 - x0, y1 - y0), (x0 + x1) / 2, (y0 + y1) / 2
    total = 0.0
    for factor, shift, sign in images:
        tx, ty = (x1 - x0) / length, sign * (y1 - y0) / length
        dx, dy = mx[:, None] - mx, my[:, None] - (shift + sign * my)
        along, off = dx * tx + dy * ty, np.abs(dx * ty - dy * tx) + 1e-300
        ends = [q * np.log(q * q + off * off) / 2 - q + off * np.arctan(q / off)
                for q in (along + length / 2, along - length / 2)]
        total = total - factor * (ends[0] - ends[1])
    return total / (2 * np.pi)


def _charges(strips, images, rest=None):
    panels = np.vstack(strips)
    length = np.hypot(panels[:, 2] - panels[:, 0], panels[:, 3] - panels[:, 1])
    first = np.arange(len(panels)) < len(strips[0])
    volts = [np.ones(len(panels)), np.where(first, 1.0, -1.0)][:len(strips)]
    potential = _potential(panels, images)
    if rest:
        middle = (panels[:, :2] + panels[:, 2:]) / 2
        potential = potential + rest(*(middle[:, None] - middle).transpose(2, 0, 1), middle[:, None, 1] + middle[:, 1]) * length
    charge = np.linalg.solve(potential, np.array(volts).T) * length[:, None]
    return charge[first].sum(axis=0) / ETA


def _strips(y, w, t, gap, n):
    return [_strip(0, y, w, t, n)] + ([_strip(w + gap, y, w, t, n)] if gap else [])


def microstrip(w, t, er, gap=None, n=40):
    def images(er):
        k = (er - 1) / (er + 1)
        found, m = [(1.0, 0.0, 1), (-k, 2.0, -1)], 1
        while m == 1 or abs(k) ** m > 1e-7:
            found.append((-(1 - k * k) * (-k) ** (m - 1), 2.0 - 2 * m, -1))
            m += 1
        return found
    strips = _strips(1.0, w, t, gap, n)
    return list(zip(_charges(strips, images(er)), _charges(strips, images(1.0)), strict=True))


def stripline(w, t, below=None, gap=None, n=40):
    """In air: ``a`` of each mode."""
    def far(dx, dy, sy):
        """The images other than the three below; together they have a closed form, and they are smooth."""
        def beyond(y, shifts):
            r2 = np.prod([dx**2 + (y - shift) ** 2 for shift in shifts], axis=0)
            total = 2 * (np.cosh(np.pi * dx) - np.cos(np.pi * y))
            return np.log(np.divide(total, r2, out=np.full_like(r2, np.pi**2), where=r2 > 1e-20))
        return (beyond(sy, (0, 2)) - beyond(dy, (0,))) / (4 * np.pi)
    strips = _strips((1 - t) / 2 if below is None else below, w, t, gap, n)
    return list(_charges(strips, [(1.0, 0.0, 1), (-1.0, 0.0, -1), (-1.0, 2.0, -1)], far))
