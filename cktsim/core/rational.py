"""S-parameters as a sum of poles, for transient analysis.

Data that is known by frequency only becomes ``S(s) = D + sum of R_k / (s - p_k)``, whose every term is a small
differential equation. The poles are shared by all S-parameters and come from vector fitting (Gustavsen and
Semlyen 1999, with the relaxed form of 2006 and the separate QR step for each element of Deschrijver 2008).

Every pole decays. That alone is not enough: a passive part whose model gives back a little more power than it gets
can make a circuit oscillate. So the residues are changed, as little as possible, until the model never
amplifies waves more than the data does, at any frequency.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.linalg import solve_continuous_lyapunov

from .touchstone import Network

ORDERS = (2, 4, 6, 8, 12, 16, 20, 26, 32, 40, 50, 64, 80, 100, 130, 160)
GOOD = 1e-3  # the largest difference that needs no more poles
NOISE = 2e-2  # below this, measured data may have no better fit
ROUNDS = 8  # of moving the poles
POINTS = 400  # the fit is made at about this many frequencies, or at those of the file when it has more
MOST_POINTS = 1000
MARGIN = 1e-5
NEARLY = 0.05
ROOM = 1.05


@dataclass(frozen=True, eq=False)
class Rational:
    """With real numbers only: a complex pair of poles has two states, and so has two columns in ``c``.

    ``a`` has a 1x1 or 2x2 block for each pole or pair, ``b`` the drive of each state. They serve every port:
    the states are ``dx/dt = a x + b w`` for each incoming wave w.
    """

    poles: np.ndarray  # real ones, and the member of each pair with the positive imaginary part
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray  # [row, column, state]
    d: np.ndarray
    error: float = 0.0  # the largest difference from the data

    @property
    def order(self) -> int:
        return len(self.b)

    def states(self, s: np.ndarray) -> np.ndarray:
        """Each state for a wave of 1, at each s."""
        return _basis(self.poles, s) * np.abs(_by_state(self.poles))

    def at(self, freqs: np.ndarray) -> np.ndarray:
        return self.d + np.einsum("ijk,fk->fij", self.c, self.states(2j * np.pi * np.asarray(freqs)))


def _by_state(poles: np.ndarray) -> np.ndarray:
    return np.repeat(poles, np.where(poles.imag > 0, 2, 1))


def _basis(poles: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Functions of s whose sums with real factors have real or paired residues."""
    out = []
    for p in poles:
        if p.imag > 0:
            one, other = 1 / (s - p), 1 / (s - p.conjugate())
            out += [one + other, 1j * (one - other)]
        else:
            out.append(1 / (s - p.real))
    return np.array(out).T.reshape(len(s), -1)


def _realization(poles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """dx/dt = a x + b w, where x are the functions of :func:`_basis` times the size of the pole."""
    n = len(_by_state(poles))
    a, b, i = np.zeros((n, n)), np.zeros(n), 0
    for p in poles:
        if p.imag > 0:
            a[i:i + 2, i:i + 2] = [[p.real, p.imag], [-p.imag, p.real]]
            b[i] = 2 * abs(p)
            i += 2
        else:
            a[i, i], b[i] = p.real, abs(p)
            i += 1
    return a, b


def _start(order: int, low: float, high: float) -> np.ndarray:
    beta = np.linspace(max(low, high / 100), high, order // 2)
    return -beta / 100 + 1j * beta


def _real_rows(m: np.ndarray) -> np.ndarray:
    return np.concatenate([m.real, m.imag])


def _move(poles: np.ndarray, s: np.ndarray, data: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """One round of vector fitting: the zeros of a function that flattens the data's poles are better poles."""
    basis = _basis(poles, s)
    n = basis.shape[1]
    left = _real_rows(np.column_stack([basis, np.ones(len(s))]) * weight[:, None])
    left_q = np.linalg.qr(left)[0]
    plain = np.column_stack([basis, np.ones(len(s))]) * weight[:, None]
    reduced = []
    for y in data.T:
        right = _real_rows(-y[:, None] * plain)
        reduced.append(np.linalg.qr(right - left_q @ (left_q.T @ right))[1])
    # the relaxed condition: the function is 1 on average, and not at infinity
    size = np.linalg.norm(data * weight[:, None]) / len(s)
    reduced.append(size * np.append(basis.real.sum(axis=0), len(s))[None, :])
    rows = np.concatenate(reduced)
    rhs = np.zeros(len(rows))
    rhs[-1] = size * len(s)
    scale = np.linalg.norm(rows, axis=0)
    scale[scale == 0] = 1
    factors = np.linalg.lstsq(rows / scale, rhs, rcond=None)[0] / scale
    c, d = factors[:-1], factors[-1]
    if abs(d) < 1e-8:
        d = 1e-8 if d >= 0 else -1e-8
    a, b = np.zeros((n, n)), np.zeros(n)
    i = 0
    for p in poles:
        if p.imag > 0:
            a[i:i + 2, i:i + 2] = [[p.real, p.imag], [-p.imag, p.real]]
            b[i] = 2
            i += 2
        else:
            a[i, i], b[i] = p.real, 1
            i += 1
    new = np.linalg.eigvals(a - np.outer(b, c) / d)
    new = new[new.imag >= 0]
    return np.where(new.imag > 0, -np.abs(new.real) + 1j * new.imag, -np.abs(new.real) + 0j)


def _tidy(poles: np.ndarray, top: float) -> np.ndarray:
    """Without the poles that are so far off that they only make the numbers bad, or that hardly decay."""
    poles = poles[np.abs(poles) < 100 * top]
    poles = np.where(poles.real > -1e-6 * np.abs(poles), -1e-6 * np.abs(poles) + 1j * poles.imag, poles)
    return poles[np.abs(poles) > 1e-7 * top]


def _residues(poles: np.ndarray, s: np.ndarray, data: np.ndarray, weight: np.ndarray, limit: float) -> Rational:
    count = round(data.shape[1] ** 0.5)
    a, b = _realization(poles)
    states = _basis(poles, s) * np.abs(_by_state(poles))

    def solve(columns: np.ndarray, y: np.ndarray) -> np.ndarray:
        left = _real_rows(columns * weight[:, None])
        scale = np.linalg.norm(left, axis=0)
        return np.linalg.lstsq(left / scale, _real_rows(y * weight[:, None]), rcond=1e-12)[0] / scale[:, None]

    found = solve(np.column_stack([states, np.ones(len(s))]), data)
    d = found[-1].reshape(count, count)
    u, size, v = np.linalg.svd(d)
    limit *= 1 - 10 * MARGIN
    if size[0] > limit:  # at infinite frequency there is nothing but D, so it must not amplify
        d = u @ np.diag(np.minimum(size, limit)) @ v
        found = solve(states, data - d.ravel())
    else:
        found = found[:-1]
    return Rational(poles, a, b, found.T.reshape(count, count, -1), d)


def _most(values: np.ndarray) -> float:
    """The largest amplification of any mix of waves. It is 1 for a passive part, even when rounding or measuring makes it look
    like a little more. An amplifier may have a little more gain outside its file's frequencies than in them."""
    most = float(np.max(np.linalg.norm(values, 2, axis=(1, 2))))
    return ROOM * most if most > 1 + NEARLY else 1.0


def _crossings(model: Rational, limit: float) -> np.ndarray:
    """The angular frequencies where the model's amplification passes the limit: eigenvalues of a Hamiltonian matrix."""
    count, n = len(model.d), model.order
    a = np.kron(np.eye(count), model.a)
    b = np.kron(np.eye(count), model.b[:, None])
    c = model.c.reshape(count, count * n) / limit
    d = model.d / limit
    r, q = np.linalg.inv(np.eye(count) - d.T @ d), np.linalg.inv(np.eye(count) - d @ d.T)
    inner = a + b @ r @ d.T @ c
    size = np.abs(model.a).max()
    h = np.block([[inner / size, b @ r @ b.T / size**2], [-c.T @ q @ c, -inner.T / size]])
    found = np.linalg.eigvals(h)
    on_axis = np.abs(found.real) < 1e-6 * np.maximum(np.abs(found), 1e-6)
    return np.unique(np.abs(found.imag[on_axis])) * size


def _places(model: Rational, limit: float, top: float, exact: bool) -> np.ndarray:
    """Angular frequencies at which to look for too much amplification: around every pole, and when it must
    be exact, which takes longer, between the crossings."""
    near = [np.abs(p.imag) + np.abs(p.real) * np.linspace(-3, 3, 13) for p in model.poles]
    edges = np.concatenate([[0.0], _crossings(model, limit) if exact else [], [10 * top]])
    between = np.concatenate([edges[:-1] + np.diff(edges) * part for part in (0.1, 0.3, 0.5, 0.7, 0.9)])
    w = np.concatenate([*near, between, np.linspace(0, 1.2 * top, 200), np.geomspace(top, 1000 * top, 40)])
    return np.unique(w[w >= 0])


def _limited(model: Rational, limit: float, top: float) -> Rational:
    """The model with residues changed until it amplifies by no more than the limit (Grivet-Talocia 2004)."""
    count, n = len(model.d), model.order
    if not n:
        return model  # only D is left, which is within the limit already
    wanted = limit * (1 - MARGIN)
    # the change is smallest in the sense of the energy of the impulse response
    weight = _gramian(model)
    shape = np.linalg.inv(np.linalg.cholesky(weight + 1e-12 * np.trace(weight) / n * np.eye(n)))
    exact = False
    for _ in range(40):
        w = _places(model, limit, top, exact)
        states = model.states(1j * w)
        u, size, v = np.linalg.svd(model.at(w / (2 * np.pi)))
        over = size[:, 0] > limit
        if not over.any():
            if exact:
                return model
            exact = True  # look again, now closely
            continue
        exact = False
        peak = [k for k in np.flatnonzero(size[:, 0] > wanted)
                if size[k, 0] >= size[max(k - 1, 0), 0] and size[k, 0] >= size[min(k + 1, len(w) - 1), 0]]
        rows, need = [], []
        for k in peak:
            for i in np.flatnonzero(size[k] > wanted):
                x = shape @ np.column_stack([states[k].real, states[k].imag])
                x = x[:, 0] + 1j * x[:, 1]
                rows.append(np.real(np.einsum("i,j,k->ijk", u[k, :, i].conj(), v[k, i].conj(), x)).ravel())
                need.append(wanted - size[k, i])
        change = np.linalg.lstsq(np.array(rows), np.array(need), rcond=1e-9)[0].reshape(count, count, n)
        model = replace(model, c=model.c + change @ shape)
    w = _places(model, limit, top, True)
    share = limit / max(limit, np.max(np.linalg.norm(model.at(w / (2 * np.pi)), 2, axis=(1, 2)))) * (1 - MARGIN)
    return replace(model, c=model.c * share, d=model.d * share)


def _gramian(model: Rational) -> np.ndarray:
    size = np.abs(model.a).max()
    found = solve_continuous_lyapunov(model.a / size, -np.outer(model.b, model.b) / size**2)
    return (found + found.T) / 2


def _error(model: Rational, s: np.ndarray, values: np.ndarray) -> float:
    return float(np.abs(model.at(s.imag / (2 * np.pi)) - values).max())


def _turns(values: np.ndarray) -> float:
    """How many times the S-parameter with the longest delay goes round."""
    steps = np.angle(values[1:] * values[:-1].conj())
    return float(np.abs(steps.sum(axis=0)).max()) / (2 * np.pi)


@lru_cache(maxsize=16)
def fit(network: Network) -> Rational:
    """A model of the curves that AC analysis draws through the data. Outside the file's frequencies it finds its own way."""
    freqs, count = network.freqs, network.values.shape[1]
    if len(freqs) > MOST_POINTS:
        freqs = freqs[np.unique(np.linspace(0, len(freqs) - 1, MOST_POINTS).astype(int))]
    elif 1 < len(freqs) < POINTS:
        pieces = int(np.ceil(POINTS / (len(freqs) - 1)))
        freqs = np.interp(np.arange(pieces * (len(freqs) - 1) + 1) / pieces, np.arange(len(freqs)), freqs)
    values, limit = network.at(freqs), _most(network.values)
    if np.ptp(values, axis=0).max() < 1e-9 or len(freqs) == 1:  # the same at every frequency: no poles
        steady = network.at(np.zeros(1))[0].real
        error = float(np.abs(values - steady).max())
        return Rational(np.array([]), *_realization(np.array([])), np.zeros((count, count, 0)), steady, error)
    unit = 2 * np.pi * freqs[-1]  # so that the numbers are near 1
    s = 2j * np.pi * freqs / unit
    data, weight = values.reshape(len(s), -1), np.ones(len(s))
    if freqs[0] == 0:
        weight[0] = 10.0  # a single point, but the operating point depends on it
    different = np.unique(data.round(12), axis=1)  # a reciprocal part has pairs that are equal
    best, tries = None, 0
    for order in ORDERS:
        if order < 2 * _turns(values) and order < ORDERS[-1]:
            continue  # each turn takes a pair of poles
        poles = _start(order, s.imag[1], 1.0)
        for _ in range(ROUNDS):
            poles = _tidy(_move(poles, s, different, weight), 1.0)
        model = _residues(poles, s, data, weight, limit)
        error = _error(model, s, values)
        if best is None or error < 0.7 * best.error:  # limiting the model will not bring it closer
            model = _limited(model, limit, 1.0)
            error = _error(model, s, values)
        if best is None or error < 0.7 * best.error:
            best, tries = replace(model, error=error), 0
        else:
            tries += 1
        if best.error < GOOD or tries == 3 and best.error < NOISE:
            break
    return replace(best, poles=best.poles * unit, a=best.a * unit, b=best.b * unit)
