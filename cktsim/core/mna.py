"""Modified nodal analysis: the circuit equations as sparse matrices.

The unknowns are the node voltages, then one current for every branch whose
current cannot be written in terms of voltages (voltage sources, inductors).
The equations are ``(G + jw C + D(w)) x = b``, where D holds the terms delayed
by transmission lines, and those of lossy lines, which are worked out for each frequency. At DC the nonlinear devices make them ``G x + i(x) = b``,
solved by Newton iteration in :mod:`dc`; their slopes at that point then join
G and C for the AC solution. Row and column ``GROUND`` are dropped.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import MatrixRankWarning, splu

from .errors import SimulationError

GROUND = -1


@dataclass
class Port:
    refdes: str
    number: str
    z0: float
    plus: int
    minus: int
    row: int  # the row whose right-hand side is the source behind the port's impedance


class System:
    def __init__(self, nets: list[str], ground: str = "0"):
        self.nets = [n for n in nets if n != ground]
        self._index = {n: i for i, n in enumerate(self.nets)}
        self._index[ground] = GROUND
        self.branches: list[str] = []
        self._g: list[tuple[int, int, float]] = []
        self._c: list[tuple[int, int, float]] = []
        self._d: list[tuple[int, int, float, float]] = []
        self._varying: list[tuple[int, int, Callable[[np.ndarray], np.ndarray]]] = []  # AC only: value at each frequency
        self._still: list[tuple[int, int, float, float]] = []  # DC and transient only, as in _d
        self._still_c: list[tuple[int, int, float]] = []  # transient only, as in _c
        self._b: dict[int, complex] = {}  # AC sources
        self._dc: dict[int, float] = {}  # DC sources
        self.waves: list[tuple[int, float, Callable]] = []  # (row, factor, waveform): sources in the time domain
        self._dc_waves: dict[int, float] = {}  # the part of _dc that the waves stand in for
        self.levels: dict[str, tuple[str, float, list[tuple[int, float]]]] = {}  # source -> unit, DC level, (row, factor)s
        self.start_charge: dict[int, float] = {}  # from capacitors' initial voltages, for "uic"
        self.start_current: dict[int, float] = {}  # branch row -> an inductor's initial current
        self._internal: dict[int, str] = {}  # row -> name of a node inside a device
        self._states: set[int] = set()  # rows of unknowns that are neither a voltage of a node nor a current
        self.in_time = False  # the equations are for transient analysis
        self.devices: list = []  # nonlinear devices, see semiconductors.py
        self.ports: list[Port] = []
        self.default_edge = 1e-9  # for a pulse whose rise or fall time is zero
        self.models = None  # a ModelLibrary, for the parts that name a model
        self.substrates: dict = {}  # name in small letters -> its part, for microstrip and stripline
        self.planar: list = []  # what to tell about each microstrip and stripline part, as devices.Planar
        self.folder = Path()  # where the files that parts name are
        self.measured: list = []  # the parts with a Touchstone file, as devices.Measured
        self.notes: list[str] = []  # what else the user should know about a part

    @property
    def size(self) -> int:
        return len(self.nets) + len(self.branches)

    def node(self, net: str) -> int:
        return self._index[net]

    def branch(self, name: str) -> int:
        """Add a branch current as an unknown and return its row."""
        self.branches.append(name)
        return self.size - 1

    def branch_row(self, name: str) -> int:
        return len(self.nets) + self.branches.index(name)

    def internal(self, name: str) -> int:
        """Add a node inside a device, such as the junction behind a series resistance."""
        row = self.branch(name)
        self._internal[row] = name
        return row

    def state(self, name: str) -> int:
        """Add an unknown, in volts, that only the equations of a part need to know."""
        row = self.branch(name)
        self._states.add(row)
        return row

    @property
    def internal_rows(self) -> list[int]:
        return list(self._internal)

    def currents(self) -> dict[str, int]:
        """Branch currents by name, with their rows."""
        start = len(self.nets)
        return {name: start + i for i, name in enumerate(self.branches) if start + i not in self._internal and start + i not in self._states}

    # -- stamps ----------------------------------------------------------------
    def add_g(self, row: int, col: int, value: float) -> None:
        if row != GROUND and col != GROUND:
            self._g.append((row, col, value))

    def add_c(self, row: int, col: int, value: float) -> None:
        if row != GROUND and col != GROUND:
            self._c.append((row, col, value))

    def add_delayed(self, row: int, col: int, value: float, delay: float) -> None:
        """``value`` times the unknown as it was ``delay`` seconds earlier."""
        if row != GROUND and col != GROUND:
            self._d.append((row, col, value, delay))

    def add_varying(self, row: int, col: int, values: Callable[[np.ndarray], np.ndarray]) -> None:
        """In AC analysis, a term that ``values`` gives at each frequency. :meth:`add_still` stands in for it elsewhere."""
        if row != GROUND and col != GROUND:
            self._varying.append((row, col, values))

    def add_still(self, row: int, col: int, value: float, delay: float = 0.0) -> None:
        """Like :meth:`add_delayed`, but not in AC analysis."""
        if row != GROUND and col != GROUND:
            self._still.append((row, col, value, delay))

    def add_still_c(self, row: int, col: int, value: float) -> None:
        """Like :meth:`add_c`, but not in AC analysis."""
        if row != GROUND and col != GROUND:
            self._still_c.append((row, col, value))

    def add_b(self, row: int, value: complex) -> None:
        if row != GROUND:
            self._b[row] = self._b.get(row, 0) + value

    def add_dc(self, row: int, value: float) -> None:
        if row != GROUND:
            self._dc[row] = self._dc.get(row, 0.0) + value

    def add_source(self, row: int, dc: float, wave: Callable, factor: float = 1.0) -> None:
        """A source with DC level ``dc``, for the operating point, that follows ``wave`` in transient analysis."""
        if row != GROUND:
            self.add_dc(row, factor * dc)
            self._dc_waves[row] = self._dc_waves.get(row, 0.0) + factor * dc
            self.waves.append((row, factor, wave))

    def add_conductance(self, a: int, b: int, siemens: float) -> None:
        for row, col, sign in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
            self.add_g(row, col, sign * siemens)

    def add_matrix(self, add, nodes: list[int], values: np.ndarray) -> None:
        """Stamp a device's matrix with ``add``, which is :meth:`add_g` or :meth:`add_c`."""
        for i, row in enumerate(nodes):
            for j, col in enumerate(nodes):
                if values[i, j]:
                    add(row, col, values[i, j])

    def add_branch_kcl(self, branch: int, a: int, b: int) -> None:
        """The branch current leaves node ``a`` and enters node ``b``; its row starts as V(a) - V(b)."""
        for node, sign in ((a, 1.0), (b, -1.0)):
            self.add_g(node, branch, sign)
            self.add_g(branch, node, sign)

    # -- solving ---------------------------------------------------------------
    def dc_equations(self) -> tuple[csc_matrix, np.ndarray]:
        """The linear part at DC: capacitors open, inductors shorted, lines without delay."""
        entries = self._g + [(r, c, v) for r, c, v, _t in self._d + self._still]
        rows, cols, vals = np.array(entries, float).reshape(-1, 3).T
        b = np.zeros(self.size)
        for row, value in self._dc.items():
            b[row] = value
        return csc_matrix((vals, (rows.astype(int), cols.astype(int))), shape=(self.size, self.size)), b

    def time_equations(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int, float, float]]]:
        """G, C and the constant sources as dense arrays, and the delayed terms (row, column, value, delay)."""
        g, c = np.zeros((self.size, self.size)), np.zeros((self.size, self.size))
        for matrix, entries in ((g, self._g), (c, self._c + self._still_c)):
            for row, col, value in entries:
                matrix[row, col] += value
        delayed = self._d + self._still
        for row, col, value, delay in delayed:
            if delay == 0:
                g[row, col] += value
        b = np.zeros(self.size)
        for row, value in self._dc.items():
            b[row] = value - self._dc_waves.get(row, 0.0)
        return g, c, b, [d for d in delayed if d[3] > 0]

    def solve(self, freqs: np.ndarray, extra: np.ndarray | None = None) -> np.ndarray:
        """Solve at each frequency in Hz. Returns an array of shape (frequencies, unknowns, cases).

        Case 0 has the circuit's AC sources. ``extra`` adds a case for each of
        its columns, which is a right-hand side of its own.
        """
        entries = [(r, c, g, 0.0, 0.0, 0.0) for r, c, g in self._g]
        entries += [(r, c, 0.0, v, 0.0, 0.0) for r, c, v in self._c]
        entries += [(r, c, 0.0, 0.0, v, t) for r, c, v, t in self._d]
        rows, cols, g, c, d, t = np.array(entries, float).reshape(-1, 6).T
        where = (np.append(rows, [v[0] for v in self._varying]).astype(int),
                 np.append(cols, [v[1] for v in self._varying]).astype(int))
        varying = np.array([values(freqs) for _r, _c, values in self._varying]).reshape(-1, len(freqs))
        b = np.zeros(self.size, complex)
        for row, value in self._b.items():
            b[row] = value
        b = b[:, None] if extra is None else np.column_stack([b, extra])
        out = np.empty((len(freqs), *b.shape), complex)
        for k, f in enumerate(freqs):
            jw = 2j * np.pi * f
            matrix = csc_matrix((np.append(g + jw * c + d * np.exp(-jw * t), varying[:, k]), where), shape=(self.size, self.size))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", MatrixRankWarning)
                    out[k] = splu(matrix).solve(b)
            except (RuntimeError, MatrixRankWarning):
                out[k] = np.nan
            if not np.all(np.isfinite(out[k])):
                raise SimulationError(
                    f"The circuit equations have no unique solution at {f:g} Hz. Look for voltage sources "
                    "in parallel, or, at 0 Hz, inductors across a source and nets fed only through capacitors.")
        return out
