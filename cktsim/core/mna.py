"""Modified nodal analysis: the circuit equations as sparse matrices.

The unknowns are the node voltages, then one current for every branch whose
current cannot be written in terms of voltages (voltage sources, inductors).
The equations are ``(G + jw C) x = b``. Row and column ``GROUND`` are dropped.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import MatrixRankWarning, splu

from .errors import SimulationError

GROUND = -1


class System:
    def __init__(self, nets: list[str], ground: str = "0"):
        self.nets = [n for n in nets if n != ground]
        self._index = {n: i for i, n in enumerate(self.nets)}
        self._index[ground] = GROUND
        self.branches: list[str] = []
        self._g: list[tuple[int, int, float]] = []
        self._c: list[tuple[int, int, float]] = []
        self._b: dict[int, complex] = {}

    @property
    def size(self) -> int:
        return len(self.nets) + len(self.branches)

    def node(self, net: str) -> int:
        return self._index[net]

    def branch(self, name: str) -> int:
        """Add a branch current as an unknown and return its row."""
        self.branches.append(name)
        return self.size - 1

    # -- stamps ----------------------------------------------------------------
    def add_g(self, row: int, col: int, value: float) -> None:
        if row != GROUND and col != GROUND:
            self._g.append((row, col, value))

    def add_c(self, row: int, col: int, value: float) -> None:
        if row != GROUND and col != GROUND:
            self._c.append((row, col, value))

    def add_b(self, row: int, value: complex) -> None:
        if row != GROUND:
            self._b[row] = self._b.get(row, 0) + value

    def add_branch_kcl(self, branch: int, a: int, b: int) -> None:
        """The branch current leaves node ``a`` and enters node ``b``; its row starts as V(a) - V(b)."""
        for node, sign in ((a, 1.0), (b, -1.0)):
            self.add_g(node, branch, sign)
            self.add_g(branch, node, sign)

    # -- solving ---------------------------------------------------------------
    def _matrix(self, entries) -> csc_matrix:
        rows, cols, vals = zip(*entries, strict=True) if entries else ((), (), ())
        return csc_matrix((np.array(vals, float), (rows, cols)), shape=(self.size, self.size))

    def solve(self, freqs: np.ndarray) -> np.ndarray:
        """Solve at each frequency in Hz. Returns an array of shape (frequencies, unknowns)."""
        g, c = self._matrix(self._g), self._matrix(self._c)
        b = np.zeros(self.size, complex)
        for row, value in self._b.items():
            b[row] = value
        out = np.empty((len(freqs), self.size), complex)
        for k, f in enumerate(freqs):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", MatrixRankWarning)
                    out[k] = splu((g + 2j * np.pi * f * c).tocsc()).solve(b)
            except (RuntimeError, MatrixRankWarning):
                out[k] = np.nan
            if not np.all(np.isfinite(out[k])):
                raise SimulationError(
                    f"The circuit equations have no unique solution at {f:g} Hz. Look for voltage sources "
                    "in parallel, or, at 0 Hz, inductors across a source and nets fed only through capacitors.")
        return out
