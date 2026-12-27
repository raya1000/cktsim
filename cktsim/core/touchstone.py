"""Write S-parameters as a Touchstone (.sNp) file."""

from __future__ import annotations

from .analysis import SParameters
from .errors import SimulationError


def touchstone(s: SParameters, title: str = "") -> str:
    if len(set(s.z0)) > 1:
        raise SimulationError("A Touchstone file holds one reference impedance, but these ports have different ones: "
                              + ", ".join(f"port {n} {z:g}" for n, z in zip(s.ports, s.z0, strict=True)))
    count = len(s.ports)
    lines = [f"! {title}".rstrip(), "! Created by cktsim", f"! Ports: {', '.join(map(str, s.ports))}",
             f"# Hz S RI R {s.z0[0]:g}"]
    for f, matrix in zip(s.freqs, s.values, strict=True):
        # two-port files go down the columns (S11 S21 S12 S22); larger ones go along the rows
        rows = [matrix.T.ravel()] if count <= 2 else list(matrix)
        first = f"{f:.12g}"
        for row in rows:
            for start in range(0, len(row), 4):  # at most four values on a line
                numbers = " ".join(f"{v.real:.10g} {v.imag:.10g}" for v in row[start:start + 4])
                lines.append(f"{first} {numbers}".strip())
                first = ""
    return "\n".join(lines) + "\n"
