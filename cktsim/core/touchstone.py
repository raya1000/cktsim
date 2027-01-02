"""Touchstone (.sNp) files: writing S-parameters, and reading the data that an S-parameter part stands for.

Read are version 1 and the keywords of version 2 that change the meaning of the numbers, with S-, Y- or
Z-parameters as real and imaginary part, or magnitude or decibels with an angle.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import CubicSpline

from .errors import SimulationError

if TYPE_CHECKING:
    from .analysis import SParameters

UNITS = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9, "THZ": 1e12}
WIDE = 5  # a gap this many times wider than one beside it gets a straight line, as a smooth curve would swing out


FLOOR = 1e-15  # -300 dB, for a value of zero, which has no decibels


def _pair(v: complex, form: str) -> str:
    """A value as the two numbers that stand for it in a file."""
    if form == "RI":
        return f"{v.real:.10g} {v.imag:.10g}"
    size = abs(v)
    return f"{20 * np.log10(max(size, FLOOR)) if form == 'DB' else size:.10g} {np.degrees(np.angle(v)):.10g}"


def touchstone(s: SParameters, title: str = "", form: str = "RI") -> str:
    """The text of a file. ``form`` is RI, MA or DB: real and imaginary part, or magnitude or decibels with an angle."""
    if len(set(s.z0)) > 1:
        raise SimulationError("A Touchstone file holds one reference impedance, but these ports have different ones: "
                              + ", ".join(f"port {n} {z:g}" for n, z in zip(s.ports, s.z0, strict=True)))
    count = len(s.ports)
    lines = [f"! {title}".rstrip(), "! Created by cktsim", f"! Ports: {', '.join(map(str, s.ports))}",
             f"# Hz S {form} R {s.z0[0]:g}"]
    for f, matrix in zip(s.freqs, s.values, strict=True):
        # two-port files go down the columns (S11 S21 S12 S22); larger ones go along the rows
        rows = [matrix.T.ravel()] if count <= 2 else list(matrix)
        first = f"{f:.12g}"
        for row in rows:
            for start in range(0, len(row), 4):  # at most four values on a line
                numbers = " ".join(_pair(v, form) for v in row[start:start + 4])
                lines.append(f"{first} {numbers}".strip())
                first = ""
    return "\n".join(lines) + "\n"


@dataclass(frozen=True, eq=False)
class Network:
    """The S-parameters in a file."""

    freqs: np.ndarray  # rising
    values: np.ndarray  # [frequency, row, column]
    z0: tuple[float, ...] | None  # each port's reference impedance, or None when the file does not say

    def at(self, freqs: np.ndarray) -> np.ndarray:
        """The values at other frequencies. Outside the file's range they stay as they are at its end.

        At 0 Hz, where nothing has a phase, it is their real part. That is still passive when they are.
        """
        x, y = self.freqs, self.values
        wanted = np.clip(freqs, x[0], x[-1])
        if len(x) == 1:
            out = np.repeat(y, len(wanted), axis=0)
        else:
            i = np.clip(np.searchsorted(x, wanted, side="right") - 1, 0, len(x) - 2)
            share = ((wanted - x[i]) / (x[i + 1] - x[i]))[:, None, None]
            out = (1 - share) * y[i] + share * y[i + 1]
            if len(x) > 2:
                gaps = np.diff(x)
                beside = np.minimum(np.append(gaps[1:], np.inf), np.insert(gaps[:-1], 0, np.inf))
                smooth = (gaps <= WIDE * beside)[i]
                out[smooth] = CubicSpline(x, y)(wanted[smooth])
        still = np.asarray(freqs) == 0
        out[still] = out[still].real
        return out


def ports_in(path: Path) -> int:
    """From the end of the file's name, or else from what a version 2 file says. Without either it is taken as 2."""
    if suffix := re.fullmatch(r"\.s(\d+)p", path.suffix.lower()):
        return int(suffix[1])
    try:
        said = re.search(r"^\s*\[number of ports\]\s*(\d+)", path.read_text(encoding="utf-8-sig", errors="replace"), re.IGNORECASE | re.MULTILINE)
    except OSError as exc:
        raise _unreadable(path, exc) from exc
    return int(said[1]) if said else 2


def _unreadable(path: Path, exc: OSError) -> SimulationError:
    return SimulationError(f"could not read the Touchstone file {path.absolute()}: {exc.strerror or exc}.")


def read_network(path: Path, ports: int) -> Network:
    """The data of a part with that number of ports."""
    try:
        stat = path.stat()
        return _read(path, ports, stat.st_mtime_ns, stat.st_size)
    except OSError as exc:
        raise _unreadable(path, exc) from exc


@lru_cache(maxsize=16)
def _read(path: Path, ports: int, _changed: int, _size: int) -> Network:
    """Kept, because every run of a .step asks for it again."""
    suffix = re.fullmatch(r"\.s(\d+)p", path.suffix.lower())
    if suffix and int(suffix[1]) != ports:
        raise SimulationError(f"{path.name} has the data of {suffix[1]} ports, but this part has {ports}. "
                              "Place the S-parameter symbol with the number of ports of the file.")
    try:
        return parse_touchstone(path.read_text(encoding="utf-8-sig", errors="replace"), ports)
    except SimulationError as exc:
        raise SimulationError(f"{path.name}: {exc}") from exc


def _numbers(words: list[str], where: str) -> list[float]:
    try:
        return [float(w) for w in words]
    except ValueError:
        raise SimulationError(f"{where}: could not read '{' '.join(words)[:60]}' as numbers.") from None


class _Options:
    """The line that starts with #, such as # GHz S MA R 50, which are also the defaults."""

    def __init__(self, text: str = "", where: str = ""):
        self.unit, self.kind, self.form, self.ohms = UNITS["GHZ"], "S", "MA", None
        words = text.upper().split()
        while words:
            word = words.pop(0)
            if word in UNITS:
                self.unit = UNITS[word]
            elif word in ("S", "Y", "Z"):
                self.kind = word
            elif word in ("DB", "MA", "RI"):
                self.form = word
            elif word == "R" and words:
                (self.ohms,) = _numbers([words.pop(0)], where)
            elif word in ("G", "H"):
                raise SimulationError(f"{where}: {word}-parameters are not supported. Save the file with S-parameters.")
            else:
                raise SimulationError(f"{where}: could not read '{word}' in '# {text.strip()}'. It should be like: # GHz S MA R 50")

    def complex(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if self.form == "RI":
            return a + 1j * b
        return (10 ** (a / 20) if self.form == "DB" else a) * np.exp(1j * np.radians(b))


def parse_touchstone(text: str, ports: int) -> Network:
    options: _Options | None = None
    version, order, shape = 1, "21_12", "FULL"
    references: list[float] = []
    records: list[list[float]] = []
    record: list[float] = []
    skipping = in_references = False
    need, where = 0, ""
    for n, raw in enumerate(text.splitlines(), 1):
        line, where = raw.split("!", 1)[0].strip(), f"line {n}"
        if not line:
            continue
        if line.startswith("["):
            key, _bracket, rest = line[1:].partition("]")
            key, rest = " ".join(key.lower().split()), rest.strip()
            in_references = key == "reference"
            if key == "begin information":
                skipping = True
            elif key == "end information":
                skipping = False
            elif key == "version":
                version = _numbers([rest], where)[0]
            elif key == "number of ports" and rest != str(ports):
                raise SimulationError(f"it has the data of {rest} ports, but this part has {ports}.")
            elif key == "two-port data order":
                order = rest
            elif key == "matrix format":
                shape = rest.upper()
            elif key == "reference":
                references += _numbers(rest.split(), where)
            elif key == "mixed-mode order":
                raise SimulationError("it has mixed-mode data, which is not supported. Save it with single-ended S-parameters.")
            elif key in ("noise data", "end"):
                break
            continue
        if skipping:
            continue
        if line.startswith("#"):
            options = options or _Options(line[1:], where)  # only the first one counts
            continue
        numbers = _numbers(line.split(), where)
        if in_references:
            references += numbers
            continue
        need = 1 + 2 * (ports**2 if shape == "FULL" else ports * (ports + 1) // 2)
        if not record and records and numbers[0] <= records[-1][0]:
            if ports == 2 and len(numbers) == 5:
                break  # a transistor's noise parameters, which follow its S-parameters
            raise SimulationError(f"{where}: the frequencies must rise, but {numbers[0]:g} follows {records[-1][0]:g}.")
        record += numbers
        if len(record) > need:
            raise SimulationError(f"{where}: a frequency must have {need - 1} numbers for {ports} port{'s' * (ports > 1)}, and here "
                                  f"are {len(record) - 1}. The file may be for another number of ports.")
        if len(record) == need:
            records.append(record)
            record = []
    if record:
        raise SimulationError(f"it ends within the data of a frequency: {len(record) - 1} of {need - 1} numbers for {ports} "
                              f"port{'s' * (ports > 1)}.")
    if not records:
        raise SimulationError("there is no data in it.")
    options = options or _Options()
    table = np.array(records)
    values = _matrices(options.complex(table[:, 1::2], table[:, 2::2]), ports, shape, order)
    if references and len(references) != ports:
        raise SimulationError(f"[Reference] has {len(references)} impedances for {ports} ports.")
    z0 = tuple(references) or (None if options.ohms is None else (options.ohms,) * ports)
    if z0 and not all(0 < z < np.inf for z in z0):
        raise SimulationError("the reference impedance must be a number greater than zero.")
    if z0 is None and version >= 2:
        z0 = (50.0,) * ports
    if options.kind != "S":
        # those of version 1 are relative to the reference impedance already
        root = np.ones(ports) if version < 2 else np.sqrt(z0)
        scale = np.outer(root, root)
        values, eye = values * scale if options.kind == "Y" else values / scale, np.eye(ports)
        above = values - eye if options.kind == "Z" else eye - values
        try:
            values = above @ np.linalg.inv(eye + values)
        except np.linalg.LinAlgError:
            raise SimulationError(f"its {options.kind}-parameters have no equivalent S-parameters.") from None
    freqs = table[:, 0] * options.unit
    if not (np.all(np.isfinite(values)) and np.all(np.isfinite(freqs)) and freqs[0] >= 0):
        raise SimulationError("it has a negative frequency, or a value that is not a finite number.")
    return Network(freqs, values, z0)


def _matrices(flat: np.ndarray, ports: int, shape: str, order: str) -> np.ndarray:
    if shape == "FULL":
        values = flat.reshape(-1, ports, ports)
        # two-port files go down the columns (S11 S21 S12 S22), unless a version 2 file says otherwise
        return values.transpose(0, 2, 1) if ports == 2 and order != "12_21" else values
    if shape not in ("LOWER", "UPPER"):
        raise SimulationError(f"could not read [Matrix Format] {shape.title()}. It should be Full, Lower or Upper.")
    rows, cols = np.tril_indices(ports) if shape == "LOWER" else np.triu_indices(ports)
    values = np.empty((len(flat), ports, ports), complex)
    values[:, rows, cols] = values[:, cols, rows] = flat
    return values
