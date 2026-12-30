"""The ``.dc`` and ``.step`` lines: what they say, and putting a stepped value into a circuit."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace

from schemcap.core.netlist import Circuit
from schemcap.core.values import format_value, parse_value

from .errors import SimulationError

MAX_VALUES = 100_000
MAX_RUNS = 200  # each step is a whole simulation
SEPARATOR = " @ "  # between a curve's name and the step it belongs to: "OUT @ R1=1k"


@dataclass(frozen=True)
class Sweep:
    target: str  # a part (R1), one of its settings (T1.z0), a netlist parameter, or a model
    values: tuple[float, ...]
    kind: str = "part"  # "part", "param" or "model"
    key: str = ""  # the model's parameter

    def label(self, value: float) -> str:
        return f"{self.target}{f'({self.key})' if self.key else ''}={format_value(float(f'{value:.6g}'))}"


def lines_of(directives: str, word: str) -> list[str]:
    return [ln.strip() for ln in directives.splitlines() if ln.split()[:1] and ln.split()[0].lower() == word]


def _bad(line: str, example: str) -> SimulationError:
    return SimulationError(f"Could not read '{line}'. Write it as: {example}")


def _grid(kind: str, numbers: list[float]) -> tuple[float, ...] | None:
    """``lin start stop increment``, or ``dec`` and ``oct`` with start, stop and points per decade or octave."""
    start, stop, third = numbers
    if kind == "lin":
        if start == stop:
            return (start,)
        if third == 0 or (stop - start) / third < 0:
            return None
        ratio = (stop - start) / third
        steps = math.floor(ratio * (1 + 1e-9) + 1e-9) if ratio < 2 * MAX_VALUES else MAX_VALUES
        values = (start + i * third for i in range(min(steps, MAX_VALUES) + 1))
        # so that 0.1 steps give 0.3 and not 0.30000000000000004, and a sweep through zero has a true zero
        return tuple(0.0 if abs(v) < 1e-9 * abs(third) else float(f"{v:.12g}") for v in values)
    if start <= 0 or stop <= 0 or third < 1:
        return None
    base = 10.0 if kind == "dec" else 2.0
    steps = math.floor(min(abs(math.log(stop / start, base)) * third, MAX_VALUES) + 1e-9)
    sign = 1 if stop >= start else -1
    return tuple(float(f"{start * base ** (sign * i / third):.12g}") for i in range(steps + 1))


def _values(words: list[str], kind: str) -> tuple[tuple[float, ...] | None, list[str]]:
    """Read ``list 1 2 3`` or three numbers. Returns the values, or None, and the words that are left."""
    if words and words[0].lower() == "list":
        count = next((i for i, w in enumerate(words[1:]) if parse_value(w) is None), len(words) - 1)
        return tuple(parse_value(w) for w in words[1:count + 1]) or None, words[count + 1:]
    numbers = [parse_value(w) for w in words[:3]]
    if len(numbers) < 3 or None in numbers:
        return None, words
    return _grid(kind, numbers), words[3:]


def _check_target(name: str) -> None:
    if name.lower() == "temp":
        raise SimulationError("The temperature cannot be swept: everything runs at 27 °C.")


def parse_dc(directives: str) -> list[Sweep]:
    """The sources that ``.dc V1 0 5 0.1`` sweeps, the innermost first."""
    lines = lines_of(directives, ".dc")
    if len(lines) > 1:
        raise SimulationError("There is more than one .dc line. Keep one.")
    example = ".dc V1 0 5 0.1"
    words, sweeps = lines[0].split()[1:], []
    while words:
        kind = words.pop(0).lower() if words[0].lower() in ("lin", "dec", "oct") else "lin"
        if not words:
            raise _bad(lines[0], example)
        target = words.pop(0)
        _check_target(target)
        values, words = _values(words, kind)
        if not values:
            raise _bad(lines[0], example)
        sweeps.append(Sweep(target, values))
    if not 1 <= len(sweeps) <= 3 or len({s.target.lower() for s in sweeps}) < len(sweeps):
        raise _bad(lines[0], example)
    if math.prod(len(s.values) for s in sweeps) > MAX_VALUES:
        raise SimulationError(f"The .dc line asks for more than {MAX_VALUES:,} points.")
    if math.prod(len(s.values) for s in sweeps[1:]) > MAX_RUNS:
        raise SimulationError(f"The .dc line asks for more than {MAX_RUNS} curves.")
    return sweeps


_MODEL = re.compile(r"^(\S+?)\((\w+)\)$")


def parse_step(line: str) -> Sweep:
    """``.step R1 1k 10k 1k``, ``.step dec C1 1n 100n 3``, ``.step param x list 1 2 5`` or ``.step Q1model(BF) 50 200 50``."""
    example = ".step R1 1k 10k 1k, or .step R1 list 1k 2k 5k"
    words = re.sub(r"\s+\(\s*(\w+)\s*\)", r"(\1)", line.replace(",", " ")).split()[1:]
    grid = words.pop(0).lower() if words and words[0].lower() in ("lin", "dec", "oct") else "lin"
    kind, key = "part", ""
    if words and words[0].lower() == "param":
        words.pop(0)
        kind = "param"
    elif len(words) > 1 and _MODEL.match(words[1]):
        words.pop(0)  # LTspice puts the model's type in front: .step NPN 2N3904(BF) ...
    if not words:
        raise _bad(line, example)
    target = words.pop(0)
    _check_target(target)
    if kind == "part" and (m := _MODEL.match(target)):
        kind, target, key = "model", m.group(1), m.group(2).upper()
    values, left = _values(words, grid)
    if not values or left:
        raise _bad(line, example)
    if len(set(values)) < len(values):
        raise SimulationError(f"'{line}' has the same value twice.")
    return Sweep(target, values, kind, key)


def parse_steps(directives: str) -> list[Sweep]:
    steps = [parse_step(line) for line in lines_of(directives, ".step")]
    if len({(s.kind, s.target.lower(), s.key) for s in steps}) < len(steps):
        raise SimulationError("Two .step lines change the same thing. Keep one.")
    runs = math.prod(len(s.values) for s in steps)
    if runs > MAX_RUNS:
        raise SimulationError(f"The .step lines ask for {runs:,} runs. At most {MAX_RUNS} are possible.")
    return steps


def own_setting(props: dict[str, str]) -> str:
    """The setting that ``.step R1`` changes, or nothing when the line must name one."""
    if "waveform" in props:
        return "dc"
    if "value" in props:
        return "value"
    # an expression in braces is a number too, by the time a value is put in its place
    filled = [k for k, v in props.items() if v.strip() and (parse_value(v) is not None or v.strip()[0] == "{")]
    return filled[0] if len(filled) == 1 else ""


def with_part(circuit: Circuit, target: str, value: float) -> Circuit:
    """A copy of the circuit where the part has another value."""
    refs = {e.refdes.lower(): i for i, e in enumerate(circuit.elements)}
    index, key = refs.get(target.lower()), ""
    if index is None and "." in target:
        ref, _dot, key = target.rpartition(".")
        index = refs.get(ref.lower())
    if index is None:
        raise SimulationError(f"The .step line changes {target}, but there is no part with that name.")
    part = circuit.elements[index]
    # the empty ones, such as an initial voltage, can be given a value too
    settings = {k.lower(): k for k, v in part.props.items() if not v.strip() or parse_value(v) is not None}
    key = settings.get(key.lower(), "") if key else own_setting(part.props)
    if not key:
        names = ", ".join(f"{part.refdes}.{k}" for k in settings.values()) or "none"
        raise SimulationError(f"The .step line must say which setting of {part.refdes} to change: {names}.")
    elements = list(circuit.elements)
    elements[index] = replace(part, props={**part.props, key: repr(float(value))})
    return replace(circuit, elements=elements)
