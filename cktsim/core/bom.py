"""A bill of materials: the parts of a schematic, those inside its blocks too, as text or as a .csv file."""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterator
from dataclasses import dataclass

from schemcap.core.model import Schematic, SymbolSource
from schemcap.core.modes import part_type
from schemcap.core.netlist import build_circuit
from schemcap.core.symbols import SymbolDef
from schemcap.core.values import format_value, parse_value

from .blocks import TYPE as BLOCK
from .blocks import contents, flat
from .directives import SOURCES, collected
from .errors import SimulationError
from .expressions import ExpressionError
from .mega import meg_props
from .parameters import Parameters
from .spice_out import PLANAR

# what belongs to the simulation or is etched on the board, so that nobody buys it
NOT_BOUGHT = {*SOURCES, "audio_file", "rfport", "vcvs", "vccs", "ccvs", "cccs", "coupling", *PLANAR, "mcoupled", "scoupled"}
_SCALED = re.compile(r"([\d.]+)(meg|mil|[tgkmunpfµμ])[a-zΩω°]*", re.IGNORECASE)


@dataclass
class Row:
    name: str
    value: str
    refs: list[str]


@dataclass
class Bill:
    rows: list[Row]
    left_out: list[str]  # the references of parts that nobody buys

    @property
    def count(self) -> int:
        return sum(len(row.refs) for row in self.rows)


def bill(sch: Schematic, symbols: SymbolSource, group: bool = True, everything: bool = False) -> Bill:
    """``group`` puts equal parts on one row. ``everything`` lists the parts in NOT_BOUGHT too.

    Raises SimulationError when the circuit in a block cannot be worked out.
    """
    drawn = collected(sch, symbols)
    try:
        parameters = Parameters(drawn.directives)
    except SimulationError:
        parameters = None  # the expressions are listed as typed; Run Checks says what is wrong
    symbol_of = dict(_symbols(drawn, symbols))
    rows: dict[object, Row] = {}
    left_out = []
    for number, el in enumerate(flat(build_circuit(drawn, symbols)).elements):
        symbol = symbol_of[el.component_id, el.refdes]
        if part_type(symbol) in NOT_BOUGHT and not everything:
            left_out.append(el.refdes)
            continue
        try:
            props = parameters.props(el.props) if parameters else meg_props(el.props)
        except ExpressionError:
            props = meg_props(el.props)
        value, same = _value(symbol, props)
        key = (symbol.base_id, symbol.name, same) if group else number
        rows.setdefault(key, Row(symbol.name, value, [])).refs.append(el.refdes)
    return Bill(list(rows.values()), left_out)


def _symbols(sch: Schematic, symbols: SymbolSource, owner: str = "", prefix: str = "") -> Iterator[tuple[tuple[str, str], SymbolDef]]:
    """The symbol of each part, by the id and the reference that it has once the blocks are flat."""
    for comp in sch.components.values():
        symbol = symbols.get(comp.symbol_id)
        yield (owner or comp.id, prefix + comp.refdes), symbol
        if part_type(symbol) == BLOCK:
            try:
                inside = contents(symbol.netlist)
            except (KeyError, TypeError, ValueError):
                continue  # flat() says what is wrong with it
            yield from _symbols(*inside, owner or comp.id, f"{prefix}{comp.refdes}:")


def _value(symbol: SymbolDef, props: dict[str, str]) -> tuple[str, tuple[str, ...]]:
    """What the schematic shows beside a part, and the same in a form that is equal for equal parts, as 1k and 1000 are."""
    kind = part_type(symbol)
    if kind == "switch":
        return "", ()  # open or closed is not a property of the part
    if kind == "potentiometer":
        halves = [parse_value(props.get(key, "")) for key in ("r_top", "r_bottom")]
        if None not in halves:
            total = _with_unit(repr(sum(halves)), "Ω")
            return total, (total,)
    shown = [(p, props.get(p.key, "").strip()) for p in symbol.props if p.show or p.key == "file"]
    shown = [(p, text) for p, text in shown if text]
    texts, same = [], []
    for p, text in shown:
        number = parse_value(text) if p.numeric else None
        same.append(f"{p.key}={text.casefold() if number is None else f'{number:.6g}'}")
        text = text if number is None else _with_unit(text, p.unit)
        plain = p.key in ("value", "model") or len(shown) == 1 and (p.unit or not p.numeric)
        texts.append(text if plain else f"{p.key}={text}")
    return ", ".join(texts), tuple(same)


def _with_unit(text: str, unit: str) -> str:
    """A number as it was typed, such as 4700u, with its unit. Those without a scale letter get one where it helps."""
    if found := _SCALED.fullmatch(text):
        digits, scale = found[1], found[2].lower()
        if scale == "mil":
            return f"{digits}mil"
        return digits + {"meg": "M", "t": "T", "g": "G", "µ": "u", "μ": "u"}.get(scale, scale) + unit
    number = parse_value(text)
    short = f"{number:.6g}" if 0.01 <= abs(number) < 1000 else format_value(number).replace("Meg", "M")
    return short + unit


def table(rows: list[Row], group: bool = True) -> list[list[str]]:
    """The headings, then the rows. Without grouping, there is no quantity to tell."""
    lines = [["Qty", "Component", "Value", "Reference"]]
    lines += [[str(len(row.refs)), row.name, row.value, ", ".join(row.refs)] for row in rows]
    return lines if group else [line[1:] for line in lines]


def as_text(lines: list[list[str]]) -> str:
    """In columns, for a font whose letters are equally wide."""
    widths = [max(map(len, column)) for column in zip(*lines, strict=True)]
    ruled = [lines[0], ["-" * w for w in widths], *lines[1:]]
    return "".join("  ".join(cell.ljust(w) for cell, w in zip(line, widths, strict=True)).rstrip() + "\n" for line in ruled)


def as_csv(lines: list[list[str]]) -> str:
    out = io.StringIO()
    csv.writer(out).writerows(lines)
    return out.getvalue()
