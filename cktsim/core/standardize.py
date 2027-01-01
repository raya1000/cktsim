"""Standard values for all resistors, inductors and capacitors of a schematic, except those that the user exempts.

The parts get the standard values themselves, so the drawing, the simulation, the netlist and the bill of materials
agree. Each part also keeps the value it had and the series it was rounded to, in two settings that no symbol shows, so
that another choice starts from the exact value and "exact" brings it back. A value typed over a standard one counts
as a new exact value.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass

from schemcap.core.model import Schematic, SymbolSource
from schemcap.core.modes import part_type
from schemcap.core.values import format_value, parse_value

from .blocks import TYPE as BLOCK
from .mega import meg
from .standard_values import EXACT, STANDARD, nearest

KINDS = {"resistor": "R", "inductor": "L", "capacitor": "C", "capacitor_pol": "C"}
EXACT_VALUE, SERIES, EXEMPT = "exact_value", "series", "exempt"  # the settings that are kept in a part


@dataclass(frozen=True)
class Part:
    id: str
    ref: str
    kind: str  # "R", "L" or "C"
    now: str  # the value on the schematic
    exact: str  # the value before it was rounded, or the same
    series: str  # what it is rounded to now
    exempt: bool
    fixed: str = ""  # why it has no value to round

    def rounded(self, series: str) -> str:
        return self.exact if self.fixed else _rounded(self.exact, series)

    def change(self, series: str) -> float:
        """How far the standard value is from the exact one, as a fraction."""
        return 0.0 if self.fixed else _number(self.rounded(series)) / _number(self.exact) - 1


def _number(text: str) -> float | None:
    return parse_value(meg(text))


def _rounded(text: str, series: str) -> str:
    """A value that is standard already stays as it was typed."""
    exact = _number(text)
    value = nearest(exact, series)
    return text if math.isclose(value, exact, rel_tol=1e-6) else format_value(value)


def parts_of(sch: Schematic, symbols: SymbolSource) -> list[Part]:
    found = []
    for comp in sch.components.values():
        symbol = symbols.get(comp.symbol_id)
        if kind := KINDS.get(part_type(symbol)):
            props = {**symbol.default_props(), **comp.props}
            found.append(_part(comp.id, comp.refdes, kind, props))
    return sorted(found, key=lambda p: ("RLC".index(p.kind), [int(w) if w.isdecimal() else w for w in re.split(r"([0-9]+)", p.ref)]))


def _part(cid: str, ref: str, kind: str, props: dict[str, str]) -> Part:
    now, number = props.get("value", "").strip(), _number(props.get("value", ""))
    exact, series = props.get(EXACT_VALUE, ""), props.get(SERIES, "")
    fixed = ("has a Touchstone file" if props.get("file", "").strip() else
             "is an expression" if "{" in now else
             "is not a number above zero" if number is None or not 0 < number < math.inf else "")
    if (fixed or series not in STANDARD or not (_number(exact) or 0) > 0
            or not math.isclose(_number(_rounded(exact, series)), number, rel_tol=1e-6)):
        exact, series = now, EXACT  # never rounded, or the user has typed another value since
    return Part(cid, ref, kind, now, exact, series, bool(props.get(EXEMPT)), fixed)


def choices_of(parts: list[Part]) -> dict[str, str]:
    """The series chosen earlier for each kind of part."""
    used = {kind: Counter(p.series for p in parts if p.kind == kind and p.series != EXACT) for kind in "RLC"}
    return {kind: count.most_common(1)[0][0] if count else EXACT for kind, count in used.items()}


def standardize(sch: Schematic, parts: list[Part], choices: dict[str, str], exempt: Collection[str]) -> int:
    """Give the parts the values of the chosen series. Those whose id is in ``exempt`` get their exact values.

    Returns how many values changed.
    """
    changed = 0
    for part in parts:
        if part.fixed:
            continue
        props = sch.components[part.id].props
        series = EXACT if part.id in exempt else choices[part.kind]
        for key in (EXACT_VALUE, SERIES, EXEMPT):
            props.pop(key, None)
        if part.id in exempt:
            props[EXEMPT] = "1"
        if series != EXACT:
            props.update({EXACT_VALUE: part.exact, SERIES: series})
        if (value := part.rounded(series)) != part.now:
            props["value"] = value
            changed += 1
    return changed


def has_blocks(sch: Schematic, symbols: SymbolSource) -> bool:
    return any(part_type(symbols.get(c.symbol_id)) == BLOCK for c in sch.components.values())
