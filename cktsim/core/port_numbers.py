"""Keeps the number of an RF port equal to the number in its reference: P3 is port 3."""

from __future__ import annotations

from schemcap.core.model import Component, Schematic, SymbolSource
from schemcap.core.modes import part_type
from schemcap.core.refdes import split_refdes


def match_number(comp: Component, symbols: SymbolSource) -> None:
    number = split_refdes(comp.refdes)[1]
    if number and "num" in comp.props and part_type(symbols.get(comp.symbol_id)) == "rfport":
        comp.props["num"] = str(number)


def follow_references(sch: Schematic, before: dict[str, tuple[str, str]], symbols: SymbolSource) -> None:
    """After an edit, number the new ports, and the renamed ones unless they had a number of their own.

    ``before`` is what ``references`` gave ahead of the edit.
    """
    for comp in sch.components.values():
        ref, num = before.get(comp.id, ("", ""))
        if comp.refdes != ref and (not ref or num == str(split_refdes(ref)[1])):
            match_number(comp, symbols)


def references(sch: Schematic) -> dict[str, tuple[str, str]]:
    return {c.id: (c.refdes, c.props.get("num", "")) for c in sch.components.values()}
