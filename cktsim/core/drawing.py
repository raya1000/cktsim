"""Schematics that a wizard draws, and putting them into the user's schematic."""

from __future__ import annotations

from dataclasses import replace

from schemcap.core.edits import add_wire_path
from schemcap.core.model import Component, Schematic, SymbolSource, new_id
from schemcap.core.refdes import next_refdes

Point = tuple[int, int]


class Drawing:
    """A schematic of its own, with references that are free in ``others``."""

    def __init__(self, symbols: SymbolSource, others: Schematic):
        self.sch, self.symbols, self.others = Schematic(), symbols, others
        self._reserved: set[str] = set()

    def place(self, kind: str, x: int, y: int, **settings) -> str:
        """Returns the reference."""
        sym = self.symbols.get(kind)
        ref = next_refdes(self.others, sym.ref_prefix, self._reserved) if sym.is_element else ""
        self._reserved.add(ref)
        self.sch.add_component(Component(kind, x, y, ref, **settings))
        return ref

    def wire(self, *points: Point) -> None:
        """A wire connects to a pin only at its end."""
        add_wire_path(self.sch, points, self.symbols)


def add_drawing(sch: Schematic, drawing: Schematic, dx: int, dy: int) -> tuple[list[str], list[str]]:
    """Put the parts and wires into a schematic. Returns their ids."""
    parts = [sch.add_component(replace(c, id=new_id(), x=c.x + dx, y=c.y + dy, props=dict(c.props)))
             for c in drawing.components.values()]
    wires = [sch.add_wire(replace(w, id=new_id(), x1=w.x1 + dx, y1=w.y1 + dy, x2=w.x2 + dx, y2=w.y2 + dy))
             for w in drawing.wires.values()]
    return [c.id for c in parts], [w.id for w in wires]
