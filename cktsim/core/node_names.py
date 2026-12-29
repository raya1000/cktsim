"""Which node names the drawing does not already show."""

from __future__ import annotations

from dataclasses import dataclass, replace

from schemcap.core.model import Schematic, SymbolSource, Wire
from schemcap.core.netlist import GROUND, extract


@dataclass
class Unnamed:
    """A connected piece of the drawing, and the name its node has in the netlist and the results."""

    name: str
    points: list[tuple[int, int]]
    wires: list[Wire]


def unnamed_pieces(sch: Schematic, symbols: SymbolSource) -> list[Unnamed]:
    """The pieces whose own labels and grounds do not say what their node is called.

    Labels and grounds join pieces that are drawn apart into one node, so each
    piece is judged by itself. One with two different labels is listed too,
    because the netlist uses only one of them.
    """
    said: dict[tuple[int, int], set[str]] = {}
    parts = {}
    for comp in sch.components.values():
        sym = symbols.get(comp.symbol_id)
        if sym.is_element:
            parts[comp.id] = comp
            continue
        text = GROUND if sym.kind == "ground" else comp.props.get("net", "")
        for point in comp.pin_positions(sym).values():
            said.setdefault(point, set()).add(text)

    whole = extract(sch, symbols)
    wire_net = {wire: net.name for net in whole.nets for wire in net.wire_ids}
    found = []
    for piece in extract(replace(sch, components=parts), symbols).nets:
        if piece.pins:
            name = whole.pin_net[piece.pins[0].component_id, piece.pins[0].pin].name
        else:
            name = wire_net[next(iter(piece.wire_ids))]
        if set().union(*(said.get(p, ()) for p in piece.points)) != {name}:
            found.append(Unnamed(name, sorted(piece.points), [w for w in sch.wires.values() if w.id in piece.wire_ids]))
    return sorted(found, key=lambda piece: (piece.name, piece.points))
