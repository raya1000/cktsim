"""Bringing a design saved as a .schx file, such as the RF Filter Designer's, into a schematic that has other things on it."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path

from schemcap.core import fileio
from schemcap.core.geometry import Point, point_on_segment
from schemcap.core.model import Component, Note, Schematic, SymbolSource, new_id
from schemcap.core.modes import part_type
from schemcap.core.refdes import split_refdes
from schemcap.core.symbols import SymbolLibrary

from .blocks import TYPE as BLOCK
from .blocks import take_in_blocks
from .directives import SYMBOL as DIRECTIVE
from .directives import collected, is_directive, line_of, split_panel
from .drawing import add_drawing
from .errors import SimulationError
from .global_q import KINDS, parse_global_q
from .global_q import WORD as GLOBAL_Q
from .parameters import WORDS as PARAMETER
from .port_numbers import match_number
from .spice import cards_of, param_line

ONLY_ONE = (".ac", ".tran", ".dc")  # a circuit can have one of each
NAMES_PARTS = (".step", ".dc")
BELOW, LINE_HEIGHT = 60, 20  # where the design's lines go, under its lowest point
PLURAL = {"C": "capacitors", "L": "inductors"}


@dataclass
class Fitted:
    drawing: Schematic
    notes: list[str] = field(default_factory=list)  # what the user should know about it


def read_design(path: str | Path, library: SymbolLibrary) -> Schematic:
    """The schematic in a file. Its model files get their full paths, because the open schematic can be in another folder."""
    take_in_blocks(path, library)
    try:
        design, _warnings = fileio.load(path, library)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        raise SimulationError(f"Could not read {path}:\n\n{exc}") from exc
    if not design.components:
        raise SimulationError(f"There are no parts in {path}.")
    design.model_files = [str(Path(path).resolve().parent / name) for name in design.model_files]
    return design


def ports_of(sch: Schematic, symbols: SymbolSource) -> list[Component]:
    return [c for c in sch.components.values() if part_type(symbols.get(c.symbol_id)) == "rfport"]


def fit(design: Schematic, sheet: Schematic, symbols: SymbolSource, with_ports: bool = True) -> Fitted:
    """A copy of the design that can be added to the sheet: no name is used twice, and no line changes what the sheet has."""
    drawing, notes = design.copy(), []
    if not with_ports:
        _remove_ports(drawing, symbols)
    _give_parts_their_q(drawing, sheet, symbols, notes)
    renamed = _rename_parts(drawing, sheet, symbols, notes)
    _rename_labels(drawing, sheet, symbols, notes)
    _choose_lines(drawing, sheet, symbols, renamed, notes)
    for note in drawing.notes.values():
        note.text = _with_names(note.text, renamed)
    return Fitted(drawing, notes)


def add_design(sch: Schematic, drawing: Schematic, dx: int, dy: int) -> tuple[list[str], list[str], list[str]]:
    """Put a fitted design into the schematic. Returns the ids of its parts, wires and comments."""
    if not sch.components and sch.title == Schematic().title:
        sch.title = drawing.title
    sch.components = dict(sch.components)  # a new one tells the window to leave the port numbers as they are
    parts, wires = add_drawing(sch, drawing, dx, dy)
    notes = [sch.add_note(replace(n, id=new_id(), x=n.x + dx, y=n.y + dy)).id
             for n in drawing.notes.values()]
    sch.model_files += [name for name in drawing.model_files if name not in sch.model_files]
    return parts, wires, notes


# -- RF ports ------------------------------------------------------------------------
def _remove_ports(sch: Schematic, symbols: SymbolSource) -> None:
    """Take out the ports, and the ground symbol and wires that only a port used."""
    ports = ports_of(sch, symbols)
    for port in ports:
        del sch.components[port.id]
    for port in ports:
        for point in port.pin_positions(symbols.get(port.symbol_id)).values():
            wires, parts = _joined(sch, symbols, point)
            if parts and all(symbols.get(sch.components[i].symbol_id).kind == "ground" for i in parts):
                for i in wires:
                    del sch.wires[i]
                for i in parts:
                    del sch.components[i]


def _joined(sch: Schematic, symbols: SymbolSource, start: Point) -> tuple[set[str], set[str]]:
    """The wires that lead to a point, and the parts on them."""
    wires: set[str] = set()
    points = {start}
    while found := {w.id for w in sch.wires.values() if w.id not in wires and (
            any(point_on_segment(p, w.a, w.b) for p in points)
            or any(point_on_segment(p, sch.wires[i].a, sch.wires[i].b) for i in wires for p in (w.a, w.b)))}:
        wires |= found
        points |= {p for i in found for p in (sch.wires[i].a, sch.wires[i].b)}
    return wires, {c.id for c in sch.components.values()
                   if points & set(c.pin_positions(symbols.get(c.symbol_id)).values())}


# -- names -----------------------------------------------------------------------------
def _rename_parts(drawing: Schematic, sheet: Schematic, symbols: SymbolSource, notes: list[str]) -> dict[str, str]:
    """If L1 is taken, all the design's inductors get the numbers after the sheet's highest, so that they keep their order."""
    taken = {c.refdes.upper() for c in sheet.components.values() if c.refdes}
    highest: dict[str, int] = {}
    for prefix, number in map(split_refdes, taken):
        highest[prefix] = max(highest.get(prefix, 0), number or 0)
    groups: dict[str, list[Component]] = {}
    for comp in drawing.components.values():
        if symbols.get(comp.symbol_id).is_element and comp.refdes and not is_directive(comp, symbols):
            groups.setdefault(split_refdes(comp.refdes)[0].upper(), []).append(comp)
    renamed: dict[str, str] = {}
    texts = []
    for key, comps in groups.items():
        if not any(c.refdes.upper() in taken for c in comps):
            continue
        comps.sort(key=lambda c: split_refdes(c.refdes)[1] or 0)
        first = comps[0].refdes, comps[-1].refdes
        for number, comp in enumerate(comps, highest.get(key, 0) + 1):
            new = f"{split_refdes(comp.refdes)[0]}{number}"
            renamed[comp.refdes] = new
            comp.refdes = new
            match_number(comp, symbols)
        texts.append(f"{first[0]} is now {comps[0].refdes}" if len(comps) == 1 else
                     f"{first[0]} to {first[1]} are now {comps[0].refdes} to {comps[-1].refdes}")
    if texts:
        notes.append("Renamed, because the schematic uses these names: " + ", ".join(texts) + ".")
    for comp in drawing.components.values():
        for key in ("inductors", "subst"):  # the settings that name other parts
            if key in comp.props:
                comp.props[key] = _with_names(comp.props[key], renamed)
    _number_ports(drawing, sheet, symbols, notes)
    return renamed


def _number_ports(drawing: Schematic, sheet: Schematic, symbols: SymbolSource, notes: list[str]) -> None:
    taken = {c.props.get("num", "").strip() for c in ports_of(sheet, symbols)}
    for port in ports_of(drawing, symbols):
        number = port.props.get("num", "").strip()
        if number in taken:
            free = next(n for n in range(1, len(taken) + 2) if str(n) not in taken)
            port.props["num"] = str(free)
            notes.append(f"{port.refdes} is port {free}, because port {number} is taken.")
        taken.add(port.props.get("num", "").strip())


def _with_names(text: str, renamed: dict[str, str]) -> str:
    names = {old.upper(): new for old, new in renamed.items()}
    return re.sub(r"(?<![\w:.])[A-Za-z]\w*", lambda m: names.get(m[0].upper(), m[0]), text)


def _rename_labels(drawing: Schematic, sheet: Schematic, symbols: SymbolSource, notes: list[str]) -> None:
    """Labels with the same name are connected. Those of supplies are meant to be, but not those of two designs."""
    def labels(sch: Schematic) -> list[Component]:
        return [c for c in sch.components.values() if symbols.get(c.symbol_id).kind == "label"]

    taken = {c.props.get("net", "").strip().upper() for c in labels(sheet)}
    mine = [c for c in labels(drawing) if part_type(symbols.get(c.symbol_id)) != "power"]
    used = taken | {c.props.get("net", "").strip().upper() for c in mine}
    renamed: dict[str, str] = {}
    for comp in mine:
        old = comp.props.get("net", "").strip()
        if old.upper() not in taken:
            continue
        if old.upper() not in renamed:
            n = 2
            while f"{old}_{n}".upper() in used:
                n += 1
            renamed[old.upper()] = f"{old}_{n}"
            used.add(f"{old}_{n}".upper())
            notes.append(f"The label {old} is now {old}_{n}, because the schematic has a {old}.")
        comp.props["net"] = renamed[old.upper()]


# -- lines -----------------------------------------------------------------------------
def _lines(sch: Schematic, symbols: SymbolSource) -> list[str]:
    """All the directives, those of the Simulation panel and those on the drawing."""
    return split_panel(collected(sch, symbols).directives)[0]


def _word(line: str) -> str:
    return line.split()[0].lower() if line.split() else ""


def _give_parts_their_q(drawing: Schematic, sheet: Schematic, symbols: SymbolSource, notes: list[str]) -> None:
    """Write the design's own ``.globalq`` into its parts, because the line would also change the sheet's parts."""
    settings = parse_global_q("\n".join(_lines(drawing, symbols)))
    others = parse_global_q("\n".join(x for x in _lines(sheet, symbols) if _word(x) == GLOBAL_Q))
    for kind, types in KINDS.items():
        parts = [c for c in drawing.components.values() if part_type(symbols.get(c.symbol_id)) in types
                 and not any(c.props.get(key, "").strip() for key in ("esr", "q"))]
        if kind in settings:
            for comp in parts:
                comp.props["q"], comp.props["fq"] = settings[kind]
            notes.append(f"Its {GLOBAL_Q} {kind} line is now the Q of each of its {PLURAL[kind]}.")
        elif kind in others and parts:
            notes.append(f"The schematic's {GLOBAL_Q} {kind} line also gives its Q to the design's {PLURAL[kind]}.")
    if settings and any(part_type(symbols.get(c.symbol_id)) == BLOCK for c in drawing.components.values()):
        notes.append(f"Parts inside the design's blocks do not get the Q of its {GLOBAL_Q} lines.")


def _defined(line: str) -> dict[tuple[str, str], str]:
    """What a line defines: (kind, name) -> its meaning."""
    if _word(line) in PARAMETER:
        return {("parameter", name.lower()): value for name, value in param_line(cards_of([line], 1)[0]).items()}
    if _word(line) == ".model" and len(line.split()) > 2:
        _dot, name, rest = line.split(None, 2)
        return {("model", name.lower()): " ".join(rest.lower().split())}
    return {}


def _choose_lines(drawing: Schematic, sheet: Schematic, symbols: SymbolSource, renamed: dict[str, str], notes: list[str]) -> None:
    there = _lines(sheet, symbols)
    words = {_word(x) for x in there}
    known = {name: value for line in there for name, value in _defined(line).items()}

    def fitted(line: str) -> str:
        """The line with the new names, or nothing if it must stay out."""
        if _word(line) in NAMES_PARTS and line.split()[1:2] != ["param"]:
            line = _with_names(line, renamed)
        if _word(line) == GLOBAL_Q or line in there:
            return ""
        if _word(line) in ONLY_ONE and _word(line) in words:
            notes.append(f"Left out, because the schematic has its own {_word(line)} line: {line}")
            return ""
        for (kind, name), value in _defined(line).items():
            if known.get((kind, name), value) != value:
                raise SimulationError(f"The design and the schematic both have a {kind} called {name}, with different values. "
                                      "Rename it in one of them.")
        return line

    lines, comments = split_panel(drawing.directives)
    drawing.directives = ""
    for comp in [c for c in drawing.components.values() if is_directive(c, symbols)]:
        if line := fitted(line_of(comp)):
            comp.props["value"] = line
        else:
            del drawing.components[comp.id]
    _draw_lines(drawing, symbols, [line for line in map(fitted, lines) if line], _with_names(comments, renamed))


def _draw_lines(drawing: Schematic, symbols: SymbolSource, lines: list[str], comments: str) -> None:
    """Show the Simulation panel's text below the design. In the panel it would stay behind when the design is deleted."""
    points = [p for c in drawing.components.values() for p in ((c.x, c.y), *c.pin_positions(symbols.get(c.symbol_id)).values())]
    points += [p for w in drawing.wires.values() for p in (w.a, w.b)]
    x, y = min(p[0] for p in points), max(p[1] for p in points) + BELOW
    for line in lines:
        drawing.add_component(Component(DIRECTIVE, x, y, props={**symbols.get(DIRECTIVE).default_props(), "value": line}))
        y += LINE_HEIGHT
    if text := "\n".join(line.strip().lstrip("*; ") for line in comments.splitlines()).strip():
        drawing.add_note(Note(text, x, y))
