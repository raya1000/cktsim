"""Making a block from a schematic: which nodes can be its pins, its symbol, and a drawing of its own to keep in it."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from schemcap.core import fileio
from schemcap.core.edits import place_component
from schemcap.core.geometry import GRID, Point, point_on_segment
from schemcap.core.model import Component, Schematic, SymbolSource
from schemcap.core.modes import part_type as symbol_type
from schemcap.core.netlist import GROUND, NO_GROUND, check, extract, sanitize_net_name
from schemcap.core.symbols import SymbolDef

from .blocks import TYPE
from .devices import SUBSTRATES, WITH_MODEL
from .directives import collected, is_directive, is_number, split_panel
from .errors import SimulationError
from .expressions import ExpressionError
from .models import model_lines
from .parameters import WORDS, Parameters
from .spice import cards_of, param_line
from .sweeps import own_setting

CATEGORY = "Blocks"
SIDES = ("left", "right", "top", "bottom")


@dataclass
class Terminal:
    """A node of the drawing that can become a pin of the block."""

    net: str  # its name on the schematic
    name: str  # the pin's
    side: str
    parts: str  # what it connects to, for the user
    used: bool  # whether it should be a pin, as far as the drawing tells


@dataclass
class Choice:
    """The parts of a drawing that go into a block."""

    sch: Schematic
    symbols: SymbolSource
    parts: set[str]  # ids
    wires: set[str]  # the selected ones
    whole: bool  # nothing was selected, so it is the whole drawing

    @property
    def names(self) -> list[str]:
        return [c.refdes for c in self.sch.components.values() if c.id in self.parts]

    def of_type(self, *kinds: str) -> list[str]:
        """The names of the chosen parts of these types."""
        return [c.refdes for c in self.sch.components.values()
                if c.id in self.parts and symbol_type(self.symbols.get(c.symbol_id)) in kinds]


def choose(sch: Schematic, symbols: SymbolSource, parts: Iterable[str] = (), wires: Iterable[str] = ()) -> Choice:
    """The selected parts, or all when none is selected. RF ports and directives stay out: they are for the simulation."""
    def fits(comp: Component) -> bool:
        sym = symbols.get(comp.symbol_id)
        return sym.is_element and symbol_type(sym) != "rfport" and not is_directive(comp, symbols)

    selected = {i for i in parts if symbols.get(sch.components[i].symbol_id).is_element
                and not is_directive(sch.components[i], symbols)}
    pool = selected or sch.components.keys()
    return Choice(sch, symbols, {i for i in pool if fits(sch.components[i])}, set(wires), not selected)


def _loose_ends(sch: Schematic, symbols: SymbolSource) -> set[Point]:
    """Where a wire stops, or a part has a pin, with nothing connected to it."""
    count = Counter(p for w in sch.wires.values() for p in (w.a, w.b))
    for comp in sch.components.values():
        count.update(comp.pin_positions(symbols.get(comp.symbol_id)).values())
    return {p for p, n in count.items() if n == 1
            and not any(point_on_segment(p, w.a, w.b, interior_only=True) for w in sch.wires.values())}


def terminals(choice: Choice) -> list[Terminal]:
    """Every node of the chosen parts but ground. Those with an RF port, a label, a loose end, or a part that was not chosen are
    marked as pins."""
    sch, symbols = choice.sch, choice.symbols
    loose = _loose_ends(sch, symbols)
    spots = [p for i in choice.parts for p in sch.components[i].pin_positions(symbols.get(sch.components[i].symbol_id)).values()]
    if not spots:
        return []
    xs, ys = [p[0] for p in spots], [p[1] for p in spots]
    middle = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    size = max(max(xs) - min(xs), GRID), max(max(ys) - min(ys), GRID)
    found = []
    for net in extract(sch, symbols).nets:
        inside = [p for p in net.pins if p.component_id in choice.parts]
        if net.is_ground or not inside:
            continue
        outside = [p for p in net.pins if p.component_id not in choice.parts]
        ports = [p.refdes for p in outside if symbol_type(symbols.get(sch.components[p.component_id].symbol_id)) == "rfport"]
        labels = [c for c in sch.components.values() if symbols.get(c.symbol_id).kind == "label"
                  and c.pin_position(symbols.get(c.symbol_id), symbols.get(c.symbol_id).pins[0].number) in net.points]
        ends = ([p.position for p in outside] or [(c.x, c.y) for c in labels] or sorted(net.points & loose)
                or [p.position for p in inside])
        dx = (sum(p[0] for p in ends) / len(ends) - middle[0]) / size[0]
        dy = (sum(p[1] for p in ends) / len(ends) - middle[1]) / size[1]
        if any(c.symbol_id == "power" for c in labels):
            side = "top"
        elif abs(dy) > 1.2 * abs(dx):
            side = "top" if dy < 0 else "bottom"
        else:
            side = "left" if dx <= 0 else "right"
        name = net.name if net.label_names else ports[0] if ports else ""
        parts = ", ".join(sorted(f"{p.refdes} pin {p.pin_name}" for p in inside))
        used = bool(outside or labels or net.points & loose)
        found.append(((SIDES.index(side), dy if side in ("left", "right") else dx), Terminal(net.name, name, side, parts, used)))
    result = [t for _key, t in sorted(found, key=lambda pair: pair[0])]
    taken, n = {t.name.lower() for t in result}, 0
    for t in sorted((t for t in result if not t.name), key=lambda t: not t.used):  # numbers for those without a name
        while str(n := n + 1) in taken:
            pass
        t.name = str(n)
    return result


@dataclass
class Value:
    """A number in the circuit that each placed copy of the block can have its own of."""

    key: str  # the property's
    label: str
    default: str
    unit: str
    numeric: bool
    target: dict[str, str]  # {"param": name}, or {"part": refdes, "key": setting}
    used: bool


def values(choice: Choice, earlier: dict[str, Any] | None = None) -> list[Value]:
    """The parameters that the chosen parts use, then the parts' numbers. Those that are worked out from others are left out.

    Marked are those that the ``earlier`` version of the block had, or else the parameters.
    """
    sch, symbols = choice.sch, choice.symbols
    before = None if earlier is None else [tuple(sorted(t.items())) for t in earlier.get("settings", {}).values()]
    found: list[Value] = []
    taken = {"model", "file", "subst", "value", "waveform", "refdes"}  # these mean something for other parts

    def add(key: str, label: str, default: str, unit: str, numeric: bool, target: dict[str, str]) -> None:
        key = re.sub(r"\W", "_", key, flags=re.ASCII)
        key = key if re.match(r"[A-Za-z_]", key) else f"_{key}"
        while key.lower() in taken:
            key += "_"
        taken.add(key.lower())
        used = "param" in target if before is None else tuple(sorted(target.items())) in before
        found.append(Value(key, label, default, unit, numeric, target, used))

    parts = sorted((sch.components[i] for i in choice.parts), key=lambda c: _natural(c.refdes))
    for name, value in _parameters(choice, parts):
        add(name, f"Parameter {name}", value, "", True, {"param": name.lower()})
    for comp in parts:
        sym = symbols.get(comp.symbol_id)
        props = {**sym.default_props(), **comp.props}
        numbers = [p for p in sym.props if not p.choices and _is_plain_number(props.get(p.key, ""), p.numeric)]
        main = own_setting(props)
        for p in numbers:
            key = comp.refdes if p.key == main else f"{comp.refdes}_{p.key}"
            add(key, f"{comp.refdes} {p.label[:1].lower()}{p.label[1:]}", props[p.key].strip(), p.unit, p.numeric,
                {"part": comp.refdes, "key": p.key})
    return found


def _natural(text: str) -> list:
    return [int(w) if w.isdecimal() else w for w in re.split(r"([0-9]+)", text)]


def _is_plain_number(text: str, numeric: bool) -> bool:
    """Also a length such as 3mm, whose property is not marked as a number."""
    return "{" not in text and (is_number(text.strip()) or not numeric and bool(re.fullmatch(r"\s*[\d.]+\s*(mm|cm|um|µm|mil|in|m)\s*", text)))


def _parameters(choice: Choice, parts: list[Component]) -> list[tuple[str, str]]:
    """The .param values that are plain numbers and that the parts use, if only through another parameter or a model."""
    text = collected(choice.sch, choice.symbols).directives
    lines = split_panel(text)[0]
    try:
        known = Parameters(text)
    except SimulationError:
        return []  # make() says what is wrong
    for source in [*(v for c in parts for v in c.props.values()), *(ln for ln in lines if ln.lower().startswith(".model"))]:
        with suppress(ExpressionError):
            known.text(source)
    found: dict[str, tuple[str, str]] = {}
    for line in lines:
        if line.split()[0].lower() in WORDS:
            for name, value in param_line(cards_of([line], 0)[0]).items():
                typed = re.search(rf"(?<!\w){name}(?=\s*=)", line, re.IGNORECASE)
                found[name] = (typed[0] if typed else name, value.strip())
    return [pair for name, pair in found.items() if name in known.top.looked_up and _is_plain_number(pair[1], True)]


def symbol_id(name: str) -> str:
    return re.sub(r"[^a-z0-9_\-]+", "_", name.lower()).strip("_-")


def symbol(name: str, pins: list[Terminal]) -> dict[str, Any]:
    """A box with the block's name and pins. The symbol editor can change how it looks."""
    on = {side: [t for t in pins if t.side == side] for side in SIDES}

    def longest(side: str) -> int:
        return max((len(t.name) for t in on[side]), default=0)

    pitch = max(2 * GRID, *(-(-(5 * longest(side) + 6) // GRID) * GRID for side in ("top", "bottom")))
    width = max(60, 5 * (longest("left") + longest("right")) + 24, 6 * len(name) + 12,
                pitch * max(len(on["top"]), len(on["bottom"])))
    half = -(-width // (2 * GRID)) * GRID
    head = 30 if on["top"] else 20  # above the first pins at the sides: the names of the top pins, and the block's
    rows = max(len(on["left"]), len(on["right"]), 1)
    height = head + 2 * GRID * rows + (GRID if on["bottom"] else 0)
    top = -(height // (2 * GRID)) * GRID
    bottom = top + height
    graphics: list[dict[str, Any]] = [
        {"type": "rect", "at": [-half, top], "size": [2 * half, height], "fill": False},
        {"type": "text", "at": [0, top + (20 if on["top"] else 10)], "text": name, "size": 9, "anchor": "c"}]
    data = {"id": symbol_id(name), "name": name, "category": CATEGORY, "refPrefix": "X", "labelAt": [0, -20],
            "graphics": graphics, "pins": [], "props": [], "netlist": {}}

    def add(t: Terminal, end: Point, edge: Point, text: Point, anchor: str) -> None:
        graphics.append({"type": "line", "points": [list(end), list(edge)]})
        graphics.append({"type": "text", "at": list(text), "text": t.name, "size": 7, "anchor": anchor})
        data["pins"].append({"number": len(data["pins"]) + 1, "name": t.name, "at": list(end)})

    for side, sign, anchor in (("left", -1, "l"), ("right", 1, "r")):
        for i, t in enumerate(on[side]):
            y = top + head + GRID + 2 * GRID * i
            add(t, (sign * (half + 2 * GRID), y), (sign * half, y), (sign * (half - 5), y), anchor)
    for side, edge, sign in (("top", top, -1), ("bottom", bottom, 1)):
        first = -(pitch * (len(on[side]) - 1) // (2 * GRID)) * GRID
        for i, t in enumerate(on[side]):
            x = first + pitch * i
            add(t, (x, edge + sign * 2 * GRID), (x, edge), (x, edge - sign * 7), "c")
    return data


def make(choice: Choice, name: str, pins: list[Terminal], folder: Path | None = None, own: Iterable[Value] = ()) -> dict[str, Any]:
    """The block's symbol file. ``own`` has the values that each placed copy can change. Raises SimulationError when the circuit cannot be used as a block by itself."""
    name = " ".join(name.split())
    if not symbol_id(name):
        raise SimulationError("Type a name for the block, with at least one letter or digit.")
    if not choice.parts:
        raise SimulationError("There are no parts to put in a block. RF ports and directives are left out.")
    if not pins:
        raise SimulationError("Tick at least one node to be a pin.")
    pins = sorted(pins, key=lambda t: SIDES.index(t.side))  # as symbol() numbers them
    inside = [_net_name(t.name) for t in pins]
    twice = [t.name for t, n in zip(pins, inside, strict=True) if [i.lower() for i in inside].count(n.lower()) > 1]
    if twice:
        raise SimulationError(f"Two pins cannot have the same name: {twice[0]}.")
    _check_companions(choice)
    sub = _drawing(choice, {t.net: n for t, n in zip(pins, inside, strict=True)})
    sub.title = name
    sub.directives = _own_lines(choice, sub, folder)
    _check_circuit(sub, choice.symbols)
    data = symbol(name, pins)
    parts = choice.names
    data["description"] = f"A block with {len(parts)} part{'s' * (len(parts) != 1)}: " + (
        ", ".join(parts[:12]) + (" and more" if len(parts) > 12 else "") + ".")
    data["netlist"] = {"type": TYPE, "spice": " ".join(["{refdes}", *(f"{{n{i}}}" for i in range(1, len(pins) + 1)), data["id"]]),
                       "nets": inside, "settings": {v.key: v.target for v in own},
                       "schematic": fileio.to_document(sub, choice.symbols)}
    data["props"] = [{"key": v.key, "label": v.label, "default": v.default, "unit": v.unit, "numeric": v.numeric, "show": True}
                     for v in own]
    SymbolDef.from_dict(data, source=name)
    return data


def _net_name(pin: str) -> str:
    name = sanitize_net_name(pin) if pin.strip() else ""
    if not name:
        raise SimulationError("Every pin needs a name.")
    if name == GROUND or name.lower() == "gnd":
        raise SimulationError(f"A pin cannot be called {pin}: that is the ground of the whole circuit, which a block shares.")
    return name


def _check_companions(choice: Choice) -> None:
    """Parts that work together by name must go into the block together."""
    inside = {n.lower() for n in choice.names}
    for comp in choice.sch.components.values():
        sym = choice.symbols.get(comp.symbol_id)
        props = {**sym.default_props(), **comp.props}
        if symbol_type(sym) == "coupling":
            coils = props["inductors"].replace(",", " ").split()
            left_out = [n for n in coils if n.lower() not in inside]
            if comp.id in choice.parts and left_out:
                raise SimulationError(f"{comp.refdes} couples {' and '.join(left_out)}, which must be selected too.")
            if comp.id not in choice.parts and len(left_out) < len(coils):
                raise SimulationError(f"{comp.refdes} couples inductors of this block, so it must be selected too.")
        elif comp.id in choice.parts and props.get("subst", "").strip():
            if props["subst"].strip().lower() not in {n.lower() for n in choice.of_type(*SUBSTRATES)}:
                raise SimulationError(f"{comp.refdes} uses the substrate {props['subst'].strip()}, which must be selected too.")


def _drawing(choice: Choice, names: dict[str, str]) -> Schematic:
    """A copy of the chosen parts and what connects them. ``names`` has the pins' nets and what the block calls them."""
    sch, symbols = choice.sch, choice.symbols
    whole = extract(sch, symbols)
    at = {p: net for net in whole.nets for p in net.points}
    ports = {c.id for c in sch.components.values() if symbol_type(symbols.get(c.symbol_id)) == "rfport"}
    for net in whole.nets:
        called = names.get(net.name, net.name)
        if net.name not in names and called.lower() in {n.lower() for n in names.values()} and any(
                p.component_id in choice.parts for p in net.pins):
            raise SimulationError(f"A pin cannot be called {called}: another node in the block has that name.")

    def pieces(sheet: Schematic):
        """What is joined by wires alone, without labels and grounds."""
        elements = {i: c for i, c in sheet.components.items() if symbols.get(c.symbol_id).is_element}
        return [n for n in extract(replace(sheet, components=elements), symbols).nets if n.pins]

    wires, spots, freed = set(), set(), set()
    for piece in pieces(sch):
        owners = {p.component_id for p in piece.pins}
        if not owners & choice.parts:
            continue
        own = owners <= choice.parts | ports
        wires |= piece.wire_ids if own else piece.wire_ids & choice.wires
        spots |= {p.position for p in piece.pins if p.component_id in choice.parts}
        freed |= {p.position for p in piece.pins if p.component_id not in choice.parts}
    spots |= {p for i in wires for p in (sch.wires[i].a, sch.wires[i].b)}

    sub = Schematic()
    for comp in sch.copy().components.values():
        sym = symbols.get(comp.symbol_id)
        if comp.id in choice.parts:
            sub.add_component(comp)
        elif not sym.is_element and (point := comp.pin_position(sym, sym.pins[0].number)) in spots:
            if sym.kind == "label":
                comp.props["net"] = names.get(at[point].name, at[point].name)
            sub.add_component(comp)
    for i in wires:
        sub.add_wire(replace(sch.wires[i]))
    if choice.whole:
        sub.notes = sch.copy().notes

    # each separate piece must say which node it is, where the block or the rest of the drawing said it before
    found = pieces(sub)
    count = Counter(at[p.pins[0].position].name for p in found)
    said = {c.pin_position(symbols.get(c.symbol_id), symbols.get(c.symbol_id).pins[0].number)
            for c in sub.components.values() if not symbols.get(c.symbol_id).is_element}
    loose = _loose_ends(sub, symbols)
    for piece in found:
        net = at[piece.pins[0].position]
        if piece.points & said or not (net.is_ground or net.name in names or count[net.name] > 1):
            continue
        spot = min(piece.points & freed or piece.points & loose or piece.points)
        if net.is_ground:
            place_component(sub, symbols, "ground", *spot)
        else:
            place_component(sub, symbols, "netlabel", *spot).props["net"] = names.get(net.name, net.name)
    return sub


def _own_lines(choice: Choice, sub: Schematic, folder: Path | None) -> str:
    """The .param lines of the drawing, and the .model line of each model that the block's parts use."""
    drawn = collected(choice.sch, choice.symbols)
    lines = split_panel(drawn.directives)[0]
    models = model_lines(drawn.model_files, "\n".join(lines), folder)
    used = {}
    for comp in sub.components.values():
        sym = choice.symbols.get(comp.symbol_id)
        if symbol_type(sym) in WITH_MODEL:
            name = {**sym.default_props(), **comp.props}.get("model", "").strip()
            if name.upper() not in models:
                raise SimulationError(f"{comp.refdes}: there is no .model line for '{name}' in the Simulation panel, its model "
                                      "files or the built-in models.")
            used[name.upper()] = models[name.upper()]
    return "\n".join([*(line for line in lines if line.split()[0].lower() in WORDS), *used.values()])


def _check_circuit(sub: Schematic, symbols: SymbolSource) -> None:
    parameters = Parameters(sub.directives)
    parts = {}
    for comp in sub.components.values():
        try:
            parts[comp.id] = replace(comp, props=parameters.props(comp.props))
        except ExpressionError as exc:
            raise SimulationError(f"{comp.refdes}: {exc}. A block needs its own .param lines.") from exc
    errors = [i.message for i in check(replace(sub, components=parts), symbols) if i.severity == "error" and i.message != NO_GROUND]
    if errors:
        raise SimulationError("Fix these first: " + " ".join(errors))
