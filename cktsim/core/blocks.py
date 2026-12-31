"""Blocks: a circuit drawn once and placed as one part, any number of times.

A block is a symbol whose ``netlist`` has the type "block", its own ``schematic`` as a
saved file has it, and ``nets``: the names of the nodes inside that its pins connect to,
in the order in which the SPICE line lists the pins. ``settings`` says which part's value,
or which parameter, each property of the symbol stands for. So one symbol file has everything,
and a schematic that uses a block carries a copy, as it does of every symbol.

The simulator never sees a block: :func:`expand` puts its parts in its place, with names
such as ``X1:R2``, as for a netlist's subcircuits.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from schemcap.core import fileio
from schemcap.core.model import Schematic
from schemcap.core.modes import part_type as symbol_type
from schemcap.core.netlist import GROUND, Circuit, Element, build_circuit
from schemcap.core.symbols import SymbolDef, SymbolLibrary
from schemcap.core.values import parse_value
from schemcap.core.writers import get_writer

from .devices import part_type
from .errors import SimulationError
from .expressions import ExpressionError
from .mega import meg
from .parameters import Parameters
from .spice_out import with_ideal_lines

TYPE = "block"
_MODEL_NAME = re.compile(r"^(\.model\s+)(\S+)", re.IGNORECASE)


def contents(netlist: dict[str, Any], symbols: SymbolLibrary | None = None) -> tuple[Schematic, SymbolLibrary]:
    """A block's schematic and the symbols to read it with: those it was made with, unless ``symbols`` is given."""
    symbols = SymbolLibrary() if symbols is None else symbols
    return fileio.loads(json.dumps(netlist["schematic"]), symbols)[0], symbols


def _inside(el: Element) -> tuple[Circuit, dict[str, str]]:
    """The circuit in a placed block, its parameters worked out, and the net outside for each net at a pin."""
    try:
        circuit = build_circuit(*contents(el.netlist))
        nets = el.netlist["nets"]
    except (KeyError, TypeError, ValueError) as exc:
        raise SimulationError(f"{el.refdes}: the circuit in this block cannot be read ({exc}).") from exc
    outside = {number: net for number, _name, net in el.pins}
    pins = [int(n) for n in re.findall(r"\{n(\d+)\}", str(el.netlist.get("spice", "")))]
    if len(pins) != len(nets) or not outside.keys() >= set(pins):
        raise SimulationError(f"{el.refdes}: the SPICE line of this block's symbol must list the {len(nets)} pins that the "
                              "block was made with. Make the block again, or correct the line in the symbol editor.")
    try:
        circuit = _with_settings(circuit, el)
        circuit = Parameters(circuit.directives).apply(circuit)
    except SimulationError as exc:
        raise SimulationError(f"{el.refdes}: {exc}") from exc
    return circuit, {net: outside[pin] for net, pin in zip(nets, pins, strict=True)}


def _with_settings(circuit: Circuit, el: Element) -> Circuit:
    """The block's circuit with the values typed on this copy. An empty one leaves the block's own."""
    settings = el.netlist.get("settings", {})
    lost, unknown = sorted(settings.keys() - el.props.keys()), sorted(el.props.keys() - settings.keys())
    if lost and unknown:
        raise SimulationError(f"the property {unknown[0]} belongs to nothing in this block, which has a value called {lost[0]}. "
                              "Give the property its old key in the symbol editor, or make the block again.")
    elements = {e.refdes: e for e in circuit.elements}
    lines = [circuit.directives]
    for key, target in settings.items():
        text = el.props.get(key, "").strip()
        if not text:
            continue
        if "param" in target:
            value = parse_value(meg(text))
            if value is None:
                raise SimulationError(f"{key} '{text}' is not a number.")
            lines.append(f".param {target['param']}={value!r}")  # the last one counts
        elif part := elements.get(target["part"]):
            elements[part.refdes] = replace(part, props={**part.props, target["key"]: text})
    return replace(circuit, elements=list(elements.values()), directives="\n".join(lines))


def _numbers(circuit: Circuit) -> Circuit:
    """For a netlist: the values typed on blocks as numbers, because a block's circuit is worked out with them."""
    parameters = Parameters(circuit.directives)
    try:
        return replace(circuit, elements=[
            replace(e, props=parameters.props(e.props)) if part_type(e) == TYPE else e for e in circuit.elements])
    except ExpressionError as exc:
        raise SimulationError(f"A value of a block: {exc}.") from exc


def flat(circuit: Circuit) -> Circuit:
    """As :func:`expand`, for a circuit whose parameters are not worked out yet."""
    return expand(_numbers(circuit)) if has_blocks(circuit) else circuit


def is_block(circuit: Circuit, target: str) -> bool:
    """Whether a .step line's target, such as X1 or X1.R2, is a value of a block."""
    names = {target.lower(), target.rpartition(".")[0].lower()}
    return any(part_type(e) == TYPE and e.refdes.lower() in names for e in circuit.elements)


def has_blocks(circuit: Circuit) -> bool:
    return any(part_type(el) == TYPE for el in circuit.elements)


def expand(circuit: Circuit) -> Circuit:
    """The circuit with the parts of every block in its place, at any depth."""
    if not has_blocks(circuit):
        return circuit
    elements, nets, lines = [], dict(circuit.nets), [circuit.directives]
    for el in circuit.elements:
        if part_type(el) != TYPE:
            elements.append(el)
            continue
        inner, joined = _inside(el)
        inner = expand(inner)
        joined[GROUND] = GROUND
        prefix = f"{el.refdes}:"
        for name, net in inner.nets.items():
            if name not in joined:
                nets[prefix + name] = replace(net, name=prefix + name)
        models = {}
        for line in inner.directives.splitlines():
            if found := _MODEL_NAME.match(line):
                models[found[2].lower()] = prefix + found[2]
                lines.append(found[1] + prefix + line[found.end(1):])
        parts = {e.refdes.lower() for e in inner.elements}
        for e in inner.elements:
            elements.append(replace(
                e, component_id=el.component_id, refdes=prefix + e.refdes, props=_renamed(e.props, prefix, parts, models),
                pins=[(number, name, joined.get(net, prefix + net)) for number, name, net in e.pins]))
    return replace(circuit, elements=elements, nets=nets, directives="\n".join(lines))


def _renamed(props: dict[str, str], prefix: str, parts: set[str], models: dict[str, str]) -> dict[str, str]:
    """The settings that name another part or a model, with the names these have outside."""
    props = dict(props)
    if "inductors" in props:
        names = props["inductors"].replace(",", " ").split()
        props["inductors"] = " ".join(prefix + n if n.lower() in parts else n for n in names)
    if props.get("subst", "").strip().lower() in parts:
        props["subst"] = prefix + props["subst"].strip()
    if "model" in props:
        props["model"] = models.get(props["model"].strip().lower(), props["model"])
    return props


def with_subcircuits(circuit: Circuit) -> Circuit:
    """For a SPICE netlist: each block is an X line, and there is a .subckt for each kind of block."""
    if not has_blocks(circuit):
        return circuit
    known: dict[str, str] = {}  # the text after a .subckt's name -> its name
    texts: list[str] = []
    circuit = _with_calls(_numbers(circuit), known, texts)
    return replace(circuit, directives="\n".join([*texts, circuit.directives]))


def _with_calls(circuit: Circuit, known: dict[str, str], texts: list[str]) -> Circuit:
    elements = []
    for el in circuit.elements:
        if part_type(el) == TYPE:
            inner, joined = _inside(el)
            inner = replace(inner, directives="\n".join(filter(None, [inner.directives, el.netlist.get("global_q", "")])))
            inner = _with_calls(with_ideal_lines(inner), known, texts)
            body = get_writer("spice").write(replace(inner, model_files=[])).splitlines()[2:-1]  # not the title and .end
            text = "\n".join([" ".join(joined), *body])
            if text not in known:
                name, n = el.symbol_id, 2
                while name.lower() in {k.lower() for k in known.values()}:
                    name, n = f"{el.symbol_id}_{n}", n + 1
                known[text] = name
                texts.append(f".subckt {name} {text}\n.ends {name}")
            ref = el.refdes if el.refdes[:1] in "Xx" else f"X{el.refdes}"
            el = replace(el, netlist={"type": TYPE, "spice": " ".join([ref, *joined.values(), known[text]])})
        elements.append(el)
    return replace(circuit, elements=elements)


def take_in_blocks(path: str | Path, library: SymbolLibrary) -> None:
    """List the blocks that a schematic file brings along, so that opening it does not report them as missing symbols."""
    try:
        for sid, data in json.loads(Path(path).read_text(encoding="utf-8")).get("symbols", {}).items():
            if data.get("netlist", {}).get("type") == TYPE and "baseId" not in data and sid not in library:
                library.add(SymbolDef.from_dict(data, source=str(path)))
    except (OSError, ValueError, AttributeError):
        pass  # opening the file says what is wrong with it


def outdated(sch: Schematic, library: SymbolLibrary) -> dict[str, str]:
    """The placed blocks that are an earlier version of a block in the library: component id -> the library's symbol."""
    found = {}
    for comp in sch.components.values():
        sym = library.get(comp.symbol_id)
        if sym.is_kept_copy and symbol_type(sym) == TYPE and sym.base_id in library \
                and symbol_type(library.get(sym.base_id)) == TYPE:
            found[comp.id] = sym.base_id
    return found


def update_placed(sch: Schematic, library: SymbolLibrary) -> int:
    """Change the placed blocks to their newest versions. Values that were typed on a copy stay. Returns how many changed."""
    old = outdated(sch, library)
    for cid, sid in old.items():
        comp = sch.components[cid]
        before, after = library.get(comp.symbol_id).default_props(), library.get(sid).default_props()
        comp.props = {k: comp.props[k] if comp.props.get(k, before.get(k)) != before.get(k) else new for k, new in after.items()}
        comp.symbol_id = sid
    return len(old)
