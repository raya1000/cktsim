"""Data files: the symbols added to schemcap's library, and the default device models."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

from schemcap.core.symbols import SymbolDef, SymbolLibrary, load_builtin_library

FOLDER = Path(__file__).resolve().parent
BUNDLED: dict[str, str] | None = None  # the one-file build puts the files' text here, by name


def data_files(suffix: str) -> dict[str, str]:
    if BUNDLED is not None:
        return {name: text for name, text in BUNDLED.items() if name.endswith(suffix)}
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(FOLDER.glob(f"*{suffix}"))}


def add_symbols(library: SymbolLibrary) -> SymbolLibrary:
    """Add this simulator's symbols; a user's own symbol with the same id wins."""
    for name, text in data_files(".json").items():
        symbol = SymbolDef.from_dict(json.loads(text), source=name)
        if symbol.id not in library:
            library.add(symbol)
    _order_like_the_stackup(library)
    _add_settings(library)
    return library


def _order_like_the_stackup(library: SymbolLibrary) -> None:
    """List the microstrip substrate's metal above its dielectric, as they lie on the board."""
    if "msubstrate" not in library:
        return
    data = library.get("msubstrate").to_dict()
    props = {p["key"]: p for p in data["props"]}
    if list(props) == ["er", "h", "t", "tand", "rho"]:  # schemcap's order; a user's own symbol keeps its own
        library.add(SymbolDef.from_dict({**data, "props": [props[key] for key in ("t", "rho", "er", "h", "tand")]}))


def _add_settings(library: SymbolLibrary) -> None:
    """Give schemcap's resistor, capacitors and inductor a Touchstone file, and the last two an ESR, ESL and Q.

    These are blank, which changes nothing, so that parts in schematics made before get them too: see ``only_adds_options``
    in schemcap. For the same reason the symbol's SPICE line stays as it is, and :mod:`cktsim.core.spice_out` adds to it.
    """
    file = [{"key": "file", "label": "Touchstone file (.s1p, .s2p), blank for none", "default": ""}]
    loss = [{"key": key, "label": label, "default": "", "unit": unit, "numeric": True} for key, label, unit in (
        ("esr", "Series resistance ESR, blank for 0", "Ω"), ("esl", "Series inductance ESL, blank for 0", "H"),
        ("q", "Q, in the place of ESR", ""), ("fq", "Frequency of that Q, blank for all", "Hz"))]
    for sid, keys, more in (("resistor", ["value"], file), *((sid, ["value", "ic"], loss + file) for sid in ("capacitor", "capacitor_pol", "inductor"))):
        data = library.get(sid).to_dict() if sid in library else {}
        if [p["key"] for p in data.get("props", [])] == keys:  # a user's own symbol keeps its own
            library.add(SymbolDef.from_dict({**data, "props": data["props"] + more}))


@cache
def standard_pins() -> dict[str, frozenset[int]]:
    """The pin numbers of each part type, from its own symbol."""
    return {s.id: frozenset(p.number for p in s.pins) for s in add_symbols(load_builtin_library())}
