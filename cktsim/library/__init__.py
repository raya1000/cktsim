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
    return library


def _order_like_the_stackup(library: SymbolLibrary) -> None:
    """List the microstrip substrate's metal above its dielectric, as they lie on the board."""
    if "msubstrate" not in library:
        return
    data = library.get("msubstrate").to_dict()
    props = {p["key"]: p for p in data["props"]}
    if list(props) == ["er", "h", "t", "tand", "rho"]:  # schemcap's order; a user's own symbol keeps its own
        library.add(SymbolDef.from_dict({**data, "props": [props[key] for key in ("t", "rho", "er", "h", "tand")]}))


@cache
def standard_pins() -> dict[str, frozenset[int]]:
    """The pin numbers of each part type, from its own symbol."""
    return {s.id: frozenset(p.number for p in s.pins) for s in add_symbols(load_builtin_library())}
