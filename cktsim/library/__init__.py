"""Data files: the symbols added to schemcap's library, and the default device models."""

from __future__ import annotations

import json
from pathlib import Path

from schemcap.core.symbols import SymbolDef, SymbolLibrary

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
    return library
