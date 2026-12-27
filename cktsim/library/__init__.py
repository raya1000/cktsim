"""Symbols this simulator adds to schemcap's library."""

from __future__ import annotations

from pathlib import Path

from schemcap.core.symbols import SymbolLibrary

FOLDER = Path(__file__).resolve().parent


def add_symbols(library: SymbolLibrary) -> SymbolLibrary:
    """Add them to ``library``; a user's own symbol with the same id wins."""
    for path in sorted(FOLDER.glob("*.json")):
        if path.stem not in library:
            library.load_file(path)
            library.paths.pop(path.stem, None)  # so the editor does not offer it as one of the user's own files
    return library
