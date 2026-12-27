import os

import pytest
from schemcap.core.netlist import Circuit, Element, Net
from schemcap.core.symbols import load_builtin_library

from cktsim.library import add_symbols

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="session")
def lib():
    return add_symbols(load_builtin_library())


@pytest.fixture
def make(lib):
    """Build a Circuit from (type, refdes, [nets], {props}) rows, without drawing it."""
    def build(rows, directives=".ac dec 10 1 1Meg"):
        elements = []
        for kind, ref, nets, props in rows:
            sym = lib.get(kind)
            pins = [(p.number, p.name, net) for p, net in zip(sym.pins, nets, strict=True)]
            elements.append(Element(ref, ref, kind, sym.ref_prefix, pins, {**sym.default_props(), **props}, sym.netlist))
        names = {net for _k, _r, nets, _p in rows for net in nets}
        return Circuit("test", elements, {n: Net(n) for n in names}, directives)
    return build
