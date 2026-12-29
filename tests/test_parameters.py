"""``.param`` and expressions in schematics."""

import numpy as np
import pytest
from PySide6.QtCore import Qt
from schemcap.core.edits import set_properties
from schemcap.core.writers import get_writer

from cktsim.core.analysis import simulate
from cktsim.core.errors import SimulationError
from cktsim.core.spice import read_netlist
from cktsim.ui.main_window import SimulatorWindow


@pytest.fixture
def divider(make):
    def build(directives, value="{Ra}"):
        return make([("vdc", "V1", ["in", "0"], {"value": "5"}), ("resistor", "R1", ["in", "out"], {"value": value}),
                     ("resistor", "R2", ["out", "0"], {"value": "1k"})], directives)
    return build


@pytest.mark.parametrize("directives, value, volts", [
    (".param Ra=1k\n.op", "{Ra}", 2.5), (".PARAM ra = {2*Rb} rb=2k\n.op", "{RA}", 1),
    (".op\n* .param Ra=9k\n.param Rb=1k ; comment\n+ Rc=3k", "{Rb+Rc}", 1), (".op", "{2k*2}", 1),
])
def test_values(divider, directives, value, volts):
    assert simulate(divider(directives, value)).op.voltages["out"] == pytest.approx(volts)


@pytest.mark.parametrize("directives, words", [
    (".op\n.param Ra 1k", 'Simulation panel line 2: the parameter Ra has no "=". Write it as: .param Ra=1k'),
    (".op", "R1: there is no parameter called ra"),
    (".op\n.param Ra=Rb", "R1: parameter ra: there is no parameter called rb"),
    (".op\n.param Ra=1k\n.ac dec {n} 1 1k", "Simulation panel line 3: there is no parameter called n"),
    (".op\n.param Ra=1k Rb=1\n.step param Rc 1 2 1", "nothing in the schematic uses it"),
])
def test_errors(divider, directives, words):
    with pytest.raises(SimulationError) as failure:
        simulate(divider(directives))
    assert words in str(failure.value)


@pytest.mark.parametrize("param", ["", ".param Ra=7k\n"])  # the line may be left out: .step gives the values
def test_stepping_a_parameter(divider, param):
    r = simulate(divider(param + ".op\n.param k=2\n.step param Ra list 1k {k*2k}"))
    assert [label for label, _r in r.runs] == ["Ra=1k", "Ra=4k"]
    assert [run.op.voltages["out"] for _label, run in r.runs] == pytest.approx([2.5, 1])


def test_other_places_and_the_exported_netlist(make):
    """In a waveform, a list of points, an analysis line, a model and a drawn switch."""
    circuit = make([("vsin", "V1", ["c", "0"], {"amplitude": "{2*a}", "freq": "{f}"}),
                    ("vpwl", "V2", ["s", "0"], {"points": "0 0 {1/f} {a}"}), ("resistor", "R1", ["s", "x"], {}),
                    ("switch_v", "S1", ["x", "0", "c", "0"], {"threshold": "{a/2}", "hysteresis": "{a/4}"}),
                    ("resistor", "R2", ["s", "d"], {}), ("diode", "D1", ["d", "0"], {"model": "mine"})],
                   ".param a=1 f=1k\n.model mine D(IS={a*1n})\n.tran 1u {2/f}")
    drawn = simulate(circuit).tran
    assert drawn.times[-1] == pytest.approx(2e-3) and np.max(drawn.voltages["c"]) == pytest.approx(2, rel=1e-3)
    assert np.max(drawn.voltages["s"]) == pytest.approx(1)
    netlist = read_netlist(get_writer("spice").write(circuit))
    read = simulate(netlist.circuit).tran
    for net in ("c", "s", "d"):
        assert np.max(np.abs(np.interp(drawn.times, read.times, read.voltages[net]) - drawn.voltages[net])) < 2e-3, net


def test_window(qtbot, lib):
    win = SimulatorWindow(lib, "examples/rc_lowpass.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    part = next(c for c in win.doc.schematic.components.values() if c.refdes == "R1")
    before = win.doc.schematic
    win.doc.edit("Edit", lambda s: set_properties(s, part.id, props={"value": "{Ra}"}))
    win.directives.text.setPlainText(".op\n.param Ra 1k")
    assert not win.simulate() and 'the parameter Ra has no "="' in win.results.message.text()
    assert [i.message for i in win.run_checks()] == ['Simulation panel line 2: the parameter Ra has no "=". '
                                                     "Write it as: .param Ra=1k"]
    win.directives.text.setPlainText(".op")
    assert not win.simulate() and "R1: there is no parameter called ra" in win.results.message.text()
    assert win.issues.count() == 1 and win.issues.item(0).data(Qt.UserRole)[1] == (part.id,)
    win.directives.text.setPlainText(".op\n.param Ra=1k")
    assert win.simulate() and win.run_checks() == [] and win.issues.item(0).text().startswith("✓")
    assert win.doc.schematic is not None and win.doc.schematic.components[part.id].props["value"] == "{Ra}"
    assert before.components[part.id].props["value"] == "{Ra}"
    win.props.show_components([part.id])
    box = win.props._fields["value"]
    assert box.text() == "{Ra}" and not box.styleSheet()
    box.setText("oops")
    assert box.styleSheet()
    box.setText("{Ra}")
