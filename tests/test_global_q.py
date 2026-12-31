"""The .globalq line: one Q for all capacitors or all inductors."""

import ngspice
import numpy as np
import pytest
from schemcap.core.netlist import build_circuit
from schemcap.core.symbols import load_builtin_library
from test_blocks import Sheet, add_block, between_ports

from cktsim.core.analysis import run_ac, simulate
from cktsim.core.blocks import with_subcircuits
from cktsim.core.directives import problem
from cktsim.core.errors import SimulationError
from cktsim.core.spice import read_netlist
from cktsim.core.spice_out import with_ideal_lines
from cktsim.library import add_symbols
from cktsim.ui.main_window import SimulatorWindow

SRC = ("vsin", "V1", ["in", "0"], {"ac": "1"})
BOTH = ".globalq C 200 10Meg\n.globalq l 50 1Meg"
W1, W10 = 2e6 * np.pi, 2e7 * np.pi


def rows(c1=None, l1=None):
    return [SRC, ("resistor", "R1", ["in", "a"], {"value": "50"}), ("inductor", "L1", ["a", "b"], {"value": "1u", **(l1 or {})}),
            ("capacitor", "C1", ["b", "0"], {"value": "1n", **(c1 or {})}), ("capacitor_pol", "C2", ["a", "0"], {"value": "2n"})]


def expected(freqs, rc1, rl, rc2, esl=0.0):
    w = 2 * np.pi * freqs
    arm = 1 / (rl + 1j * w * 1e-6 + rc1 + 1j * w * esl + 1 / (1j * w * 1e-9))
    y = arm + 1 / (rc2 + 1 / (1j * w * 2e-9))
    return 1 / (1 + 50 * y)


@pytest.mark.parametrize("c1, l1, esl, rc1, rl", [
    ({}, {}, 0, 1 / (W10 * 1e-9 * 200), W1 * 1e-6 / 50),
    ({"esr": "3"}, {"esr": "0"}, 0, 3, 0),  # the part's own value comes first, also zero
    ({"q": "10", "fq": "1Meg"}, {"q": "20", "fq": "2Meg"}, 0, 1 / (W1 * 1e-9 * 10), 2 * W1 * 1e-6 / 20),
    ({"esl": "5n"}, {}, 5e-9, 1 / (W10 * 1e-9 * 200), W1 * 1e-6 / 50)])
def test_parts_without_their_own_loss_get_it(make, c1, l1, esl, rc1, rl):
    result = run_ac(make(rows(c1, l1), f".ac dec 7 10k 100Meg\n{BOTH}"))
    np.testing.assert_allclose(result.voltages["a"], expected(result.freqs, rc1, rl, 1 / (W10 * 2e-9 * 200), esl), rtol=1e-7)


def test_only_the_named_kind(make):
    result = run_ac(make(rows(), ".ac dec 7 10k 100Meg\n.globalq L 50 1Meg"))
    np.testing.assert_allclose(result.voltages["a"], expected(result.freqs, 0, W1 * 1e-6 / 50, 0), rtol=1e-7)


def test_stepped_as_a_parameter_and_one_part_apart(make):
    volts = simulate(make(rows(), ".ac lin 1 5Meg 5Meg\n.globalq L {QL} 1M\n.step param QL list 10 50")).ac.voltages
    for q in (10, 50):
        assert volts[f"a @ QL={q}"][0] == pytest.approx(expected(np.array(5e6), 0, W1 * 1e-6 / q, 0), rel=1e-7)


@ngspice.needs_ngspice
def test_export_matches_ngspice(make, tmp_path):
    circuit = make(rows({"esl": "5n"}), ".ac dec 11 10k 100Meg\n.param QC=200\n.globalq C {QC} 10Meg\n.globalq L 50 1Meg")
    written = with_ideal_lines(circuit)
    assert not any(ln.startswith(".globalq") for ln in written.directives.splitlines())
    _freqs, reference = ngspice.ac(written, tmp_path)
    ours = simulate(circuit).ac.voltages
    for net, volts in reference.items():
        np.testing.assert_allclose(ours[net], volts, rtol=1e-6, err_msg=net)


def test_in_a_netlist(tmp_path):
    text = ("t\nV1 in 0 AC 1\nR1 in a 50\nL1 a b 1u\nC1 b 0 1n Rser=3\nC2 a 0 2n\n" + BOTH + "\n.ac dec 7 10k 100Meg\n.end\n")
    result = simulate(read_netlist(text).circuit).ac
    np.testing.assert_allclose(result.voltages["a"], expected(result.freqs, 3, W1 * 1e-6 / 50, 1 / (W10 * 2e-9 * 200)), rtol=1e-7)


@pytest.mark.parametrize("line, words", [
    (".globalq C 200", "Could not read"), (".globalq R 200 1Meg", "Could not read"), (".globalq C 0 1Meg", "Q must be"),
    (".globalq L 50 x", "frequency must be")])
def test_mistakes(make, line, words):
    assert words in problem(line)
    with pytest.raises(SimulationError, match=words):
        simulate(make(rows(), f".op\n{line}"))
    with pytest.raises(SimulationError, match="more than one .globalq C"):
        simulate(make(rows(), ".op\n.globalq C 1 1\n.globalq c 2 1"))


@ngspice.needs_ngspice
def test_parts_inside_blocks(tmp_path):
    """A block in a block, simulated here and exported to ngspice, with the Q as a parameter of the outer circuit."""
    lib = add_symbols(load_builtin_library())
    tank = Sheet(lib)
    tank.across(tank.put("inductor", 0, 0, value="1u"), "A", "B")
    tank.across(tank.put("capacitor", 200, 0, value="1n"), "B", "0")
    tank.across(tank.put("resistor", 400, 0, value="1k"), "B", "0")
    add_block(lib, tank, "Tank")
    outer = Sheet(lib)
    placed = outer.put("tank", 0, 0)
    for pin in lib.get("tank").pins:
        outer.put("netlabel", *outer.pin(placed, pin.number), net=f"P{pin.number}")
    outer.across(outer.put("resistor", 200, 200, value="1"), "P1", "P2")
    add_block(lib, outer, "Outer")

    def circuit(lines):
        return build_circuit(between_ports(lib, "outer", directives=".ac dec 9 100k 100Meg" + lines).sch, lib)

    lossy = circuit("\n.param Qx=5\n.globalq C {Qx} 10Meg\n.globalq L {Qx} 1Meg")
    ours, ideal = simulate(lossy).ac.voltages, simulate(circuit("")).ac.voltages
    assert np.max(np.abs(ours["n1"] - ideal["n1"])) > 1e-3
    _f, theirs = ngspice.ac(with_subcircuits(with_ideal_lines(lossy)), tmp_path)
    for net, volts in theirs.items():
        if net in ("n0", "n1"):
            np.testing.assert_allclose(ours[net], volts, rtol=1e-6, err_msg=net)


def test_placed_on_a_schematic(qtbot, lib):
    win = SimulatorWindow(lib, "examples/rc_lowpass.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    win.simulate()
    before = win.results.results.ac.voltages["OUT"]
    win.doc.edit("Add", lambda s: win.placed_directives._place(s, 0, 300, ".globalq C 2 1k"))
    assert win.simulate() and win.run_checks() == [], win.results.message.text()
    assert not np.allclose(win.results.results.ac.voltages["OUT"], before)
    text = win._netlist_text("spice")
    assert "RC1_esr" in text and "\n* in the parts above: .globalq C 2 1k" in text
