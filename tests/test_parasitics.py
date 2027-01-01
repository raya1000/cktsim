"""ESR, ESL and Q of capacitors and inductors."""

import ngspice
import numpy as np
import pytest
from schemcap.core import fileio
from schemcap.core.writers import get_writer

from cktsim.core.analysis import run_ac, simulate
from cktsim.core.errors import SimulationError
from cktsim.core.spice import read_netlist
from cktsim.core.spice_out import with_ideal_lines
from cktsim.ui.main_window import SimulatorWindow

SRC = ("vsin", "V1", ["in", "0"], {"ac": "1", "amplitude": "1", "freq": "1Meg"})
R1 = ("resistor", "R1", ["in", "a"], {"value": "50"})
ALL = {"esr": "2", "esl": "20n"}


def part(kind, value, ref="X1", nets=("a", "0"), **props):
    return (kind, ref, list(nets), {"value": value, **props})


def impedance(make, row, sweep=".ac dec 7 1k 1G"):
    """Of a part from net a to ground, from the divider that it makes with R1."""
    result = run_ac(make([SRC, R1, row], sweep))
    v = result.voltages["a"]
    return 2 * np.pi * result.freqs, 50 * v / (1 - v)


@pytest.mark.parametrize("kind", ["capacitor", "capacitor_pol"])
@pytest.mark.parametrize("props, ohms, henries", [
    ({}, 0, 0), ({"esr": "0", "esl": "0"}, 0, 0), ({"esr": "2"}, 2, 0), ({"esl": "20n"}, 0, 20e-9), (ALL, 2, 20e-9),
    ({"q": "40", "fq": "1Meg"}, 1 / (2e6 * np.pi * 1e-9 * 40), 0), ({"q": "40", "fq": "1Meg", "esl": "5n"}, 1 / (2e6 * np.pi * 1e-9 * 40), 5e-9)])
def test_capacitor(make, kind, props, ohms, henries):
    w, z = impedance(make, part(kind, "1n", **props))
    np.testing.assert_allclose(z, ohms + 1j * w * henries + 1 / (1j * w * 1e-9), rtol=1e-6)


@pytest.mark.parametrize("props, ohms, henries", [
    ({}, 0, 0), (ALL, 2, 20e-9), ({"q": "40", "fq": "1Meg", "esl": "1u"}, 2e6 * np.pi * 10e-6 / 40, 1e-6)])
def test_inductor(make, props, ohms, henries):
    w, z = impedance(make, part("inductor", "10u", **props))
    np.testing.assert_allclose(z, ohms + 1j * w * (10e-6 + henries), rtol=1e-6)


@pytest.mark.parametrize("kind, value", [("capacitor", "1n"), ("inductor", "10u")])
def test_q_without_a_frequency_is_the_same_everywhere(make, kind, value):
    w, z = impedance(make, part(kind, value, q="25"))
    x = w * 10e-6 if kind == "inductor" else -1 / (w * 1e-9)
    np.testing.assert_allclose(z, np.abs(x) / 25 + 1j * x, rtol=1e-6)
    at_dc = run_ac(make([SRC, R1, part(kind, value, q="25")], ".ac lin 1 0 0")).voltages["a"][0]
    assert at_dc == pytest.approx(0 if kind == "inductor" else 1)
    results = simulate(make([SRC, R1, part(kind, value, q="25")], ".tran 2u"))
    assert any("X1" in n and "Q that has no frequency" in n for n in results.notes)


CASES = {
    "both": [SRC, R1, part("capacitor", "1n", "C1", **ALL), part("inductor", "10u", "L1", **ALL)],
    "Q": [SRC, R1, part("capacitor", "1n", "C1", q="30", fq="2Meg"), part("inductor", "10u", "L1", q="20", fq="1Meg", esl="1u")],
    "expressions": [SRC, R1, part("capacitor", "{2*Cx}", "C1", esr="{Rx}", esl="{Rx*1n}"),
                    part("inductor", "10u", "L1", q="{Rx*10}", fq="1M")],
    "coupled": [SRC, R1, part("inductor", "10u", "L1", **ALL), part("inductor", "40u", "L2", ("b", "0"), esr="3", esl="2u"),
                ("resistor", "R2", ["b", "0"], {"value": "200"}), ("coupling", "K1", [], {"inductors": "L1 L2", "k": "0.95"})],
}


@ngspice.needs_ngspice
@pytest.mark.parametrize("name", CASES)
def test_matches_the_exported_netlist_in_ngspice(make, tmp_path, name):
    circuit = make(CASES[name], ".ac dec 11 1k 1G\n.param Cx=0.5n Rx=2")
    result = simulate(circuit).ac
    for e in circuit.elements:  # as the window does before it exports
        e.props = {k: v.replace("1M", "1Meg") for k, v in e.props.items()}
    _freqs, reference = ngspice.ac(with_ideal_lines(circuit), tmp_path)
    for net, volts in reference.items():
        np.testing.assert_allclose(result.voltages[net], volts, rtol=1e-6, atol=1e-12, err_msg=net)


@ngspice.needs_ngspice
@pytest.mark.parametrize("name, end", [("both", ""), ("coupled", ""), ("start", " uic")])
def test_transient_matches_ngspice(make, tmp_path, name, end):
    start = [("resistor", "R1", ["a", "0"], {"value": "20"}), part("capacitor", "1n", "C1", ("a", "b"), ic="3", **ALL),
             part("inductor", "1u", "L1", ("b", "0"), ic="50m", esr="1")]
    circuit = make(start if name == "start" else CASES[name], f".tran 1n 3u 0 1n{end}")
    ours = simulate(circuit).tran
    times, reference = ngspice.tran(with_ideal_lines(circuit), tmp_path)
    grid = np.linspace(20e-9, 3e-6, 400)
    for net, volts in reference.items():
        np.testing.assert_allclose(np.interp(grid, ours.times, ours.voltages[net]), np.interp(grid, times, volts),
                                   atol=4e-3 * np.max(np.abs(volts)), err_msg=net)


def test_an_inductors_resistance_counts_at_dc(make):
    rows = [("vdc", "V1", ["in", "0"], {"value": "5"}), R1, part("inductor", "1m", esr="50"), part("capacitor", "1u", "C1", **ALL)]
    op = simulate(make(rows, ".op")).op
    assert op.voltages["a"] == pytest.approx(2.5) and op.currents["C1"] == pytest.approx(0)


def test_a_transistor_circuit_finds_its_bias_with_a_lossy_capacitor(make):
    rows = [("vdc", "V1", ["in", "0"], {"value": "5"}), R1, ("diode", "D1", ["a", "0"], {}), part("capacitor", "1u", "C1", **ALL)]
    plain = simulate(make([*rows[:-1], part("capacitor", "1u", "C1")], ".op")).op.voltages["a"]
    assert simulate(make(rows, ".op")).op.voltages["a"] == pytest.approx(plain, rel=1e-6)


def test_esr_can_be_stepped_from_zero(make):
    runs = simulate(make([SRC, R1, part("capacitor", "1n", "C1")], ".ac lin 1 1Meg 1Meg\n.step C1.esr list 0 50")).ac.voltages
    x = 1 / (2e6j * np.pi * 1e-9)
    assert runs["a @ C1.esr=0"][0] == pytest.approx(x / (50 + x))
    assert runs["a @ C1.esr=50"][0] == pytest.approx((50 + x) / (100 + x))


@pytest.mark.parametrize("props, words", [
    ({"esr": "1", "q": "50"}, "X1: ESR and Q are both set"), ({"esr": "-1"}, "ESR must not be negative"),
    ({"esl": "-1n"}, "ESL must not be negative"), ({"q": "0"}, "q must be greater than zero"),
    ({"q": "50", "fq": "0"}, "fq must be greater than zero")])
@pytest.mark.parametrize("kind", ["capacitor", "inductor"])
def test_errors(make, kind, props, words):
    with pytest.raises(SimulationError, match=words):
        run_ac(make([SRC, R1, part(kind, "1u", **props)]))


def test_exported_lines(make):
    def lines(*rows):
        return get_writer("spice").write(with_ideal_lines(make([SRC, *rows]))).splitlines()

    assert "C1 a 0 1n" in lines(part("capacitor", "1n", "C1"))
    assert "C1 a 0 1n" in lines(part("capacitor", "1n", "C1", esr="0", esl="0"))
    found = lines(part("capacitor", "1n", "C1", ic="2", **ALL))
    assert [ln for ln in found if "C1" in ln] == ["C1 a C1_1 1n IC=2", "RC1_esr C1_1 C1_2 2", "LC1_esl C1_2 0 20n"]
    found = lines(part("inductor", "1u", "L1", q="50"))
    assert "L1 a 0 1u" in found and any("same Q at every frequency" in ln for ln in found)


def test_netlist_with_rser_and_lser(tmp_path):
    path = tmp_path / "t.cir"
    path.write_text("title\nV1 in 0 AC 1\nR1 in a 50\nC1 a 0 1n Rser=4 Lser=40n m=2\nL1 a 0 10u Rser=3\n.ac dec 5 1k 1G\n.end\n")
    netlist = read_netlist(path.read_text(), path.parent)
    result = simulate(netlist.circuit).ac
    w = 2 * np.pi * result.freqs
    z = 1 / (1 / (2 + 20e-9j * w + 1 / (2e-9j * w)) + 1 / (3 + 10e-6j * w))
    np.testing.assert_allclose(result.voltages["a"], z / (50 + z), rtol=1e-6)


@pytest.mark.parametrize("example", ["coupled_inductors", "lowpass_s_parameters", "rectifier"])
def test_parts_in_schematics_made_before_get_the_settings(lib, example):
    sch, warnings = fileio.load(f"examples/{example}.schx", lib)
    symbols = [lib.get(c.symbol_id) for c in sch.components.values()]
    reactive = [s for s in symbols if s.base_id in ("capacitor", "capacitor_pol", "inductor")]
    assert reactive and not warnings
    assert all([p.key for p in s.props] == ["value", "ic", "esr", "esl", "q", "fq", "file"] and not s.is_kept_copy for s in reactive)


def test_typed_on_a_drawn_capacitor(qtbot, lib):
    win = SimulatorWindow(lib, "examples/rc_lowpass.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    cid = next(c.id for c in win.doc.schematic.components.values() if c.symbol_id == "capacitor")
    win.props.show_components([cid])
    for key, text in {"esr": "100", "esl": "1u"}.items():
        win.props._fields[key].setText(text)
        win.props._fields[key].editingFinished.emit()
    assert win.simulate(), win.results.message.text()
    assert "_esr" in win._netlist_text("spice") and "_esl" in win._netlist_text("spice")
    result = win.results.results.ac
    assert abs(result.voltages["OUT"][-1]) > 0.05  # the capacitor alone would leave less
