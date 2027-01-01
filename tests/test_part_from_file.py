"""Resistors, inductors and capacitors that a Touchstone file describes."""

from pathlib import Path

import ngspice
import numpy as np
import pytest
from schemcap.core import fileio
from schemcap.core.edits import place_component
from schemcap.core.netlist import build_circuit
from schemcap.core.values import parse_value
from schemcap.core.writers import get_writer

from cktsim.core.analysis import simulate
from cktsim.core.bom import bill
from cktsim.core.directives import collected
from cktsim.core.errors import SimulationError
from cktsim.core.spice_out import with_ideal_lines
from cktsim.core.touchstone import touchstone
from cktsim.ui import touchstone_file
from cktsim.ui.main_window import SimulatorWindow

KINDS = {"R": "resistor", "L": "inductor", "C": "capacitor"}


def port(n, net):
    return ("rfport", f"P{n}", [net, "0"], {"num": str(n), "z0": "50"})


def real_part(kind, value, a="a", b="b", pads=True):
    """What a file is made from: the part with its parasitics."""
    if kind == "C":
        rows = [("capacitor", "Cx", [a, b], {"value": value, "esr": "50m", "esl": "0.5n"})]
    elif kind == "L":
        rows = [("inductor", "Lx", [a, b], {"value": value, "esr": "0.5"}), ("capacitor", "Cx", [a, b], {"value": "0.3p"}),
                ("resistor", "Rx", [a, b], {"value": "50k"})]
    else:
        rows = [("resistor", "Rx", [a, "m"], {"value": value}), ("inductor", "Lx", ["m", b], {"value": "0.5n"})]
    return rows + [("capacitor", f"Cp{n}", [net, "0"], {"value": "0.1p"}) for n, net in ((1, a), (2, b)) if pads]


def file_of(make, folder, kind, value, form, sweep=".ac dec 40 1Meg 3G"):
    """Saves the part's file. ``form`` is s1p, s2p, or shunt for a .s2p file with the part from the line to ground."""
    if form == "s2p":
        rows = [port(1, "a"), port(2, "b"), *real_part(kind, value)]
    else:
        rows = [port(1, "a"), *([port(2, "a")] if form == "shunt" else []), *real_part(kind, value, b="0", pads=False)]
    path = folder / f"part.{'s1p' if form == 's1p' else 's2p'}"
    path.write_text(touchstone(simulate(make(rows, sweep)).s))
    return path.name


def around(time):
    pulse = {"v1": "1", "v2": "3", "td": f"{time / 5}", "tr": f"{time / 20}", "tf": f"{time / 20}", "pw": "1", "per": "2", "ac": "1"}
    return [("vpulse", "V1", ["in", "0"], pulse), ("resistor", "Rs", ["in", "a"], {"value": "50"}), ("resistor", "RL", ["b", "0"], {"value": "50"})]


PARTS = [("C", "4p", 20e-9), ("C", "100p", 20e-9), ("C", "100n", 10e-6), ("C", "10u", 1e-3), ("L", "20n", 20e-9), ("L", "1u", 50e-9),
         ("L", "100u", 1e-6), ("R", "50", 20e-9), ("R", "10m", 20e-9), ("R", "100k", 20e-9)]


@pytest.mark.parametrize("form", ["s2p", "s1p", "shunt"])
@pytest.mark.parametrize("kind, value, time", PARTS)
def test_works_as_the_part_that_the_file_came_from(make, tmp_path, kind, value, time, form):
    """In every analysis, and far below the file's first frequency too."""
    name = file_of(make, tmp_path, kind, value, form)
    lines = f".ac dec 10 1k 3G\n.op\n.tran {time / 100} {4 * time}"
    right = simulate(make(around(time) + real_part(kind, value, pads=form == "s2p"), lines))
    got = simulate(make([*around(time), (KINDS[kind], "X1", ["a", "b"], {"value": value, "file": name})], lines), tmp_path)
    for net in "ab":
        np.testing.assert_allclose(got.ac.voltages[net], right.ac.voltages[net], atol=5e-4)
        assert got.op.voltages[net] == pytest.approx(right.op.voltages[net], abs=5e-4)
        np.testing.assert_allclose(got.tran.voltages[net], np.interp(got.tran.times, right.tran.times, right.tran.voltages[net]), atol=4e-3)
    assert any("from a line to ground" in n for n in got.notes) == (form == "shunt")
    assert any("starts at 1 MHz. Below that the part is taken as" in n for n in got.notes)


@pytest.mark.parametrize("kind, value, time", [("L", "1u", 50e-9), ("L", "100n", 20e-9), ("C", "100p", 20e-9), ("C", "10n", 2e-6)])
def test_a_sweep_with_equal_steps(make, tmp_path, kind, value, time):
    """Its first points are an octave and more apart, where the part changes most."""
    name = file_of(make, tmp_path, kind, value, "s2p", ".ac lin 201 1Meg 3G")
    lines = f".ac dec 20 100k 3G\n.tran {time / 100} {4 * time}"
    right = simulate(make(around(time) + real_part(kind, value), lines))
    got = simulate(make([*around(time), (KINDS[kind], "X1", ["a", "b"], {"value": value, "file": name})], lines), tmp_path)
    np.testing.assert_allclose(got.ac.voltages["b"], right.ac.voltages["b"], atol=3e-3)
    np.testing.assert_allclose(got.tran.voltages["b"], np.interp(got.tran.times, right.tran.times, right.tran.voltages["b"]), atol=5e-3)


@pytest.mark.parametrize("kind", KINDS)
def test_same_as_the_s_parameter_part_within_the_file(make, tmp_path, kind):
    name = file_of(make, tmp_path, kind, "30p" if kind == "C" else "30n" if kind == "L" else "30", "s2p")
    ends = [port(1, "a"), port(2, "b")]
    ours = simulate(make([*ends, (KINDS[kind], "X1", ["a", "b"], {"value": "1", "file": name})], ".ac dec 9 2Meg 3G"), tmp_path).s
    other = simulate(make([*ends, ("sparam2", "SP1", ["a", "b", "0"], {"file": name})], ".ac dec 9 2Meg 3G"), tmp_path).s
    np.testing.assert_allclose(ours.values, other.values, atol=1e-5)


def test_a_capacitor_to_ground_and_a_transistors_bias(make, tmp_path):
    """Coupling and bypass capacitors with a file block DC, as those without one do."""
    name = file_of(make, tmp_path, "C", "10u", "s2p")

    def stage(setting):
        return make([("vdc", "V1", ["vcc", "0"], {"value": "12"}), ("vsin", "V2", ["in", "0"], {"ac": "1", "amplitude": "1m", "freq": "10k"}),
                     ("resistor", "R1", ["vcc", "b"], {"value": "47k"}), ("resistor", "R2", ["b", "0"], {"value": "10k"}),
                     ("resistor", "R3", ["vcc", "c"], {"value": "4.7k"}), ("resistor", "R4", ["e", "0"], {"value": "1k"}),
                     ("npn", "Q1", ["c", "b", "e"], {"model": "2N3904"}), ("capacitor", "C1", ["in", "b"], {"value": "10u", **setting}),
                     ("capacitor_pol", "C2", ["e", "0"], {"value": "10u", **setting})], ".op\n.ac dec 5 100 1Meg")
    plain, got = simulate(stage({})), simulate(stage({"file": name}), tmp_path)
    for net, volts in plain.op.voltages.items():
        assert got.op.voltages[net] == pytest.approx(volts, abs=1e-5)
    np.testing.assert_allclose(got.ac.voltages["c"], plain.ac.voltages["c"], rtol=0.01)


def test_a_file_that_starts_above_the_self_resonance_uses_the_value(make, tmp_path):
    name = file_of(make, tmp_path, "C", "100n", "s2p", ".ac dec 40 100Meg 3G")
    got = simulate(make([*around(1e-5), ("capacitor", "C1", ["a", "b"], {"value": "100n", "file": name})], ".ac dec 10 1k 3G"), tmp_path)
    right = simulate(make(around(1e-5) + real_part("C", "100n"), ".ac dec 10 1k 3G"))
    np.testing.assert_allclose(got.ac.voltages["b"], right.ac.voltages["b"], atol=1e-3)
    (note,) = got.notes
    assert "100 nF (the part's own value)" in note


def test_an_initial_voltage(make, tmp_path):
    name = file_of(make, tmp_path, "C", "100n", "s1p")
    rows = [("resistor", "R1", ["a", "0"], {"value": "100"}), ("capacitor", "C1", ["a", "0"], {"value": "100n", "ic": "5", "file": name})]
    got = simulate(make(rows, ".tran 100n 20u uic"), tmp_path).tran
    late = got.times > 100e-9
    np.testing.assert_allclose(got.voltages["a"][late], 5 * np.exp(-got.times[late] / 1e-5), atol=0.02)


def test_a_file_with_0_hz_and_one_without_an_impedance(make, tmp_path):
    name = file_of(make, tmp_path, "L", "1u", "s2p", ".ac lin 301 0 300Meg")
    got = simulate(make([*around(1e-7), ("inductor", "L1", ["a", "b"], {"file": name})], ".op"), tmp_path)
    assert got.op.voltages["b"] == pytest.approx(50 / 100.5, rel=1e-4) and got.notes == []
    (tmp_path / "x.s1p").write_text("# MHz S MA\n1 0 0\n2 0 0\n")
    got = simulate(make([*around(1e-7), ("resistor", "R1", ["a", "b"], {"file": "x.s1p"})], ".op"), tmp_path)
    assert got.op.voltages["b"] == pytest.approx(1 / 3)


def test_settings_that_the_file_replaces(make, tmp_path):
    name = file_of(make, tmp_path, "L", "1u", "s2p")
    part = ("inductor", "L1", ["a", "b"], {"value": "1u", "file": name, "esr": "5", "ic": "1m"})
    got = simulate(make([*around(1e-7), part], ".ac lin 1 10Meg 10Meg"), tmp_path)
    assert "L1: ESR and the initial current are not used, because the part has a Touchstone file." in got.notes
    plain = simulate(make([*around(1e-7), (*part[:3], {"value": "1u", "file": name})], ".ac lin 1 10Meg 10Meg\n.globalq L 5 10Meg"), tmp_path)
    assert plain.ac.voltages["b"] == pytest.approx(got.ac.voltages["b"]) and plain.notes == []


def test_what_cannot_be_simulated(make, tmp_path):
    (tmp_path / "x.s3p").write_text("")
    for name, said in (("x.s3p", "R1: x.s3p has the data of 3 ports. A part with two pins"), ("none.s2p", "R1: could not read"),
                       ("none.ts", "R1: could not read")):
        with pytest.raises(SimulationError, match=said):
            simulate(make([*around(1e-7), ("resistor", "R1", ["a", "b"], {"file": name})], ".op"), tmp_path)
    name = file_of(make, tmp_path, "L", "1u", "s2p")
    rows = [*around(1e-7), ("inductor", "L1", ["a", "b"], {"file": name}), ("inductor", "L2", ["b", "0"], {}),
            ("coupling", "K1", [], {"inductors": "L1 L2", "k": "0.5"})]
    with pytest.raises(SimulationError, match="K1: L1 has a Touchstone file"):
        simulate(make(rows, ".op"), tmp_path)


def test_a_version_2_file_says_how_many_ports(make, tmp_path):
    (tmp_path / "x.ts").write_text("[Version] 2.0\n# MHz S RI R 50\n[Number of Ports] 1\n[Network Data]\n1 0.5 0\n2 0.5 0\n[End]\n")
    got = simulate(make([*around(1e-7), ("resistor", "R1", ["a", "b"], {"file": "x.ts"})], ".op"), tmp_path)
    assert got.op.voltages["b"] == pytest.approx(50 / 250)


@ngspice.needs_ngspice
def test_an_exported_netlist_has_the_plain_value(make, tmp_path):
    rows = [("vsin", "V1", ["a", "0"], {"ac": "1"}), ("resistor", "RL", ["b", "0"], {"value": "50"}),
            ("resistor", "R1", ["a", "m"], {"value": "10", "file": "r.s2p"}),
            ("capacitor", "C1", ["m", "b"], {"value": "1n", "ic": "2", "file": "c.s2p"})]
    circuit = with_ideal_lines(make(rows, ".ac dec 5 1k 1G"))
    text = get_writer("spice").write(circuit).splitlines()
    assert "R1 a m 10" in text and "C1 m b 1n IC=2" in text and sum("SPICE cannot read its Touchstone file" in ln for ln in text) == 2
    _freqs, reference = ngspice.ac(circuit, tmp_path)
    plain = simulate(make([(*r[:3], {**r[3], "file": ""}) for r in rows], ".ac dec 5 1k 1G")).ac
    np.testing.assert_allclose(plain.voltages["b"], reference["b"], rtol=1e-5)


def test_bill_of_materials_names_the_file(lib):
    sch, _ = fileio.load("examples/lowpass_from_files.schx", lib)
    found = {row.value: row.refs for row in bill(sch, lib).rows}
    assert found["128.8nH, file=coil_129nH.s2p"] == ["L1", "L2"]


# -- in the window -----------------------------------------------------------------------------
def test_example(qtbot, lib):
    win = SimulatorWindow(lib, "examples/lowpass_from_files.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    assert win.simulate(), win.results.message.text()
    sch, _ = fileio.load("examples/lowpass_from_files.schx", lib)
    s = simulate(build_circuit(collected(sch, lib), lib), Path("examples")).s
    loss = -20 * np.log10(np.abs(s.values[:, 1, 0]))
    assert loss[s.freqs < 80e6].max() < 1 and loss[np.argmin(np.abs(s.freqs - 300e6))] > 40


def test_choosing_the_file(qtbot, lib, monkeypatch, tmp_path):
    win = SimulatorWindow(lib, offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    win.doc.path = str(tmp_path / "drawing.schx")
    (tmp_path / "mine.s1p").write_text("")
    asked = []
    monkeypatch.setattr(touchstone_file.QFileDialog, "getOpenFileName", lambda *args: (asked.append(args), (str(tmp_path / "mine.s1p"), ""))[1])
    for n, sid in enumerate(("resistor", "capacitor", "capacitor_pol", "inductor")):
        part = place_component(win.doc.schematic, win.library, sid, 100 * n, 100)
        assert part.props["file"] == ""
        win.props.show_components([part.id])
        [b for b in win.props.findChildren(touchstone_file.QPushButton) if b.text() == "Choose File…"][-1].click()
        assert win.doc.schematic.components[part.id].props["file"] == "mine.s1p"
        assert "1 or 2 ports" in asked[-1][3] and "*.s1p" in asked[-1][3] and "*.s2p" in asked[-1][3]


def test_parts_without_a_file_are_as_before(make):
    rows = [*around(1e-7), ("resistor", "R1", ["a", "m"], {"value": "10", "file": " "}), ("capacitor", "C1", ["m", "b"], {"value": "1n"})]
    got = simulate(make(rows, ".ac dec 5 1Meg 100Meg"))
    w = 2 * np.pi * got.ac.freqs
    np.testing.assert_allclose(got.ac.voltages["b"], 50 / (110 + 1 / (1j * w * parse_value("1n"))), rtol=1e-9)
    assert got.notes == []
