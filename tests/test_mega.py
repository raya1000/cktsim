"""A capital M is mega in schematics, and milli in netlists and model files."""

import pytest
from schemcap.core.edits import set_properties
from schemcap.core.values import parse_value

from cktsim.core.analysis import simulate
from cktsim.core.mega import meg, meg_directives
from cktsim.core.spice import read_netlist
from cktsim.ui.main_window import SimulatorWindow


@pytest.mark.parametrize("text, value", [
    ("2M", 2e6), ("2Meg", 2e6), ("2MEG", 2e6), ("2meg", 2e6), ("2m", 2e-3), ("-.5M", -5e5), ("1e-3M", 1e3), ("2MHz", 2e6),
    ("2MOhm", 2e6), ("2MΩ", 2e6), ("4M7", 4.7e6), ("2mV", 2e-3), ("10MIL", 254e-6), ("10mil", 254e-6), ("3k", 3e3)])
def test_values(text, value):
    assert parse_value(meg(text)) == pytest.approx(value, rel=1e-12)
    assert meg(meg(text)) == meg(text)


@pytest.mark.parametrize("text", ["R1M", "10MQ100N", "V(1M)", "10M_x", "x.2M", "M", "1N4148M"])
def test_names_are_left_alone(text):
    assert meg(text) == text


def test_lines():
    typed = ".step R1 1M 3M 1m\n.param a={2M*b}\n* 1M\n.model d D(IS=1M\n* 1M\n+ RS=2M)\n.ac dec 5 1 1M\n+ 2M\n.include 10M.lib"
    assert meg_directives(typed) == (".step R1 1Meg 3Meg 1m\n.param a={2Meg*b}\n* 1M\n.model d D(IS=1M\n* 1M\n+ RS=2M)\n"
                                     ".ac dec 5 1 1Meg\n+ 2Meg\n.include 10M.lib")


@pytest.mark.parametrize("value, volts", [("1M", 1), ("1m", 2), ("{2M/2}", 1), ("{a}", 1), ("{0M5*2}", 1)])
def test_simulated(make, value, volts):
    circuit = make([("vdc", "V1", ["in", "0"], {"value": "2"}), ("resistor", "R1", ["in", "out"], {"value": value}),
                    ("resistor", "R2", ["out", "0"], {"value": "1Meg"})], ".op\n.param a=1M")
    assert simulate(circuit).op.voltages["out"] == pytest.approx(volts, rel=1e-6)


def test_analysis_and_step_lines(make):
    circuit = make([("vsin", "V1", ["in", "0"], {}), ("resistor", "R1", ["in", "0"], {})], ".ac dec 1 1k 1M\n.step R1 list 1m 1M")
    runs = simulate(circuit).runs
    assert [label for label, _r in runs] == ["R1=1m", "R1=1Meg"] and runs[0][1].ac.freqs[-1] == pytest.approx(1e6)


def test_netlists_and_model_files_keep_the_spice_meaning(make, tmp_path):
    netlist = read_netlist("title\nV1 in 0 1\nR1 in 0 2M\nR2 in 0 2Meg\n.op\n")
    assert [float(e.props["value"]) for e in netlist.circuit.elements if e.refdes[0] == "R"] == [2e-3, 2e6]
    (tmp_path / "maker.lib").write_text(".model mine D(IS=1N RS=500M)\n")
    results = []
    for directives, files in ((".op", ["maker.lib"]), (".op\n.model mine D(IS=1N RS=500M)", []), (".op\n.model mine D(IS=1n RS=0.5)", [])):
        circuit = make([("vdc", "V1", ["a", "0"], {"value": "1"}), ("diode", "D1", ["a", "0"], {"model": "mine"})], directives)
        circuit.model_files = files
        results.append(simulate(circuit, tmp_path).op.currents["V1"])
    assert results[0] == results[1] == pytest.approx(results[2], rel=1e-9)


def test_window_and_exported_netlist(qtbot, lib):
    win = SimulatorWindow(lib, "examples/rc_lowpass.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    part = next(c for c in win.doc.schematic.components.values() if c.refdes == "R1")
    win.doc.edit("Edit", lambda s: set_properties(s, part.id, props={"value": "2M"}))
    win.directives.text.setPlainText(".ac dec 5 1 1M\n.op")
    assert win.simulate() and win.results
    text = win._netlist_text("spice")
    assert " 2Meg\n" in text and ".ac dec 5 1 1Meg" in text
    assert win.doc.schematic.components[part.id].props["value"] == "2M"  # as typed
    r1 = next(e for e in read_netlist(text).circuit.elements if e.refdes == "R1")
    assert float(r1.props["value"]) == 2e6
