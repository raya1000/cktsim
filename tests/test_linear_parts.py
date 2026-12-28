"""Every linear part against ngspice, or against a formula where it has no SPICE line."""

import ngspice
import numpy as np
import pytest
from schemcap.core import fileio
from schemcap.core.netlist import build_circuit

from cktsim.core.analysis import ACSweep, run_ac
from cktsim.core.errors import SimulationError

SRC = ("vsin", "V1", ["in", "0"], {"ac": "1"})


def r(ref, a, b, value):
    return ("resistor", ref, [a, b], {"value": value})


COILS = [("inductor", "L1", ["a", "0"], {"value": "1m"}), ("inductor", "L2", ["b", "0"], {"value": "4m"}),
         ("inductor", "L3", ["0", "c"], {"value": "2m"})]
CIRCUITS = {
    "potentiometer": [SRC, ("potentiometer", "RV1", ["in", "0", "w"], {"r_top": "3k", "r_bottom": "7k"}), r("R1", "w", "0", "10k")],
    "switch closed": [SRC, ("switch", "S1", ["in", "a"], {"ron": "5"}), r("R1", "a", "0", "10")],
    "switch open": [SRC, ("switch", "S1", ["in", "a"], {"state": "open", "roff": "1Meg"}), r("R1", "a", "0", "1Meg")],
    "crystal": [SRC, ("crystal", "Y1", ["in", "a"], {}), r("R1", "a", "0", "50")],
    "rfport": [("rfport", "P1", ["a", "0"], {"ac": "2"}), r("R1", "a", "0", "100"), ("capacitor", "C1", ["a", "0"], {"value": "10p"})],
    "vcvs": [SRC, ("vcvs", "E1", ["a", "b", "in", "0"], {"gain": "3"}), r("R1", "a", "0", "1k"), r("R2", "b", "0", "2k")],
    "vccs": [SRC, ("vccs", "G1", ["a", "b", "in", "0"], {"gm": "2m"}), r("R1", "a", "0", "1k"), r("R2", "b", "0", "2k")],
    "ccvs": [SRC, r("R3", "in", "c", "1k"), ("ccvs", "H1", ["a", "b", "c", "0"], {"transres": "500"}), r("R1", "a", "0", "1k"), r("R2", "b", "0", "2k")],
    "cccs": [SRC, r("R3", "in", "c", "1k"), ("cccs", "F1", ["a", "b", "c", "0"], {"gain": "4"}), r("R1", "a", "0", "1k"), r("R2", "b", "0", "2k")],
    "op-amp": [SRC, r("R1", "in", "n", "1k"), r("R2", "n", "out", "10k"), ("capacitor", "C1", ["n", "out"], {"value": "10n"}),
               ("opamp", "U1", ["0", "n", "out"], {})],
    "op-amp differential": [SRC, r("R1", "in", "p", "1k"), r("R2", "0", "n", "1k"), r("R3", "p", "m", "5k"), r("R4", "n", "q", "5k"),
                            ("opamp_diff", "U1", ["p", "n", "q", "m"], {})],
    "transformer": [SRC, r("R1", "in", "a", "50"), ("transformer", "T1", ["a", "0", "b", "0"], {}), r("R2", "b", "0", "50")],
    "coupling": [SRC, r("R1", "in", "a", "50"), *COILS, r("R2", "b", "0", "200"), r("R3", "c", "0", "100"),
                 ("coupling", "K1", [], {"inductors": "L1 L2", "k": "0.9"}), ("coupling", "K2", [], {"inductors": "l3, L1", "k": "-0.8"}),
                 ("coupling", "K3", [], {"inductors": "L2 L3", "k": "-0.7"})],
    "tline": [SRC, r("R1", "in", "a", "50"), ("tline", "TL1", ["a", "0", "b", "0"], {"z0": "75", "td": "1.3n"}), r("R2", "b", "0", "20")],
    "stubs": [SRC, r("R1", "in", "a", "50"), ("stub_open", "TL1", ["a"], {"td": "0.7n"}), ("stub_short", "TL2", ["a"], {"td": "1.1n", "z0": "30"})],
}
SWEEPS = {**dict.fromkeys(("tline", "stubs", "rfport"), ".ac dec 23 10Meg 3G"), "crystal": ".ac lin 401 9.95Meg 10.15Meg"}


def true_open(deck: str) -> str:
    """schemcap's SPICE line ends an open stub in 1 GOhm, which shows up (3e-6) near resonance."""
    return deck.replace("_o 0 1G\n", "_o 0 1e18\n").replace("l3, L1", "L3 L1")


@ngspice.needs_ngspice
@pytest.mark.parametrize("name", CIRCUITS)
def test_matches_ngspice(make, tmp_path, name):
    circuit = make(CIRCUITS[name], SWEEPS.get(name, ".ac dec 23 10 10Meg"))
    freqs, reference = ngspice.ac(circuit, tmp_path, true_open)
    result = run_ac(circuit)
    np.testing.assert_allclose(result.freqs, freqs, rtol=1e-9)
    for net, volts in reference.items():
        # atol: nets that ought to be zero, such as an op-amp's virtual ground
        np.testing.assert_allclose(result.voltages[net], volts, rtol=1e-6, atol=1e-9, err_msg=net)


def at(circuit, freq):
    res = run_ac(circuit, ACSweep("lin", 1, freq, freq))
    return {k: v[0] for k, v in res.voltages.items()}, {k: v[0] for k, v in res.currents.items()}


def test_quarter_wave_example_is_matched(lib):
    sch, _ = fileio.load("examples/quarter_wave.schx", lib)
    circuit = build_circuit(sch, lib)
    volts, amps = at(circuit, 1e9)
    port = next(e for e in circuit.elements if e.symbol_id == "rfport")
    zin = volts[port.net_of(1)] / -amps[port.refdes]
    assert zin == pytest.approx(70.7**2 / 100, rel=1e-9)


def test_half_wave_line_repeats_its_load(make):
    line = ("tline", "TL1", ["in", "0", "b", "0"], {"z0": "75", "td": "1n"})
    for freq in (0.0, 0.5e9, 1e9, 5e9):
        _v, amps = at(make([SRC, line, r("R1", "b", "0", "20")]), freq)
        assert 1 / -amps["V1"] == pytest.approx(20, rel=1e-9)


def test_inverting_op_amp_gain(make):
    volts, _ = at(make([SRC, r("R1", "in", "n", "1k"), r("R2", "n", "out", "10k"), ("opamp", "U1", ["0", "n", "out"], {})]), 1e3)
    assert volts["out"] == pytest.approx(-10 / (1 + 11 / 1e6), rel=1e-9)


def test_ideal_transformer(make):
    volts, amps = at(make([SRC, r("R1", "in", "a", "50"), ("ideal_xfmr", "T1", ["a", "0", "b", "0"], {"n": "3"}), r("R2", "b", "0", "450")]), 1e6)
    assert volts["a"] == pytest.approx(0.5) and volts["b"] == pytest.approx(1.5)
    assert -amps["V1"] == pytest.approx(0.01)


def test_coupled_lines_as_a_directional_coupler(make):
    """At a quarter wave, a pair matched with Z0 = sqrt(Ze Zo) couples C = (Ze - Zo) / (Ze + Zo)."""
    ze, zo = 80.0, 31.25
    c = (ze - zo) / (ze + zo)
    rows = [("vsin", "V1", ["s", "0"], {"ac": "2"}), r("R1", "s", "p1", "50"),
            ("coupled_lines", "TL1", ["p1", "p2", "p3", "p4"], {"z0e": str(ze), "z0o": str(zo)}),
            r("R2", "p2", "0", "50"), r("R3", "p3", "0", "50"), r("R4", "p4", "0", "50")]
    for freq in (0.4e9, 1e9, 2.3e9):
        volts, _ = at(make(rows), freq)
        th = np.pi / 2 * freq / 1e9
        den = np.sqrt(1 - c**2) * np.cos(th) + 1j * np.sin(th)
        assert volts["p1"] == pytest.approx(1, rel=1e-9)
        assert volts["p3"] == pytest.approx(1j * c * np.sin(th) / den, rel=1e-9)
        assert volts["p2"] == pytest.approx(np.sqrt(1 - c**2) / den, rel=1e-9)
        assert abs(volts["p4"]) < 1e-9


def test_gyrator_needs_no_other_path_to_ground(make):
    """Two transconductances turn a capacitor into an inductor of C / gm^2."""
    rows = [SRC, r("R1", "in", "a", "1k"), ("vccs", "G1", ["0", "b", "a", "0"], {"gm": "1m"}),
            ("vccs", "G2", ["a", "0", "b", "0"], {"gm": "1m"}), ("capacitor", "C1", ["b", "0"], {"value": "1n"})]
    volts, _ = at(make(rows), 1e5)
    z = 2j * np.pi * 1e5 * 1e-9 / 1e-6
    assert volts["a"] == pytest.approx(z / (z + 1e3), rel=1e-9)


@pytest.mark.parametrize("rows, words", [
    ([SRC, ("transformer", "T1", ["in", "0", "x", "y"], {}), r("R1", "x", "y", "50")], "no path to ground: x, y"),
    ([SRC, ("opamp", "U1", ["float", "in", "out"], {})], "no path to ground: float"),
    ([SRC, *COILS, ("coupling", "K1", [], {"inductors": "L1 L9"})], "no inductor called L9"),
    ([SRC, *COILS, ("coupling", "K1", [], {"inductors": "L1"})], "two or more"),
    ([SRC, *COILS, ("coupling", "K1", [], {"inductors": "L1 L2", "k": "1.2"})], "No real set"),
    ([SRC, *COILS, ("coupling", "K1", [], {"k": "0.9"}), ("coupling", "K2", [], {"inductors": "L2 L3", "k": "0.9"})], "No real set"),
    ([SRC, *COILS, ("coupling", "K1", [], {}), ("coupling", "K2", [], {"inductors": "L2 L1"})], "already coupled"),
    ([SRC, ("tline", "TL1", ["in", "0", "b", "0"], {"z0": "0"}), r("R1", "b", "0", "50")], "greater than zero"),
])
def test_errors(make, rows, words):
    with pytest.raises(SimulationError, match=words):
        at(make(rows), 1e3)


def test_a_custom_copy_simulates_and_other_pins_are_explained(make, lib):
    from schemcap.core.symbols import SymbolDef, SymbolLibrary, custom_copy

    from cktsim.core.analysis import run_ac
    from cktsim.core.errors import SimulationError

    circuit = make([("vsin", "V1", ["IN", "0"], {"ac": "1"}), ("resistor", "R1", ["IN", "OUT"], {}),
                    ("resistor", "R2", ["OUT", "0"], {})])
    mine = SymbolLibrary()
    mine.add(SymbolDef.from_dict(custom_copy(lib.get("resistor"), "my_r")))
    r1 = next(e for e in circuit.elements if e.refdes == "R1")
    r1.symbol_id, r1.netlist = "my_r", mine.get("my_r").netlist
    assert abs(run_ac(circuit).voltages["OUT"][0]) == pytest.approx(0.5)
    r1.pins.append((3, "tap", "OUT"))
    with pytest.raises(SimulationError, match="R1.*simulates as resistor.*numbered 1, 2"):
        run_ac(circuit)
