"""Bias points and frequency responses of nonlinear circuits, against ngspice."""

import ngspice
import numpy as np
import pytest

from cktsim.core.analysis import simulate
from cktsim.core.errors import SimulationError
from cktsim.core.semiconductors import VT


def r(ref, a, b, value):
    return ("resistor", ref, [a, b], {"value": value})


def c(ref, a, b, value):
    return ("capacitor", ref, [a, b], {"value": value})


def vdc(ref, a, volts, ac=""):
    return ("vdc", ref, [a, "0"], {"value": volts, "ac": ac})


def two_pin(kind, model, volts, a="a", k="0"):
    return [vdc("V1", "in", volts, "1"), r("R1", "in", "a", "1k"), (kind, "D1", [a, k], {"model": model})]


def bjt(kind, model, vcc, rb="470k"):
    return [vdc("V1", "vcc", vcc), ("vsin", "V2", ["in", "0"], {}), c("C1", "in", "b", "10u"), r("R1", "vcc", "b", rb),
            r("R2", "vcc", "c", "2.2k"), r("R3", "e", "0", "100"), (kind, "Q1", ["c", "b", "e"], {"model": model})]


def fet(kind, model, vdd, vg, rd="100", rs="10"):
    return [vdc("V1", "vdd", vdd), vdc("V2", "in", vg, "1"), r("R1", "in", "g", "1k"), r("R2", "vdd", "d", rd),
            r("R3", "s", "0", rs), (kind, "J1" if "jf" in kind else "M1", ["d", "g", "s"], {"model": model})]


FULL_NPN = """.model full NPN(IS=1e-15 BF=150 NF=1.02 VAF=60 IKF=20m ISE=2e-13 NE=1.7 BR=3 NR=1.01 VAR=15 IKR=10m ISC=1e-13 NC=1.8
+ RB=80 RBM=15 IRB=50u RE=0.5 RC=3 CJE=1p VJE=.8 MJE=.4 TF=80p XTF=4 VTF=3 ITF=30m CJC=.8p VJC=.6 MJC=.35 XCJC=.4 TR=5n
+ CJS=1.5p VJS=.6 MJS=.4 FC=.6)"""
DIODE = ".model dx D(IS=1e-12 N=1.3 RS=4 CJO=5p VJ=.6 M=.4 TT=3n IKF=5m BV=8 IBV=1m FC=.4)"
NMOS = ".model mx NMOS(VTO=1 UO=500 TOX=50n NSUB=5e15 LAMBDA=.02 RD=50 RS=30 CBD=2p CBS=3p PB=.7 CGSO=2n CGDO=1n CGBO=.5n)"
PMOS = ".model mp PMOS(VTO=-1 KP=2m GAMMA=.5 PHI=.65 TOX=40n LAMBDA=.03 RD=20 CBD=2p)"
JFET = ".model jx NJF(VTO=-3 BETA=1m LAMBDA=.01 RD=20 RS=30 CGS=4p CGD=2p PB=.9 IS=1e-13 FC=.4)"

CIRCUITS = {
    "diode forward": two_pin("diode", "1N4148", "5"),
    "diode reverse": two_pin("diode", "1N4148", "-5"),
    "diode off": two_pin("diode", "1N4007", "0"),
    "zener": two_pin("zener", "1N4733A", "-15"),
    "led": two_pin("led", "LED_RED", "12"),
    "varactor": two_pin("varactor", "BB131", "-4"),
    "pin diode": two_pin("pin_diode", "BAP64", "3"),
    "diode, high current": [*two_pin("diode", "dx", "20"), DIODE],
    "diode, breakdown": [*two_pin("diode", "dx", "-20"), DIODE],
    "bridge": [("vsin", "V1", ["p", "0"], {"offset": "9"}), r("R2", "q", "0", "1"), ("diode_bridge", "D1", ["p", "x", "q", "y"], {}),
               r("R1", "x", "y", "330"), c("C1", "x", "y", "10n"), r("R3", "y", "0", "1Meg")],
    "npn amplifier": bjt("npn", "2N3904", "12"),
    "npn saturated": bjt("npn", "2N3904", "12", "20k"),
    "pnp amplifier": bjt("pnp", "2N3906", "-12"),
    "npn, every parameter": [*bjt("npn", "full", "10", "150k"), FULL_NPN],
    "npn, every parameter, saturated": [*bjt("npn", "full", "10", "15k"), FULL_NPN],
    "nmos saturated": fet("nmos", "2N7000", "12", "3"),
    "nmos on": fet("nmos", "2N7000", "12", "9"),
    "nmos off": fet("nmos", "2N7000", "12", "1"),
    "pmos": fet("pmos", "BS250", "-12", "-4"),
    "nmos, process parameters": [*fet("nmos", "mx", "10", "3", "10k", "1k"), NMOS],
    "nmos, process parameters, on": [*fet("nmos", "mx", "5", "9", "20k", "1k"), NMOS],
    "nmos, process parameters, near threshold": [*fet("nmos", "mx", "5", ".9", "20k", "1k"), NMOS],
    "nmos, drain and source reversed": [*fet("nmos", "2N7000", "-0.3", "4")],
    "pmos, process parameters": [*fet("pmos", "mp", "-10", "-3", "3k", "500"), PMOS],
    "njf": fet("njf", "2N5457", "15", "0", "2k", "500"),
    "njf in its resistive region": fet("njf", "2N5457", "2", "0", "2k", "0.1"),
    "pjf": fet("pjf", "2N5460", "-15", "0", "2k", "500"),
    "njf, own model": [*fet("njf", "jx", "15", "-1", "1k", "100"), JFET],
    "two-stage feedback amplifier": [
        vdc("V1", "vcc", "15"), ("vsin", "V2", ["in", "0"], {}), c("C1", "in", "b1", "1u"), r("R1", "e2", "b1", "100k"),
        r("R2", "vcc", "c1", "10k"), ("npn", "Q1", ["c1", "b1", "0"], {}), ("npn", "Q2", ["c2", "c1", "e2"], {}),
        r("R3", "vcc", "c2", "3.3k"), r("R4", "e2", "0", "1k"), c("C2", "e2", "0", "10u")],
    "op-amp with a transistor inside its loop": [
        vdc("V1", "vcc", "12"), vdc("V2", "in", "3", "1"), ("opamp", "U1", ["in", "out", "o"], {}),
        ("npn", "Q1", ["vcc", "o", "out"], {}), r("R1", "out", "0", "100")],
}


def build(make, name, directives):
    rows = CIRCUITS[name]
    models = "\n".join(row for row in rows if isinstance(row, str))
    return make([row for row in rows if not isinstance(row, str)], f"{directives}\n{models}")


@ngspice.needs_ngspice
@pytest.mark.parametrize("name", CIRCUITS)
def test_matches_ngspice(make, tmp_path, name):
    circuit = build(make, name, ".ac dec 3 10 1G")
    results = simulate(circuit)
    # atol: far below any voltage of interest, above ngspice's own rounding
    for net, volts in ngspice.op(circuit, tmp_path).items():
        assert results.op.voltages[net] == pytest.approx(volts, rel=1e-4, abs=1e-7), net
    freqs, reference = ngspice.ac(circuit, tmp_path)
    np.testing.assert_allclose(results.ac.freqs, freqs, rtol=1e-9)
    for net, volts in reference.items():
        np.testing.assert_allclose(results.ac.voltages[net], volts, rtol=1e-3, atol=1e-7, err_msg=net)


def test_bias_table(make):
    op = simulate(build(make, "npn amplifier", ".op")).op
    q = op.devices["Q1"]
    assert q["IC"] == pytest.approx((12 - op.voltages["c"]) / 2200, rel=1e-6)
    assert q["VCE"] == pytest.approx(op.voltages["c"] - op.voltages["e"], abs=0.01)  # differs by the drop in RC and RE
    assert 0.6 < q["VBE"] < 0.75 and 50 < q["IC"] / q["IB"] < 300


def test_op_alone_runs_no_sweep_and_covers_linear_circuits(make):
    results = simulate(make([vdc("V1", "in", "10"), r("R1", "in", "a", "1k"), r("R2", "a", "0", "3k")], ".op"))
    assert results.ac is None and results.op.voltages["a"] == pytest.approx(7.5)
    assert results.op.currents["V1"] == pytest.approx(-2.5e-3)


def test_model_file_wins_over_the_builtin(make, tmp_path):
    (tmp_path / "my.lib").write_text("* mine\n.MODEL 1n4148 d ( Is = 1e-9 ; comment\n+ n=2, foo=3 mfg=Me)\n")
    circuit = make(two_pin("diode", "1N4148", "5"), ".op")
    circuit.model_files = ["my.lib"]
    results = simulate(circuit, tmp_path)
    d = results.op.devices["D1"]
    assert d["I"] == pytest.approx(1e-9 * (np.exp(d["V"] / (2 * VT)) - 1), rel=1e-5)
    assert results.notes == ["Model 1n4148: these parameters are not used: FOO."]


@pytest.mark.parametrize("rows, extra, words", [
    (two_pin("diode", "nope", "5"), "", "no model called 'nope'"),
    (two_pin("diode", "2N3904", "5"), "", "needs D"),
    (two_pin("diode", "sub", "5"), ".subckt sub 1 2", "subckt"),
    (fet("nmos", "pw", "5", "3"), ".model pw VDMOS(VTO=3)", "VDMOS"),
    (fet("nmos", "m3", "5", "3"), ".model m3 NMOS(LEVEL=3)", "level 3"),
    ([vdc("V1", "in", "5", "1"), c("C1", "in", "a", "1n"), c("C2", "a", "0", "1n"), ("diode", "D1", ["in", "0"], {})], "", "no DC path to ground: a"),
])
def test_errors(make, rows, extra, words):
    with pytest.raises(SimulationError, match=words):
        simulate(make(rows, ".op\n" + extra))
