"""DC sweeps, stepped runs and controlled switches."""

import ngspice
import numpy as np
import pytest
from schemcap.core.writers import get_writer

from cktsim.core.analysis import simulate
from cktsim.core.errors import Cancelled, SimulationError
from cktsim.core.markers import crossings
from cktsim.core.spice import NetlistError, read_netlist
from cktsim.core.sweeps import parse_dc, parse_step


def run(body, *lines):
    netlist = read_netlist(deck(body, *lines))
    return simulate(netlist.circuit, with_params=netlist.with_params)


def deck(body, *lines):
    return "\n".join(["test", body, *lines, ".end", ""])


DIVIDER = "V1 in 0 10\nR1 in out 1k\nR2 out 0 1k"
RC = "V1 in 0 AC 1 PULSE(0 1 0 1n 1n 1 2)\nR1 in out 1k\nC1 out 0 1u"

# -- .dc -------------------------------------------------------------------------------------
CURVES = """
Vce c 0 5
Ib 0 b 10u
Q1 c b 0 qn
.model qn NPN(IS=10f BF=150 VAF=70 RB=50 RC=2 IKF=50m ISE=10f)
"""


@ngspice.needs_ngspice
def test_transistor_curves_match_ngspice(tmp_path):
    text = deck(CURVES, ".dc Vce 0 5 0.25 Ib 10u 50u 20u")
    netlist = read_netlist(text)
    dc = simulate(netlist.circuit).dc
    volts, reference = ngspice.deck(text, netlist.circuit, tmp_path)
    count = len(dc.values)
    assert (dc.source, dc.unit, count) == ("Vce", "V", 21)
    np.testing.assert_allclose(dc.values, volts[:count], atol=1e-12)
    for n, label in enumerate(("Ib=10u", "Ib=30u", "Ib=50u")):
        np.testing.assert_allclose(dc.voltages[f"b @ {label}"], reference["b"][n * count:(n + 1) * count], atol=1e-6)
        np.testing.assert_allclose(dc.currents[f"IC(Q1) @ {label}"], -dc.currents[f"I(Vce) @ {label}"], atol=1e-9)
    assert 3e-3 < dc.currents["IC(Q1) @ Ib=30u"][-1] < 5e-3
    assert list(dc.voltages)[:3] == ["b @ Ib=10u", "b @ Ib=30u", "b @ Ib=50u"]


def test_dc_sweep_of_a_drawn_circuit(make):
    rows = [("vdc", "V1", ["in", "0"], {"value": "3"}), ("resistor", "R1", ["in", "out"], {}), ("resistor", "R2", ["out", "0"], {}),
            ("idc", "I1", ["0", "out"], {"value": "2m"})]
    dc = simulate(make(rows, ".dc v1 4 -4 -2")).dc
    assert dc.source == "V1" and list(dc.values) == [-4, -2, 0, 2, 4]  # rising, whichever way it was run
    np.testing.assert_allclose(dc.voltages["out"], dc.values / 2 + 1)
    dc = simulate(make(rows, ".dc I1 0 1m 0.5m")).dc
    assert dc.unit == "A"
    np.testing.assert_allclose(dc.voltages["out"], 1.5 + 500 * dc.values)


def test_a_sweep_replaces_only_the_dc_level_and_leaves_other_analyses_alone():
    r = run("V1 a 0 DC 5 AC 1 SIN(1 1 1k)\nR1 a 0 1k", ".dc V1 0 1 0.1", ".tran 1m", ".op")
    np.testing.assert_allclose(r.dc.voltages["a"], np.linspace(0, 1, 11), atol=1e-12)
    assert r.dc.values[3] == 0.3 and r.op.voltages["a"] == pytest.approx(5) and r.tran.voltages["a"][0] == pytest.approx(1)


@pytest.mark.parametrize("line, values", [
    (".dc V1 0 1 0.25", [0, 0.25, 0.5, 0.75, 1]), (".dc V1 0 1 0.3", [0, 0.3, 0.6, 0.9]), (".dc V1 5 5 1", [5]),
    (".dc V1 -0.3 0.3 0.1", [-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3]), (".dc dec V1 1 100 1", [1, 10, 100]), (".dc V1 list 3 1 2", [3, 1, 2]),
])
def test_sweep_values(line, values):
    assert list(parse_dc(line)[0].values) == values


# -- .step -----------------------------------------------------------------------------------
def test_stepping_a_part_and_a_parameter_agree():
    a = run(RC, ".ac dec 5 1 10k", ".step R1 list 1k 2k 5k")
    b = run(RC.replace("1k", "{2*r}"), ".ac dec 5 1 10k", ".step param r list 0.5k 1k 2.5k")
    assert [label for label, _r in a.runs] == ["R1=1k", "R1=2k", "R1=5k"] and [label for label, _r in b.runs][0] == "r=500"
    for ohms, x, y in zip((1e3, 2e3, 5e3), ("R1=1k", "R1=2k", "R1=5k"), ("r=500", "r=1k", "r=2.5k"), strict=True):
        expected = 1 / (1 + 2j * np.pi * a.ac.freqs * ohms * 1e-6)
        np.testing.assert_allclose(a.ac.voltages[f"out @ {x}"], expected, rtol=1e-9)
        np.testing.assert_allclose(b.ac.voltages[f"out @ {y}"], expected, rtol=1e-9)


def test_stepped_waveforms_share_one_time_axis():
    tran = run(RC, ".tran 5m", ".step C1 0.5u 1.5u 0.5u").tran
    assert np.all(np.diff(tran.times) > 0)
    for farads, label in ((0.5e-6, "500n"), (1e-6, "1u"), (1.5e-6, "1.5u")):
        np.testing.assert_allclose(tran.voltages[f"out @ C1={label}"], 1 - np.exp(-tran.times / (1e3 * farads)), atol=2e-3)
        assert f"I(V1) @ C1={label}" in tran.currents


def test_two_steps_with_a_sweep_and_an_operating_point():
    r = run(DIVIDER, ".op", ".dc V1 0 10 5", ".step R1 list 1k 3k", ".step R2 list 1k 2k")
    assert [label for label, _r in r.runs] == ["R1=1k, R2=1k", "R1=1k, R2=2k", "R1=3k, R2=1k", "R1=3k, R2=2k"]
    np.testing.assert_allclose(r.dc.voltages["out @ R1=3k, R2=1k"], [0, 1.25, 2.5])
    assert [x.op.voltages["out"] for _label, x in r.runs] == pytest.approx([5, 20 / 3, 2.5, 4])


def test_stepping_sources_settings_and_models(make):
    r = run(DIVIDER, ".op", ".step V1 1 3 1")
    assert [x.op.voltages["out"] for _label, x in r.runs] == pytest.approx([0.5, 1, 1.5])
    r = run(CURVES, ".op", ".step NPN qn(BF) list 50 200")
    assert [label for label, _r in r.runs] == ["qn(BF)=50", "qn(BF)=200"]
    low, high = (x.op.devices["Q1"]["IC"] for _label, x in r.runs)
    assert high > 2.5 * low
    line = [("vsin", "V1", ["in", "0"], {}), ("resistor", "R1", ["in", "a"], {"value": "50"}), ("tline", "TL1", ["a", "0", "b", "0"], {}),
            ("resistor", "R2", ["b", "0"], {"value": "50"})]
    r = simulate(make(line, ".ac lin 1 250Meg 250Meg\n.step TL1.z0 list 50 100"))
    assert abs(r.ac.voltages["b @ TL1.z0=50"][0]) == pytest.approx(0.5) and abs(r.ac.voltages["b @ TL1.z0=100"][0]) == pytest.approx(0.4)


def test_step_changes_subcircuit_parameters_and_the_analysis():
    r = run(".param tau=1m\n.subckt rc a b r=1k\nR1 a b {r}\nC1 b 0 {tau/r}\n.ends\nV1 in 0 PULSE(0 1 0 1n 1n 1 2)\nX1 in out rc",
            ".tran {5*tau}", ".step param tau list 1m 2m")
    tran = r.tran
    short, long = tran.voltages["out @ tau=1m"], tran.voltages["out @ tau=2m"]
    assert np.isnan(short[-1]) and long[-1] == pytest.approx(1 - np.exp(-5), abs=1e-3)
    assert np.interp(2e-3, tran.times, long) == pytest.approx(1 - np.exp(-1), abs=1e-3)


@pytest.mark.parametrize("lines, words", [
    ([".dc V1 0 5"], "Could not read"), ([".dc V1 0 5 -1"], "Could not read"), ([".dc V9 0 5 1"], "no source with that name"),
    ([".dc R1 0 5 1"], "R1 is not a voltage or current source.*use .step"), ([".dc V1 0 5 1p"], "more than 100,000"),
    ([".dc temp 0 50 10"], "27 °C"), ([".dc V1 0 5 1", ".dc V1 0 5 1"], "more than one .dc"),
    ([".op", ".step R9 1 2 1"], "no part with that name"), ([".op", ".step R1 1 2"], "Could not read"),
    ([".op", ".step R1 1 1000 1"], "At most 200"), ([".op", ".step param zz 1 2 1"], "nothing in the netlist uses it"),
    ([".op", ".step qq(BF) 1 2 1"], "no model called qq"), ([".op", ".step R1 list 1k 0"], "With R1=0: R1: a resistance is zero"),
    ([".step R1 1 2 1"], "does not say what to run"), ([".op", ".step R1 1 2 1", ".step R1 1 2 1"], "same thing"),
])
def test_errors(lines, words):
    with pytest.raises(SimulationError, match=words):
        run(DIVIDER, *lines)


def test_more_errors(make):
    rows = [("vsin", "V1", ["a", "0"], {}), ("resistor", "R1", ["a", "0"], {})]
    with pytest.raises(SimulationError, match="which setting of V1 to change: .*V1.amplitude"):
        simulate(make(rows, ".op\n.step V1 1 2 1"))
    with pytest.raises(SimulationError, match="nothing in the schematic uses it"):
        simulate(make(rows, ".op\n.step param x 1 2 1"))
    with pytest.raises(NetlistError, match="Line 5: Could not read"):
        run(DIVIDER, ".step param x 1 2")
    for line in (".step temp 0 50 10", ".step"):
        with pytest.raises(SimulationError):
            parse_step(line)
    with pytest.raises(Cancelled):
        simulate(make(rows, ".op\n.step R1 1 9 1"), progress=lambda done: done < 0.5)


# -- switches ----------------------------------------------------------------------------------
SWITCHES = {
    "comparator with hysteresis": ("""
V1 c 0 SIN(0 2 1k)
V2 vcc 0 5
R1 vcc out 1k
S1 out 0 c 0 sw
C1 out 0 10n
.model sw SW(VT=0.5 VH=0.4 RON=10 ROFF=1Meg)
""", ".tran 1u 3m 0 1u", 0.02),
    "buck converter": ("""
V1 in 0 12
Vg g 0 PULSE(0 5 0 50n 50n 4u 10u)
S1 in sw g 0 sw
D1 0 sw dx
L1 sw out 47u
C1 out 0 22u
R1 out 0 5
.model sw SW(VT=2.5 VH=0 RON=0.05 ROFF=1Meg)
.model dx D(IS=1u N=1.05 RS=20m CJO=100p)
""", ".tran 50n 300u 0 50n", 0.03),
    "relaxation oscillator": ("""
V1 vcc 0 10
R1 vcc a 10k
C1 a 0 10n
S1 a b a 0 sw
R2 b 0 500
.model sw SW(VT=5 VH=2 RON=1 ROFF=100Meg)
""", ".tran 1u 300u 0 0.05u uic", 0.05),
    "current controlled": ("""
V1 a 0 SIN(0 10 1k)
Vs a b 0
R1 b 0 1k
V2 p 0 5
W1 p q Vs wsw
R2 q 0 100
C2 q 0 100n
.model wsw CSW(IT=3m IH=1m RON=5 ROFF=1Meg)
""", ".tran 1u 2m 0 1u", 0.02),
}


@ngspice.needs_ngspice
@pytest.mark.parametrize("name", SWITCHES)
def test_switching_matches_ngspice(tmp_path, name):
    body, analysis, tolerance = SWITCHES[name]
    text = deck(body, analysis)
    netlist = read_netlist(text)
    times, reference = ngspice.deck(text, netlist.circuit, tmp_path, "reltol=1e-4 vntol=1e-7 abstol=1e-10")
    tran = simulate(netlist.circuit).tran
    print(name, len(tran.times), "points")
    for net, volts in reference.items():
        error = np.interp(times, tran.times, tran.voltages[net]) - volts
        # the two programs find the moment of switching to within a time step
        rms = np.sqrt(np.trapezoid(error**2, times) / times[-1])
        print(net, rms, np.ptp(volts))
        assert rms < tolerance * max(np.ptp(volts), 1e-3), net


def test_an_oscillator_starts_without_a_stable_state():
    body = SWITCHES["relaxation oscillator"][0]
    tran = run(body, ".tran 2m").tran
    a, late = tran.voltages["a"], tran.times > 0.5e-3
    assert a[late].max() == pytest.approx(7, abs=0.01) and a[late].min() == pytest.approx(3, abs=0.01)
    ups = crossings(tran.times, a, 5)[1::2]  # the first two are its start from 10 V, and the first rise
    low = 10 * 501 / 10501  # where the capacitor would settle with the switch closed
    period = 1e-4 * np.log(7 / 3) + 1e-8 * (1e4 * 501 / 10501) * np.log((7 - low) / (3 - low))
    assert np.diff(ups) == pytest.approx(period, rel=5e-3)


def test_the_moment_of_switching_is_exact():
    tran = run("V1 c 0 PWL(0 0 1m 1)\nV2 a 0 1\nR1 a out 1k\nS1 out 0 c 0 m off\n.model m SW(VT=0.3 VH=0.1 RON=0 ROFF=1G)", ".tran 1m").tran
    out = tran.voltages["out"]
    k = np.flatnonzero(np.diff(out) < -0.5)
    assert len(k) == 1 and tran.times[k[0]] == pytest.approx(0.4e-3, rel=1e-6)
    assert out[k[0]] == pytest.approx(1, abs=1e-5) and out[k[0] + 1] == 0


def test_a_sweep_shows_hysteresis_and_the_starting_state():
    body = "V1 c 0 0\nV2 a 0 1\nR1 a out 1k\nS1 out 0 c 0 m {}\n.model m SW(VT=0.5 VH=0.2 RON=1m ROFF=1G)"
    for start, line, closes in (("", ".dc V1 0 1 0.1", 0.75), ("", ".dc V1 1 0 -0.1", 0.25), ("ON", ".dc V1 0.4 1 0.1", 0.35)):
        dc = run(body.format(start), line).dc
        np.testing.assert_allclose(dc.voltages["out"] < 0.5, dc.values > closes)


def test_smooth_switches():
    for model in ("VSWITCH(VON=2 VOFF=1 RON=1 ROFF=10k)", "SW(VT=1.5 VH=-0.5 RON=1 ROFF=10k)"):
        dc = run(f"V1 c 0 0\nI1 0 a 1m\nS1 a 0 c 0 m\n.model m {model}", ".dc V1 0 3 0.25").dc
        ohms = dc.voltages["a"] / 1e-3
        np.testing.assert_allclose(ohms[dc.values <= 1], 1e4, rtol=1e-6)
        np.testing.assert_allclose(ohms[dc.values >= 2], 1, rtol=1e-5)
        assert ohms[dc.values == 1.5] == pytest.approx(100, rel=1e-6) and np.all(np.diff(ohms) < 1e-3)


def test_switch_in_ac_uses_its_state_at_dc():
    body = "V1 a 0 AC 1\nVc c 0 {}\nR1 a b 1k\nS1 b 0 c 0 m\n.model m SW(VT=1 RON=1k ROFF=1T)"
    assert abs(run(body.format(2), ".ac lin 1 1k 1k").ac.voltages["b"][0]) == pytest.approx(0.5)
    assert abs(run(body.format(0), ".ac lin 1 1k 1k").ac.voltages["b"][0]) == pytest.approx(1)


@pytest.mark.parametrize("line", [".op", ".tran 1m"])
def test_a_switch_that_opens_itself_is_explained(line):
    with pytest.raises(SimulationError, match="S1 .*hysteresis"):
        run("V1 a 0 5\nR1 a b 1k\nS1 b 0 b 0 m\n.model m SW(VT=2 RON=1)", line)


def test_drawn_switches(make):
    """And their SPICE lines give the same when read back."""
    rows = [("vsin", "V1", ["c", "0"], {"amplitude": "2", "freq": "1k"}), ("vdc", "V2", ["a", "0"], {"value": "5"}),
            ("resistor", "R1", ["a", "x"], {}), ("switch_v", "S1", ["x", "0", "c", "0"], {"threshold": "1", "hysteresis": "0.5"}),
            ("resistor", "R2", ["c", "d"], {}), ("resistor", "R3", ["a", "y"], {}),
            ("switch_i", "W1", ["y", "0", "d", "0"], {"threshold": "0.5m", "start": "on"})]
    circuit = make(rows, ".tran 1u 2m")
    drawn = simulate(circuit).tran
    first = np.flatnonzero(drawn.voltages["x"] < 2.5)[0]
    assert drawn.times[first] == pytest.approx(np.arcsin(0.75) / (2e3 * np.pi), rel=1e-4)
    read = run("\n".join(get_writer("spice").write(circuit).splitlines()[2:-1])).tran
    for net in ("x", "y"):
        assert np.max(np.abs(np.interp(drawn.times, read.times, read.voltages[net]) - drawn.voltages[net])) < 1e-3
