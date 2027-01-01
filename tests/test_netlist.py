"""Reading SPICE netlists: the same file in ngspice and here, and the errors people meet."""

from pathlib import Path

import ngspice
import numpy as np
import pytest
from schemcap.core import fileio
from schemcap.core.netlist import build_circuit
from schemcap.core.writers import get_writer

from cktsim.core.analysis import simulate
from cktsim.core.blocks import with_subcircuits
from cktsim.core.directives import collected
from cktsim.core.errors import SimulationError
from cktsim.core.expressions import ExpressionError, evaluate
from cktsim.core.spice import NetlistError, read_netlist, read_text

EXAMPLES = Path("examples")


def run(text, folder=None):
    netlist = read_netlist(text, folder)
    return simulate(netlist.circuit, folder)


def deck(body, analysis=".op"):
    return f"test\n{body}\n{analysis}\n.end\n"


AC = {
    "parameters and phase": """
.param f0=10k r={2k/2}
+ c='1/(2*3.14159*f0*r)' ; joined on
V1 in 0 DC 1 AC 2 30
R1 IN out {r}
* a comment
C1 out gnd {c}
R2 out 0 1Meg
""",
    "controlled sources": """
V1 in 0 AC 1
R1 in a 1k
Vs a 0 0
F1 0 b Vs 5
R2 b 0 100
H1 c 0 POLY(2) V1 Vs 0 10 20
R3 c 0 1k
E1 d 0 (in,b) 3
R4 d 0 1k
G1 0 e POLY(2) (in,0) (c,0) 1m 1m 2m
R5 e 0 1k
""",
    "nested subcircuits": """
.param r=1k cap=1n
.subckt rc in out params: r=5k c=1n
R1 in mid {r}
C1 mid 0 {c}
Xb mid out buffer
.subckt buffer a b
E1 b1 0 a 0 2
R1 b1 b {r/10}
.ends
.ends rc
V1 1 0 AC 1
X1 1 2 rc r=2k
X2 2 3 rc params: c={2*cap}
X3 3 4 inner
R9 4 0 10k
.subckt inner a b
R1 a b {r}
.ends
""",
    "coupled coils and a line": """
V1 in 0 AC 1
R1 in a 50
L1 a 0 1u
L2 b 0 4u
K1 L1 L2 0.95
R2 b c 200
T1 c 0 d 0 Z0=75 F=100Meg NL=0.3
R3 d 0 50 m=2
C1 d 0 10p m=3
""",
    "bipolar with substrate and area": """
.model qn NPN(IS=1f BF=120 VAF=60 RB=100 RC=10 RE=1 IKF=5m CJE=1p CJC=.5p CJS=2p MJS=.4 TF=.3n)
Vcc vcc 0 10
Vee vee 0 -5
V1 in 0 DC 0 AC 1
R1 in b 1k
R2 vcc c 1k
R3 e vee 1k
Q1 c b e vee qn 3
Q2 vcc c out qn area=2 m=2
R4 out 0 2k
""",
    "mosfet with sizes": """
.model mn NMOS(VTO=.7 KP=110u GAMMA=.4 PHI=.7 LAMBDA=.04 TOX=14n CGSO=.2n CGDO=.2n CGBO=.7n CJ=.5m MJ=.45 CJSW=.4n MJSW=.3 PB=.9 JS=1u LD=20n RSH=30)
.model mp PMOS(VTO=-.8 KP=50u GAMMA=.6 PHI=.7 LAMBDA=.05 TOX=14n CGSO=.2n CGDO=.2n CJ=.6m CJSW=.5n PB=.9 LD=20n)
Vdd vdd 0 5
V1 g 0 1.2 AC 1
Rg g g1 1k
M1 d g1 s 0 mn W=20u L=1u AD=40p AS=40p PD=24u PS=24u NRD=.5 NRS=.5 M=2
Rs s 0 500
M2 d d vdd vdd mp W=30u L=1u AD=60p AS=60p PD=34u PS=34u
""",
    "jfet and diode": """
.model jn NJF(VTO=-2 BETA=1m LAMBDA=.01 CGS=3p CGD=2p RD=10 RS=20)
.model dx D(IS=1n N=1.8 RS=2 CJO=4p TT=5n)
Vdd vdd 0 12
V1 in 0 AC 1
R0 in g 10k
J1 vdd g s jn 2
R1 s 0 1k
D1 s k dx area=4
R2 k 0 5k
""",
    "op-amp macromodel": """
.subckt amp 1 2 3 4 5
C1 11 12 8.7p
C2 6 7 30p
DC 5 53 dx
DE 54 5 dx
DP 4 3 dx
EGND 99 0 POLY(2) (3,0) (4,0) 0 .5 .5
FB 7 99 POLY(3) VB VC VE 0 10.6E6 -10E6 10E6
GA 6 0 11 12 188.5U
GCM 0 6 10 99 5.96N
IEE 10 4 DC 15.16U
HLIM 90 0 VLIM 1K
Q1 11 2 13 qx
Q2 12 1 14 qx
R2 6 9 100K
RC1 3 11 5.3K
RC2 3 12 5.3K
RE1 13 10 1.84K
RE2 14 10 1.84K
REE 10 99 13.2MEG
RO1 8 5 50
RO2 7 99 100
RP 3 4 18.16K
RL 90 0 1k
VB 9 0 DC 0
VC 3 53 DC 1
VE 54 4 DC 1
VLIM 7 8 DC 0
.model dx D(IS=800E-18 RS=1)
.model qx NPN(IS=800E-18 BF=93.75)
.ends
Vp p 0 15
Vn n 0 -15
V1 in 0 AC 1
R1 in m 1k
R2 m out 10k
X1 0 m p n out amp
""",
}
ANALYSIS = {"coupled coils and a line": ".ac lin 50 1Meg 300Meg"}


@ngspice.needs_ngspice
@pytest.mark.parametrize("name", AC)
def test_ac_matches_ngspice(tmp_path, name):
    text = deck(AC[name], ANALYSIS.get(name, ".ac dec 7 10 100Meg"))
    netlist = read_netlist(text)
    freqs, reference = ngspice.deck(text, netlist.circuit, tmp_path)
    ac = simulate(netlist.circuit).ac
    np.testing.assert_allclose(ac.freqs, freqs, rtol=1e-9)
    for net, volts in reference.items():
        np.testing.assert_allclose(ac.voltages[net], volts, rtol=2e-5, atol=1e-7, err_msg=net)


SOURCES = """
V1 a 0 DC 3 SIN(1 2 5k 100u 2k 30)
R1 a 0 1k
V2 b 0 EXP(0 5 50u 40u 400u 80u)
R2 b 0 1k
V4 d 0 PULSE 0 5 20u 0 0 100u 250u
R4 d 0 1k
V5 e 0 PWL(0 0, 100u 1, 200u -1) td=50u
R5 e 0 1k
V6 f 0 DC 1 AC 1
R6 f g 1k
C6 g 0 100n
I7 0 h PULSE(0 1m 100u)
R7 h 0 1k
V8 i 0 SIN(0 1)
R8 i 0 1k
"""
TRAN = {
    "sources": (SOURCES, ".tran 1u 1m 0 1u", 2e-3),
    "initial voltages": ("C1 a 0 1u IC=5\nR1 a b 1k\nC2 b 0 1u\nR2 b 0 10k\n.ic V(b)=2 v(a)=9", ".tran 1u 5m 0 5u uic", 1e-3),
    "ring of inverters": (AC["mosfet with sizes"].split("Vdd")[0] + """
.subckt inv in out vdd
Mn out in 0 0 mn W=4u L=1u AD=8p AS=8p PD=8u PS=8u
Mp out in vdd vdd mp W=8u L=1u AD=16p AS=16p PD=12u PS=12u
C1 out 0 20f
.ends
Vdd vdd 0 5
V1 in 0 PULSE(0 5 1n .1n .1n 5n 10n)
X1 in 1 vdd inv
X2 1 2 vdd inv
X3 2 3 vdd inv
""", ".tran 10p 12n 0 5p", 0.03),
}


@ngspice.needs_ngspice
@pytest.mark.parametrize("name", TRAN)
def test_waveforms_match_ngspice(tmp_path, name):
    body, analysis, tolerance = TRAN[name]
    text = deck(body, analysis)
    netlist = read_netlist(text)
    times, reference = ngspice.deck(text, netlist.circuit, tmp_path, "reltol=1e-5 vntol=1e-8 abstol=1e-12")
    tran = simulate(netlist.circuit).tran
    for net, volts in reference.items():
        error = np.interp(times, tran.times, tran.voltages[net]) - volts
        near_edge = np.abs(np.gradient(volts, times)) > 0.2 * np.ptp(volts) / 1e-6 if name == "sources" else np.zeros(len(times), bool)
        assert np.max(np.abs(error[~near_edge])) < tolerance * max(np.ptp(reference[net]), 0.1), net


def test_frequency_modulated_source():
    """Against SPICE3's formula: ngspice 42 agrees with it, but 45 takes the two frequencies in the other order."""
    t = run(deck("I1 0 a SFFM(1m 2m 20k 3 2k)\nR1 a 0 1k", ".tran 1u 1m")).tran
    w = 2 * np.pi * t.times
    np.testing.assert_allclose(t.voltages["a"], 1 + 2 * np.sin(20e3 * w + 3 * np.sin(2e3 * w)), atol=1e-9)


@ngspice.needs_ngspice
def test_operating_point_uses_dc_or_the_value_at_time_zero(tmp_path):
    text = deck("V1 a 0 SIN(1 2 1k 0 0 90)\nR1 a 0 1k\nV2 b 0 7 SIN(1 2 1k)\nR2 b 0 1k\nR3 a c 0\nR4 c 0 1k")
    netlist = read_netlist(text)
    _t, reference = ngspice.deck(text, netlist.circuit, tmp_path)
    volts = simulate(netlist.circuit).op.voltages
    assert volts["a"] == pytest.approx(3) and volts["b"] == pytest.approx(7)
    for net, value in reference.items():
        assert volts[net] == pytest.approx(value[0], rel=1e-6), net
    assert any("R3" in note for note in netlist.notes)


@pytest.mark.parametrize("name", [p.stem for p in sorted(EXAMPLES.glob("*.schx"))
                                  if p.stem not in ("microstrip_feed", "microstrip_filter", "stripline_coupler",
                                                     "s2p_amplifier", "s2p_pulse", "lowpass_from_files")])  # SPICE has no such parts
def test_an_exported_schematic_reads_back_the_same(lib, name):
    sch, _ = fileio.load(EXAMPLES / f"{name}.schx", lib)
    circuit = build_circuit(collected(sch, lib), lib)
    drawn = simulate(circuit)
    read = run(get_writer("spice").write(with_subcircuits(circuit)))
    for a, b in ((drawn.ac, read.ac), (drawn.tran, read.tran)):
        assert (a is None) == (b is None)
        for net, volts in (a.voltages if a else {}).items():
            if a is drawn.tran:
                assert np.max(np.abs(np.interp(a.times, b.times, b.voltages[net]) - volts)) < 1e-2 * np.ptp(volts) + 1e-6, net
            else:
                np.testing.assert_allclose(b.voltages[net], volts, rtol=1e-6, atol=1e-9, err_msg=net)


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.cir")), ids=lambda p: p.stem)
def test_examples_run(path):
    netlist = read_netlist(read_text(path), path.parent)
    assert simulate(netlist.circuit, path.parent, with_params=netlist.with_params) and not netlist.notes


def test_exported_ports_give_the_schematics_s_parameters(lib):
    for name in ("lowpass_s_parameters", "quarter_wave"):
        sch, _ = fileio.load(EXAMPLES / f"{name}.schx", lib)
        circuit = build_circuit(sch, lib)
        drawn, read = simulate(circuit), run(get_writer("spice").write(circuit))
        assert read.s.ports == drawn.s.ports and read.s.z0 == drawn.s.z0
        np.testing.assert_allclose(read.s.values, drawn.s.values, rtol=1e-9, atol=1e-12)
        assert read.ac.voltages.keys() == drawn.ac.voltages.keys()  # no P1_s, the node behind the port


@pytest.mark.parametrize("change", [("VP1 P1_s 0 AC 1", "VP1 P1_s 0 SIN(0 1 1k) AC 1"), ("RL", "R3 P1_s 0 1k\nRL"),
                                    ("RL", "F1 a 0 VP1 1\nRL"), ("P1_s", "drive")])
def test_only_exported_ports_are_taken_for_ports(change):
    text = deck("RP1 a P1_s 50\nVP1 P1_s 0 AC 1\nRL a 0 50", ".ac lin 1 1k 1k")
    assert run(text).s.values[0, 0, 0] == pytest.approx(0, abs=1e-12)
    assert run(text.replace(*change)).s is None


def test_ports_give_s_parameters():
    s = run(deck("V1 a 0 DC 0 AC 1 portnum 1 z0 50\nR1 a b 50\nV2 b 0 SIN(0 1 1k) portnum=2 z0=50", ".sp lin 1 1Meg 1Meg")).s
    np.testing.assert_allclose(s.values[0], [[1 / 3, 2 / 3], [2 / 3, 1 / 3]], rtol=1e-9)


def test_a_port_with_a_waveform_drives_through_its_impedance():
    t = run(deck("V1 a 0 SIN(0 2 1k) portnum 1 z0 50\nR1 a 0 50", ".tran 1m")).tran
    np.testing.assert_allclose(t.voltages["a"], np.sin(2e3 * np.pi * t.times), atol=1e-6)


def test_included_files_and_library_sections(tmp_path):
    (tmp_path / "parts").mkdir()
    (tmp_path / "parts" / "all.lib").write_text(".lib slow\n.param r=9k\n.endl\n.lib fast\n.param r=1k\n.inc 'half.inc'\n.endl\n")
    (tmp_path / "parts" / "half.inc").write_text("R2 b 0 {r}\n.end\n")
    text = deck('.lib "parts/all.lib" fast\nV1 a 0 2\nR1 a b {r}')
    assert run(text, tmp_path).op.voltages["b"] == pytest.approx(1)
    with pytest.raises(NetlistError, match="no section called typical"):
        read_netlist(text.replace("fast", "typical"), tmp_path)
    (tmp_path / "loop.inc").write_text(".include loop.inc\n")
    with pytest.raises(NetlistError, match="includes itself"):
        read_netlist(deck(".include loop.inc"), tmp_path)
    (tmp_path / "bad.inc").write_text("R1 1 0 1k\nR2 1 0 oops\n")
    with pytest.raises(NetlistError, match="bad.inc line 2.*oops") as caught:
        read_netlist(deck(".include bad.inc"), tmp_path)
    assert caught.value.line is None


def test_script_lines_names_and_file_encodings(tmp_path):
    text = "title\r\nV1 In 0 AC 1\r\nR1 IN 0 1k\r\n.control\r\nac lin 1 1k 1k\r\nplot v(in)\r\n.endc\r\n.end\r\nnot read\r\n"
    netlist = read_netlist(text)
    assert list(simulate(netlist.circuit).ac.voltages) == ["In"] and ".control" in netlist.notes[0]
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "utf-16"):
        (tmp_path / "x.cir").write_bytes("t\r\nC1 1 0 1µ\r\n".encode(encoding))
        assert read_text(tmp_path / "x.cir") == "t\nC1 1 0 1µ\n"


def test_borrowed_models_and_other_notes():
    notes = read_netlist("R1 1 0 1k\nV1 1 0 5\nD1 1 2 1N4148\nR2 2 0 1k\n.op\n.temp 50\n.noise v(1) V1 dec 1 1 10\n.ic v(1)=2\n").notes
    for words in ("first line", "1N4148", "27 °C", ".noise", ".ic line"):
        assert any(words in note for note in notes), words


@pytest.mark.parametrize("body, line, words", [
    ("V1 1 0 5\nR1 1 0 {x}", 3, "no parameter called x"),
    ("R1 1 0 {Ra}\n.param Ra 1k", 3, 'the parameter Ra has no "=". Write it as: .param Ra=1k'),
    (".param a=1k Rb 2.2k\nR1 1 0 {a}", 2, 'the parameter Rb has no "=". Write it as: .param Rb=2.2k'),
    (".param a={1k}, Rb {2*a}\nR1 1 0 {a}", 2, r"Write it as: \.param Rb=\{2\*a\}"),
    (".param a 1 b=2\nR1 1 0 {b}", 2, ".param a=1"),
    (".param a\nR1 1 0 1", 2, 'the parameter a has no "="'),
    (".param a=\nR1 1 0 1", 2, "the parameter a has no value"),
    (".param\nR1 1 0 1", 2, "could not read this .param line"),
    (".param a={b} b={a}\nR1 1 0 {a}", 3, "depends on itself"),
    ("R1 1 0 1k\nR1 1 0 1k", 3, "more than once"),
    ("R1 1 0", 2, "no value"),
    ("R1 1 0 1k banana", 2, "banana"),
    ("S1 1 0 2 0 sw", 2, "no model called .sw."),
    ("B1 1 0 V=1", 2, "behavioral"),
    ("E1 1 0 VALUE={V(2)*2}", 2, "formula"),
    ("E1 1 0 POLY(1) 2 0 0 1 1", 2, "squares"),
    ("X1 1 0 amp", 2, "no .subckt called 'amp'"),
    (".subckt amp a b\nR1 a b 1\n.ends\nX1 1 amp", 5, "connects 1 nodes, but amp has 2"),
    (".subckt a 1\nX1 1 a\n.ends\nX1 1 a", 3, "contains itself"),
    (".subckt a 1\nR1 1 0 1", 2, "no .ends"),
    ("Q1 1 2 0 nosuch", 2, "no model called 'nosuch'"),
    (".model m D(IS=1f)\nQ1 1 2 0 m", 3, "a D model"),
    (".model m VDMOS(VTO=2)\nM1 1 2 0 m", 3, "VDMOS model, which is not supported"),
    ("F1 1 0 V9 2\nR1 1 0 1", 2, "no voltage source called V9"),
    ("V1 1 0 PWL(0 0 0 1)", 2, "rising times"),
    (".include nowhere.lib", 2, "could not read"),
    ("+ 1k", 2, "continues"),
    (".func f(x) {x}", 2, "not supported"),
    ("R1 1 2 1k", None, "no node 0"),
    ("", None, "no parts"),
])
def test_errors_say_where(tmp_path, body, line, words):
    with pytest.raises(NetlistError, match=words) as caught:
        read_netlist(deck(body), tmp_path)
    assert caught.value.line == line


def test_several_errors_at_once_and_no_analysis():
    with pytest.raises(NetlistError) as caught:
        read_netlist(deck("R1 1 0 x\nR2 1 0 y"))
    assert "Line 2" in str(caught.value) and "Line 3" in str(caught.value)
    with pytest.raises(NetlistError, match="does not say what to run"):
        read_netlist(deck("R1 1 0 1", ""))
    with pytest.raises(SimulationError, match="level 3"):
        run(deck(".model m NMOS(LEVEL=3)\nV1 1 0 1\nM1 1 1 0 0 m"))


def test_expressions():
    def lookup(name):
        return {"a": 2.0, "e1": 5.0}[name]

    for text, value in (("2k*a", 4000), ("a^3", 8), ("-1meg/(a+e1-6)", -1e6), ("sqrt(4)+max(1,a)", 4), ("1e-3*10u", 1e-8)):
        assert evaluate(text, lookup) == pytest.approx(value), text
    for text in ("__import__('os')", "a.real", "1/0", "a**1e9", "[1]", "2 +", "'x'", "(-1)**0.5", "sqrt(-1)"):
        with pytest.raises(ExpressionError):
            evaluate(text, lookup)
