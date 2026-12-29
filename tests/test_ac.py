import shutil
import subprocess

import numpy as np
import pytest
from schemcap.core import fileio
from schemcap.core.netlist import build_circuit
from schemcap.core.writers import get_writer

from cktsim.core.analysis import ACSweep, parse_ac, run_ac
from cktsim.core.errors import SimulationError

RLC = [("vsin", "V1", ["in", "0"], {"ac": "1"}), ("resistor", "R1", ["in", "a"], {"value": "10"}),
       ("inductor", "L1", ["a", "out"], {"value": "10u"}), ("capacitor", "C1", ["out", "0"], {"value": "1n"})]


def test_rc_lowpass_from_the_schematic(lib):
    sch, _ = fileio.load("examples/rc_lowpass.schx", lib)
    r = run_ac(build_circuit(sch, lib))
    assert len(r.freqs) == 101 and r.freqs[-1] == pytest.approx(1e6)
    expected = 1 / (1 + 2j * np.pi * r.freqs * 1e3 * 100e-9)
    np.testing.assert_allclose(r.voltages["OUT"], expected, rtol=1e-9)


def test_series_rlc_resonance_and_current(make):
    f = np.array([1e5, 1 / (2 * np.pi * np.sqrt(10e-6 * 1e-9)), 1e7])
    c = make(RLC)
    for freq in f:
        r = run_ac(c, ACSweep("lin", 1, freq, freq))
        w = 2 * np.pi * freq
        i = 1 / (10 + 1j * w * 10e-6 + 1 / (1j * w * 1e-9))
        np.testing.assert_allclose(r.voltages["out"], i / (1j * w * 1e-9), rtol=1e-9)
        np.testing.assert_allclose(r.currents["L1"], i, rtol=1e-9)
        np.testing.assert_allclose(r.currents["V1"], -i, rtol=1e-9)


def test_current_source_direction_follows_spice(make):
    c = make([("idc", "I1", ["0", "out"], {"ac": "2m"}), ("resistor", "R1", ["out", "0"], {"value": "1k"})])
    np.testing.assert_allclose(run_ac(c).voltages["out"], 2.0)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_rlc_matches_ngspice(make, tmp_path):
    c = make(RLC, ".ac dec 20 10k 100Meg")
    deck = get_writer("spice").write(c)
    out = tmp_path / "out.txt"
    control = f".control\nset wr_singlescale\nset numdgt=12\nrun\nwrdata {out} v(out)\n.endc\n.end"
    (tmp_path / "t.cir").write_text(deck.replace(".end", control))
    subprocess.run(["ngspice", "-b", str(tmp_path / "t.cir")], check=True, capture_output=True, timeout=60)
    ref = np.loadtxt(out)
    r = run_ac(c)
    np.testing.assert_allclose(r.freqs, ref[:, 0], rtol=1e-9)
    np.testing.assert_allclose(r.voltages["out"], ref[:, 1] + 1j * ref[:, 2], rtol=1e-6)


def test_sweep_points():
    assert len(parse_ac(".op\n.AC dec 10 1 1k").frequencies()) == 31
    assert len(parse_ac(".ac oct 3 1k 8k").frequencies()) == 10
    uneven = parse_ac(".ac dec 23 10Meg 3G").frequencies()
    assert len(uneven) == 57 and uneven[-1] == pytest.approx(3e9)
    assert len(parse_ac(".ac dec 1 100 200").frequencies()) == 2
    assert len(parse_ac(".ac dec 10 1k 1k").frequencies()) == 1
    np.testing.assert_allclose(parse_ac(".ac lin 3 0 2").frequencies(), [0, 1, 2])


@pytest.mark.parametrize("text", ["", ".tran 1u 1m", ".ac dec 10 1", ".ac dec 10 0 1k", ".ac dec 10 1k 1",
                                  ".ac dec x 1 1k", ".ac dec 10 1 1k\n.ac lin 5 1 2"])
def test_bad_ac_lines(text):
    with pytest.raises(SimulationError):
        parse_ac(text)


@pytest.mark.parametrize("rows, words", [
    ([("mixer", "MS1", ["a", "0", "b"], {})], "MS1"),
    ([("vsin", "V1", ["in", "0"], {}), ("resistor", "R1", ["x", "y"], {})], "x, y"),
    ([("vsin", "V1", ["in", "0"], {}), ("vsin", "V2", ["in", "0"], {})], "no unique solution"),
    ([("vsin", "V1", ["in", "q"], {})], "no ground"),
])
def test_errors_say_what_is_wrong(make, rows, words):
    with pytest.raises(SimulationError, match=words):
        run_ac(make(rows))
