"""Waveforms against formulas, and nonlinear circuits against ngspice."""

import time

import ngspice
import numpy as np
import pytest

from cktsim.core.analysis import simulate
from cktsim.core.errors import SimulationError
from cktsim.core.transient import Cancelled
from cktsim.core.waves import PiecewiseLinear, pulse


def r(ref, a, b, value):
    return ("resistor", ref, [a, b], {"value": value})


def c(ref, a, b, value, ic=""):
    return ("capacitor", ref, [a, b], {"value": value, "ic": ic})


def coil(ref, a, b, value, ic=""):
    return ("inductor", ref, [a, b], {"value": value, "ic": ic})


def step(volts="1", rise="1p", td="0", a="in"):
    return ("vpulse", "V1", [a, "0"], {"v1": "0", "v2": volts, "td": td, "tr": rise, "tf": rise, "pw": "1", "per": "2"})


def sine(amplitude, freq, offset="0", a="in", phase="0"):
    return ("vsin", "V1", [a, "0"], {"amplitude": amplitude, "freq": freq, "offset": offset, "phase": phase})


def run(make, rows, directives):
    return simulate(make(rows, directives)).tran


def test_rc_step(make):
    t = run(make, [step(td="1u"), r("R1", "in", "a", "1k"), c("C1", "a", "0", "1n")], ".tran 1n 8u")
    expected = np.where(t.times > 1e-6, 1 - np.exp(-(t.times - 1e-6) / 1e-6), 0)
    np.testing.assert_allclose(t.voltages["a"], expected, atol=1e-3)
    assert t.times[-1] == 8e-6 and len(t.times) < 1000


def test_rlc_ringing(make):
    t = run(make, [step(), r("R1", "in", "a", "10"), coil("L1", "a", "b", "10u"), c("C1", "b", "0", "1n")], ".tran 1n 5u")
    alpha, w0 = 10 / 2 / 10e-6, 1e7
    wd = np.sqrt(w0**2 - alpha**2)
    expected = 1 - np.exp(-alpha * t.times) * (np.cos(wd * t.times) + alpha / wd * np.sin(wd * t.times))
    np.testing.assert_allclose(t.voltages["b"], expected, atol=6e-3)
    np.testing.assert_allclose(t.currents["V1"], -t.currents["L1"], atol=1e-12)


def test_initial_values_and_a_lossless_tank(make):
    """With uic an LC tank keeps its energy: the method must add no damping."""
    t = run(make, [c("C1", "a", "0", "1n", "2"), coil("L1", "a", "0", "1u", "10m")], ".tran 1n 10u uic")
    w = 1 / np.sqrt(1e-15)
    # the trapezoidal rule runs very slightly slow; allow 0.05% in frequency over these 50 cycles
    phase = np.unwrap(np.angle(t.voltages["a"] + 1j * np.sqrt(1e3) * t.currents["L1"]))
    assert phase[0] == pytest.approx(np.angle(2 + 1j * np.sqrt(1e3) * 10e-3), abs=1e-3)
    assert phase[-1] - phase[0] == pytest.approx(w * t.times[-1], rel=5e-4)
    energy = 0.5e-9 * t.voltages["a"] ** 2 + 0.5e-6 * t.currents["L1"] ** 2
    np.testing.assert_allclose(energy[1:], energy[1], rtol=1e-9)  # after the first step, which is backward Euler
    assert energy[1] == pytest.approx(energy[0], rel=1e-5)


def test_unused_initial_values_are_noted(make):
    results = simulate(make([step(), r("R1", "in", "a", "1k"), c("C1", "a", "0", "1n", "2")], ".tran 1u"))
    assert results.tran.voltages["a"][0] == 0 and "C1" in results.notes[0] and "uic" in results.notes[0]


def test_reflections_on_a_mismatched_line(make):
    """25 ohm source, 50 ohm line of 1 ns, 150 ohm load: arrivals every 2 ns, each -1/3 x 1/2 of the last."""
    rows = [step(rise="10p"), r("R1", "in", "a", "25"), ("tline", "TL1", ["a", "0", "b", "0"], {"z0": "50", "td": "1n"}), r("R2", "b", "0", "150")]
    t = run(make, rows, ".tran 10n")
    first, load, source = 50 / 75, 0.5, -1 / 3
    far = near = 0.0
    for n in range(4):
        forward = first * (load * source) ** n
        near += forward if n == 0 else forward + forward / source  # the wave that came back, and its reflection
        far += forward * (1 + load)
        assert np.interp((2 * n + 0.5) * 1e-9, t.times, t.voltages["a"]) == pytest.approx(near, abs=1e-6)
        assert np.interp((2 * n + 1.5) * 1e-9, t.times, t.voltages["b"]) == pytest.approx(far, abs=1e-6)
    # the edge arrives sharp, at the right time
    assert np.interp(1.0e-9 + 5e-12, t.times, t.voltages["b"]) == pytest.approx(first * 1.5 / 2, rel=1e-3)
    assert np.interp(0.999e-9, t.times, t.voltages["b"]) == pytest.approx(0, abs=1e-9)


def test_sine_through_a_line_is_delayed(make):
    rows = [sine("1", "1G"), r("R1", "in", "a", "50"), ("tline", "TL1", ["a", "0", "b", "0"], {"td": "1.3n"}), r("R2", "b", "0", "50")]
    t = run(make, rows, ".tran 5n")
    expected = np.where(t.times > 1.3e-9, 0.5 * np.sin(2e9 * np.pi * (t.times - 1.3e-9)), 0)
    np.testing.assert_allclose(t.voltages["b"], expected, atol=1e-3)


def test_stubs_and_coupled_lines_settle_to_their_ac_response(make):
    rows = [sine("1", "1G"), r("R1", "in", "a", "50"), ("stub_open", "S1", ["a"], {"td": "0.1n"}), ("stub_short", "S2", ["a"], {"td": "0.17n"}),
            ("coupled_lines", "TL1", ["a", "b", "c", "d"], {}), r("R2", "b", "0", "40"), r("R3", "c", "0", "60"), r("R4", "d", "0", "70")]
    results = simulate(make(rows, ".tran 1p 30n 28n\n.ac lin 1 1G 1G"))
    t = results.tran
    for net in "abcd":
        phasor = results.ac.voltages[net][0]
        expected = np.abs(phasor) * np.sin(2e9 * np.pi * t.times + np.angle(phasor))
        np.testing.assert_allclose(t.voltages[net], expected, atol=4e-3, err_msg=net)


def test_start_time_and_longest_step(make):
    t = run(make, [sine("1", "1k"), r("R1", "in", "0", "1k")], ".tran 1u 5m 2m 2u")
    assert t.times[0] >= 2e-3 and np.max(np.diff(t.times)) <= 2.0000001e-6
    np.testing.assert_allclose(t.voltages["in"], np.sin(2e3 * np.pi * t.times), atol=1e-9)


INVERTER = ".model mn NMOS(VTO=1 KP=.2 LAMBDA=.02 TOX=50n CGSO=20n CGDO=20n CBD=10p)\n.model mp PMOS(VTO=-1 KP=.1 LAMBDA=.02 TOX=50n CGSO=20n CGDO=20n CBD=10p)"
CIRCUITS = {
    "bridge rectifier": ([("vsin", "V1", ["p", "q"], {"amplitude": "12", "freq": "60"}), ("diode_bridge", "D1", ["p", "x", "q", "0"], {}),
                          c("C1", "x", "0", "220u"), r("R1", "x", "0", "470"), r("R2", "q", "0", "1Meg")], "50m", "20u", ["x"], 0.02),
    "diode with stored charge": ([("vpulse", "V1", ["in", "0"], {"v1": "5", "v2": "-5", "td": "50n", "tr": "1n", "tf": "1n", "pw": "100n", "per": "300n"}),
                                  r("R1", "in", "a", "470"), ("diode", "D1", ["a", "0"], {})], "250n", "20p", ["a"], 0.05),
    "clipping amplifier": ([("vdc", "V2", ["vcc", "0"], {"value": "12"}), sine("0.6", "10k"), c("C1", "in", "b", "10u"), r("R1", "vcc", "b", "68k"),
                            r("R2", "b", "0", "12k"), r("R3", "vcc", "c", "4.7k"), r("R4", "e", "0", "1k"), c("C2", "e", "0", "100n"),
                            ("npn", "Q1", ["c", "b", "e"], {})], "300u", "50n", ["c", "e"], 0.03),
    "saturated switch": ([("vdc", "V2", ["vcc", "0"], {"value": "5"}), step("5", "2n", "20n"), r("R1", "in", "b", "4.7k"), r("R2", "vcc", "c", "1k"),
                          c("C1", "c", "0", "20p"), ("npn", "Q1", ["c", "b", "0"], {})], "1u", "100p", ["c"], 0.05),
    "mos inverter": ([("vdc", "V2", ["vdd", "0"], {"value": "5"}),
                      ("vpulse", "V1", ["in", "0"], {"v1": "0", "v2": "5", "td": "10n", "tr": "5n", "tf": "5n", "pw": "50n", "per": "120n"}),
                      r("R1", "in", "g", "50"), ("nmos", "M1", ["d", "g", "0"], {"model": "mn"}), ("pmos", "M2", ["d", "g", "vdd"], {"model": "mp"}),
                      c("C1", "d", "0", "100p"), INVERTER], "250n", "50p", ["g", "d"], 0.05),
    "jfet follower": ([("vdc", "V2", ["vdd", "0"], {"value": "15"}), sine("3", "1Meg"), ("njf", "J1", ["vdd", "in", "s"], {}), r("R1", "s", "0", "2k"),
                       c("C1", "s", "0", "50p")], "3u", "1n", ["s"], 0.01),
    "transformer": ([step("10", "10n", "1u"), r("R1", "in", "a", "50"), ("transformer", "T1", ["a", "0", "b", "0"], {}), r("R2", "b", "0", "200"),
                     c("C1", "b", "0", "1n")], "50u", "10n", ["a", "b"], 0.02),
}


@ngspice.needs_ngspice
@pytest.mark.parametrize("name", CIRCUITS)
def test_matches_ngspice(make, tmp_path, name):
    rows, stop, fine, nets, tolerance = CIRCUITS[name]
    models = "\n".join(row for row in rows if isinstance(row, str))
    rows = [row for row in rows if not isinstance(row, str)]
    times, reference = ngspice.tran(make(rows, f".tran {fine} {stop} 0 {fine}\n{models}"), tmp_path)
    began = time.perf_counter()
    t = run(make, rows, f".tran {stop}\n{models}")
    print(f"{name}: {len(t.times)} points, {time.perf_counter() - began:.2f} s")
    for net in nets:
        error = np.interp(times, t.times, t.voltages[net]) - reference[net]
        print(net, "largest error", np.max(np.abs(error)), "rms", np.sqrt(np.trapezoid(error**2, times) / times[-1]), "swing", np.ptp(reference[net]))
        assert np.max(np.abs(error)) < tolerance * np.ptp(reference[net]), net


def test_device_currents_are_reported(make):
    t = run(make, [sine("5", "1k"), r("R1", "in", "a", "1k"), ("diode", "D1", ["a", "0"], {})], ".tran 2m")
    np.testing.assert_allclose(t.currents["I(D1)"], (t.voltages["in"] - t.voltages["a"]) / 1e3, atol=1e-5)


def test_waveforms():
    p = pulse(0, 5, 1.0, 0.1, 0.2, 0.3, 1.0)
    assert [p(x) for x in (0, 1.05, 1.2, 1.5, 1.9, 2.05)] == pytest.approx([0, 2.5, 5, 2.5, 0, 2.5])
    breaks, t = [], 0.0
    while t < 2.5:
        t = p.next_break(t)
        breaks.append(t)
    assert breaks == pytest.approx([1, 1.1, 1.4, 1.6, 2, 2.1, 2.4, 2.6])
    w = PiecewiseLinear([(0, 0), (1, 2), (3, -2)])
    assert [w(x) for x in (0.5, 2, 9)] == [1, 0, -2] and w.next_break(3) == float("inf")


@pytest.mark.parametrize("directives, words", [
    (".tran", "Could not read"), (".tran 1u x", "Could not read"), (".tran 1u 1m 2m", "after the start"),
    (".tran 1m\n.tran 2m", "more than one"), ("", "does not say what to run"), (".tran 10", "very short delay"),
])
def test_errors(make, directives, words):
    rows = [step(), r("R1", "in", "a", "50"), ("tline", "TL1", ["a", "0", "b", "0"], {}), r("R2", "b", "0", "50")]
    with pytest.raises(SimulationError, match=words):
        run(make, rows, directives)


def test_can_be_cancelled(make):
    with pytest.raises(Cancelled):
        simulate(make([sine("1", "1k"), r("R1", "in", "0", "1k")], ".tran 1"), progress=lambda done: done < 0.01)


def test_echoes_in_a_chain_of_lines_do_not_multiply(make):
    """Eight lines of different impedance and delay: their echoes of echoes run into millions."""
    lines = [("tline", f"TL{i}", [f"a{i}" if i else "in", "0", f"a{i + 1}", "0"],
              {"z0": str(40 + 7 * i), "td": f"{0.1 + 0.013 * i:.3f}n"}) for i in range(8)]
    t = run(make, [step(rise="50p"), *lines, r("RL", "a8", "0", "70")], ".tran 1p 20n")
    assert len(t.times) < 10_000
    np.testing.assert_allclose(t.voltages["a8"][-1], 1, atol=1e-3)  # it settles at the source voltage
