import numpy as np
import pytest
from schemcap.core import fileio
from schemcap.core.netlist import build_circuit

from cktsim.core.analysis import simulate
from cktsim.core.errors import SimulationError
from cktsim.core.touchstone import parse_touchstone, touchstone


def port(n, net, z0="50", ref="0"):
    return ("rfport", f"P{n}", [net, ref], {"num": str(n), "z0": z0})


def run(make, rows, sweep=".ac lin 5 0.5G 1.5G"):
    return simulate(make(rows, sweep))


def test_series_resistor_with_unequal_ports(make):
    s = run(make, [port(2, "b", "75"), port(1, "a", "50"), ("resistor", "R1", ["a", "b"], {"value": "25"})]).s
    assert s.ports == [1, 2] and s.z0 == [50, 75]
    expected = [[(25 + 75 - 50) / 150, 2 * np.sqrt(50 * 75) / 150], [2 * np.sqrt(50 * 75) / 150, (25 + 50 - 75) / 150]]
    np.testing.assert_allclose(s.values, np.broadcast_to(expected, (5, 2, 2)), atol=1e-12)


def test_quarter_wave_line_formula(make):
    """A line of 75 ohms between 50 ohm ports, which do not share a ground with the line's symbol pins."""
    s = run(make, [port(1, "a"), port(2, "b"), ("tline", "TL1", ["a", "0", "b", "0"], {"z0": "75", "td": "0.25n"})]).s
    th = 2 * np.pi * s.freqs * 0.25e-9
    den = 2 * np.cos(th) + 1j * (75 / 50 + 50 / 75) * np.sin(th)
    np.testing.assert_allclose(s.values[:, 1, 0], 2 / den, rtol=1e-9)
    np.testing.assert_allclose(s.values[:, 0, 0], 1j * (75 / 50 - 50 / 75) * np.sin(th) / den, atol=1e-12)


def test_other_sources_do_not_change_them(make):
    rows = [port(1, "a"), port(2, "b"), ("capacitor", "C1", ["a", "b"], {"value": "1p"})]
    alone = run(make, rows).s.values
    source = [("vsin", "V9", ["x", "0"], {"ac": "5"}), ("capacitor", "C9", ["x", "y"], {}), ("resistor", "R9", ["y", "0"], {})]
    np.testing.assert_allclose(run(make, rows + source).s.values, alone, rtol=1e-12)


def test_lossless_three_port_is_unitary(make):
    s = run(make, [port(1, "a"), port(2, "b"), port(3, "c", "100"),
                   *[("inductor", f"L{i}", [n, "m"], {"value": "3n"}) for i, n in enumerate("abc")],
                   ("capacitor", "C1", ["m", "0"], {"value": "2p"})]).s
    for m in s.values:
        np.testing.assert_allclose(m @ m.conj().T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(m, m.T, atol=1e-12)


def test_butterworth_filter_example(lib):
    sch, _ = fileio.load("examples/lowpass_s_parameters.schx", lib)
    s = simulate(build_circuit(sch, lib)).s
    np.testing.assert_allclose(np.abs(s.values[:, 1, 0]) ** 2, 1 / (1 + (s.freqs / 100e6) ** 10), rtol=5e-3)


def test_port_numbering_problems_are_noted(make):
    rows = [port(1, "a"), ("rfport", "P2", ["a", "0"], {"num": "1"})]
    results = run(make, rows)
    assert results.s is None and results.ac is not None
    assert results.notes == ["No S-parameters: P1 and P2 are both port 1."]


def test_touchstone_layout(make):
    rows = [port(1, "a"), port(2, "b"), port(3, "c"), port(4, "d"), port(5, "d")]
    text = touchstone(run(make, rows, ".ac lin 1 1G 1G").s, "Five")
    body = [ln for ln in text.splitlines() if ln[0] not in "!#"]
    assert "# Hz S RI R 50" in text and len(body) == 10  # each row of 5 takes two lines
    assert body[0].split()[0] == "1000000000" and len(body[0].split()) == 9 and len(body[1].split()) == 2
    with pytest.raises(SimulationError, match="different"):
        touchstone(run(make, [port(1, "a"), port(2, "a", "75")]).s)


@pytest.mark.parametrize("form", ["DB", "MA", "RI"])
def test_touchstone_number_formats(make, form):
    s = run(make, [port(1, "a"), port(2, "b"), ("resistor", "R1", ["a", "b"], {"value": "50"}),
                   ("capacitor", "C1", ["b", "0"], {"value": "10p"})], ".ac dec 3 1Meg 1G").s
    text = touchstone(s, form=form)
    assert f"# Hz S {form} R 50" in text
    np.testing.assert_allclose(parse_touchstone(text, 2).values, s.values, rtol=1e-8)
    s.values[0, 0, 1] = 0  # has no decibels
    np.testing.assert_allclose(parse_touchstone(touchstone(s, form=form), 2).values, s.values, rtol=1e-8, atol=2e-15)
