"""Microstrip and stripline: the formulas against a numerical solution, and the parts against exact cases."""

import cross_section
import ngspice
import numpy as np
import pytest
from schemcap.core import edits, fileio
from schemcap.core.model import Schematic
from schemcap.core.netlist import build_circuit
from schemcap.core.symbols import load_builtin_library

from cktsim.core.analysis import ACSweep, run_ac, simulate
from cktsim.core.errors import SimulationError
from cktsim.core.planar import ETA, LIGHT, Microstrip, Stripline, series_and_shunt
from cktsim.core.spice_out import with_ideal_lines

SRC = ("vsin", "V1", ["in", "0"], {})
COPPER = 1.72e-8
BOARD = {"er": "4.4", "h": "1.6mm", "t": "35um", "tand": "0.02"}
PLANES = {"er": "4.4", "b": "1.6mm", "t": "35um", "tand": "0.02"}


def r(ref, a, b, value):
    return ("resistor", ref, [a, b], {"value": value})


def port(n, net):
    return ("rfport", f"P{n}", [net, "0"], {"num": str(n)})


def worst(pairs) -> float:
    """Largest difference in percent."""
    return max(abs(100 * (ours / reference - 1)) for ours, reference in pairs)


# -- formulas ------------------------------------------------------------------------------
@pytest.mark.parametrize("er", [1.0, 2.2, 4.4, 9.8])
def test_microstrip_matches_the_numerical_solution(er):
    z, e = [], []
    for w in (0.2, 0.5, 1, 3, 8):
        for t in (0, 0.02, 0.1):
            ((c, a),) = cross_section.microstrip(w, t, er)
            (mode,) = Microstrip(w, er, t, None, 1.0).modes()
            z.append((mode.z, 1 / np.sqrt(c * a)))
            e.append((mode.permittivity, c / a))
    assert worst(z) < 0.3 and worst(e) < 0.6


@pytest.mark.parametrize("er", [1.0, 4.4, 9.8])
def test_coupled_microstrip_matches_the_numerical_solution(er):
    z, e = [], []
    for w in (0.3, 1, 2):
        for s in (0.1, 0.3, 1, 3):
            for t in (0, 0.02, 0.1):
                for (c, a), mode in zip(cross_section.microstrip(w, t, er, s), Microstrip(w, er, t, s, 1.0).modes(), strict=True):
                    z.append((mode.z, 1 / np.sqrt(c * a)))
                    e.append((mode.permittivity, c / a))
    assert worst(z) < 2.2 and worst(e) < 2.5


@pytest.mark.parametrize("below, limit", [(None, 0.7), (0.4, 0.7), (0.3, 0.7), (0.2, 1.2), (0.1, 2.5)])
def test_stripline_matches_the_numerical_solution(below, limit):
    pairs = []
    for w in (0.1, 0.2, 0.5, 1, 2):
        for t in (0.005, 0.05):
            (a,) = cross_section.stripline(w, t, below)
            pairs.append((Stripline(w, 1.0, t, None, 1.0, below).modes()[0].z, 1 / a))
    assert worst(pairs) < limit


def test_coupled_stripline_matches_the_numerical_solution():
    even, odd = [], []
    for w in (0.2, 0.5, 1, 2):
        for s in (0.05, 0.1, 0.5):
            for t in (0, 0.01, 0.05):
                a = cross_section.stripline(w, t, None, s)
                modes = Stripline(w, 1.0, t, s, 1.0).modes()
                even.append((modes[0].z, 1 / a[0]))
                odd.append((modes[1].z, 1 / a[1]))
    assert worst(even) < 3 and worst(odd) < 2


def test_loose_coupling_of_striplines_matches_the_numerical_solution():
    for t in (0.02, 0.08):
        for w in (0.3, 1, 2):
            for s in (0.5, 1, 2):
                ours, exact = ((o - e) / (o + e) for e, o in (
                    [1 / m.z for m in Stripline(w, 4.4, t, s, 1.0).modes()], cross_section.stripline(w, t, None, s)))
                assert ours == pytest.approx(exact, rel=0.16)


def test_strips_far_apart_do_not_couple():
    for pair in (Microstrip(1.0, 4.4, 0.02, 9.0, 1.0), Stripline(1.0, 4.4, 0.02, 5.0, 1.0)):
        alone = (Microstrip(1.0, 4.4, 0.02, None, 1.0) if isinstance(pair, Microstrip) else Stripline(1.0, 4.4, 0.02, None, 1.0)).modes()[0].z
        assert [m.z for m in pair.modes()] == pytest.approx([alone, alone], rel=0.02)


def ohms_per_square(solve, shape, size, step):
    """The incremental inductance rule, with the numerical solution."""
    more, less = (np.array(solve(shape.recessed(d), size + 2 * d)) for d in (step, -step))
    return (1 / more - 1 / less) / (2 * step) / ETA


@pytest.mark.parametrize("gap, limit", [(None, 3), (0.3, 8)])
def test_conductor_loss_matches_the_numerical_solution(gap, limit):
    def microstrip(s, h):
        return [a for _c, a in cross_section.microstrip(s.width / h, s.thickness / h, 1.0, s.gap and s.gap / h)]

    def stripline(s, b):
        return cross_section.stripline(s.width / b, s.thickness / b, None, s.gap and s.gap / b)

    freqs = np.array([1e12])  # the current is in the skin only
    skin = np.sqrt(np.pi * freqs[0] * 4e-7 * np.pi * COPPER)
    for w in (0.3, 1, 3):
        for shape, solve in ((Microstrip(w, 1.0, 0.03, gap, 1.0), microstrip), (Stripline(w, 1.0, 0.03, gap, 1.0), stripline)):
            ours = [series.real[0] / skin for series, _shunt in series_and_shunt(shape, freqs, COPPER)]
            assert worst(zip(ours, ohms_per_square(solve, shape, 1.0, 6e-4), strict=True)) < limit


def test_microstrip_goes_from_its_static_values_towards_the_dielectric():
    for gap in (None, 0.5e-3):
        shape = Microstrip(1e-3, 9.8, 0.0, gap, 1e-3)
        for (z, e), mode in zip(shape.with_frequency(np.array([0, 1e6, 5e9, 1e10, 1e12])), shape.modes(), strict=True):
            assert (z[0], e[0]) == pytest.approx((mode.z, mode.permittivity), rel=1e-9)
            assert e[1] == pytest.approx(e[0], rel=1e-4)
            assert np.all(np.diff(e) > 0) and 9.6 < e[-1] < 9.8


# -- parts -----------------------------------------------------------------------------------
def test_low_frequency_resistance_is_that_of_the_metal(make):
    rows = [SRC, r("R1", "in", "a", "1"), ("mline", "TL1", ["a", "b"], {"w": "1mm", "l": "1"}), r("R2", "b", "0", "1"),
            ("msubstrate", "Subst1", [], BOARD)]
    volts = run_ac(make(rows), ACSweep("lin", 2, 0, 10)).voltages
    metal = COPPER / (1e-3 * 35e-6)
    assert volts["b"] == pytest.approx([1 / (2 + metal)] * 2, rel=1e-4)


def test_stripline_loss_and_delay(make):
    rows = [port(1, "a"), port(2, "b"), ("sline", "TL1", ["a", "b"], {"w": "{w}", "l": "0.1"}), ("ssubstrate", "Subst1", [], {**PLANES, "rho": "0"})]
    w = 0.686e-3
    z = Stripline(w, 4.4, 35e-6, None, 1.6e-3).modes()[0].z
    rows[0][3]["z0"] = rows[1][3]["z0"] = repr(z)
    s = simulate(make(rows, f".param w={w}\n.ac lin 3 1G 5G")).s
    travel = 2j * np.pi * s.freqs * np.sqrt(4.4 * (1 - 0.02j)) / LIGHT * 0.1
    np.testing.assert_allclose(s.values[:, 1, 0], np.exp(-travel), rtol=2e-4)
    assert np.all(np.abs(s.values[:, 0, 0]) < 0.011)


def test_a_line_equals_its_two_halves(make):
    long = [("mline", "TL1", ["a", "b"], {"l": "40mm"})]
    halves = [("mline", "TL1", ["a", "m"], {"l": "20mm"}), ("mline", "TL2", ["m", "b"], {"l": "20mm"})]
    ends = [port(1, "a"), port(2, "b"), ("msubstrate", "Subst1", [], BOARD)]
    one, two = (simulate(make(ends + lines, ".ac dec 10 1Meg 20G")).s.values for lines in (long, halves))
    np.testing.assert_allclose(one, two, atol=1e-9)


def test_a_very_lossy_line_absorbs_everything(make):
    rows = [port(1, "a"), port(2, "b"), ("mline", "TL1", ["a", "b"], {"l": "9"}), ("msubstrate", "Subst1", [], {**BOARD, "tand": "5"})]
    s = simulate(make(rows, ".ac lin 3 10G 20G")).s.values
    assert np.all(np.isfinite(s)) and np.all(np.abs(s[:, 1, 0]) < 1e-12)


@pytest.mark.parametrize("line, substrate, shape", [
    ("mcoupled", ("msubstrate", {**BOARD, "tand": "0", "rho": "0"}), Microstrip(1e-3, 4.4, 35e-6, 0.3e-3, 1.6e-3)),
    ("scoupled", ("ssubstrate", {**PLANES, "tand": "0", "rho": "0"}), Stripline(1e-3, 4.4, 35e-6, 0.3e-3, 1.6e-3)),
])
def test_coupled_lines_have_an_even_and_an_odd_mode(make, line, substrate, shape):
    """Driven with equal and with opposite voltages, against the exact impedance of one open line."""
    kind, props = substrate
    freqs = np.linspace(0.3e9, 3e9, 7)
    for (z, e), volts in zip(shape.with_frequency(freqs), ("1", "-1"), strict=True):
        rows = [SRC, ("vsin", "V2", ["c", "0"], {"ac": volts}), (line, "MS1", ["in", "x", "y", "c"], {"w": "1mm", "s": "0.3mm", "l": "20mm"}),
                (kind, "Subst1", [], props)]
        got = run_ac(make(rows), ACSweep("lin", 7, 0.3e9, 3e9))
        angle = 2 * np.pi * freqs * np.sqrt(e) / LIGHT * 20e-3
        np.testing.assert_allclose(got.voltages["x"], 1 / np.cos(angle), rtol=1e-6)
        np.testing.assert_allclose(got.currents["V1"], -1j * np.tan(angle) / z, rtol=1e-6)


def test_parts_are_passive_and_reciprocal(make):
    rows = [port(n, net) for n, net in enumerate("abcd", 1)]
    for line, kind, props in (("mcoupled", "msubstrate", BOARD), ("scoupled", "ssubstrate", PLANES)):
        part = (line, "MS1", list("abcd"), {"w": "1mm", "s": "0.2mm", "l": "30mm"})
        s = simulate(make([*rows, part, (kind, "Subst1", [], props)], ".ac dec 20 1Meg 15G")).s.values
        np.testing.assert_allclose(s, s.transpose(0, 2, 1), atol=1e-12)
        assert np.linalg.norm(s, 2, axis=(1, 2)).max() <= 1 + 1e-9


def test_transient_uses_the_low_frequency_delay(make):
    rows = [("vpulse", "V1", ["in", "0"], {"v1": "0", "v2": "1", "tr": "10p", "tf": "10p", "pw": "1", "per": "2"}), r("R1", "in", "a", "50"),
            ("mline", "TL1", ["a", "b"], {"w": "3mm", "l": "100mm"}), r("R2", "b", "0", "50"), ("msubstrate", "Subst1", [], BOARD)]
    results = simulate(make(rows, ".op\n.tran 1p 2n"))
    (mode,) = Microstrip(3e-3, 4.4, 35e-6, None, 1.6e-3).modes()
    t, v = results.tran.times, results.tran.voltages["b"]
    assert np.interp(0.25, v[:t.searchsorted(1e-9)], t[:t.searchsorted(1e-9)]) == pytest.approx(
        0.1 * np.sqrt(mode.permittivity) / LIGHT + 5e-12, rel=2e-3)
    assert v[-1] == pytest.approx(0.5, abs=1e-3)
    assert any("leaves out the loss" in note for note in results.notes)


@ngspice.needs_ngspice
def test_exported_lines_match_ngspice(make, tmp_path):
    """At low frequency and without loss, a line equals the ideal one in the exported netlist."""
    rows = [SRC, r("R1", "in", "a", "50"), ("microstrip", "TL1", ["a", "b"], {"l": "{2*x}"}),
            ("mline", "TL2", ["b", "c"], {"l": "{x}"}), ("sline", "TL3", ["c", "d"], {"subst": "Subst2", "l": "{x}"}), r("R2", "d", "0", "20"),
            ("msubstrate", "Subst1", [], {**BOARD, "h": "0.1mm", "tand": "0", "rho": "0"}), ("ssubstrate", "Subst2", [], {**PLANES, "tand": "0", "rho": "0"})]
    circuit = make(rows, ".param x=0.4\n.ac dec 20 1Meg 30Meg")
    ours = simulate(circuit).ac
    freqs, reference = ngspice.ac(with_ideal_lines(circuit), tmp_path)
    np.testing.assert_allclose(ours.freqs, freqs, rtol=1e-9)
    for net, volts in reference.items():
        np.testing.assert_allclose(ours.voltages[net], volts, atol=2e-4)


@pytest.mark.parametrize("text, meters", [("0.1cm", 1e-3), ("1mm", 1e-3), ("0.04in", 1.016e-3), ("40mil", 1.016e-3), ("1000um", 1e-3), ("1e-3", 1e-3)])
def test_length_units(make, text, meters):
    def reflection(width):
        rows = [port(1, "a"), port(2, "b"), ("mline", "TL1", ["a", "b"], {"w": width}), ("msubstrate", "Subst1", [], BOARD)]
        return simulate(make(rows, ".ac lin 1 1G 1G")).s.values[0, 0, 0]
    assert reflection(text) == pytest.approx(reflection(repr(meters)), rel=1e-9)


@pytest.mark.parametrize("line, props, base, words", [
    ("mline", {"w": "3"}, ("msubstrate", {}), "Lengths need a unit"),
    ("mline", {"w": "0"}, ("msubstrate", {}), "greater than zero"),
    ("mline", {"l": "20"}, ("msubstrate", {}), "Lengths need a unit"),
    ("mline", {"subst": "Subst7"}, ("msubstrate", {}), "no substrate called 'Subst7'"),
    ("mline", {}, ("ssubstrate", {}), "needs a microstrip substrate"),
    ("sline", {}, ("msubstrate", {}), "needs a stripline substrate"),
    ("sline", {}, ("ssubstrate", {"h1": "1.59mm"}), "does not fit"),
    ("scoupled", {}, ("ssubstrate", {"h1": "0.3mm"}), "midway"),
    ("mline", {}, ("msubstrate", {"er": "0.5"}), "1 or more"),
])
def test_errors(make, line, props, base, words):
    nets = ["in", "b", "c", "d"][:4 if line == "scoupled" else 2]
    rows = [SRC, (line, "TL1", nets, props), r("R1", "b", "0", "50"), (base[0], "Subst1", [], base[1])]
    with pytest.raises(SimulationError, match=words):
        run_ac(make(rows, ".ac dec 5 1Meg 1G"))


def test_notes_name_what_is_outside_the_formulas(make):
    rows = [SRC, ("mcoupled", "MS1", ["in", "b", "c", "d"], {"s": "50um"}), r("R1", "b", "0", "50"), ("msubstrate", "Subst1", [], {})]
    notes = simulate(make(rows, ".ac dec 5 1G 40G")).notes
    assert any("MS1: spacing / height is 0.05, outside 0.1 to 10" in n for n in notes)
    assert any("up to 25 GHz" in n for n in notes)
    assert not simulate(make([*rows[:1], ("mcoupled", "MS1", ["in", "b", "c", "d"], {}), *rows[2:]], ".ac dec 5 1G 10G")).notes


def test_a_step_changes_the_substrate(make):
    rows = [port(1, "a"), port(2, "b"), ("mline", "TL1", ["a", "b"], {}), ("msubstrate", "Subst1", [], BOARD)]
    runs = simulate(make(rows, ".ac lin 2 1G 2G\n.step Subst1.er list 2 10")).runs
    assert abs(runs[0][1].s.values[1, 0, 0] - runs[1][1].s.values[1, 0, 0]) > 0.01


def test_the_substrate_lists_its_metal_above_its_dielectric(lib, tmp_path):
    def keys(library):
        return [p.key for p in library.get("msubstrate").props]

    assert keys(lib) == ["t", "rho", "er", "h", "tand"]
    # a schematic saved with the earlier order takes the new one, and keeps its values
    old = load_builtin_library()
    assert keys(old) == ["er", "h", "t", "tand", "rho"]
    sch = Schematic()
    edits.place_component(sch, old, "msubstrate", 0, 0).props["er"] = "3.55"
    fileio.save(sch, old, tmp_path / "old.schx")
    (part,) = fileio.load(tmp_path / "old.schx", lib)[0].components.values()
    assert part.symbol_id == "msubstrate" and part.props["er"] == "3.55"


def test_examples(lib):
    def s(name, f):
        sch, _ = fileio.load(f"examples/{name}.schx", lib)
        result = simulate(build_circuit(sch, lib))
        assert not result.notes
        return 20 * np.log10(np.abs(result.s.values[np.abs(result.s.freqs - f).argmin(), :, 0]))

    assert s("microstrip_filter", 2.45e9)[1] > -1.6 and s("microstrip_filter", 1.8e9)[1] < -45
    assert s("microstrip_feed", 5e9)[0] < -25 and s("microstrip_feed", 5e9)[1] > -0.1
    _match, through, coupled, isolated = s("stripline_coupler", 2e9)
    assert through > -0.6 and coupled == pytest.approx(-10, abs=0.2) and isolated < -40
