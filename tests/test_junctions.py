"""Microstrip junctions: the formulas against a numerical solution, and the parts in a circuit."""

import math

import flat_metal as metal
import ngspice
import numpy as np
import pytest

from cktsim.core import junctions
from cktsim.core.analysis import ACSweep, run_ac, simulate
from cktsim.core.errors import SimulationError
from cktsim.core.planar import LIGHT, Microstrip
from cktsim.core.spice_out import with_ideal_lines

H = 1e-3  # the numerical solutions are for a height of 1, and capacitance and inductance follow the height
EDGE = metal.TINY
BOARD = {"er": "9.8", "h": "0.635mm", "t": "5um", "tand": "0.001", "rho": "1.72e-8"}
BOTH = pytest.mark.parametrize("er", [2.2, 9.8])


def lines(er, *widths):
    return [Microstrip(w * H, er, 0.0, None, H) for w in widths]


def static(shape):
    (mode,) = shape.modes()
    return mode.c / LIGHT, 1 / (mode.a * LIGHT)


# -- formulas ----------------------------------------------------------------------------
@pytest.mark.parametrize("er", [2.2, 4.4, 9.8])
@pytest.mark.parametrize("w", [0.3, 1, 3])
def test_open_end(w, er):
    assert junctions.open_end(*lines(er, w)) == pytest.approx(metal.line(w, er)[1] * H, rel=0.06)


@pytest.mark.parametrize("w", [0.3, 1, 2.5])
@pytest.mark.parametrize("s", [0.2, 0.5, 1])
def test_gap(w, s):
    c = metal.capacitance([(0, 6, 0, w), (6 + s, 12 + s, 0, w)], 9.8, split=6 + s / 2) * H
    found = junctions.gap(*lines(9.8, w, w), s * H)
    whole = metal.line(w, 9.8)[1] * H
    assert found.across == pytest.approx(-c[0, 1], abs=max(-0.15 * c[0, 1], 0.08 * whole))
    assert found.ends[0] == pytest.approx(c.sum() / 2 - metal.line(w, 9.8)[0] * 6 * H - whole, abs=0.1 * whole)
    assert found.ends[0] == pytest.approx(found.ends[1])


def test_a_wide_gap_is_two_open_ends():
    one, two = lines(9.8, 0.5, 1.2)
    found = junctions.gap(one, two, 10 * H)
    assert found.across < 1e-20
    assert found.ends == pytest.approx((junctions.open_end(one), junctions.open_end(two)), rel=1e-3)
    assert junctions.gap(two, one, 0.3 * H).ends == junctions.gap(one, two, 0.3 * H).ends[::-1]


@pytest.mark.parametrize("wide, narrow", [(1, 0.5), (1.5, 1), (2, 1), (3, 1), (4, 2), (5, 1)])
def test_step(wide, narrow):
    # the same cells in every solution, so that their errors cancel
    size = {"xs": (0, 6, 12), "ys": (-wide / 2, -narrow / 2, narrow / 2, wide / 2)}
    halves = [(0, 6, -wide / 2, wide / 2), (6, 12, -narrow / 2, narrow / 2)]
    for er in (2.2, 9.8):
        c = metal.capacitance(halves, er, **size) - sum(
            metal.capacitance([(0, 12, -w / 2, w / 2)], er, **size) for w in (wide, narrow)) / 2
        assert junctions.step(*lines(er, wide, narrow)).shunt == pytest.approx(c * H, rel=0.15)

    def side(x, y):
        return -1 if x < EDGE and abs(y) < wide / 2 - EDGE or x > 12 - EDGE and abs(y) < narrow / 2 - EDGE else int(y < 0)

    def straight(w):
        return metal.inductance([(0, 12, -w / 2, w / 2)],
                                lambda _x, y: 0 if y > w / 2 - EDGE else 1 if y < EDGE - w / 2 else -1, **size)[0, 0]

    henries = metal.inductance(halves, side, **size)[0, 0] - (straight(wide) + straight(narrow)) / 2
    found = junctions.step(*lines(4.4, narrow, wide)).arms
    assert sum(found) == pytest.approx(henries * H, rel=0.1)
    assert found[0] > found[1] > 0  # the narrow line has more inductance


@BOTH
@pytest.mark.parametrize("w", [0.3, 1, 3])
def test_bend(w, er):
    farads = metal.capacitance([(-6, 0, 0, w), (0, w, 0, w), (0, w, -6, 0)], er) - 2 * metal.arm(w, 6, er)
    found = junctions.bend(*lines(er, w), mitered=False)
    assert found.shunt == pytest.approx(farads * H, abs=0.05 * er * junctions.EPS0 * (w + 2) ** 2 * H + 3e-15)

    def solve(long):
        def side(x, y):
            if x < EDGE - long and EDGE < y < w - EDGE or y < EDGE - long and EDGE < x < w - EDGE:
                return -1
            return int(y < w - EDGE and x < w - EDGE)
        return metal.inductance([(-long, 0, 0, w), (0, w, 0, w), (0, w, -long, 0)], side)[0, 0] - 2 * metal.arm(w, long)

    assert sum(found.arms) == pytest.approx(metal.without_tail(solve) * H, abs=75e-12)
    assert w < 1 or junctions.bend(*lines(er, w), mitered=True).shunt < 0.9 * found.shunt


@BOTH
@pytest.mark.parametrize("through, branch", [(1, 1), (1, 0.3), (2, 1), (3, 1)])
def test_tee(through, branch, er):
    a, b = through / 2, branch / 2

    def shape(long):
        return [(-long - b, long + b, -a, a), (-b, b, -long - a, -a)]

    def side(long):
        def number(x, y):
            if abs(x) > long + b - EDGE and abs(y) < a - EDGE or y < EDGE - long - a and abs(x) < b - EDGE:
                return -1
            return 0 if y > a - EDGE else 1 if x < 0 else 2
        return number

    found = junctions.tee(*lines(er, through, through, branch))
    (first, second, third), turns, shunt = (np.squeeze(v) for v in found.at(np.array([1e6])))
    assert first == second and turns == pytest.approx(1, abs=1e-6)
    (c, henries), (c3, henries3) = (static(shape) for shape in lines(er, through, branch))
    farads = metal.capacitance(shape(6), er) - 2 * metal.arm(through, 6, er) - metal.arm(branch, 6, er)
    # no more than what 0.35 mm of these lines have
    assert shunt / (2e6 * np.pi) + 2 * first * c + third * c3 == pytest.approx(farads * H, abs=0.35 * c * H)

    def solve(long):
        m = metal.inductance(shape(long), side(long))
        return np.array([m[1, 1] + m[1, 2] - metal.arm(through, long), -m[1, 2] - metal.arm(branch, long)])

    assert [first * henries, third * henries3] == pytest.approx(metal.without_tail(solve) * H, abs=60e-12)


CROSSINGS = pytest.mark.parametrize("one, two", [(1, 1), (1, 0.5), (2, 1), (2, 2), (1, 3)])


@CROSSINGS
@BOTH
def test_cross_capacitance(one, two, er):
    a, b = one / 2, two / 2
    farads = (metal.capacitance([(-6 - b, 6 + b, -a, a), (-b, b, -6 - a, 6 + a)], er)
              - 2 * metal.arm(one, 6, er) - 2 * metal.arm(two, 6, er))
    found = junctions.cross([one * H, two * H] * 2, er, H)
    assert sum(found.ends) == pytest.approx(farads * H, abs=6e-15)


@CROSSINGS
def test_cross_inductance(one, two):
    a, b = one / 2, two / 2

    def solve(long):
        def side(x, y):
            if abs(x) > long + b - EDGE and abs(y) < a - EDGE or abs(y) > long + a - EDGE and abs(x) < b - EDGE:
                return -1
            return (0 if x > 0 else 1) if y > 0 else (2 if x < 0 else 3)
        m = metal.inductance([(-long - b, long + b, -a, a), (-b, b, -long - a, long + a)], side)
        # currents straight through each line, and around a corner
        return [np.array(v) @ m @ v - rest for v, rest in (
            ([1, 1, 0, 0], 2 * metal.arm(one, long)), ([0, 1, 1, 0], 2 * metal.arm(two, long)),
            ([0, 1, 0, 0], metal.arm(one, long) + metal.arm(two, long)))]

    p, q, *_ = (found := junctions.cross([one * H, two * H] * 2, 9.8, H)).arms
    assert [2 * p, 2 * q, p + q + found.middle] == pytest.approx(
        metal.without_tail(lambda long: np.array(solve(long))) * H, abs=30e-12)


@BOTH
@pytest.mark.parametrize("inner, outer, degrees", [(0.5, 4, 60), (0.5, 4, 90), (0.5, 2, 60), (0.3, 6, 30), (1, 15, 90)])
def test_radial_stub(inner, outer, degrees, er):
    angle = math.radians(degrees)
    stub = junctions.radial_stub(*lines(er, 1), inner * H, outer * H, angle, 0.0, 0.0)
    assert stub.shunt == pytest.approx(metal.fan(inner, outer, angle, er) * H, rel=0.1)
    # below resonance it is like the inductor and capacitor that stand in for it in transient analysis
    w = 2 * np.pi * (f := 0.3 / (2 * np.pi * math.sqrt(stub.series * stub.shunt)))
    lumped = w * stub.shunt / (1 - w * w * stub.series * stub.shunt)
    assert stub.admittance(np.array([f]))[0] == pytest.approx(1j * lumped, rel=0.02)


# -- parts ---------------------------------------------------------------------------------
SRC = ("vsin", "V1", ["in", "0"], {})
PARTS = [
    ("mopen", 1, {"w": "0.6mm"}),
    ("mgap", 2, {"w1": "0.6mm", "w2": "1mm", "s": "0.2mm"}),
    ("mstep", 2, {"w1": "1.5mm", "w2": "0.6mm"}),
    ("mbend", 2, {"w": "0.6mm"}),
    ("mmbend", 2, {"w": "0.6mm"}),
    ("mtee", 3, {"w1": "0.6mm", "w2": "0.9mm", "w3": "0.6mm"}),
    ("mcross", 4, {"w1": "0.6mm", "w2": "1mm", "w3": "0.6mm", "w4": "1mm"}),
    ("mrstub", 1, {"ri": "0.3mm", "ro": "3mm", "alpha": "60"}),
]
EACH = pytest.mark.parametrize("kind, pins, props", PARTS, ids=[p[0] for p in PARTS])
JOINED = {"mstep", "mbend", "mmbend", "mtee", "mcross"}


def with_ports(kind, pins, props, **board):
    nets = [f"n{n}" for n in range(1, pins + 1)]
    return [("msubstrate", "Subst1", [], BOARD | board), (kind, "MS1", nets, {"subst": "Subst1"} | props),
            *(("rfport", f"P{n}", [net, "0"], {"num": str(n)}) for n, net in enumerate(nets, 1))]


@EACH
def test_parts_are_passive_and_reciprocal(make, kind, pins, props):
    s = simulate(make(with_ports(kind, pins, props), ".ac lin 41 1Meg 10G")).s.values
    np.testing.assert_allclose(s, s.transpose(0, 2, 1), atol=1e-9)
    # an arm of negative length has negative loss, which the line on the pin makes up for
    assert max(np.linalg.norm(at, 2) for at in s) < (1.001 if kind == "mtee" else 1 + 1e-9)


@EACH
def test_without_loss_all_power_comes_out(make, kind, pins, props):
    for s in simulate(make(with_ports(kind, pins, props, tand="0", rho="0"), ".ac lin 5 1G 10G")).s.values:
        np.testing.assert_allclose(s.conj().T @ s, np.eye(pins), atol=1e-9)


@EACH
def test_parts_at_dc_and_in_time(make, kind, pins, props):
    nets = [f"n{n}" for n in range(1, pins + 1)]
    rows = [("msubstrate", "Subst1", [], BOARD), ("vpulse", "V1", ["in", "0"], {
                "v1": "0", "v2": "2", "td": "0.1n", "tr": "50p", "tf": "50p", "pw": "10n", "per": "20n"}),
            ("resistor", "R0", ["in", "n1"], {"value": "50"}),
            (kind, "MS1", nets, {"subst": "Subst1"} | props),
            *(("resistor", f"R{n}", [net, "0"], {"value": "50"}) for n, net in enumerate(nets[1:], 1))]
    results = simulate(make(rows, ".op\n.tran 5p 3n"))
    end = 2 / pins if kind in JOINED else 2.0
    for net in nets[1:] if kind in JOINED else nets[:1]:
        v = results.tran.voltages[net]
        assert results.op.voltages[net] == pytest.approx(0, abs=1e-9)
        assert v[-1] == pytest.approx(end, rel=1e-3)
        assert v.max() < 1.1 * end and v.min() > -0.1 * end
    note = "plain connections" if kind in {"mbend", "mmbend", "mtee", "mcross"} else "leaves out the loss"
    assert [note in n for n in results.notes if "transient" in n] == [True]


def test_equal_widths_make_no_step(make):
    s = simulate(make(with_ports("mstep", 2, {"w1": "1mm", "w2": "1mm"}), ".ac lin 1 5G 5G")).s.values
    np.testing.assert_allclose(s[0], [[0, 1], [1, 0]], atol=1e-12)


def test_an_open_end_is_like_a_little_more_line(make):
    def current(long, *more):
        rows = [SRC, ("msubstrate", "Subst1", [], BOARD | {"tand": "0", "rho": "0"}),
                ("mline", "TL1", ["in", "end"], {"subst": "Subst1", "w": "0.6mm", "l": f"{long!r}"}), *more,
                ("resistor", "R1", ["end", "0"], {"value": "1e12"})]
        return run_ac(make(rows), ACSweep("lin", 1, 1e9, 1e9)).currents["V1"][0]

    shape = Microstrip(0.6e-3, 9.8, 5e-6, None, 0.635e-3)
    longer = 10e-3 + junctions.open_end(shape) / static(shape)[0]
    end = ("mopen", "MS1", ["end"], {"subst": "Subst1", "w": "0.6mm"})
    assert current(10e-3, end) == pytest.approx(current(longer), rel=2e-3)


def test_a_mitered_bend_reflects_less(make):
    def reflection(kind):
        return abs(simulate(make(with_ports(kind, 2, {"w": "0.6mm"}), ".ac lin 1 10G 10G")).s.values[0, 0, 0])

    assert reflection("mmbend") < 0.5 * reflection("mbend")


@pytest.mark.parametrize("kind, pins, props, words", [
    ("mopen", 1, {"w": "0"}, "w must be greater than zero"),
    ("mopen", 1, {"w": "1mm", "subst": "Other"}, "no substrate called 'Other'"),
    ("mrstub", 1, {"ri": "2mm", "ro": "1mm", "alpha": "60"}, "outer radius must be larger"),
    ("mrstub", 1, {"ri": "1mm", "ro": "2mm", "alpha": "400"}, "less than 360"),
])
def test_errors(make, kind, pins, props, words):
    with pytest.raises(SimulationError, match=words):
        run_ac(make(with_ports(kind, pins, props)), ACSweep("lin", 1, 1e9, 1e9))


@pytest.mark.parametrize("kind, pins, props, words", [
    ("mbend", 2, {"w": "20mm"}, "MS1: width / height is 31.5, outside 0.2 to 6"),
    ("mgap", 2, {"w1": "0.6mm", "w2": "0.6mm", "s": "10um"}, "spacing / height is"),
    ("mstep", 2, {"w1": "3mm", "w2": "0.2mm"}, "the ratio of the widths is 15"),
    ("mcross", 4, {"w1": "0.6mm", "w2": "1mm", "w3": "0.9mm", "w4": "1mm"}, "opposite arms have different widths"),
])
def test_notes_name_what_is_outside_the_formulas(make, kind, pins, props, words):
    result = simulate(make(with_ports(kind, pins, props), ".ac lin 1 1G 1G"))
    assert len(result.notes) == 1
    assert words in result.notes[0]


@pytest.mark.parametrize("kind", ["mtee", "mbend"])
def test_a_note_names_too_high_a_frequency(make, kind):
    pins, props = next((n, p) for k, n, p in PARTS if k == kind)
    result = simulate(make(with_ports(kind, pins, props), ".ac lin 2 1G 40G"))
    assert len(result.notes) == 1 and "MS1: the microstrip formulas were made for frequencies up to" in result.notes[0]


@ngspice.needs_ngspice
@EACH
def test_exported_junctions_match_ngspice(make, tmp_path, kind, pins, props):
    nets = ["a", "b", "c", "d"][:pins]
    rows = [SRC, ("resistor", "R0", ["in", "a"], {"value": "50"}), ("msubstrate", "Subst1", [], BOARD | {"tand": "0", "rho": "0"}),
            (kind, "MS1", nets, {"subst": "Subst1"} | props),
            *(("resistor", f"R{n}", [net, "0"], {"value": "30"}) for n, net in enumerate(nets[1:], 1))]
    circuit = make(rows, ".ac dec 5 1Meg 20Meg" if kind in JOINED - {"mstep"} else ".ac dec 5 10Meg 1G")
    ours = simulate(circuit).ac
    _freqs, reference = ngspice.ac(with_ideal_lines(circuit), tmp_path)
    for net in ["in", *nets]:
        np.testing.assert_allclose(ours.voltages[net], reference[net], atol=2e-3 if kind == "mrstub" else 3e-4)
