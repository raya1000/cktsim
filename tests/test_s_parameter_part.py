import re
from pathlib import Path

import numpy as np
import pytest
from ngspice import ac, needs_ngspice
from schemcap.core import fileio
from schemcap.core.edits import place_component
from schemcap.core.netlist import Circuit, Element, Net, build_circuit
from schemcap.core.symbols import SymbolDef

from cktsim.core.analysis import simulate
from cktsim.core.block_maker import choose, terminals
from cktsim.core.block_maker import make as make_block
from cktsim.core.directives import collected
from cktsim.core.errors import SimulationError
from cktsim.core.touchstone import parse_touchstone, touchstone
from cktsim.ui import touchstone_file
from cktsim.ui.main_window import SimulatorWindow


def port(n, net, z0="50", ref="0"):
    return ("rfport", f"P{n}", [net, ref], {"num": str(n), "z0": z0})


def write(folder, text, name="part.s2p"):
    (folder / name).write_text(text)
    return {"file": name}


def measured(make, folder, inside, sweep, nets, name="part"):
    """Write the S-parameters of a circuit between the given nets and ground to a file."""
    s = simulate(make([*(port(n, net) for n, net in enumerate(nets, 1)), *inside], sweep)).s
    return write(folder, touchstone(s), f"{name}.s{len(nets)}p")


# -- reading files -------------------------------------------------------------------------
def test_option_line_and_its_defaults():
    data = "1 0.5 90  2 0  0.1 180  0.25 -90"
    expected = [[0.5j, 0.1 * -1], [2, -0.25j]]  # a two-port file goes down the columns
    for head, hertz in (("", 1e9), ("# MHz S MA R 50", 1e6), ("# r 50 ma khz s", 1e3), ("# GHz\n# Hz S RI R 75", 1e9)):
        net = parse_touchstone(f"! a comment\n{head}\n{data} ! another", 2)
        np.testing.assert_allclose(net.values[0], expected, atol=1e-15)
        assert net.freqs[0] == hertz
    assert parse_touchstone(data, 2).z0 is None and parse_touchstone("# S R 75\n" + data, 2).z0 == (75, 75)


def test_number_formats_agree():
    want = np.array([[0.5j, -0.1], [2, -0.25j]])
    ri = parse_touchstone("# Hz S RI R 50\n5 0 .5 2 0 -.1 0 0 -.25", 2)
    db = parse_touchstone("# Hz S DB R 50\n5 -6.0205999 90 6.0205999 0 -20 180 -12.0411998 -90", 2)
    np.testing.assert_allclose(ri.values[0], want)
    np.testing.assert_allclose(db.values[0], want, atol=1e-8)


def test_three_ports_go_along_the_rows_over_several_lines():
    text = "# Hz S RI R 50\n" + "\n".join(f"{f} 11 0 12 0 13 0\n 21 0 22 0 23 0 ! row 2\n 31 0 32 0 33 0" for f in (1, 2))
    np.testing.assert_array_equal(parse_touchstone(text, 3).values[1], [[11, 12, 13], [21, 22, 23], [31, 32, 33]])


def test_noise_parameters_are_left_out():
    text = "# GHz S MA R 50\n1 .9 0 3 0 .1 0 .5 0\n2 .8 0 2 0 .1 0 .5 0\n! noise\n1 1.5 .4 30 .2\n2 1.8 .4 60 .2\n"
    assert len(parse_touchstone(text, 2).freqs) == 2


def test_version_2():
    head = "[Version] 2.0\n# Hz S RI R 50\n[Number of Ports] 2\n"
    full = head + "[Two-Port Data Order] 12_21\n[Reference] 50\n75\n[Begin Information]\n1 words\n[End Information]\n"
    net = parse_touchstone(full + "[Network Data]\n1 11 0 12 0 21 0 22 0\n[Noise Data]\n1 1 1 1 1\n[End]", 2)
    np.testing.assert_array_equal(net.values[0], [[11, 12], [21, 22]])
    assert net.z0 == (50, 75) and len(net.freqs) == 1
    for shape in ("Lower", "Upper"):
        net = parse_touchstone(f"{head}[Matrix Format] {shape}\n[Network Data]\n1 11 0 21 0 22 0", 2)
        np.testing.assert_array_equal(net.values[0], [[11, 21], [21, 22]])


def test_y_and_z_parameters():
    """A series resistor of 25 ohms, and a shunt one. Version 1 has them relative to the reference."""
    series, shunt = np.array([[0.2, 0.8], [0.8, 0.2]]), np.array([[-0.5, 0.5], [0.5, -0.5]])
    for text, want in (("# Hz Y RI R 50\n1 1.999999 0 -2 0 -2 0 2 0", series),
                       ("[Version] 2.0\n# Hz Y RI R 50\n1 .03999999 0 -.04 0 -.04 0 .04 0", series),
                       ("# Hz Z RI R 50\n1 .5 0 .5 0 .5 0 .5 0", shunt),
                       ("[Version] 2.0\n# Hz Z RI R 50\n1 25 0 25 0 25 0 25 0", shunt)):
        np.testing.assert_allclose(parse_touchstone(text, 2).values[0], want, atol=1e-5)


@pytest.mark.parametrize("text, said", [
    ("", "no data"),
    ("# GHz H MA R 50\n1 1 1 1 1 1 1 1 1", "H-parameters are not supported"),
    ("# GHz S XX R 50\n1 1 1 1 1 1 1 1 1", "could not read 'XX'"),
    ("# GHz S MA R 50\n1 1 1 1 1 x 1 1 1", "line 2: could not read"),
    ("# GHz S MA R 50\n1 1 1 1 1 1", "5 of 8 numbers"),
    ("# GHz S MA R 50\n1 1 1 1 1 1 1 1 1 1 1", "another number of ports"),
    ("# GHz S MA R 50\n2 1 1 1 1 1 1 1 1\n1 1 1 1 1 1 1 1 1", "must rise, but 1 follows 2"),
    ("# GHz S MA R 0\n1 1 1 1 1 1 1 1 1", "greater than zero"),
    ("# GHz S MA R 50\n1 nan 1 1 1 1 1 1 1", "not a finite number"),
    ("[Version] 2.0\n[Number of Ports] 4", "the data of 4 ports"),
    ("[Version] 2.0\n[Mixed-Mode Order] D1,2 C1,2", "mixed-mode"),
])
def test_what_is_wrong_with_a_file(text, said):
    with pytest.raises(SimulationError, match=re.escape(said)):
        parse_touchstone(text, 2)


def test_between_and_outside_the_frequencies():
    """A line with 31 degrees between its points, as in many makers' files."""
    f = np.linspace(0.1, 6.1, 13)
    text = "# GHz S MA R 50\n" + "\n".join(f"{x} 0.95 {-61.2 * x}" for x in f)
    net = parse_touchstone(text, 1)
    fine = np.linspace(0.1, 6.1, 500)
    np.testing.assert_allclose(net.at(fine * 1e9)[:, 0, 0], 0.95 * np.exp(-1j * np.radians(61.2 * fine)), atol=3e-3)
    low, high, still = net.at(np.array([1e3, 1e12, 0.0]))[:, 0, 0]
    np.testing.assert_allclose([low, high, still], [*net.values[[0, -1], 0, 0], low.real], rtol=1e-12)


def test_a_wide_gap_does_not_swing_out():
    rows = [(1, 0.5), (1.001, 0.501), (1.002, 0.5), (5, 0.5), (5.001, 0.499), (5.002, 0.5)]
    net = parse_touchstone("# GHz S RI R 50\n" + "\n".join(f"{f} {v} 0" for f, v in rows), 1)
    np.testing.assert_allclose(net.at(np.linspace(1.002e9, 5e9, 50)), 0.5, atol=1e-6)


# -- in a circuit -----------------------------------------------------------------------------
@pytest.mark.parametrize("count", range(1, 9))
def test_every_size_gives_back_its_file(make, tmp_path, count):
    rng = np.random.default_rng(count)
    s = rng.normal(size=(count, count, 2)) @ [1, 1j]
    s *= 0.9 / np.linalg.norm(s, 2)
    numbers = (s.T if count == 2 else s).ravel()
    lines = [" ".join(f"{v.real:.12g} {v.imag:.12g}" for v in numbers[i:i + 4]) for i in range(0, count**2, 4)]
    setting = write(tmp_path, "# GHz S RI R 50\n1 " + "\n".join(lines), f"x.s{count}p")
    nets = [f"n{i}" for i in range(1, count + 1)]
    result = simulate(make([*(port(i, net) for i, net in enumerate(nets, 1)), (f"sparam{count}", "SP1", [*nets, "0"], setting)],
                           ".ac lin 1 1G 1G"), tmp_path)
    np.testing.assert_allclose(result.s.values[0], s, atol=1e-10)
    assert result.notes == []


INSIDE = [("inductor", "L1", ["a", "m"], {"value": "8n"}), ("capacitor", "C1", ["m", "0"], {"value": "3p"}),
          ("resistor", "R1", ["m", "b"], {"value": "10"}), ("vccs", "G1", ["b", "0", "m", "0"], {"gm": "20m"})]


@needs_ngspice
def test_against_the_circuit_itself_in_ngspice(make, tmp_path):
    """A file made from part of a circuit, between other ends than it was made with."""
    around = [("vsin", "V1", ["in", "0"], {"ac": "1"}), ("resistor", "R8", ["in", "a"], {"value": "120"}),
              ("capacitor", "C9", ["b", "out"], {"value": "4p"}), ("resistor", "R9", ["out", "0"], {"value": "300"})]
    sweep = ".ac lin 40 0.1G 2G"
    setting = measured(make, tmp_path, INSIDE, ".ac lin 201 0.1G 2.1G", "ab")
    got = simulate(make([*around, ("sparam2", "SP1", ["a", "b", "0"], setting)], sweep), tmp_path)
    freqs, want = ac(make([*around, *INSIDE], sweep), tmp_path)
    np.testing.assert_allclose(got.ac.freqs, freqs)
    for net in ("a", "b", "out"):
        np.testing.assert_allclose(got.ac.voltages[net], want[net], rtol=1e-4)
    i = got.ac.currents["SP1 pin 1"]
    np.testing.assert_allclose(i, (got.ac.voltages["in"] - got.ac.voltages["a"]) / 120, rtol=1e-9)
    assert got.notes == []


def test_the_common_pin_need_not_be_ground(make, tmp_path):
    lead = ("inductor", "L9", ["e", "0"], {"value": "1n"})
    setting = measured(make, tmp_path, INSIDE, ".ac lin 5 1G 2G", "ab")
    lifted = [(k, r, ["e" if n == "0" else n for n in nets], p) for k, r, nets, p in INSIDE]
    ports = [port(1, "a", "75"), port(2, "b", "20")]
    want = simulate(make([*ports, lead, *lifted], ".ac lin 5 1G 2G")).s.values
    got = simulate(make([*ports, lead, ("sparam2", "SP1", ["a", "b", "e"], setting)], ".ac lin 5 1G 2G"), tmp_path).s.values
    np.testing.assert_allclose(got, want, rtol=1e-7)


def test_reference_impedance(make, tmp_path):
    """That of the file is used; the part's is for a file that gives none."""
    def reflection(head, typed):
        setting = write(tmp_path, f"{head}\n1 0 0", "x.s1p") | {"z0": typed}
        found = simulate(make([port(1, "a"), ("sparam1", "SP1", ["a", "0"], setting)], ".ac lin 1 1G 1G"), tmp_path)
        return found.s.values[0, 0, 0], found.notes

    for head, typed, z in (("# GHz S MA R 75", "75", 75), ("# GHz S MA", "75", 75), ("# GHz S MA R 50", "50", 50)):
        value, notes = reflection(head, typed)
        assert value == pytest.approx((z - 50) / (z + 50)) and notes == []
    value, notes = reflection("# GHz S MA R 75", "50")
    assert value == pytest.approx(0.2) and "reference impedance of 75 Ω" in notes[0] and "not the 50 Ω" in notes[0]


def test_a_different_impedance_at_each_port(make, tmp_path):
    text = "[Version] 2.0\n# Hz S RI\n[Number of Ports] 2\n[Two-Port Data Order] 21_12\n[Reference] 50 75\n[Network Data]\n"
    setting = write(tmp_path, text + "1e9 .1 .2 .5 .1 .4 0 .3 0")
    got = simulate(make([port(1, "a"), port(2, "b", "75"), ("sparam2", "SP1", ["a", "b", "0"], setting)], ".ac lin 1 1G 1G"), tmp_path)
    np.testing.assert_allclose(got.s.values[0], [[.1 + .2j, .4], [.5 + .1j, .3]], atol=1e-12)


def test_operating_point_and_dc_sweep(make, tmp_path):
    pad = [("resistor", "Ra", ["a", "b"], {"value": "100"}), ("resistor", "Rb", ["b", "0"], {"value": "100"})]
    rows = [("vdc", "V1", ["a", "0"], {"value": "4"}), ("resistor", "RL", ["b", "0"], {"value": "100"})]
    for start, notes in (("0", 0), ("1G", 1)):
        setting = measured(make, tmp_path, pad, f".ac lin 3 {start} 2G", "ab")
        result = simulate(make([*rows, ("sparam2", "SP1", ["a", "b", "0"], setting)], ".op\n.dc V1 0 4 2"), tmp_path)
        assert result.op.voltages["b"] == pytest.approx(4 / 3)
        np.testing.assert_allclose(result.dc.voltages["b"], [0, 2 / 3, 4 / 3], atol=1e-9)
        assert len(result.notes) == notes and all("starts at 1 GHz" in n for n in result.notes)


def test_notes_about_the_frequency_range(make, tmp_path):
    setting = measured(make, tmp_path, INSIDE, ".ac lin 5 1G 2G", "ab")
    rows = [port(1, "a"), port(2, "b"), ("sparam2", "SP1", ["a", "b", "0"], setting)]
    (note,) = simulate(make(rows, ".ac lin 5 0.5G 2G"), tmp_path).notes
    assert "part.s2p covers 1 GHz to 2 GHz" in note


def test_what_cannot_be_simulated(make, tmp_path):
    setting = measured(make, tmp_path, INSIDE, ".ac lin 5 1G 2G", "ab")
    rows = [port(1, "a"), port(2, "b"), ("sparam2", "SP1", ["a", "b", "0"], setting)]
    with pytest.raises(SimulationError, match="SP1: transient analysis cannot use"):
        simulate(make(rows, ".tran 1n 10n"), tmp_path)
    for name, said in (("", "SP1: choose its Touchstone file"), ("none.s2p", "SP1: could not read"),
                       ("part.s3p", "has the data of 3 ports")):
        (tmp_path / "part.s3p").write_text("")
        with pytest.raises(SimulationError, match=said):
            simulate(make([*rows[:2], ("sparam2", "SP1", ["a", "b", "0"], {"file": name})], ".ac lin 1 1G 1G"), tmp_path)


def test_a_changed_file_is_read_again(make, tmp_path):
    for value in (0.25, 0.5):
        setting = write(tmp_path, f"# GHz S MA R 50\n1 {value} 0", "x.s1p")
        got = simulate(make([port(1, "a"), ("sparam1", "SP1", ["a", "0"], setting)], ".ac lin 1 1G 1G"), tmp_path)
        assert got.s.values[0, 0, 0] == pytest.approx(value)


def test_in_a_block_the_file_is_by_the_schematic(lib):
    sch, _ = fileio.load("examples/s2p_amplifier.schx", lib)
    choice = choose(sch, lib, [c.id for c in sch.components.values() if c.refdes in ("SP1", "L1", "C1")])
    sym = SymbolDef.from_dict(make_block(choice, "Stage", [t for t in terminals(choice) if t.used]))
    assert len(sym.pins) == 2
    block = Element("X1", "X1", sym.id, "X", [(1, "1", "a"), (2, "2", "b")], sym.default_props(), sym.netlist)
    ports = [Element(f"P{n}", f"P{n}", "rfport", "P", [(1, "+", net), (2, "-", "0")], {"num": str(n), "z0": "50"}, {})
             for n, net in ((1, "a"), (2, "b"))]
    got = simulate(Circuit("t", [block, *ports], {n: Net(n) for n in "ab0"}, ".ac lin 296 0.1G 6G"), Path("examples")).s
    want = simulate(build_circuit(collected(sch, lib), lib), Path("examples")).s
    np.testing.assert_allclose(got.values, want.values, rtol=1e-9)


# -- in the window -----------------------------------------------------------------------------
@pytest.fixture
def window(qtbot, lib):
    win = SimulatorWindow(lib, "examples/s2p_amplifier.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    return win


def test_example(window, lib):
    assert window.simulate(), window.results.message.text()
    sch, _ = fileio.load("examples/s2p_amplifier.schx", lib)
    s = simulate(build_circuit(collected(sch, lib), lib), Path("examples")).s
    assert s.freqs[np.argmin(np.abs(s.values[:, 0, 0]))] == pytest.approx(2e9, rel=0.02)


def test_choosing_the_file(window, monkeypatch, tmp_path):
    parts = window.doc.schematic.components
    cid = next(c.id for c in parts.values() if c.refdes == "SP1")
    (folder := tmp_path / "data").mkdir()
    (folder / "mine.s2p").write_text("")
    asked = []
    monkeypatch.setattr(touchstone_file.QFileDialog, "getOpenFileName",
                        lambda *args: (asked.append(args), (str(folder / "mine.s2p"), ""))[1])

    def buttons(panel):
        return [b for b in panel.findChildren(touchstone_file.QPushButton) if b.text() == "Choose File…"]

    window.props.show_components([cid])
    buttons(window.props)[-1].click()
    assert parts[cid].props["file"] == (folder / "mine.s2p").as_posix() and "*.s2p" in asked[0][3]
    assert asked[0][2].endswith("fet_stage.s2p")  # starts at the present one
    window.doc.path = str(tmp_path / "drawing.schx")
    window._edit_component(cid)
    buttons(window._prop_dialog.panel)[-1].click()
    assert parts[cid].props["file"] == "data/mine.s2p"
    assert window._prop_dialog.panel._fields["file"].text() == "data/mine.s2p"
    window._prop_dialog.close()
    other = place_component(window.doc.schematic, window.library, "resistor", 600, 600)
    window.props.show_components([other.id])
    assert "file" not in window.props._fields


def test_the_symbols_are_offered(window, lib):
    assert all(window.symbol_mode.supports(lib.get(f"sparam{n}")) for n in range(1, 9))
