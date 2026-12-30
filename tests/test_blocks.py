import json

import ngspice
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QInputDialog, QMessageBox
from schemcap.core import fileio
from schemcap.core.edits import add_wire_path, place_component
from schemcap.core.model import Schematic
from schemcap.core.netlist import build_circuit
from schemcap.core.symbols import SymbolDef, SymbolLibrary, load_builtin_library
from schemcap.core.writers import get_writer
from schemcap.ui import userlib

from cktsim.core.analysis import simulate
from cktsim.core.block_maker import choose, make, symbol, terminals
from cktsim.core.blocks import expand, with_subcircuits
from cktsim.core.directives import collected
from cktsim.core.errors import SimulationError
from cktsim.core.spice import read_netlist
from cktsim.library import add_symbols
from cktsim.ui.blocks import BlockDialog
from cktsim.ui.main_window import SimulatorWindow

AC = ".ac lin 3 1Meg 3Meg"
SHUNT, SERIES = 96.248, 71.151  # a 10 dB pad for 50 ohms


@pytest.fixture
def lib():
    """A library of its own for each test, because blocks are added to it."""
    return add_symbols(load_builtin_library())


class Sheet:
    def __init__(self, lib, directives=""):
        self.lib, self.sch = lib, Schematic(directives=directives)

    def put(self, kind, x, y, rotation=0, **props):
        comp = place_component(self.sch, self.lib, kind, x, y, rotation)
        comp.props.update(props)
        return comp

    def pin(self, comp, number):
        return comp.pin_position(self.lib.get(comp.symbol_id), number)

    def wire(self, *points):
        return add_wire_path(self.sch, points, self.lib)

    def across(self, comp, first, second):
        """Label both pins of a part."""
        for number, net in ((1, first), (2, second)):
            where = self.pin(comp, number)
            if net == "0":
                self.put("ground", *where)
            else:
                self.put("netlabel", *where, net=net)
        return comp


def pi_pad(lib, ends=True):
    """R1 and R2 to ground and R3 between them, with wires that lead out."""
    s = Sheet(lib)
    r1, r2 = s.put("resistor", 0, 0, value=str(SHUNT)), s.put("resistor", 200, 0, value=str(SHUNT))
    r3 = s.put("resistor", 100, -100, 90, value=str(SERIES))
    left, right = sorted((s.pin(r3, 1), s.pin(r3, 2)))
    a, b = s.pin(r1, 1), s.pin(r2, 1)
    s.wire(a, (a[0], left[1]), left)
    s.wire(right, (b[0], right[1]), b)
    if ends:
        s.wire((a[0], left[1]), (a[0] - 100, left[1]))
        s.wire((b[0], right[1]), (b[0] + 100, right[1]))
    s.put("ground", *s.pin(r1, 2))
    s.put("ground", *s.pin(r2, 2))
    return s


def pinned(choice):
    return [t for t in terminals(choice) if t.used]


def add_block(lib, sheet, name="Pad", **selection):
    choice = choose(sheet.sch, lib, **selection)
    data = make(choice, name, pinned(choice))
    lib.add(SymbolDef.from_dict(json.loads(json.dumps(data))))
    return data


def s_parameters(sheet):
    result = simulate(build_circuit(collected(sheet.sch, sheet.lib), sheet.lib))
    assert not result.notes
    return result.s.values


def between_ports(lib, sid, count=1, directives=AC):
    s = Sheet(lib, directives)
    for i in range(count):
        s.across(s.put(sid, 300 * i, 0), f"n{i}", f"n{i + 1}")
    s.across(s.put("rfport", -300, 200, num="1"), "n0", "0")
    s.across(s.put("rfport", 300 * count, 200, num="2"), f"n{count}", "0")
    return s


def test_pi_attenuator(lib):
    data = add_block(lib, pi_pad(lib), "10 dB pad")
    assert data["id"] == "10_db_pad" and data["category"] == "Blocks"
    assert [(p["name"], p["at"][0] < 0) for p in data["pins"]] == [("1", True), ("2", False)]
    s = s_parameters(between_ports(lib, "10_db_pad"))
    assert 20 * np.log10(abs(s[:, 1, 0])) == pytest.approx(-10, abs=1e-3)
    assert abs(s[:, 0, 0]).max() < 1e-4
    twice = s_parameters(between_ports(lib, "10_db_pad", 2))
    assert 20 * np.log10(abs(twice[:, 1, 0])) == pytest.approx(-20, abs=2e-3)


def test_a_pad_without_loose_ends_offers_its_nodes(lib):
    choice = choose(pi_pad(lib, ends=False).sch, lib)
    found = terminals(choice)
    assert [(t.side, t.used, t.parts) for t in found] == [
        ("left", False, "R1 pin 1, R3 pin 2"), ("right", False, "R2 pin 1, R3 pin 1")]
    make(choice, "pad", found)
    with pytest.raises(SimulationError, match="Tick at least one"):
        make(choice, "pad", [])


def test_ports_and_analysis_stay_out(lib):
    s = pi_pad(lib)
    for num, end in (("1", (-100, -100)), ("2", (300, -100))):
        port = s.put("rfport", 0, 0, num=num)
        at = s.pin(port, 1)
        port.x, port.y = end[0] - at[0], end[1] - at[1]
        s.put("ground", *s.pin(port, 2))
    s.sch.directives = AC
    s.put("directive", 0, 300, value=".op")
    assert s_parameters(s)[:, 1, 0] == pytest.approx(10 ** -.5, abs=1e-4)  # it works as drawn
    data = add_block(lib, s)
    assert [p["name"] for p in data["pins"]] == ["P1", "P2"]
    kept = data["netlist"]["schematic"]
    assert sorted(c["refdes"] for c in kept["components"] if c["symbol"] == "resistor") == ["R1", "R2", "R3"]
    assert not {"rfport", "directive"} & {c["symbol"] for c in kept["components"]} and kept["directives"] == ""
    assert s_parameters(between_ports(lib, "pad"))[:, 1, 0] == pytest.approx(10 ** -.5, abs=1e-4)


def test_part_of_a_schematic(lib):
    """Without its ground symbols and wires selected, and with the rest of the circuit attached."""
    s = pi_pad(lib)
    more = s.put("resistor", 400, 0, value="50")
    s.wire((300, -100), (400, -100), s.pin(more, 1))
    s.put("ground", *s.pin(more, 2))
    pad = [c.id for c in s.sch.components.values() if c.refdes in ("R1", "R2", "R3")]
    choice = choose(s.sch, lib, pad)
    assert not choice.whole and choice.names == ["R1", "R2", "R3"]
    data = add_block(lib, s, parts=pad)
    assert "R4" not in json.dumps(data["netlist"]["schematic"]["components"])
    assert s_parameters(between_ports(lib, "pad"))[:, 1, 0] == pytest.approx(10 ** -.5, abs=1e-4)
    before = s.sch.to_dict()
    make(choice, "other", pinned(choice))
    assert s.sch.to_dict() == before


def test_a_schematic_carries_its_blocks(lib, tmp_path):
    add_block(lib, pi_pad(lib))
    top = between_ports(lib, "pad")
    fileio.save(top.sch, lib, tmp_path / "top.schx")
    elsewhere = add_symbols(load_builtin_library())
    sch, _ = fileio.load(tmp_path / "top.schx", elsewhere)
    result = simulate(build_circuit(sch, elsewhere))
    assert result.s.values[:, 1, 0] == pytest.approx(10 ** -.5, abs=1e-4)


def test_blocks_in_blocks_with_the_names_of_parts_inside(lib):
    add_block(lib, pi_pad(lib))
    outer = Sheet(lib)
    for i in range(2):
        outer.across(outer.put("pad", 300 * i, 0), f"n{i}", f"n{i + 1}")
    choice = choose(outer.sch, lib)
    data = make(choice, "Double", [t for t in terminals(choice) if t.net != "n1"])
    lib.add(SymbolDef.from_dict(data))
    top = between_ports(lib, "double")
    assert s_parameters(top)[:, 1, 0] == pytest.approx(.1, abs=1e-4)
    flat = expand(build_circuit(top.sch, lib))
    assert {e.refdes for e in flat.elements} >= {"X1:X1:R1", "X1:X2:R3"} and "X1:n1" in flat.nets
    top.sch.directives += "\n.step X1:X1:R3 list 71.151 1Meg"
    low, high = (r.s.values[0, 1, 0] for _l, r in simulate(build_circuit(top.sch, lib)).runs)
    assert abs(low) == pytest.approx(.1, abs=1e-4) and abs(high) < 1e-3


def test_parameters_and_models_are_the_blocks_own(lib, tmp_path):
    (tmp_path / "maker.lib").write_text(".model FAST D(IS=1e-12\n+ N=1.2)\n.model OTHER D(IS=1)\n")
    s = Sheet(lib, ".param Ra=2k\n.model SLOW D(IS={Ra}f)\n.op\n.tran 1m")
    s.sch.model_files = ["maker.lib"]
    s.across(s.put("resistor", 0, 0, value="{Ra/2M*1M}"), "IN", "MID")
    s.across(s.put("diode", 200, 0, model="FAST"), "MID", "A")
    s.across(s.put("diode", 400, 0, model="slow"), "A", "B")
    s.across(s.put("diode", 600, 0, model="1N4148"), "B", "0")
    choice = choose(s.sch, lib)
    data = make(choice, "clamp", [t for t in terminals(choice) if t.net == "IN"], tmp_path)
    lib.add(SymbolDef.from_dict(data))
    inside = data["netlist"]["schematic"]
    assert inside["modelFiles"] == [] and "OTHER" not in inside["directives"] and ".tran" not in inside["directives"]

    # the schematic around it uses the same names for other things
    top = Sheet(lib, ".param Ra=5\n.model FAST D(IS=1)\n.model 1N4148 D(IS=1)\n.op")
    block, source = top.put("clamp", 0, 0), top.put("vdc", 300, 0, value="{Ra}")
    top.across(source, "IN", "0")
    top.put("netlabel", *top.pin(block, 1), net="IN")
    found = simulate(build_circuit(top.sch, lib)).op

    s.sch.directives = s.sch.directives.replace(".tran 1m", "")
    s.across(s.put("vdc", 900, 0, value="5"), "IN", "0")
    alone = simulate(build_circuit(s.sch, lib), tmp_path).op
    for net in ("MID", "A", "B"):
        assert found.voltages[f"X1:{net}"] == pytest.approx(alone.voltages[net], abs=1e-9)
    assert found.voltages["IN"] == 5


def test_coupled_coils_and_substrates_keep_their_partners(lib):
    s = Sheet(lib)
    s.across(s.put("inductor", 0, 0, value="1u"), "A", "0")
    s.across(s.put("inductor", 200, 0, value="4u"), "B", "0")
    s.put("coupling", 100, 200, inductors="L1, l2", k="0.9")
    s.put("msubstrate", 400, 300)
    s.across(s.put("mline", 400, 0, subst="Subst1"), "B", "C")
    by_name = {c.refdes: c.id for c in s.sch.components.values()}
    for names, message in ((["L1", "L2"], "K1 couples inductors"), (["L1", "K1"], "K1 couples l2"),
                           (["TL1"], "substrate Subst1")):
        with pytest.raises(SimulationError, match=message):
            choice = choose(s.sch, lib, [by_name[n] for n in names])
            make(choice, "x", pinned(choice))
    choice = choose(s.sch, lib)
    lib.add(SymbolDef.from_dict(make(choice, "coils", [t for t in terminals(choice) if t.net != "B"])))
    boxed = s_parameters(between_ports(lib, "coils"))
    s.sch.directives = AC
    s.across(s.put("rfport", 700, 0, num="1"), "A", "0")
    s.across(s.put("rfport", 900, 0, num="2"), "C", "0")
    assert boxed == pytest.approx(s_parameters(s), abs=1e-12)


@ngspice.needs_ngspice
def test_exported_as_a_subcircuit(lib, tmp_path):
    add_block(lib, pi_pad(lib))
    s = Sheet(lib)
    s.across(s.put("pad", 0, 0), "IN", "A")
    s.across(s.put("diode", 200, 0, model="1N4148"), "A", "OUT")
    choice = choose(s.sch, lib)
    lib.add(SymbolDef.from_dict(make(choice, "detector", [t for t in terminals(choice) if t.net != "A"])))
    top = Sheet(lib, ".ac dec 5 1k 100Meg")
    top.across(top.put("vsin", -300, 0, ac="1", offset="3"), "IN", "0")
    top.across(top.put("detector", 0, 0), "IN", "OUT")
    top.across(top.put("detector", 0, 200), "OUT", "END").refdes = "D7"
    top.across(top.put("resistor", 300, 0, value="1k"), "OUT", "0")
    top.across(top.put("resistor", 600, 0, value="1k"), "END", "0")
    circuit = build_circuit(top.sch, lib)
    ours = simulate(circuit).ac
    called = with_subcircuits(circuit)
    text = get_writer("spice").write(called)
    assert text.count(".subckt detector ") == text.count(".subckt pad ") == 1 and "\nXD7 OUT END detector\n" in text
    _freqs, theirs = ngspice.ac(called, tmp_path)
    again = simulate(read_netlist(text).circuit).ac
    for net in ("OUT", "END"):
        assert ours.voltages[net] == pytest.approx(theirs[net], rel=1e-3)
        assert again.voltages[net] == pytest.approx(ours.voltages[net], rel=1e-9)


def test_two_versions_of_a_block_in_one_netlist(lib):
    add_block(lib, pi_pad(lib))
    top = between_ports(lib, "pad", 2)
    changed = pi_pad(lib)
    next(c for c in changed.sch.components.values() if c.refdes == "R3").props["value"] = "1"
    old = lib.keep_copy(lib.get("pad").to_dict())
    add_block(lib, changed)
    next(c for c in top.sch.components.values() if c.symbol_id == "pad").symbol_id = old
    text = get_writer("spice").write(with_subcircuits(build_circuit(top.sch, lib)))
    assert ".subckt pad " in text and ".subckt pad_2 " in text


def test_pins_follow_the_symbol_editor(lib):
    """Pins renamed and renumbered there still go to the same nodes."""
    s = Sheet(lib, AC)
    s.across(s.put("resistor", 0, 0, value="100"), "A", "B")
    s.across(s.put("resistor", 0, 200, value="50"), "B", "0")
    data = add_block(lib, s, "ell")
    a, b = sorted(data["pins"], key=lambda p: p["name"])
    data["netlist"]["spice"] = f"{{refdes}} {{n{a['number']}}} {{n{b['number']}}} ell"
    data["netlist"]["nets"] = ["A", "B"]
    a.update(number=2, name="left"), b.update(number=1, name="right")
    data["netlist"]["spice"] = "{refdes} {n2} {n1} ell"
    lib.add(SymbolDef.from_dict(data))
    top = Sheet(lib, ".op")
    top.across(top.put("ell", 0, 0), "OUT", "IN")
    top.across(top.put("vdc", 300, 0, value="3"), "IN", "0")
    assert simulate(build_circuit(top.sch, lib)).op.voltages["OUT"] == pytest.approx(1)
    data["netlist"]["spice"] = "{refdes} {n2} ell"
    lib.add(SymbolDef.from_dict(data))
    with pytest.raises(SimulationError, match="X1: the SPICE line"):
        simulate(build_circuit(top.sch, lib))


@pytest.mark.parametrize("name, pins, message", [
    ("", ("a", "b"), "Type a name"), ("pad", ("a", ""), "needs a name"), ("pad", ("a", "A"), "same name"),
    ("pad", ("a", "0"), "ground"), ("pad", ("a", "GND"), "ground")])
def test_names_that_cannot_be_used(lib, name, pins, message):
    choice = choose(pi_pad(lib).sch, lib)
    found = terminals(choice)
    for t, pin in zip(found, pins, strict=True):
        t.name = pin
    with pytest.raises(SimulationError, match=message):
        make(choice, name, found)


def test_mistakes_inside_are_found_when_it_is_made(lib):
    s = pi_pad(lib)
    part = next(c for c in s.sch.components.values() if c.refdes == "R3")
    choice = choose(s.sch, lib)
    for value, message in (("{Rx}", "R3: .*rx"), ("abc", "not a number"), ("", "empty")):
        part.props["value"] = value
        with pytest.raises(SimulationError, match=message):
            make(choice, "pad", pinned(choice))


def test_every_pin_of_the_symbol_is_on_the_grid_and_apart(lib):
    s = Sheet(lib)
    for i in range(6):
        s.across(s.put("resistor", 0, 200 * i), f"a_long_name_{i}", "0")
    pins = terminals(choose(s.sch, lib))
    for sides in (("left",), ("top",), ("left", "right", "top", "bottom")):
        for i, t in enumerate(pins):
            t.side = sides[i % len(sides)]
        spots = [(p.x, p.y) for p in SymbolDef.from_dict(symbol("Six", pins)).pins]  # from_dict checks the grid
        assert len(set(spots)) == 6


# -- in the window ------------------------------------------------------------------
@pytest.fixture
def window(qtbot, lib, tmp_path, monkeypatch):
    monkeypatch.setattr(userlib, "default_symbol_dir", lambda: tmp_path / "symbols")
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    win = SimulatorWindow(lib, None, offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    return win


def accept(monkeypatch, **change):
    """Answer the dialog: press Create Block, after typing the name."""
    def run(dialog):
        if "name" in change:
            dialog.name.setText(change["name"])
        dialog.create.click()
        assert dialog.result() == QDialog.Accepted, dialog.message.text()
        return dialog.result()
    monkeypatch.setattr(BlockDialog, "exec", run)


def test_make_place_change_and_update(window, monkeypatch, tmp_path):
    window.doc.replace(pi_pad(window.library).sch)
    accept(monkeypatch, name="Pad")
    window.blocks.act_new.trigger()
    path = tmp_path / "symbols" / "pad.json"
    assert path.exists() and "pad" in window.library
    assert window._current_symbol_id() == "pad" and not window.palette.tree.currentItem().isHidden()

    top = between_ports(window.library, "pad")
    window.doc.replace(top.sch)
    assert window.run_checks() == [] and window.simulate()
    assert ".subckt pad 1 2" in window._netlist_text("spice")
    assert "X1:R1" in window._netlist_text("json")
    saved = tmp_path / "top.schx"
    fileio.save(window.doc.schematic, window.library, saved)

    placed = next(c.id for c in window.doc.schematic.components.values() if c.symbol_id == "pad")
    window.show_schematic()
    window.scene.select_ids([placed])
    assert window.blocks.open()  # its circuit, to change it
    assert window.doc.schematic.title == "Pad" and window.doc.path is None
    part = next(c for c in window.doc.schematic.components.values() if c.refdes == "R3")
    part.props["value"] = "1"
    accept(monkeypatch)  # the name is there already
    window.blocks.act_new.trigger()

    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    window.open_path(str(saved))
    assert simulate(build_circuit(window.doc.schematic, window.library)).s.values[0, 1, 0] == pytest.approx(10 ** -.5, abs=1e-4)
    assert window.blocks.update() == 1 and window.blocks.update() == 0
    assert abs(simulate(build_circuit(window.doc.schematic, window.library)).s.values[0, 1, 0]) > .4
    window.doc.undo()
    assert window.blocks.update() == 1


def test_open_asks_which_block(window, monkeypatch):
    said = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: said.append(a[2]))
    assert not window.blocks.open() and "no blocks yet" in said[0]
    for name in ("One", "Two"):
        add_block(window.library, pi_pad(window.library), name)
    monkeypatch.setattr(QInputDialog, "getItem", lambda *a, **k: (a[3][1], True))
    assert window.blocks.open() and window.doc.schematic.title == "Two"


def test_a_block_cannot_replace_another_kind_of_part(window, monkeypatch):
    window.doc.replace(pi_pad(window.library).sch)
    said, names = [], iter(["Resistor", "Pad"])

    def run(dialog):
        dialog.name.setText(next(names))
        dialog.create.click()
        return dialog.result()
    monkeypatch.setattr(BlockDialog, "exec", run)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    assert window.blocks.new().name == "pad.json"
    assert len(said) == 1 and "not a block" in said[0]


def test_dialog_ticks_names_and_reports(window, qtbot):
    choice = choose(pi_pad(window.library, ends=False).sch, window.library)
    dialog = BlockDialog(choice, "", None, window)
    assert dialog.pins() == []
    dialog.create.click()
    assert "name" in dialog.message.text() and dialog.data is None
    dialog.name.setText("Pad")
    assert dialog.message.text() == ""
    dialog.create.click()
    assert "Tick at least one" in dialog.message.text()
    for row, name in enumerate(("IN", "OUT")):
        dialog.table.item(row, 0).setCheckState(Qt.Checked)
        dialog.table.item(row, 1).setText(name)
    dialog.sides[1].setCurrentIndex(2)
    dialog.create.click()
    assert [p["name"] for p in dialog.data["pins"]] == ["IN", "OUT"] and dialog.data["pins"][1]["at"][1] < 0


def test_example(lib):
    sch, _ = fileio.load("examples/pi_attenuator.schx", lib)
    s = simulate(build_circuit(collected(sch, lib), lib)).s.values
    assert 20 * np.log10(abs(s[:, 1, 0])) == pytest.approx(-20, abs=2e-3)


def test_opening_a_schematic_with_a_new_block_asks_nothing(window, monkeypatch, tmp_path):
    said = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: said.append(a[2]))
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: said.append(a[2]))
    assert window.open_path("examples/pi_attenuator.schx") and window.simulate() and said == []
    (tmp_path / "bad.schx").write_text("[1]")
    assert not window.open_path(str(tmp_path / "bad.schx")) and len(said) == 1


def test_contents_need_no_other_library(lib):
    from cktsim.core.blocks import contents
    data = add_block(lib, pi_pad(lib))
    sch, symbols = contents(data["netlist"])
    assert isinstance(symbols, SymbolLibrary) and len(symbols) < 5 and len(sch.wires) >= 4
