"""Tools > Standard Values: one series for all R, L and C of a schematic, with exemptions."""

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog
from schemcap.core import fileio
from schemcap.core.edits import place_component
from schemcap.core.model import Schematic
from schemcap.core.netlist import build_circuit

from cktsim.core.bom import bill
from cktsim.core.standard_values import EXACT, FIVE_PERCENT, ONE_PERCENT
from cktsim.core.standardize import choices_of, has_blocks, parts_of, standardize
from cktsim.ui.main_window import SimulatorWindow
from cktsim.ui.standardize import CHANGE, EXEMPT, USED, StandardValuesDialog

ROWS = (("resistor", "71.1512"), ("resistor", "4k7"), ("inductor", "1.59155u"), ("capacitor", "318.31p"),
        ("capacitor_pol", "3.1M"), ("resistor", "{Ra}"), ("resistor", "0"), ("vdc", "3.14159"))


@pytest.fixture
def sch(lib):
    sch = Schematic()
    for n, (kind, value) in enumerate(ROWS):
        place_component(sch, lib, kind, 200 * n, 0).props["value"] = value
    return sch


def values(sch):
    return {c.refdes: c.props["value"] for c in sch.components.values()}


def use(sch, lib, r=EXACT, l=EXACT, c=EXACT, exempt=()):  # noqa: E741
    parts = parts_of(sch, lib)
    return standardize(sch, parts, {"R": r, "L": l, "C": c}, {p.id for p in parts if p.ref in exempt})


def test_every_kind_has_its_own_series(sch, lib):
    before = values(sch)
    assert use(sch, lib, r=ONE_PERCENT, c=FIVE_PERCENT) == 4
    assert values(sch) == {**before, "R1": "71.5", "R2": "4.75k", "C1": "330p", "C2": "3Meg"}
    assert choices_of(parts_of(sch, lib)) == {"R": ONE_PERCENT, "L": EXACT, "C": FIVE_PERCENT}
    assert [(p.ref, bool(p.fixed)) for p in parts_of(sch, lib)] == [
        ("R1", False), ("R2", False), ("R3", True), ("R4", True), ("L1", False), ("C1", False), ("C2", False)]


def test_another_choice_starts_from_the_exact_value(sch, lib):
    before = sch.to_dict()
    use(sch, lib, r=FIVE_PERCENT, l=FIVE_PERCENT, c=FIVE_PERCENT)
    assert values(sch)["C1"] == "330p" and values(sch)["R2"] == "4k7"  # standard already, so it stays as typed
    sch = fileio.loads(fileio.dumps(sch, lib), lib)[0]  # remembered in the file
    use(sch, lib, r=ONE_PERCENT, l=ONE_PERCENT, c=ONE_PERCENT)
    assert values(sch)["C1"] == "316p"  # not 332p, which is next to 330p
    use(sch, lib)
    assert sch.to_dict()["components"] == before["components"]  # as it was typed, and nothing left behind


def test_exempt_parts_keep_or_get_back_their_exact_value(sch, lib):
    use(sch, lib, c=FIVE_PERCENT, exempt=["C2"])
    assert values(sch)["C1"] == "330p" and values(sch)["C2"] == "3.1M"
    use(sch, lib, c=FIVE_PERCENT, exempt=["C1"])
    assert values(sch)["C1"] == "318.31p" and values(sch)["C2"] == "3Meg"
    assert [p.ref for p in parts_of(sch, lib) if p.exempt] == ["C1"]


def test_a_value_typed_later_is_the_new_exact_value(sch, lib):
    use(sch, lib, r=FIVE_PERCENT)
    sch.components[next(i for i, c in sch.components.items() if c.refdes == "R1")].props["value"] = "123.4"
    assert parts_of(sch, lib)[0].exact == "123.4"
    use(sch, lib, r=FIVE_PERCENT)
    assert values(sch)["R1"] == "120"
    use(sch, lib)
    assert values(sch)["R1"] == "123.4"


def test_a_part_with_a_touchstone_file_is_left_alone(sch, lib):
    next(iter(sch.components.values())).props["file"] = "r.s2p"
    use(sch, lib, r=FIVE_PERCENT)
    assert values(sch)["R1"] == "71.1512"


def test_the_bill_and_the_circuit_have_the_standard_values(sch, lib):
    use(sch, lib, r=ONE_PERCENT)
    assert {row.value for row in bill(sch, lib).rows} >= {"71.5Ω", "4.75kΩ"}
    assert next(e for e in build_circuit(sch, lib).elements if e.refdes == "R1").props["value"] == "71.5"


def test_blocks_are_noticed(sch, lib):
    assert not has_blocks(sch, lib) and has_blocks(fileio.load("examples/attenuator_values.schx", lib)[0], lib)


@pytest.fixture
def window(qtbot, lib, sch):
    win = SimulatorWindow(lib, offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    win.doc.replace(sch)
    return win


def test_the_window(window, monkeypatch):
    def choose(dialog):
        rows = {p.ref: n for n, p in enumerate(dialog.parts)}

        def text(ref, column):
            return dialog.table.item(rows[ref], column).text()
        dialog.boxes["C"].setCurrentIndex(dialog.boxes["C"].findData(FIVE_PERCENT))
        assert (text("C1", USED), text("C1", CHANGE), text("C2", CHANGE)) == ("330p", "+3.67%", "-3.23%")
        assert "2 of 7 parts" in dialog.message.text() and "C1 the most, by 3.67%" in dialog.message.text()
        dialog.table.item(rows["C1"], EXEMPT).setCheckState(Qt.Checked)
        assert (text("C1", USED), text("C1", CHANGE)) == ("318.31p", "")
        assert not dialog.table.item(rows["R3"], EXEMPT).flags() & Qt.ItemIsUserCheckable
        return QDialog.Accepted

    def look(dialog):
        assert dialog.boxes["C"].currentData() == FIVE_PERCENT and dialog.boxes["R"].currentData() == EXACT
        assert [p.ref for p in dialog.parts if p.id in dialog.exempt()] == ["C1"]
        return QDialog.Rejected

    before = window.doc.schematic.to_dict()
    monkeypatch.setattr(StandardValuesDialog, "exec", choose)
    assert window.act_standard_values in window.tools_menu.actions()
    window.act_standard_values.trigger()
    after = window.doc.schematic.to_dict()
    assert values(window.doc.schematic)["C2"] == "3Meg" and values(window.doc.schematic)["C1"] == "318.31p"
    monkeypatch.setattr(StandardValuesDialog, "exec", look)
    window.act_standard_values.trigger()
    assert window.doc.schematic.to_dict() == after
    window.doc.undo()
    assert window.doc.schematic.to_dict() == before


def test_an_empty_schematic(qtbot, lib):
    dialog = StandardValuesDialog(Schematic(), lib)
    qtbot.addWidget(dialog)
    assert not dialog.apply_button.isEnabled() and "no resistors" in dialog.message.text()
