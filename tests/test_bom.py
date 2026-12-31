import csv

import pytest
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QFileDialog
from schemcap.core.edits import place_component
from schemcap.core.fileio import load
from schemcap.core.model import Schematic

from cktsim.core.bom import as_csv, as_text, bill, table
from cktsim.core.devices import PARTS
from cktsim.ui.bom import BomDialog
from cktsim.ui.main_window import SimulatorWindow


@pytest.fixture
def parts(lib):
    """A schematic with these (symbol, settings), not wired."""
    def build(*rows, directives=""):
        sch = Schematic(directives=directives)
        for n, (kind, props) in enumerate(rows):
            place_component(sch, lib, kind, 200 * n, 0).props.update(props)
        return sch
    return build


def listed(sch, lib, **choice):
    return [(row.name, row.value, row.refs) for row in bill(sch, lib, **choice).rows]


def test_equal_parts_share_a_row(parts, lib):
    sch = parts(*[("resistor", {"value": v}) for v in ("1k", "2.2k", "1000", "1kOhm", "2k2")], ("capacitor", {"value": "1k"}))
    assert listed(sch, lib) == [("Capacitor", "1kF", ["C1"]), ("Resistor", "1kΩ", ["R1", "R3", "R4"]),
                                ("Resistor", "2.2kΩ", ["R2", "R5"])]
    assert [refs for _n, _v, refs in listed(sch, lib, group=False)] == [["C1"], ["R1"], ["R2"], ["R3"], ["R4"], ["R5"]]


@pytest.mark.parametrize("kind, props, value", [
    ("capacitor", {"value": "4700u"}, "4700uF"),
    ("capacitor", {"value": "0.1µF"}, "0.1uF"),
    ("capacitor", {"value": "3.3e-12"}, "3.3pF"),
    ("resistor", {"value": "2M"}, "2MΩ"),
    ("resistor", {"value": "2Meg"}, "2MΩ"),
    ("resistor", {"value": "2m"}, "2mΩ"),
    ("resistor", {"value": "4R7"}, "4.7Ω"),
    ("resistor", {"value": "0"}, "0Ω"),
    ("resistor", {"value": "0.5"}, "0.5Ω"),
    ("resistor", {"value": "{2*Ra}"}, "3kΩ"),
    ("resistor", {"value": "{missing}"}, "{missing}"),
    ("npn", {"model": "2N3904"}, "2N3904"),
    ("crystal", {}, "10MHz"),
    ("transformer", {}, "lp=1mH, ls=1mH"),
    ("ideal_xfmr", {"n": "4"}, "n=4"),
    ("potentiometer", {"r_top": "2k", "r_bottom": "8k"}, "10kΩ"),
    ("switch", {}, ""),
    ("opamp", {}, ""),
])
def test_values(parts, lib, kind, props, value):
    assert listed(parts((kind, props), directives=".param Ra=1.5k"), lib)[0][1] == value


def test_expressions_stay_when_the_parameters_are_wrong(parts, lib):
    assert listed(parts(("resistor", {"value": "{Ra}"}), directives=".param Ra"), lib) == [("Resistor", "{Ra}", ["R1"])]


def test_what_nobody_buys_is_left_out(parts, lib):
    sch = parts(("vdc", {}), ("resistor", {}), ("rfport", {}), ("msubstrate", {}), ("mcoupled", {}), ("ground", {}),
                ("netlabel", {}), ("directive", {"value": ".op"}))
    found = bill(sch, lib)
    assert [row.refs for row in found.rows] == [["R1"]]
    assert sorted(found.left_out) == ["MS1", "P1", "Subst1", "V1"]
    everything = bill(sch, lib, everything=True)
    assert everything.count == 5 and not everything.left_out


def test_every_part_can_be_listed(parts, lib):
    sch = parts(*[(kind, {}) for kind in PARTS])
    assert bill(sch, lib, group=False, everything=True).count == len(PARTS)


def test_parts_inside_blocks(lib):
    sch = load("examples/attenuator_values.schx", lib)[0]
    refs = [ref for row in bill(sch, lib).rows for ref in row.refs]
    assert {"X1:R1", "X1:R2", "X1:R3", "X2:R1"} <= set(refs) and "X1" not in refs
    assert not any("{" in row.value for row in bill(sch, lib).rows)


def test_text_and_csv(parts, lib):
    sch = parts(("resistor", {}), ("resistor", {}), ("diode", {}))
    lines = table(bill(sch, lib).rows)
    assert as_text(lines) == ("Qty  Component  Value   Reference\n"
                              "---  ---------  ------  ---------\n"
                              "1    Diode      1N4148  D1\n"
                              "2    Resistor   1kΩ     R1, R2\n")
    assert list(csv.reader(as_csv(lines).splitlines())) == lines
    assert table(bill(sch, lib, group=False).rows, group=False)[0] == ["Component", "Value", "Reference"]


@pytest.fixture
def window(qtbot, lib):
    win = SimulatorWindow(lib, "examples/common_emitter.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    return win


def test_the_window(window, monkeypatch, tmp_path):
    target = tmp_path / "parts.csv"
    offered = []

    def choose(_parent, _title, start, _filter):
        offered.append(start)
        return str(tmp_path / "parts"), ""

    def use(dialog):
        text = dialog.text.toPlainText()
        assert "2N3904" in text and "V1" not in text and "V1" in dialog.summary.text()
        dialog.copy_button.click()
        assert QGuiApplication.clipboard().text() == text
        dialog.save_button.click()
        dialog.everything.click()
        assert "V1" in dialog.text.toPlainText()

    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose)
    monkeypatch.setattr(BomDialog, "exec", use)
    window.act_bom.trigger()
    assert offered[0].endswith("common_emitter-bom.csv")
    assert target.read_bytes().startswith(b"\xef\xbb\xbfQty,Component,Value,Reference\r\n")
    assert "Ω" in target.read_text(encoding="utf-8-sig")


def test_an_empty_schematic(qtbot, lib, tmp_path):
    dialog = BomDialog(Schematic(), lib, tmp_path / "x.csv")
    qtbot.addWidget(dialog)
    assert dialog.summary.text() == "0 parts." and not dialog.save_button.isEnabled()
