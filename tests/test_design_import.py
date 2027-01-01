"""File > Import Design, with a file from the RF Filter Designer."""

import json
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox
from schemcap.core.edits import place_component, set_properties
from schemcap.core.model import Schematic
from schemcap.core.netlist import build_circuit, check

from cktsim.core.analysis import simulate
from cktsim.core.design_import import add_design, fit, ports_of, read_design
from cktsim.core.directives import collected
from cktsim.core.errors import SimulationError
from cktsim.ui.design_import import ImportDialog
from cktsim.ui.main_window import SimulatorWindow

SAMPLE = Path("tests/data/filter_designer.schx")
FAR = 1000  # below the first design


def put(lib, sheet, path=SAMPLE, dy=0, **options):
    fitted = fit(read_design(path, lib), sheet, lib, **options)
    add_design(sheet, fitted.drawing, 0, dy)
    return " ".join(fitted.notes)


def variant(tmp_path, change):
    data = json.loads(SAMPLE.read_text(encoding="utf-8"))
    change(data)
    path = tmp_path / "design.schx"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def values(sch, prefix, key="value"):
    return {c.refdes: c.props.get(key, "") for c in sch.components.values() if c.refdes.startswith(prefix)}


def lines(sheet, lib):
    return collected(sheet, lib).directives


def curves(lib, sheet):
    return simulate(build_circuit(collected(sheet, lib), lib)).s


def s21_db(lib, sheet, hz, to=1, start=0):
    s = curves(lib, sheet)
    return 20 * np.log10(abs(s.values[np.argmin(abs(s.freqs - hz)), to, start]))


def with_q(data):
    for comp in data["components"]:
        if comp["symbol"] in ("inductor", "capacitor"):
            comp["props"]["q"] = "100" if comp["symbol"] == "inductor" else "400"
            comp["props"]["fq"] = "1G"


def with_line(text):
    def change(data):
        data["directives"] += "\n" + text
    return change


def test_into_an_empty_schematic(lib):
    sheet = Schematic()
    assert put(lib, sheet) == ""
    assert sheet.title.startswith("Chebyshev order 5") and sheet.directives == ""
    assert ".ac dec 500 100Meg 10G" in lines(sheet, lib)
    assert values(sheet, "L") == {"L1": "67.8716n", "L2": "1.29436n", "L3": "101.095n", "L4": "1.29436n", "L5": "67.8716n"}
    assert not check(collected(sheet, lib), lib)
    assert s21_db(lib, sheet, 1e9) == pytest.approx(0, abs=0.02) and s21_db(lib, sheet, 0.8e9) < -30


def test_a_second_design_gets_its_own_names_and_the_same_response(lib):
    sheet = Schematic()
    put(lib, sheet)
    alone = curves(lib, sheet)
    notes = put(lib, sheet, dy=FAR)
    assert "L1 to L5 are now L6 to L10" in notes and "P1 to P2 are now P3 to P4" in notes
    assert values(sheet, "L")["L8"] == "101.095n" and values(sheet, "P", "num") == {f"P{n}": str(n) for n in range(1, 5)}
    assert lines(sheet, lib).count(".ac") == 1 and "(L6, C6, L7," in list(sheet.notes.values())[1].text
    assert not check(collected(sheet, lib), lib)
    both = curves(lib, sheet).values
    np.testing.assert_allclose(both[:, :2, :2], alone.values, atol=1e-9)
    np.testing.assert_allclose(both[:, 2:, 2:], alone.values, atol=1e-9)
    np.testing.assert_allclose(both[:, 2:, :2], 0, atol=1e-9)


def test_q_of_each_part_or_of_all_gives_the_same_loss(lib, tmp_path):
    each, every = Schematic(), Schematic()
    put(lib, each, variant(tmp_path, with_q))
    assert set(values(each, "L", "q").values()) == {"100"} and set(values(each, "C", "fq").values()) == {"1G"}
    notes = put(lib, every, variant(tmp_path, with_line(".globalq L 100 1G\n.globalq C 400 1G")))
    assert ".globalq L line is now the Q of each of its inductors" in notes and ".globalq" not in lines(every, lib)
    np.testing.assert_allclose(curves(lib, each).values, curves(lib, every).values, rtol=1e-12)
    # midband loss of a narrow filter: 4.34 (f0 / BW) sum(g) / Qu, where 1/Qu = 1/QL + 1/QC and each g is wL BW / (f0 Z)
    w0, bw = 2e9 * np.pi, 0.2
    g = [w0 * 67.8716e-9 * bw / 50, bw / (w0 * 1.29436e-9 / 50), w0 * 101.095e-9 * bw / 50]
    assert s21_db(lib, each, 1e9) == pytest.approx(-4.343 / bw * (2 * g[0] + 2 * g[1] + g[2]) * (1 / 100 + 1 / 400), rel=0.05)


def test_only_one_ac_line(lib):
    sheet = Schematic(directives=".ac dec 20 10 1Meg")
    assert "its own .ac line: .ac dec 500 100Meg 10G" in put(lib, sheet)
    assert lines(sheet, lib).count(".ac") == 1


def test_the_q_of_one_design_leaves_the_others_alone(lib, tmp_path):
    sheet = Schematic()
    put(lib, sheet)
    put(lib, sheet, variant(tmp_path, with_line(".globalq L 100 1G")), dy=FAR)
    assert {ref for ref, q in values(sheet, "L", "q").items() if q} == {"L6", "L7", "L8", "L9", "L10"}
    sheet = Schematic(directives=".globalq C 50 1G")
    assert "also gives its Q to the design's capacitors" in put(lib, sheet)


def test_without_ports_their_grounds_go_too(lib):
    sheet = Schematic()
    put(lib, sheet, with_ports=False)
    assert not ports_of(sheet, lib)
    assert sum(c.symbol_id == "ground" for c in sheet.components.values()) == 2  # those of the two shunt branches
    assert len(values(sheet, "L")) == len(values(sheet, "C")) == 5
    points = {p for w in sheet.wires.values() for p in (w.a, w.b)}
    assert {(100, 240), (1500, 240)} <= points and not {(100, 320), (1500, 320)} & points


def test_a_ground_that_a_port_shares_stays(lib, tmp_path):
    def share(data):
        data["wires"].append({"id": "w", "points": [[100, 340], [440, 340]]})
        data["wires"].append({"id": "w2", "points": [[440, 340], [440, 310]]})
    sheet = Schematic()
    put(lib, sheet, variant(tmp_path, share), with_ports=False)
    assert sum(c.symbol_id == "ground" for c in sheet.components.values()) == 3


def test_labels_of_two_designs_are_not_connected(lib, tmp_path):
    def label(data):
        data["components"] += [{"id": kind, "symbol": kind, "at": at, "refdes": "", "props": {"net": name}}
                               for kind, at, name in (("netlabel", [160, 200], "ANT"), ("power", [1440, 200], "VCC"))]
        data["symbols"] |= {kind: lib.get(kind).to_dict() for kind in ("netlabel", "power")}
    path, sheet = variant(tmp_path, label), Schematic()
    put(lib, sheet, path)
    assert "label ANT is now ANT_2" in put(lib, sheet, path, dy=FAR)
    assert sorted(c.props["net"] for c in sheet.components.values() if c.symbol_id in ("netlabel", "power")) \
        == ["ANT", "ANT_2", "VCC", "VCC"]


def test_lines_that_name_parts_and_parameters(lib, tmp_path):
    path, sheet = variant(tmp_path, with_line(".step L1 list 60n 70n\n.param BW=1")), Schematic()
    put(lib, sheet, path)
    put(lib, sheet, path, dy=FAR)
    assert ".step L6 list 60n 70n" in lines(sheet, lib) and lines(sheet, lib).count(".param") == 1
    with pytest.raises(SimulationError, match="parameter called bw"):
        fit(read_design(variant(tmp_path, with_line(".param bw=2")), lib), sheet, lib)


def test_port_numbers_of_the_file_are_kept_when_free(lib, tmp_path):
    def swap(data):
        ports = [c for c in data["components"] if c["symbol"] == "rfport"]
        ports[0]["props"]["num"], ports[1]["props"]["num"] = "2", "1"
    sheet = Schematic()
    put(lib, sheet, variant(tmp_path, swap))
    assert values(sheet, "P", "num") == {"P1": "2", "P2": "1"}


@pytest.mark.parametrize("text", ["", "[]", "{}", '{"format": "schemcap-schematic", "version": 1}',
                                  '{"format": "schemcap-schematic", "version": 1, "components": [{}]}'])
def test_files_that_are_no_design(lib, tmp_path, text):
    path = tmp_path / "x.schx"
    path.write_text(text)
    with pytest.raises(SimulationError):
        read_design(path, lib)


@pytest.fixture
def window(qtbot, lib, monkeypatch):
    win = SimulatorWindow(lib, "examples/rc_lowpass.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    monkeypatch.setattr(win.settings, "setValue", lambda *_a: None)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_k: (str(SAMPLE), ""))
    monkeypatch.setattr(ImportDialog, "exec", lambda self: QDialog.Accepted)
    return win


def test_from_the_file_menu_and_undo(window):
    before = window.doc.schematic.to_dict()
    assert window.design_import.action in window.recent_menu.parentWidget().actions()
    window.design_import.action.trigger()
    parts, wires, _notes = window.scene.selected_ids()
    assert len(parts) == 16 and wires and window.doc.schematic.title == before["title"]
    window.simulate()  # takes in the text of the Simulation panel
    assert [n.text.splitlines()[1] for n in window.doc.schematic.notes.values()] == ["Generated by RF Filter LC Designer"]
    window.doc.undo()
    assert window.doc.schematic.to_dict() == before


def test_importing_clears_the_results_unless_cancelled(window, monkeypatch):
    window.simulate()
    monkeypatch.setattr(ImportDialog, "exec", lambda self: QDialog.Rejected)
    window.design_import.action.trigger()
    assert window.results.results and window.results.ac.left.listDataItems()
    monkeypatch.setattr(ImportDialog, "exec", lambda self: QDialog.Accepted)
    window.design_import.action.trigger()
    assert window.results.results is None and not window.results.ac.left.listDataItems()


def test_deleting_the_design_leaves_nothing_behind(window, lib):
    """Also not its .ac line, which would clash with the next one."""
    window.directives.text.setPlainText("")
    window.directives._apply()
    before = window.doc.schematic.to_dict()
    for _ in range(3):
        window.design_import.action.trigger()
        assert ".ac dec 500 100Meg 10G" in lines(window.doc.schematic, lib)
        window.act_delete.trigger()
        window.directives._apply()
        assert window.doc.schematic.to_dict() == before


def test_while_typing_in_the_simulation_panel(window):
    window.doc.edit("Empty", lambda s: s.components.clear())
    window.directives.title.setText("Untitled")
    window.directives.text.setPlainText(".op")
    window.design_import.action.trigger()
    window.directives._apply()
    assert window.doc.schematic.directives == ".op" and window.doc.schematic.title.startswith("Chebyshev")


def test_ports_come_along_unless_the_schematic_has_some(window, qtbot, lib):
    empty, sheet = Schematic(), Schematic()
    set_properties(sheet, place_component(sheet, lib, "rfport", 0, 0).id, props={"num": "1"})
    for others, included in ((empty, True), (sheet, False)):
        dialog = ImportDialog(read_design(SAMPLE, lib), lib, others)
        qtbot.addWidget(dialog)
        assert dialog.ports.isChecked() == included and len(ports_of(dialog.drawing, lib)) == 2 * included
        dialog.ports.toggle()
        assert len(ports_of(dialog.drawing, lib)) == 2 * (not included) and dialog.place.isEnabled()


def test_a_wrong_file_is_reported(window, monkeypatch):
    said = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_k: ("pyproject.toml", ""))
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: said.append(a[-1]))
    window.design_import.action.trigger()
    assert "pyproject.toml" in said[0] and window.doc.schematic.title != "Untitled"
