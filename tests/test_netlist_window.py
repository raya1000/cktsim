import subprocess
import sys

import numpy as np
import pytest
from PySide6.QtWidgets import QMessageBox

from cktsim import __version__
from cktsim.ui import netlist_window
from cktsim.ui.main_window import SimulatorWindow
from cktsim.ui.netlist_window import NetlistWindow

RC = "RC filter\nV1 in 0 AC 1\nR1 in out 1k\nC1 out 0 1u\n.ac dec 10 1 1Meg\n.end\n"


@pytest.fixture
def window(qtbot, tmp_path):
    path = tmp_path / "rc.cir"
    path.write_text(RC)
    win = NetlistWindow(str(path))
    qtbot.addWidget(win)
    yield win
    win.text.document().setModified(False)  # no "save changes?" dialog when the test ends


def test_opens_and_simulates(window):
    assert window.windowTitle() == f"rc.cir[*] — Circuit Simulator {__version__}"
    window.act_simulate.trigger()
    assert window.results.ac.shown() == ["in", "out"]
    out = window.results.results.ac.voltages["out"]
    np.testing.assert_allclose(out, 1 / (1 + 2j * np.pi * window.results.results.ac.freqs * 1e-3), rtol=1e-9)


def test_runs_edited_text_and_shows_the_line_with_a_mistake(window):
    window.text.setPlainText(RC.replace("1k", "oops"))
    assert not window.simulate()
    assert "Line 3" in window.results.message.text() and window.results.ac.left.listDataItems() == []
    assert window.text.textCursor().selectedText() == "R1 in out oops"
    window.text.setPlainText(RC.replace("dec 10", "dec 20"))
    assert window.simulate()


def test_saving_and_changes_by_another_program(window, monkeypatch):
    window.path.write_text(RC.replace("RC filter", "Newer"))
    assert window.simulate() and window.text.toPlainText().startswith("Newer")
    window.text.insertPlainText("Mine\n")
    assert window.isWindowModified()
    assert window.save_file() and window.path.read_text().startswith("Mine") and not window.isWindowModified()
    window.path.write_text(RC)
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a: asked.append(a) or QMessageBox.No)
    assert not window.save_file() and asked and window.path.read_text() == RC


def test_closing_asks_about_unsaved_changes(window, monkeypatch):
    window.text.setPlainText("changed")
    window.text.document().setModified(True)
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Cancel)
    assert not window.close()
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Discard)
    assert window.close()


def test_opened_from_the_schematic_window(qtbot, lib, window, monkeypatch):
    main = SimulatorWindow(lib, "examples/rc_lowpass.schx", offer_recovery=False)
    qtbot.addWidget(main)
    main._confirm_discard = lambda: True
    file_menu = main.menuBar().actions()[0].menu()
    assert main.act_open_netlist in file_menu.actions()
    monkeypatch.setattr("cktsim.ui.main_window.QFileDialog.getOpenFileName", lambda *a: (str(window.path), ""))
    main.act_open_netlist.trigger()
    main.open_file()  # chosen in the ordinary Open window
    assert len(netlist_window._open) == 2 and main.doc.path.endswith("rc_lowpass.schx")
    for win in list(netlist_window._open):
        assert win.simulate() and win.close()
    assert not netlist_window._open


def test_nets_inside_subcircuits_are_not_ticked_at_first(qtbot):
    win = NetlistWindow("examples/op_amp_filter.cir")
    qtbot.addWidget(win)
    assert win.simulate(), win.results.message.text()
    assert win.results.ac.shown() == ["a", "b", "in", "out"] and "X1:pole" in win.results.ac.curves
    ac = win.results.results.ac
    assert np.interp(1e3, ac.freqs, abs(ac.voltages["out"])) == pytest.approx(np.sqrt(0.5), rel=0.01)


def test_self_test_reads_netlists(tmp_path):
    report = tmp_path / "report.txt"
    done = subprocess.run([sys.executable, "-m", "cktsim", "--self-test", "examples/push_pull.cir", str(report)], timeout=60)
    assert done.returncode == 0 and report.read_text() == "ok"
