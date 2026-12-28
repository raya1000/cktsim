import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtWidgets import QGraphicsSceneMouseEvent
from schemcap.core.edits import place_component, set_properties
from schemcap.core.model import Schematic

from cktsim import __version__
from cktsim.ui.main_window import SimulatorWindow
from cktsim.ui.results import readable


@pytest.fixture
def window(qtbot, lib):
    win = SimulatorWindow(lib, "examples/rc_lowpass.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True  # no "save changes?" dialog when the test ends
    return win


def test_simulate_plots_in_the_same_window(window):
    assert "Circuit Simulator" in window.windowTitle()
    window.act_simulate.trigger()  # what F9 does
    assert window.results.ac.shown() == ["IN", "OUT"]
    assert len(window.results.ac.left.listDataItems()) == 2
    assert not window.results_dock.isHidden()
    assert not hasattr(window, "_sim_proc")  # no separate program


def test_an_error_replaces_old_curves(window):
    window.simulate()
    window.directives.text.setPlainText(".ac nonsense")
    assert not window.simulate()
    assert "nonsense" in window.results.message.text()
    assert window.results.ac.left.listDataItems() == []


def test_coupling_symbol_survives_a_reload(window):
    assert "coupling" in window.library
    window.reload_library()
    assert "coupling" in window.library


def test_drawn_coupled_inductors(qtbot, lib):
    """The example has two inductors joined only by the K part."""
    win = SimulatorWindow(lib, "examples/coupled_inductors.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    assert win.simulate(), win.results.message.text()
    f, v = win.results.results.ac.freqs, win.results.results.ac.voltages
    w = 2j * np.pi * f
    m = 0.95 * np.sqrt(1e-3 * 4e-3)
    expected = w * m * 1e3 / ((50 + w * 1e-3) * (1e3 + w * 4e-3) - (w * m) ** 2)
    np.testing.assert_allclose(v["OUT"], expected, rtol=1e-9)


def test_transistor_amplifier_shows_bias_and_gain(qtbot, lib):
    win = SimulatorWindow(lib, "examples/common_emitter.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    assert win.simulate(), win.results.message.text()
    rows = [[win.results.op.item(i, j).text() for j in range(3)] for i in range(win.results.op.rowCount())]
    vce = next(value for item, name, value in rows if item == "Q1" and name == "VCE")
    assert 4 < float(vce.split()[0]) < 8 and vce.endswith(" V")
    gain = np.abs(win.results.results.ac.voltages["OUT"])
    assert 5 < gain.max() < 30


def test_s_parameter_tab_and_touchstone(qtbot, lib, tmp_path, monkeypatch):
    win = SimulatorWindow(lib, "examples/lowpass_s_parameters.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    assert win.simulate(), win.results.message.text()
    assert win.results.s.shown() == ["S11", "S21"]
    path = tmp_path / "f.s2p"
    monkeypatch.setattr("cktsim.ui.results.QFileDialog.getSaveFileName", lambda *a: (str(path), ""))
    win.results.save_button.click()
    data = np.loadtxt(path, comments=["!", "#"])
    s = win.results.results.s
    np.testing.assert_allclose(data[:, 3] + 1j * data[:, 4], s.values[:, 1, 0], rtol=1e-8)


def test_readable_values():
    assert readable(-1.23456789e-3, "A") == "-1.2346 mA"
    assert readable(2.5e6, "V") == "2.5 MV"
    assert readable(3e-17, "A") == "0 A" and readable(2e-15, "A") == "2 fA"


def test_transient_tab(qtbot, lib):
    win = SimulatorWindow(lib, "examples/rectifier.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    assert win.simulate(), win.results.message.text()
    assert win.results.tabs.currentWidget() is win.results.tran
    assert "OUT" in win.results.tran.shown() and "I(D1)" in win.results.tran.curves
    out = win.results.results.tran.voltages["OUT"]
    assert 8 < out[-1] < 10


def test_a_long_run_can_be_cancelled(window, monkeypatch):
    monkeypatch.setattr("cktsim.ui.main_window.QProgressDialog.wasCanceled", lambda self: True)
    window.directives.text.setPlainText(".tran 10")
    assert not window.simulate()
    assert "stopped" in window.results.message.text()


def test_about_names_the_simulator(window, monkeypatch):
    shown = []
    monkeypatch.setattr("cktsim.ui.main_window.QMessageBox.about", lambda *args: shown.append(args))
    window.show_about()
    assert "cktsim" in shown[0][2] and __version__ in shown[0][2]


def test_the_symbols_list_shows_what_this_version_simulates(window, lib):
    from cktsim.core.devices import PARTS

    assert window.symbol_mode.id == "cktsim" and window.symbol_mode.types == PARTS.keys()
    shown = window.palette.mode_box
    assert [shown.itemText(i) for i in range(shown.count())] == ["cktsim", "General"]
    window.palette.search.setText("mixer")
    assert window.palette.tree.topLevelItemCount() and "more match" in window.palette.more.text()
    assert window.symbol_mode.supports(lib.get("coupling")) and not window.symbol_mode.supports(lib.get("mixer"))


def test_schemcaps_remembered_mode_is_not_used(qtbot, lib):
    from PySide6.QtCore import QSettings

    settings = QSettings("schemcap", "schemcap")
    before = settings.value("symbolMode")
    settings.setValue("symbolMode", "rfsim")
    try:
        win = SimulatorWindow(lib, offer_recovery=False)
        qtbot.addWidget(win)
        assert win.symbol_mode.id == "cktsim"
    finally:
        settings.remove("symbolMode") if before is None else settings.setValue("symbolMode", before)


@pytest.fixture
def empty(qtbot, lib):
    win = SimulatorWindow(lib, offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    return win


def port_numbers(win):
    return {c.refdes: c.props["num"] for c in win.doc.schematic.components.values() if c.symbol_id == "rfport"}


def click(win, x, y):
    event = QGraphicsSceneMouseEvent(QEvent.GraphicsSceneMousePress)
    event.setButton(Qt.LeftButton)
    event.setScenePos(QPointF(x, y))
    win.scene.mousePressEvent(event)


def test_placed_rf_ports_are_numbered_like_their_references(empty):
    empty.scene.start_place("rfport")
    for n in (1, 2, 3):
        ghost = empty.scene._ghost.comp
        assert (ghost.refdes, ghost.props["num"]) == (f"P{n}", str(n))  # the outline under the mouse
        click(empty, 100 * n, 0)
    empty.scene.place_at("rfport", QPointF(400, 0))  # dragged from the list
    assert port_numbers(empty) == {"P1": "1", "P2": "2", "P3": "3", "P4": "4"}
    empty.doc.undo()
    empty.doc.redo()
    assert port_numbers(empty)["P4"] == "4"


def test_pasted_and_renamed_rf_ports(empty):
    empty.scene.place_at("rfport", QPointF(0, 0))
    empty.scene.duplicate()
    assert port_numbers(empty) == {"P1": "1", "P2": "2"}
    first, second = empty.doc.schematic.components
    empty.doc.edit("Rename", lambda s: set_properties(s, second, refdes="P7"))
    assert port_numbers(empty) == {"P1": "1", "P7": "7"}
    empty.annotate()
    assert port_numbers(empty) == {"P1": "1", "P2": "2"}
    empty.doc.edit("Number", lambda s: set_properties(s, first, props={"num": "5"}))
    empty.doc.edit("Rename", lambda s: set_properties(s, first, refdes="P9"))
    assert port_numbers(empty) == {"P9": "5", "P2": "2"}  # a typed number stays


def test_restored_work_keeps_its_port_numbers(empty, lib):
    saved = Schematic()
    place_component(saved, lib, "rfport", 0, 0).props["num"] = "4"
    empty.doc.edit("Restore", lambda s: s.__dict__.update(saved.__dict__))  # as schemcap does it
    assert port_numbers(empty) == {"P1": "4"}
