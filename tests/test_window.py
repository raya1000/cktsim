import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtWidgets import QGraphicsSceneMouseEvent, QMessageBox
from schemcap.core.edits import place_component, set_properties
from schemcap.core.model import Schematic

from cktsim import __version__
from cktsim.core.touchstone import parse_touchstone
from cktsim.ui.main_window import SimulatorWindow
from cktsim.ui.results import readable


@pytest.fixture
def window(qtbot, lib):
    win = SimulatorWindow(lib, "examples/rc_lowpass.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True  # no "save changes?" dialog when the test ends
    return win


def test_simulate_plots_in_the_same_window(window):
    assert window.windowTitle() == f"rc_lowpass.schx[*] — Circuit Simulator {__version__}"
    window.act_simulate.trigger()  # what F9 does
    assert window.results.ac.shown() == ["IN", "OUT"]
    assert len(window.results.ac.left.listDataItems()) == 2
    assert window.pages.currentWidget() is window.results
    assert not hasattr(window, "_sim_proc")  # no separate program


def test_display_all_and_none(window, qtbot, monkeypatch):
    window.simulate()
    ac = window.results.ac
    names = [ac.traces.item(i).text() for i in range(ac.traces.count())]
    draws = []
    draw_markers = ac._show_markers
    monkeypatch.setattr(ac, "_show_markers", lambda: (draws.append(1), draw_markers()))
    qtbot.mouseClick(ac.none_button, Qt.LeftButton)
    assert ac.shown() == [] and len(draws) == 1  # drawn once, not once for each node
    assert not ac.left.listDataItems() and not ac.right.listDataItems()
    window.simulate()
    assert ac.shown() == []  # the choice is kept
    ac.traces.item(0).setCheckState(Qt.Checked)
    assert ac.shown() == names[:1]  # single nodes still work
    qtbot.mouseClick(ac.all_button, Qt.LeftButton)
    assert ac.shown() == names and len(ac.left.listDataItems()) == len(ac.right.listDataItems()) == len(names)


def test_display_all_and_none_with_two_kinds_of_curve(window, qtbot):
    window.directives.text.setPlainText(".dc V1 -1 1 0.5")
    window.simulate()
    sweep = window.results.dc
    qtbot.mouseClick(sweep.all_button, Qt.LeftButton)
    assert "I(V1)" in sweep.shown() and not sweep.left.isHidden() and not sweep.right.isHidden()
    qtbot.mouseClick(sweep.none_button, Qt.LeftButton)
    assert sweep.shown() == [] and not sweep.left.isHidden() and sweep.right.isHidden()


def test_schematic_and_results_are_tabs(window):
    pages = window.pages
    assert [pages.tabText(i) for i in range(pages.count())] == ["Schematic", "Results"]
    assert pages.currentWidget() is window.view
    window.simulate()
    assert pages.currentWidget() is window.results and window.issues_dock.isHidden()  # no problems to list
    window.act_schematic_page.trigger()
    assert pages.currentWidget() is window.view
    window.act_results_page.trigger()
    assert pages.currentWidget() is window.results
    assert window.results.ac.shown() == ["IN", "OUT"]  # still there


def test_the_hidden_drawing_is_not_edited(window):
    window.scene.select_all()
    parts = len(window.doc.schematic.components)
    window.simulate()
    window.act_delete.trigger()
    window.act_wire.trigger()
    assert len(window.doc.schematic.components) == parts and window.scene.mode == "select"
    window.show_schematic()
    window.act_delete.trigger()
    assert not window.doc.schematic.components


def test_what_needs_the_drawing_shows_it(window):
    window.show_results()
    window.palette.symbolChosen.emit("resistor")
    assert window.pages.currentWidget() is window.view and window.scene.mode == "place"
    window.scene.cancel()
    window.show_results()
    window.open_path("examples/rectifier.schx")
    assert window.pages.currentWidget() is window.view
    window.show_results()
    window.new_file()
    assert window.pages.currentWidget() is window.view
    window._choose_symbol("resistor")
    click(window, 0, 0)
    window.scene.cancel()
    window.show_results()
    window.run_checks()
    window.issues.itemActivated.emit(window.issues.item(0))
    assert window.pages.currentWidget() is window.view
    assert not window.issues_dock.isHidden()


@pytest.mark.parametrize("change", [lambda win: win.new_file(), lambda win: win.open_path("examples/rectifier.schx")])
def test_another_schematic_clears_the_results(window, change):
    window.simulate()
    change(window)
    results = window.results
    assert results.results is None and results.message.text() == "Press F9 to simulate."
    assert not results.ac.left.listDataItems() and not any(results.tabs.isTabVisible(i) for i in range(results.tabs.count()))


def test_results_stay_when_no_other_schematic_is_opened(window, monkeypatch, tmp_path):
    monkeypatch.setattr(QMessageBox, "critical", lambda *_a: None)
    window.simulate()
    (tmp_path / "x.schx").write_text("no schematic")
    assert not window.open_path(str(tmp_path / "x.schx"))
    window._confirm_discard = lambda: False  # Cancel in "save changes?"
    window.new_file()
    assert window.results.results and window.results.ac.left.listDataItems()
    window._confirm_discard = lambda: True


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
    for form, name in (("DB", "DB (dB / angle)"), ("MA", "MA (Magnitude / angle)")):
        win.results.file_format.setCurrentText(name)
        win.results.save_button.click()
        assert f"# Hz S {form} R 50" in path.read_text()
        np.testing.assert_allclose(parse_touchstone(path.read_text(), 2).values, s.values, rtol=1e-8)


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
    monkeypatch.setattr("cktsim.ui.common.QProgressDialog.wasCanceled", lambda self: True)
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

    assert window.symbol_mode.id == "cktsim" and window.symbol_mode.types == {*PARTS, "directive", "block"}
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


def test_dc_sweep_tab(window):
    window.directives.text.setPlainText(".dc V1 -1 1 0.5")
    assert window.simulate(), window.results.message.text()
    sweep = window.results.dc
    assert window.results.tabs.currentWidget() is sweep and sweep.shown() == ["IN", "OUT"]
    np.testing.assert_allclose(sweep.curves["OUT"], [-1, -0.5, 0, 0.5, 1], atol=1e-9)
    for i in range(sweep.traces.count()):  # only a current: the plot of voltages goes, the range stays right
        item = sweep.traces.item(i)
        item.setCheckState(Qt.Checked if item.text() == "I(V1)" else Qt.Unchecked)
    assert sweep.left.isHidden()
    low, high = sweep.right.getViewBox().childrenBounds()[0]
    assert (low, high) == pytest.approx((-1, 1), abs=0.05) and sweep.right.getViewBox().linkedView(0) is None
    sweep.traces.item(0).setCheckState(Qt.Checked)
    assert not sweep.left.isHidden() and sweep.right.getViewBox().linkedView(0) is sweep.left.getViewBox()


def test_stepped_curves_share_a_line_in_the_list(window):
    window.directives.text.setPlainText(".ac dec 5 1 1Meg\n.op\n.step R1 list 1k 2k")
    assert window.simulate(), window.results.message.text()
    ac = window.results.ac
    names = [ac.traces.item(i).text() for i in range(ac.traces.count())]
    assert "OUT" in names and not any("@" in name for name in names)
    assert set(ac.curves) >= {"OUT @ R1=1k", "OUT @ R1=2k"}
    assert ac.left.getPlotItem().legend.isVisible()
    headings = [window.results.op.horizontalHeaderItem(i).text() for i in range(window.results.op.columnCount())]
    assert headings[-2:] == ["R1=1k", "R1=2k"]
    window.directives.text.setPlainText(".ac dec 5 1 1Meg")
    assert window.simulate() and not ac.left.getPlotItem().legend.isVisible()
    assert "OUT" in ac.shown()


def test_a_touchstone_file_for_each_step(qtbot, lib, tmp_path, monkeypatch):
    win = SimulatorWindow(lib, "examples/lowpass_s_parameters.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    part = next(c for c in win.doc.schematic.components.values() if c.refdes.startswith("C"))
    win.directives.text.appendPlainText(f".step {part.refdes} list 10p 20p")
    assert win.simulate(), win.results.message.text()
    monkeypatch.setattr("cktsim.ui.results.QFileDialog.getSaveFileName", lambda *a: (str(tmp_path / "f.s2p"), ""))
    win.results.save_button.click()
    files = sorted(tmp_path.glob("*.s2p"))
    assert len(files) == 2
    for path, (_label, result) in zip(files, win.results.results.runs, strict=True):
        data = np.loadtxt(path, comments=["!", "#"])
        np.testing.assert_allclose(data[:, 3] + 1j * data[:, 4], result.s.values[:, 1, 0], rtol=1e-8)


def test_drawn_switch_example(qtbot, lib):
    win = SimulatorWindow(lib, "examples/switch_hysteresis.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    assert "switch_v" in win.library and "switch_i" in win.library
    assert win.simulate(), win.results.message.text()
    tran = win.results.tran
    assert tran.shown() == ["OUT"]
    closes = tran.x[np.flatnonzero(tran.curves["OUT @ R1=1k"] < 2.5)[0]]
    assert closes == pytest.approx(np.arcsin(0.5) / (2e3 * np.pi), abs=2e-6)  # at 0.5 V + 0.5 V of 2 V


def test_exported_netlist_has_ideal_lines_for_microstrip(qtbot, lib):
    from schemcap.core import edits

    win = SimulatorWindow(lib, "examples/microstrip_filter.schx", offer_recovery=False)
    qtbot.addWidget(win)
    edits.place_component(win.doc.schematic, lib, "mline", 0, 400)
    text = win._netlist_text("spice")
    line = next(ln for ln in text.splitlines() if ln.startswith("TL1 "))
    assert "Z0=" in line and "TD=" in line and "MS1 (mcoupled) has no SPICE model" in text
