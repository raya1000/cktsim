import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication
from schemcap.core.values import parse_value

from cktsim.core.markers import MarkerError, crossings, marker_position
from cktsim.ui.main_window import SimulatorWindow

POS = np.array([1.0, 2.0, 3.0, 4.0])  # 10 Hz to 10 kHz on a log axis
CURVES = {"OUT": np.array([0.0, -10.0, 0.0, -20.0])}


def place(text, log=True):
    return marker_position(text, POS, list(CURVES), CURVES.get, log)


def test_marker_at_a_frequency_or_time():
    assert place("0.001M") == pytest.approx(3) == place("1000000m")
    assert place("1k") == pytest.approx(3) and place("0.001 MHz") == pytest.approx(3)
    assert place("10") == 1 and place("10k") == 4  # both ends count
    assert place("2.5", log=False) == 2.5


def test_marker_at_a_level():
    np.testing.assert_allclose(crossings(POS, CURVES["OUT"], -5), [1.5, 2.5, 3.25])
    assert place("OUT=-5") == 1.5 and place("out = -5 dB : 2") == 2.5


@pytest.mark.parametrize("text, message", [
    ("1", "Outside"), ("0", "Outside"), ("10M", "M is mega"), ("what", "Could not read"), ("OUT=", "Could not read"),
    ("OUT=-5:0", "second place"), ("X=1", "no curve"), ("OUT=-15:2", "only once"), ("OUT=-5:4", "only 3 times"), ("OUT=5", "never")])
def test_what_is_wrong_with_a_marker(text, message):
    with pytest.raises(MarkerError, match=message):
        place(text)


@pytest.fixture
def simulated(qtbot, lib):
    def run(example):
        win = SimulatorWindow(lib, f"examples/{example}.schx", offer_recovery=False)
        qtbot.addWidget(win)
        win._confirm_discard = lambda: True
        win.resize(1300, 900)
        with qtbot.waitExposed(win):
            win.show()
        assert win.simulate(), win.results.message.text()
        QApplication.processEvents()
        return win
    return run


def rows(plots):
    heads = [plots.table.horizontalHeaderItem(j).text() for j in range(plots.table.columnCount())]
    return [dict(zip(heads, (plots.table.item(i, j).text() for j in range(len(heads))), strict=True))
            for i in range(plots.table.rowCount())]


def point_at(plots, plot, x):
    view = plot.getViewBox()
    plot.scene().sigMouseMoved.emit(view.mapViewToScene(QPointF(x, view.viewRect().center().y())))


def test_typed_marker_is_drawn_and_tabled(simulated, qtbot):
    ac = simulated("rc_lowpass").results.ac
    assert ac.table.isHidden()
    qtbot.keyClicks(ac.markers.boxes["M2"], "1k")
    qtbot.keyClick(ac.markers.boxes["M2"], Qt.Key_Return)
    row, = rows(ac)
    f = 1000
    k = np.argmin(abs(ac.x - f))
    assert ac.x[k] == pytest.approx(f)
    assert row["Marker"] == "M2" and row["Frequency"] == "1 kHz"
    assert float(row["OUT"].split()[0]) == pytest.approx(20 * np.log10(abs(ac.curves["OUT"][k])), abs=1e-3)
    for overlay in ac._overlays.values():
        assert overlay.markers["M2"].line.isVisible() and overlay.tags["M2"].isVisible()
        assert not overlay.tags["M1"].isVisible()
    ac.markers.clear_button.click()
    assert ac.table.isHidden() and not ac._overlays[ac.left].tags["M2"].isVisible()


def test_level_markers_follow_the_circuit(simulated):
    win = simulated("rc_lowpass")
    ac = win.results.ac
    ac.markers.curve.setCurrentText("OUT")
    ac.markers.add_button.click()
    ac.markers.add_button.click()
    assert ac.markers.texts() == {"M1": "OUT=-3", "M2": "OUT=-3:2"}
    first, second = rows(ac)
    assert second["Frequency"] == "OUT crosses -3 only once" and second["OUT"] == ""
    r, c = (next(p for p in win.doc.schematic.components.values() if p.refdes == ref) for ref in ("R1", "C1"))
    corner = 1 / (2 * np.pi * parse_value(r.props["value"]) * parse_value(c.props["value"]))
    at = parse_value(first["Frequency"].replace(" ", ""))
    assert at == pytest.approx(corner * np.sqrt(10**0.3 - 1), rel=2e-3)
    c.props["value"] = str(parse_value(c.props["value"]) / 2)
    assert win.simulate()
    assert parse_value(rows(ac)[0]["Frequency"].replace(" ", "")) == pytest.approx(2 * at, rel=2e-3)
    win.directives.text.setPlainText(".ac nonsense")
    assert not win.simulate()
    assert ac.table.isHidden() and not ac._overlays[ac.left].tags["M1"].isVisible()


def test_s_parameter_markers_give_vswr_impedance_and_delay(simulated):
    s = simulated("lowpass_s_parameters").results.s
    s.markers.boxes["M1"].setText("93MHz")  # between two simulated points
    s.markers.changed.emit()
    row, = rows(s)

    def exact(f):
        w = 2j * np.pi * f
        chain = np.eye(2)
        for kind, value in (("c", 19.67e-12), ("l", 128.8e-9), ("c", 63.66e-12), ("l", 128.8e-9), ("c", 19.67e-12)):
            chain = chain @ (np.array([[1, 0], [w * value, 1]]) if kind == "c" else np.array([[1, w * value], [0, 1]]))
        (a, b), (c, d) = chain
        return (a * 50 + b) / (c * 50 + d), 2 / (a + b / 50 + c * 50 + d)

    zin, _ = exact(93e6)
    gamma = abs((zin - 50) / (zin + 50))
    assert float(row["VSWR 1"]) == pytest.approx((1 + gamma) / (1 - gamma), rel=0.01)
    real, sign, imag, _ohm = row["Zin 1"].split()
    assert float(real) == pytest.approx(zin.real, rel=0.01)
    assert float(sign + imag[1:]) == pytest.approx(zin.imag, rel=0.01)
    slope = np.angle(exact(93.01e6)[1] / exact(92.99e6)[1]) / 0.02e6
    assert float(row["Delay S21"].split()[0]) == pytest.approx(-slope / 2 / np.pi * 1e9, rel=0.002)


def test_cursor_reads_every_ticked_curve(simulated):
    tran = simulated("rectifier").results.tran
    count = len(tran.left.listDataItems())
    ranges = tran.left.viewRange()
    point_at(tran, tran.left, 0.0025)
    overlay = tran._overlays[tran.left]
    text = overlay.box.toPlainText().splitlines()
    assert overlay.box.isVisible() and overlay.cursor.line.value() == pytest.approx(0.0025)
    assert text[0].startswith("2.5") and len(text) == 3
    assert float(text[2].split()[-2]) == pytest.approx(np.interp(0.0025, tran.x, tran.curves["OUT"]), abs=1e-3)
    assert len(tran.left.listDataItems()) == count and tran.left.viewRange() == ranges
    QApplication.sendEvent(tran.left, QEvent(QEvent.Leave))
    assert not overlay.box.isVisible() and not overlay.cursor.line.isVisible()
    point_at(tran, tran.left, -0.001)  # before the first result
    assert not overlay.box.isVisible()


def drag(qtbot, plot, start, dx):
    """With the events a real mouse gives. The pauses are for pyqtgraph, which skips moves that come too fast."""
    target = plot.viewport()
    qtbot.mouseMove(target, start)
    qtbot.wait(30)
    qtbot.mousePress(target, Qt.LeftButton, pos=start)
    for part in (0.3, 0.7, 1):
        qtbot.wait(30)
        pos = start + QPoint(round(dx * part), 0)
        QApplication.sendEvent(target, QMouseEvent(QEvent.MouseMove, QPointF(pos), QPointF(target.mapToGlobal(pos)),
                                                   Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
    qtbot.mouseRelease(target, Qt.LeftButton, pos=start + QPoint(dx, 0))


@pytest.mark.parametrize("side, by_tag", [("left", False), ("right", False), ("left", True)])
def test_drag_a_marker(simulated, qtbot, side, by_tag):
    ac = simulated("rc_lowpass").results.ac
    ac.markers.boxes["M1"].setText("OUT=-3")
    ac.markers.changed.emit()
    QApplication.processEvents()
    plot = getattr(ac, side)
    view, overlay, ranges = plot.getViewBox(), ac._overlays[plot], plot.viewRange()
    x = view.mapViewToScene(QPointF(overlay.markers["M1"].line.value(), 0)).x()
    tag = overlay.tags["M1"].sceneBoundingRect()
    start = plot.mapFromScene(QPointF(x, tag.center().y() if by_tag else view.sceneBoundingRect().top() + 0.7 * view.height()))
    drag(qtbot, plot, start, 60)
    f = 10 ** view.mapSceneToView(QPointF(x + 60, 0)).x()
    text = ac.markers.boxes["M1"].text()
    assert text.endswith("Hz") and parse_value(text) == pytest.approx(f, rel=0.02)
    assert parse_value(rows(ac)[0]["Frequency"].replace(" ", "")) == parse_value(text)
    assert ac._overlays[ac.left].markers["M1"].line.value() == ac._overlays[ac.right].markers["M1"].line.value()
    assert plot.viewRange() == ranges  # the plot was not panned


def test_a_marker_stops_at_the_ends(simulated):
    ac = simulated("rc_lowpass").results.ac
    ac.markers.boxes["M1"].setText("1k")
    for end, k in ((-99, 0), (99, -1)):
        ac._move_marker("M1", end)
        assert parse_value(rows(ac)[0]["Frequency"].replace(" ", "").replace("MHz", "Meg")) == pytest.approx(ac.x[k])


def test_double_click_places_the_next_free_marker(simulated, qtbot, monkeypatch):
    tran = simulated("rectifier").results.tran
    view = tran.left.getViewBox()

    def double_click(x):
        pos = tran.left.mapFromScene(view.mapViewToScene(QPointF(x, 3)))
        for event in (qtbot.mousePress, qtbot.mouseRelease, qtbot.mouseDClick, qtbot.mouseRelease):
            event(tran.left.viewport(), Qt.LeftButton, pos=pos)

    tran.markers.boxes["M1"].setText("1m")
    double_click(0.05)
    assert list(tran.markers.texts()) == ["M1", "M2"]
    assert parse_value(tran.markers.boxes["M2"].text()) == pytest.approx(0.05, abs=2e-4)
    assert rows(tran)[1]["Marker"] == "M2" and rows(tran)[1]["OUT"].endswith(" V")
    double_click(-0.002)  # before the first result
    assert len(tran.markers.texts()) == 2
    for x in (0.01, 0.02, 0.03, 0.04):
        double_click(x)
    before, shown = tran.markers.texts(), []
    monkeypatch.setattr("cktsim.ui.results.QToolTip.showText", lambda pos, text, widget: shown.append(text))
    double_click(0.06)
    assert len(before) == 6 and tran.markers.texts() == before and "All six" in shown[0]
