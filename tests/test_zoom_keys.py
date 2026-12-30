"""The arrow keys, which change the scales of a plot in place of the mouse wheel."""

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QEnterEvent, QKeyEvent
from PySide6.QtWidgets import QApplication
from test_markers import simulated  # noqa: F401 (a fixture)

from cktsim.ui.markers import HELD_STEP, ZOOM_STEP


def spans(plot):
    return np.ptp(plot.viewRange(), axis=1)


def enter(plot):
    at = QPointF(plot.rect().center())
    QApplication.sendEvent(plot, QEnterEvent(at, at, QPointF(plot.mapToGlobal(at))))


@pytest.mark.parametrize("key, x, y", [(Qt.Key_Right, 1 / ZOOM_STEP, 1), (Qt.Key_Left, ZOOM_STEP, 1),
                                       (Qt.Key_Up, 1, 1 / ZOOM_STEP), (Qt.Key_Down, 1, ZOOM_STEP)])
@pytest.mark.parametrize("side", ["left", "right"])
def test_each_arrow_zooms_one_axis_around_the_mouse(simulated, qtbot, side, key, x, y):  # noqa: F811
    ac = simulated("rc_lowpass").results.ac
    plot, other = (ac.left, ac.right) if side == "left" else (ac.right, ac.left)
    view = plot.getViewBox()
    for p in (plot, other):
        p.disableAutoRange()  # it would refit the other axis when the numbers beside the plot change width
    pos = plot.mapFromScene(view.sceneBoundingRect().center()) + QPoint(60, 40)
    qtbot.mouseMove(plot.viewport(), pos)
    before, under, others = spans(plot), view.mapSceneToView(plot.mapToScene(pos)), spans(other)
    qtbot.keyClick(plot, key)
    np.testing.assert_allclose(spans(plot), before * (x, y), rtol=1e-6)
    np.testing.assert_allclose(spans(other), others * (x, 1), rtol=1e-6)  # they share the frequency axis
    now = view.mapSceneToView(plot.mapToScene(pos))
    np.testing.assert_allclose((now.x(), now.y()), (under.x(), under.y()), atol=1e-6 * before.max())


def test_away_from_the_mouse_it_zooms_around_the_middle(simulated, qtbot):  # noqa: F811
    tran = simulated("rectifier").results.tran
    tran.left.disableAutoRange()
    qtbot.mouseMove(tran.traces)
    middle = np.mean(tran.left.viewRange(), axis=1)
    before = spans(tran.left)
    qtbot.keyClick(tran.left, Qt.Key_Right, Qt.KeypadModifier)  # as a keypad and a Mac send it
    qtbot.keyClick(tran.left, Qt.Key_Up)
    np.testing.assert_allclose(np.mean(tran.left.viewRange(), axis=1), middle, rtol=1e-6)
    np.testing.assert_allclose(spans(tran.left), before / ZOOM_STEP, rtol=1e-6)
    QApplication.sendEvent(tran.left, QKeyEvent(QEvent.KeyPress, Qt.Key_Left, Qt.NoModifier, "", True))
    assert spans(tran.left)[0] == pytest.approx(before[0] / ZOOM_STEP * HELD_STEP)
    ranges = tran.left.viewRange()
    qtbot.keyClick(tran.left, Qt.Key_Right, Qt.ControlModifier)
    assert tran.left.viewRange() == ranges


def test_the_plot_under_the_mouse_gets_the_keys_unless_someone_is_typing(simulated, qtbot):  # noqa: F811
    win = simulated("rc_lowpass")
    ac = win.results.ac
    win.activateWindow()
    qtbot.waitUntil(win.isActiveWindow)
    for plot in (ac.right, ac.left):
        enter(plot)
        assert QApplication.focusWidget() is plot
    for typing in (ac.markers.boxes["M1"], win.directives.text):
        typing.setFocus()
        assert QApplication.focusWidget() is typing
        enter(ac.left)
        assert QApplication.focusWidget() is typing
    qtbot.mouseClick(ac.left.viewport(), Qt.LeftButton)
    assert QApplication.focusWidget() is ac.left


def test_a_smith_chart_keeps_its_shape(simulated, qtbot):  # noqa: F811
    results = simulated("lowpass_s_parameters").results
    s = results.s
    results.tabs.setCurrentWidget(s)
    s.display.setCurrentText("Smith chart")
    QApplication.processEvents()
    before = spans(s.smith)
    for key, scale in ((Qt.Key_Right, 1 / ZOOM_STEP), (Qt.Key_Left, 1), (Qt.Key_Up, 1 / ZOOM_STEP), (Qt.Key_Down, 1)):
        qtbot.keyClick(s.smith, key)
        QApplication.processEvents()
        np.testing.assert_allclose(spans(s.smith), before * scale, rtol=1e-3)
