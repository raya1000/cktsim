"""The Smith chart: its geometry against the definition, and the display in the S-parameters tab."""

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication
from schemcap.core.values import parse_value
from test_markers import drag, rows, simulated  # noqa: F401 (a fixture)

from cktsim.core import smith


def test_grid_lines_have_constant_resistance_or_reactance():
    for value in smith.GRID:
        for points, part in ((smith.resistance_circle(value), np.real), (smith.reactance_arc(value), np.imag),
                             (smith.reactance_arc(-value), lambda z: -z.imag)):
            points = points[abs(points - 1) > 1e-6]  # the open circuit is on all of them
            np.testing.assert_allclose(part((1 + points) / (1 - points)), value, rtol=1e-6)
            assert abs(points).max() < 1 + 1e-12


def test_impedance_from_reflection():
    assert smith.impedance(complex(smith.reflection(0.4 - 2j)), 75) == pytest.approx(75 * (0.4 - 2j))
    assert smith.impedance(1, 50) is None and smith.impedance(-1, 50) == 0


def test_a_trace_is_smooth_and_goes_through_the_points():
    pos, degrees = np.array([1.0, 2, 4]), np.array([0.0, -90, -100])
    at, gamma = smith.trace(pos, np.zeros(3), degrees)
    np.testing.assert_allclose(abs(gamma), 1)  # a lossless load stays on the rim
    assert abs(np.diff(np.unwrap(np.angle(gamma)))).max() <= np.radians(smith.SMOOTH) + 1e-9
    for p, d in zip(pos, degrees, strict=True):
        assert gamma[np.flatnonzero(at == p)[0]] == pytest.approx(np.exp(1j * np.radians(d)))
    assert smith.nearest(at, gamma, 2 * np.exp(-1j * np.pi / 4)) == (pytest.approx(1.5, abs=1e-3), pytest.approx(1, abs=1e-3))


def test_a_trace_of_one_frequency():
    at, gamma = smith.trace(np.array([3.0]), np.array([0.0]), np.array([180.0]))
    assert smith.nearest(at, gamma, 0) == (3, pytest.approx(1))


@pytest.fixture
def filtered(simulated):  # noqa: F811
    results = simulated("lowpass_s_parameters").results
    s = results.s
    results.tabs.setCurrentWidget(s)
    s.display.setCurrentText("Magnitude and Smith chart")
    QApplication.processEvents()
    return s


def test_choose_the_display(filtered):
    s = filtered
    for name, shown in (("Smith chart", [s.smith]), ("Magnitude and phase", [s.left, s.right]), ("Magnitude and Smith chart", [s.left, s.smith])):
        s.display.setCurrentText(name)
        assert [p for p in (s.left, s.right, s.smith) if p.isVisible()] == shown


def test_only_ticked_reflections_are_drawn(filtered):
    s = filtered
    assert list(s.smith.traces) == ["S11"] and not s.smith.hint.isVisible()  # S21 is ticked too
    x, y = s.smith.items[0].getData()
    for point in s.curves["S11"]:
        assert np.hypot(x - point.real, y - point.imag).min() < 1e-9
    s.traces.item(0).setCheckState(Qt.Unchecked)
    assert not s.smith.traces and s.smith.hint.isVisible()


def test_marker_and_cursor_on_the_chart(filtered):
    s = filtered
    k = 40
    s.markers.boxes["M2"].setText(f"{s.x[k]:.12g}")
    s.markers.changed.emit()
    dot, = s.smith.dots["M2"].points()
    assert complex(dot.pos().x(), dot.pos().y()) == pytest.approx(s.curves["S11"][k], abs=1e-6)
    assert [t.isVisible() for t in s.smith.tags["M2"]] == [True, False, False, False]

    def move_to(point):
        s.smith.scene().sigMouseMoved.emit(s.smith.view.mapViewToScene(QPointF(point.real, point.imag)))

    move_to(s.curves["S11"][k])
    line = s._overlays[s.left].cursor.line
    assert line.isVisible() and 10 ** line.value() == pytest.approx(s.x[k], rel=1e-3)  # the magnitude plot follows
    zin = 50 * (1 + s.curves["S11"][k]) / (1 - s.curves["S11"][k])
    real, _sign, _imag, ohm = s.smith.box.toPlainText().split(", ")[1].split()
    assert float(real) == pytest.approx(zin.real, rel=0.01) and ohm == "Ω"
    move_to(-0.6 + 0.5j)  # far from the curve
    assert not s.smith.box.isVisible() and not line.isVisible()
    s.markers.clear()
    assert not len(s.smith.dots["M2"].points()) and not s.smith.tags["M2"][0].isVisible()


def test_drag_and_double_click_on_the_chart(filtered, qtbot):
    s = filtered
    s.markers.boxes["M1"].setText("S21=-3")
    s.markers.changed.emit()
    QApplication.processEvents()
    ranges, before = s.smith.viewRange(), s.placed["M1"]
    start = s.smith.mapFromScene(s.smith.tags["M1"][0].sceneBoundingRect().center())
    drag(qtbot, s.smith, start, 40)
    text = s.markers.boxes["M1"].text()
    assert text.endswith("Hz") and s.placed["M1"] > before and s.smith.viewRange() == ranges
    assert parse_value(rows(s)[0]["Frequency"].replace(" ", "")) == parse_value(text)
    point = s.curves["S11"][85]
    pos = s.smith.mapFromScene(s.smith.view.mapViewToScene(QPointF(point.real, point.imag)))
    for event in (qtbot.mousePress, qtbot.mouseRelease, qtbot.mouseDClick, qtbot.mouseRelease):
        event(s.smith.viewport(), Qt.LeftButton, pos=pos)
    assert 10 ** s.placed["M2"] == pytest.approx(s.x[85], rel=0.1)


def test_steps_and_errors(filtered):
    s, win = filtered, filtered.window()
    win.directives.text.appendPlainText(".step C2 list 20p 60p")
    assert win.simulate(), win.results.message.text()
    assert list(s.smith.traces) == ["S11 @ C2=20p", "S11 @ C2=60p"] and s.smith.legend.isVisible()
    win.directives.text.setPlainText(".ac nonsense")
    assert not win.simulate() and not s.smith.traces and not s.smith.items
