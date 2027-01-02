"""The table of values in the S-parameters tab."""

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from test_markers import simulated  # noqa: F401 (a fixture)

from cktsim.ui.response_table import frequency_texts


def test_frequencies_keep_the_digits_that_tell_them_apart():
    assert frequency_texts(np.array([0.5, 10, 1e3, 1.5e6, 2.4e9])) == ["0.5 Hz", "10 Hz", "1 kHz", "1.5 MHz", "2.4 GHz"]
    assert frequency_texts(np.array([1e9, 1e9 + 100, 1e9 + 200])) == ["1 GHz", "1.0000001 GHz", "1.0000002 GHz"]
    assert frequency_texts(np.array([50.0])) == ["50 Hz"] and frequency_texts(np.array([])) == []


@pytest.fixture
def tabled(simulated):  # noqa: F811
    results = simulated("lowpass_s_parameters").results
    s = results.s
    results.tabs.setCurrentWidget(s)
    s.display.setCurrentText("Table")
    QApplication.processEvents()
    return s


def headings(s):
    model = s.numbers.model()
    return [model.headerData(j, Qt.Horizontal) for j in range(model.columnCount())]


def test_the_table_holds_every_simulated_point(tabled):
    s = tabled
    assert s.numbers.isVisible() and not any(p.isVisible() for p in (s.left, s.right, s.smith))
    assert headings(s) == ["S11 (dB)", "∠S11 (deg)", "S21 (dB)", "∠S21 (deg)"]
    model = s.numbers.model()
    assert model.rowCount() == len(s.x)
    cells = np.array([[float(model.index(i, j).data()) for j in range(4)] for i in range(len(s.x))])
    for j, name in ((0, "S11"), (2, "S21")):
        np.testing.assert_allclose(cells[:, j], 20 * np.log10(abs(s.curves[name])), atol=6e-4)
        turn = np.exp(1j * np.radians(cells[:, j + 1]))
        np.testing.assert_allclose(turn, s.curves[name] / abs(s.curves[name]), atol=1e-4)


def test_the_number_format_of_the_table(tabled):
    s = tabled
    assert s.number_format.isVisible() and s.number_format.currentText() == "dB / angle"

    def column(j):
        model = s.numbers.model()
        return np.array([float(model.index(i, j).data()) for i in range(len(s.x))])

    s21 = s.curves["S21"]
    s.number_format.setCurrentText("Magnitude / angle")
    assert headings(s) == ["S11 (mag)", "∠S11 (deg)", "S21 (mag)", "∠S21 (deg)"]
    np.testing.assert_allclose(column(2), abs(s21), rtol=6e-5)
    s.number_format.setCurrentText("Real / imaginary")
    assert headings(s) == ["S11 (real)", "S11 (imag)", "S21 (real)", "S21 (imag)"]
    np.testing.assert_allclose(column(2), s21.real, rtol=6e-5)
    np.testing.assert_allclose(column(3), s21.imag, rtol=6e-5)
    assert s.window().simulate() and headings(s)[3] == "S21 (imag)"  # the choice stays
    s.display.setCurrentText("Smith chart")
    assert not s.number_format.isVisible()


def test_the_table_scrolls_and_keeps_the_frequencies_in_view(tabled):
    s = tabled
    assert s.numbers.verticalScrollBar().maximum() > 0
    s.numbers.scrollToBottom()
    last = s.numbers.model().index(len(s.x) - 1, 0)
    assert s.numbers.viewport().rect().contains(s.numbers.visualRect(last).center())
    assert s.numbers.verticalHeader().isVisible()


def test_the_table_follows_the_ticks_steps_and_errors(tabled):
    s, win = tabled, tabled.window()
    s.traces.item(0).setCheckState(Qt.Unchecked)
    assert headings(s) == ["S21 (dB)", "∠S21 (deg)"]
    win.directives.text.appendPlainText(".step C2 list 20p 60p")
    assert win.simulate(), win.results.message.text()
    assert headings(s) == [f"{part}S21 @ C2={c} ({unit})" for c in ("20p", "60p") for part, unit in (("", "dB"), ("∠", "deg"))]
    win.directives.text.setPlainText(".ac nonsense")
    assert not win.simulate() and s.numbers.model().rowCount() == s.numbers.model().columnCount() == 0
