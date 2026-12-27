import numpy as np
import pytest

from cktsim.ui.main_window import SimulatorWindow


@pytest.fixture
def window(qtbot, lib):
    win = SimulatorWindow(lib, "examples/rc_lowpass.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True  # no "save changes?" dialog when the test ends
    return win


def test_simulate_plots_in_the_same_window(window):
    assert "Circuit Simulator" in window.windowTitle()
    window.act_simulate.trigger()  # what F9 does
    assert window.results.shown() == ["IN", "OUT"]
    assert len(window.results.magnitude.listDataItems()) == 2
    assert not window.results_dock.isHidden()
    assert not hasattr(window, "_sim_proc")  # no separate program


def test_an_error_replaces_old_curves(window):
    window.simulate()
    window.directives.text.setPlainText(".ac nonsense")
    assert not window.simulate()
    assert "nonsense" in window.results.message.text()
    assert window.results.magnitude.listDataItems() == []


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
    f, v = win.results.result.freqs, win.results.result.voltages
    w = 2j * np.pi * f
    m = 0.95 * np.sqrt(1e-3 * 4e-3)
    expected = w * m * 1e3 / ((50 + w * 1e-3) * (1e3 + w * 4e-3) - (w * m) ** 2)
    np.testing.assert_allclose(v["OUT"], expected, rtol=1e-9)
