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
