"""The filter wizard: its values, the simulated response of its drawing, and placing it from the window."""

import itertools

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog
from schemcap.core.edits import add_wire_path, place_component
from schemcap.core.model import Schematic
from schemcap.core.netlist import build_circuit, extract

from cktsim.core.analysis import simulate
from cktsim.core.attenuator import PI, SERIES, SHUNT, T
from cktsim.core.errors import SimulationError
from cktsim.core.filters import (
    BANDPASS,
    BANDS,
    BANDSTOP,
    BUTTERWORTH,
    CHEBYSHEV,
    HIGHPASS,
    LOWPASS,
    design,
    drawn,
    measured,
    moved_edges,
    prototype,
    read_frequency,
    read_ripple,
    three_db_edge,
)
from cktsim.core.standard_values import EXACT, FIVE_PERCENT, ONE_PERCENT, TWO_PERCENT, nearest
from cktsim.ui.filters import FilterDialog, in_hertz
from cktsim.ui.main_window import SimulatorWindow

RESPONSES = LOWPASS, HIGHPASS, BANDPASS, BANDSTOP


def test_prototypes_from_published_tables():
    assert prototype(BUTTERWORTH, 3) == pytest.approx([1, 2, 1, 1])
    assert prototype(BUTTERWORTH, 5) == pytest.approx([0.6180, 1.6180, 2, 1.6180, 0.6180, 1], abs=1e-4)
    assert prototype(CHEBYSHEV, 3, 0.5) == pytest.approx([1.5963, 1.0967, 1.5963, 1], abs=1e-4)
    assert prototype(CHEBYSHEV, 4, 0.5) == pytest.approx([1.6703, 1.1926, 2.3661, 0.8419, 1.9841], abs=1e-4)
    assert prototype(CHEBYSHEV, 5, 3) == pytest.approx([3.4817, 0.7618, 4.5381, 0.7618, 3.4817, 1], abs=1e-3)


def ideal(response, kind, order, hz, ripple, f):
    """The part of the available power that gets through, from the formula of the response."""
    if response in BANDS:
        x = (f ** 2 - hz[0] * hz[1]) / (f * (hz[1] - hz[0]))
    else:
        x = f / hz[0]
    x = np.abs(1 / x if response in (HIGHPASS, BANDSTOP) else x)
    if kind == BUTTERWORTH:
        return 1 / (1 + x ** (2 * order))
    chebyshev = np.where(x <= 1, np.cos(order * np.arccos(np.minimum(x, 1))), np.cosh(order * np.arccosh(np.maximum(x, 1))))
    return 1 / (1 + (10 ** (ripple / 10) - 1) * chebyshev ** 2)


@pytest.mark.parametrize("topology", [PI, T])
@pytest.mark.parametrize("kind, ripple", [(BUTTERWORTH, 0), (CHEBYSHEV, 0.1), (CHEBYSHEV, 3)])
@pytest.mark.parametrize("response, order", list(itertools.product(RESPONSES, (1, 2, 3, 4, 7, 10))))
@pytest.mark.parametrize("values", [EXACT, FIVE_PERCENT])
def test_simulated_drawing_has_the_response(lib, response, order, kind, ripple, topology, values):
    hz, z = ((9e6, 13e6) if response in BANDS else (10e6,)), 75
    found = design(response, kind, topology, order, hz, z, ripple, values)
    assert found.branches[0].how == (SHUNT if topology == PI else SERIES)
    if order % 2 or kind == BUTTERWORTH:
        assert found.load == pytest.approx(z)
    sch = drawn(found, lib, Schematic())
    ends = [pick(p[0] for w in sch.wires.values() for p in (w.a, w.b)) for pick in (min, max)]
    for n, (x, ohms) in enumerate(zip(ends, (z, found.load), strict=True), 1):
        port = place_component(sch, lib, "rfport", x, 300)
        port.props.update(z0=repr(ohms), num=str(n))
        pins = port.pin_positions(lib.get("rfport"))
        add_wire_path(sch, [(x, 0), pins[1]], lib)
        place_component(sch, lib, "ground", *pins[2])
    assert not extract(sch, lib).missing_pins(sch, lib)
    sch.directives = ".ac lin 60 1Meg 30Meg"
    result = simulate(build_circuit(sch, lib)).s
    f = np.linspace(1e6, 30e6, 60)
    power = abs(result.values[:, 1, 0]) ** 2
    assert power == pytest.approx(10 ** (-found.loss(f) / 10), abs=3e-4)  # what the wizard's text is based on
    if values == EXACT:
        assert power == pytest.approx(ideal(response, kind, order, hz, ripple, f), abs=3e-4)


@pytest.mark.parametrize("response, order", list(itertools.product(RESPONSES, (1, 2, 5))))
def test_three_db_frequencies(response, order):
    hz = (9e6, 13e6) if response in BANDS else (10e6,)
    edges = moved_edges(response, hz, three_db_edge(order, 0.5))
    assert len(edges) == len(hz)
    assert ideal(response, CHEBYSHEV, order, hz, 0.5, np.array(edges)) == pytest.approx(0.5, abs=1e-9)


@pytest.mark.parametrize("values", [ONE_PERCENT, TWO_PERCENT, FIVE_PERCENT])
def test_standard_values(values):
    def parts(found):
        return [v for b in found.branches for v in (b.henries, b.farads) if v]
    args = BANDPASS, CHEBYSHEV, PI, 3, (9e6, 11e6), 50, 0.5
    assert parts(design(*args, values)) == [nearest(v, values) for v in parts(design(*args))]


@pytest.mark.parametrize("response, order", list(itertools.product(RESPONSES, (1, 4, 7))))
@pytest.mark.parametrize("kind, ripple", [(BUTTERWORTH, 0), (CHEBYSHEV, 0.5)])
@pytest.mark.parametrize("low, high", [(9e6, 13e6), (10e6, 10.1e6), (1e6, 30e6)])
def test_measured_frequencies(response, order, kind, ripple, low, high):
    hz = (low, high) if response in BANDS else (low,)
    edges, worst = measured(design(response, kind, T, order, hz, 50, ripple), ripple)
    assert edges == pytest.approx(moved_edges(response, hz, three_db_edge(order, ripple) if ripple else 1), rel=1e-4)
    assert worst == pytest.approx(ripple or 3.0103, abs=1e-3)
    found = design(response, kind, T, order, hz, 50, ripple, FIVE_PERCENT)
    edges, _worst = measured(found, ripple)
    if edges:
        assert found.loss(edges) == pytest.approx(3.0103, abs=1e-3)


def test_what_can_be_typed():
    assert [read_frequency(t) for t in ("10M", "10 MHz", "2.4GHz", "455k", "60", "1e3")] == pytest.approx(
        [10e6, 10e6, 2.4e9, 455e3, 60, 1e3])
    assert read_ripple("0.1 dB") == 0.1
    for read, texts in ((read_frequency, ("", "x", "0", "-1k", "10m")), (read_ripple, ("", "x", "0", "4"))):
        for text in texts:
            with pytest.raises(SimulationError):
                read(text)
    for hz in ((11e6, 9e6), (9e6, 9e6)):
        with pytest.raises(SimulationError, match="above the lower"):
            design(BANDPASS, BUTTERWORTH, PI, 3, hz, 50)
    assert [in_hertz(f) for f in (10e6, 455e3, 60, 2.4e9)] == ["10 MHz", "455 kHz", "60 Hz", "2.4 GHz"]


@pytest.fixture
def window(qtbot, lib):
    win = SimulatorWindow(lib, "examples/rc_lowpass.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    return win


def test_dialog(window, qtbot):
    dialog = FilterDialog(window.library, window.doc.schematic)
    qtbot.addWidget(dialog)
    dialog.show()

    def parts():
        return [(c.refdes, c.props["value"]) for c in dialog.drawing.components.values() if c.symbol_id != "ground"]

    def choose(box, key):
        box.setCurrentIndex(box.findData(key))
    assert parts() == [("C2", "318.31p"), ("L1", "1.59155u"), ("C3", "318.31p")]  # the drawing has a C1
    assert dialog.cutoff.isVisible() and not any(b.isVisible() for b in (dialog.ripple, dialog.lower, dialog.upper))
    choose(dialog.topology, T)
    assert [ref for ref, _value in parts()] == ["L1", "C2", "L2"]
    choose(dialog.kind, CHEBYSHEV)
    assert dialog.ripple.isVisible() and "3 dB at 11.675 MHz" in dialog.message.text()
    dialog.order.setValue(4)
    assert "load of 99.2 Ω" in dialog.message.text()
    choose(dialog.response, BANDPASS)
    assert not dialog.cutoff.isVisible() and dialog.lower.isVisible() and len(parts()) == 8
    dialog.upper.setText("8M")
    assert dialog.drawing is None and not dialog.place.isEnabled() and "above the lower" in dialog.message.text()
    dialog.upper.setText("12M")
    dialog.order.setValue(10)  # too long for the picture, so it scrolls
    assert dialog.place.isEnabled() and dialog.preview.width() > dialog.scroll.viewport().width()


def test_dialog_with_standard_values(window, qtbot):
    dialog = FilterDialog(window.library, Schematic())
    qtbot.addWidget(dialog)

    def parts():
        return [c.props["value"] for c in dialog.drawing.components.values() if c.symbol_id != "ground"]
    dialog.values.setCurrentIndex(dialog.values.findText("Standard 1% (E96)"))
    assert parts() == ["316p", "1.58u", "316p"] and "3 dB at 10.073 MHz, instead of 10 MHz" in dialog.message.text()
    dialog.values.setCurrentIndex(dialog.values.findText("Standard 2% (E48)"))
    assert parts() == ["316p", "1.62u", "316p"]
    dialog.values.setCurrentIndex(dialog.values.findText("Standard 5% (E24)"))
    assert parts() == ["330p", "1.6u", "330p"] and "far off" not in dialog.message.text()
    dialog.response.setCurrentIndex(dialog.response.findData(BANDPASS))
    dialog.upper.setText("9.1M")
    assert "far off" in dialog.message.text() and dialog.place.isEnabled()


@pytest.mark.parametrize("empty", [False, True])
def test_place_from_the_tools_menu_and_undo(window, monkeypatch, empty):
    if empty:
        window.doc.replace(Schematic())
    before = window.doc.schematic.to_dict()
    monkeypatch.setattr(FilterDialog, "exec", lambda self: QDialog.Accepted)
    assert window.filter.action in window.tools_menu.actions()
    window.filter.action.trigger()
    parts, _wires, _notes = window.scene.selected_ids()
    assert len(parts) == 5 and len(window.doc.schematic.components) == len(before["components"]) + 5
    window.doc.undo()
    assert window.doc.schematic.to_dict() == before


def test_a_long_filter_is_in_view_when_placed(window, monkeypatch):
    def accept(dialog):
        dialog.order.setValue(10)
        return QDialog.Accepted
    monkeypatch.setattr(FilterDialog, "exec", accept)
    window.show()
    window.filter.action.trigger()
    seen = window.view.mapToScene(window.view.viewport().rect()).boundingRect()
    assert all(seen.contains(window.scene.component_item(i).sceneBoundingRect()) for i in window.scene.selected_ids()[0])
