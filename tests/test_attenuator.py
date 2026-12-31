"""The attenuator wizard: its values, its drawing, and placing it from the window."""

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog
from schemcap.core.edits import add_wire_path, place_component
from schemcap.core.model import Schematic
from schemcap.core.netlist import build_circuit, extract

from cktsim.core.analysis import simulate
from cktsim.core.attenuator import (
    INPUT,
    OUTPUT,
    PI,
    L,
    T,
    design,
    drawn,
    read_db,
    read_impedance,
)
from cktsim.core.errors import SimulationError
from cktsim.core.standard_values import EXACT, FIVE_PERCENT, ONE_PERCENT, STANDARD, TWO_PERCENT, nearest
from cktsim.ui.attenuator import AttenuatorDialog
from cktsim.ui.common import drawn_areas
from cktsim.ui.main_window import SimulatorWindow


def test_values_from_published_tables():
    def ohms(*args):
        return [round(r, 2) for _how, r in design(*args).resistors]
    assert ohms(10, 50, PI) == [96.25, 71.15, 96.25]
    assert ohms(10, 50, T) == [25.97, 35.14, 25.97]
    assert ohms(6, 75, PI) == [225.71, 56.03, 225.71]
    assert ohms(10, 50, L) == [34.19, 23.12]
    assert ohms(10, 50, L, OUTPUT) == [23.12, 34.19]


@pytest.mark.parametrize("topology, matched", [(PI, INPUT), (T, INPUT), (L, INPUT), (L, OUTPUT)])
@pytest.mark.parametrize("db, z", [(0.1, 50), (3, 75), (20, 600), (100, 50)])
@pytest.mark.parametrize("values", [EXACT, ONE_PERCENT, TWO_PERCENT, FIVE_PERCENT])
def test_simulated_drawing_has_the_attenuation_and_match(lib, topology, matched, db, z, values):
    found = design(db, z, topology, matched, values)
    sch = drawn(found, lib, Schematic())
    ends = [min(p[0] for w in sch.wires.values() for p in (w.a, w.b)), max(p[0] for w in sch.wires.values() for p in (w.a, w.b))]
    for x in ends:
        port = place_component(sch, lib, "rfport", x, 200)
        port.props["z0"] = str(z)
        pins = port.pin_positions(lib.get("rfport"))
        add_wire_path(sch, [(x, 0), pins[1]], lib)
        place_component(sch, lib, "ground", *pins[2])
    for n, port in enumerate((c for c in sch.components.values() if c.symbol_id == "rfport"), 1):
        port.props["num"] = str(n)
    assert not extract(sch, lib).missing_pins(sch, lib)
    sch.directives = ".ac lin 1 1Meg 1Meg"
    s = simulate(build_circuit(sch, lib)).s.values[0]
    loss = -20 * np.log10(abs(s[1, 0]))
    assert loss == pytest.approx(found.loss(), abs=2e-4)
    seen = {side: (z * (1 + r) / (1 - r)).real for side, r in ((INPUT, s[0, 0]), (OUTPUT, s[1, 1]))}
    assert all(seen[side] == pytest.approx(found.looks_like(side), rel=1e-4) for side in seen)
    if values == EXACT:
        assert loss == pytest.approx(db, abs=2e-4)
        assert all(seen[side] == pytest.approx(z, rel=1e-4) for side in ([matched] if topology == L else seen))


def test_standard_values():
    assert STANDARD[TWO_PERCENT] == [
        1.00, 1.05, 1.10, 1.15, 1.21, 1.27, 1.33, 1.40, 1.47, 1.54, 1.62, 1.69, 1.78, 1.87, 1.96, 2.05,
        2.15, 2.26, 2.37, 2.49, 2.61, 2.74, 2.87, 3.01, 3.16, 3.32, 3.48, 3.65, 3.83, 4.02, 4.22, 4.42,
        4.64, 4.87, 5.11, 5.36, 5.62, 5.90, 6.19, 6.49, 6.81, 7.15, 7.50, 7.87, 8.25, 8.66, 9.09, 9.53]
    assert [nearest(r, ONE_PERCENT) for r in (96.2475, 71.1512, 25.9747, 9.9, 99.5, 1234)] == pytest.approx(
        [95.3, 71.5, 26.1, 10, 100, 1240])
    assert [nearest(r, FIVE_PERCENT) for r in (96.2475, 71.1512, 25.9747, 0.034, 1e6)] == pytest.approx([100, 68, 27, 0.033, 1e6])
    assert [r for _how, r in design(10, 50, PI, values=FIVE_PERCENT).resistors] == pytest.approx([100, 68, 100])


def test_what_can_be_typed():
    assert [read_db(t) for t in ("10", " 3 dB", "0.5dB")] == [10, 3, 0.5]
    assert [read_impedance(t) for t in ("50", "75 ohm", "50Ω", "1.2k", "1M")] == [50, 75, 50, 1200, 1e6]
    for read, texts in ((read_db, ("", "ten", "0", "-10", "121", "10k")), (read_impedance, ("", "x", "0", "-50"))):
        for text in texts:
            with pytest.raises(SimulationError):
                read(text)


@pytest.fixture
def window(qtbot, lib):
    win = SimulatorWindow(lib, "examples/rc_lowpass.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    return win


def test_dialog(window, qtbot):
    dialog = AttenuatorDialog(window.library, window.doc.schematic)
    qtbot.addWidget(dialog)
    dialog.show()

    def parts():
        return [(c.refdes, c.props["value"]) for c in dialog.drawing.components.values() if c.symbol_id == "resistor"]
    assert parts() == [("R2", "96.2475"), ("R3", "71.1512"), ("R4", "96.2475")]  # the drawing has an R1
    assert not dialog.matched.isVisible() and "Both sides" in dialog.message.text()
    dialog.topology.setCurrentIndex(dialog.topology.findData(L))
    assert dialog.matched.isVisible() and "the output looks like 18.14 Ω" in dialog.message.text()
    dialog.matched.setCurrentIndex(1)
    assert "the input looks like 18.14 Ω" in dialog.message.text()
    dialog.topology.setCurrentIndex(dialog.topology.findData(PI))
    dialog.values.setCurrentIndex(dialog.values.findData(FIVE_PERCENT))
    assert parts() == [("R2", "100"), ("R3", "68"), ("R4", "100")]
    assert "9.629 dB" in dialog.message.text()
    dialog.values.setCurrentIndex(dialog.values.findData(ONE_PERCENT))
    assert parts() == [("R2", "95.3"), ("R3", "71.5"), ("R4", "95.3")]
    dialog.values.setCurrentIndex(dialog.values.findData(TWO_PERCENT))
    assert parts() == [("R2", "95.3"), ("R3", "71.5"), ("R4", "95.3")]
    dialog.db.setText("-3")
    assert dialog.drawing is None and not dialog.place.isEnabled() and "positive" in dialog.message.text()
    dialog.db.setText("3")
    assert dialog.place.isEnabled()


def test_tools_menu(window):
    menus = [a.text().replace("&", "") for a in window.menuBar().actions()]
    assert menus[menus.index("Netlist"):][:3] == ["Netlist", "Tools", "Simulate"]
    assert window.attenuator.action in window.tools_menu.actions()


def test_place_in_free_space_and_undo(window, monkeypatch):
    window.show()
    window.show_results()
    before = window.doc.schematic.to_dict()
    monkeypatch.setattr(AttenuatorDialog, "exec", lambda self: QDialog.Accepted)
    for count in (1, 2):  # the second one keeps clear of the first
        taken = drawn_areas(window.scene)
        window.attenuator.action.trigger()
        assert window.pages.currentWidget() is window.view
        parts, wires, _notes = window.scene.selected_ids()
        assert len(parts) == 5 and len(wires) == 4
        new = [window.scene.component_item(i).sceneBoundingRect() for i in parts]
        assert not any(a.intersects(b) for a in new for b in taken)
        refs = [c.refdes for c in window.doc.schematic.components.values() if c.symbol_id == "resistor"]
        assert sorted(refs) == [f"R{n}" for n in range(1, 2 + 3 * count)]
    window.doc.undo()
    window.doc.undo()
    assert window.doc.schematic.to_dict() == before
    monkeypatch.setattr(AttenuatorDialog, "exec", lambda self: QDialog.Rejected)
    window.attenuator.action.trigger()
    assert window.doc.schematic.to_dict() == before


def test_place_on_an_empty_sheet(window, monkeypatch):
    window.doc.replace(Schematic())
    monkeypatch.setattr(AttenuatorDialog, "exec", lambda self: QDialog.Accepted)
    window.attenuator.start()
    assert len(window.doc.schematic.components) == 5
