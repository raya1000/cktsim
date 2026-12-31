"""The attenuator wizard: its values, its drawing, and placing it from the window."""

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog
from schemcap.core.edits import add_wire_path, place_component
from schemcap.core.model import Schematic
from schemcap.core.netlist import build_circuit, extract

from cktsim.core.analysis import simulate
from cktsim.core.attenuator import INPUT, OUTPUT, PI, L, T, design, drawn, read_db, read_impedance
from cktsim.core.errors import SimulationError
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
def test_simulated_drawing_has_the_attenuation_and_match(lib, topology, matched, db, z):
    found = design(db, z, topology, matched)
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
    assert -20 * np.log10(abs(s[1, 0])) == pytest.approx(db, abs=2e-4)
    match = {INPUT: s[0, 0], OUTPUT: s[1, 1]}
    good = [matched] if topology == L else [INPUT, OUTPUT]
    assert all(abs(match[side]) < 1e-5 for side in good)
    if topology == L:
        other = match[OUTPUT if matched == INPUT else INPUT]
        assert z * (1 + other) / (1 - other) == pytest.approx(found.unmatched, rel=1e-4)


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
    dialog.db.setText("-3")
    assert dialog.drawing is None and not dialog.place.isEnabled() and "positive" in dialog.message.text()
    dialog.db.setText("3")
    assert dialog.place.isEnabled()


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
