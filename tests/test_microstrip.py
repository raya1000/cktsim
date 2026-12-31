"""The microstrip line wizard: its values, the simulated line, and placing it from the window."""

import cmath
import math
from dataclasses import replace

import cross_section
import numpy as np
import pytest
from PySide6.QtWidgets import QDialog
from schemcap.core.edits import add_wire_path, place_component
from schemcap.core.model import Schematic
from schemcap.core.netlist import build_circuit

from cktsim.core.analysis import simulate
from cktsim.core.errors import SimulationError
from cktsim.core.microstrip import (
    Board,
    drawn,
    length_for,
    line,
    read_angle,
    read_length,
    read_number,
    width_for,
    with_unit,
    written,
)
from cktsim.core.planar import ETA, MU0
from cktsim.ui.main_window import SimulatorWindow
from cktsim.ui.microstrip import NEW, MicrostripDialog

MIL = 25.4e-6
THIN = Board(4.0, 3.4 * MIL, 35e-6, 2e-3, 1.72e-8)
ALUMINA = Board(9.8, 1e-3, 35e-6, 2e-4, 1.72e-8)


def test_the_example_of_usimmics():
    """Its line calculator, version 5.9. Its conductor loss, 0.628 dB, differs: see the next test."""
    found = line(THIN, 6 * MIL, 0.1, 1e9)
    assert found.impedance == pytest.approx(50.0143, rel=1e-4)
    assert found.angle == pytest.approx(202.982, rel=2e-3)
    assert found.permittivity == pytest.approx(2.85727, rel=3e-3)
    assert found.dielectric_loss == pytest.approx(0.026603, rel=1e-3)
    assert found.skin_depth / MIL == pytest.approx(0.0821773, rel=1e-4)
    assert found.one_mode_up_to == pytest.approx(401e9, rel=1e-3)


def test_conductor_loss_of_that_thick_strip_matches_the_numerical_solution():
    strip, step = replace(THIN.strip(6 * MIL), er=1.0), 0.01 * THIN.height

    def air(shape):
        return cross_section.microstrip(shape.width / shape.height, shape.thickness / shape.height, 1.0)[0][1]
    ohms = (1 / air(strip.recessed(step)) - 1 / air(strip.recessed(-step))) / (2 * step) / ETA  # Wheeler's rule
    hz = 1e9
    loss = math.sqrt(math.pi * hz * MU0 * 1.72e-8) * ohms / (2 * 50.0143) * 0.1 * 20 / math.log(10)
    assert line(THIN, 6 * MIL, 0.1, hz).conductor_loss == pytest.approx(loss, rel=0.03)


@pytest.mark.parametrize("board", [THIN, ALUMINA, Board(1.0, 1e-3, 0.0, 0.0, 0.0), Board(4.4, 1.6e-3, 70e-6, 0.02, 1.72e-8)])
@pytest.mark.parametrize("hz", [1e6, 1e9, 20e9])
def test_width_and_length_are_the_way_back(board, hz):
    for ohms in (20, 50, 100, 130):
        width = width_for(board, ohms, hz)
        found = line(board, width, length_for(board, width, 0.5, hz), hz)
        assert found.impedance == pytest.approx(ohms, rel=1e-6) and found.angle == pytest.approx(0.5, rel=1e-6)
    with pytest.raises(SimulationError, match="No width gives 1000 Ω"):
        width_for(board, 1000, hz)


@pytest.mark.parametrize("board, width, unit", [(THIN, 6 * MIL, "mil"), (ALUMINA, 0.93e-3, "mm")])
def test_the_simulation_agrees(lib, board, width, unit):
    found = line(board, width, 0.05, 1e9)
    settings = {"t": written(board.thickness, "um"), "h": written(board.height, unit), "er": str(board.er),
                "tand": str(board.tand), "rho": str(board.resistivity)}
    sch = drawn(written(width, unit), written(0.05, unit), settings, lib, Schematic())
    for n, x in enumerate((-40, 40), 1):
        port = place_component(sch, lib, "rfport", x, 200)
        port.props |= {"num": str(n), "z0": "50"}
        pins = port.pin_positions(lib.get("rfport"))
        add_wire_path(sch, [(x, 0), pins[1]], lib)
        place_component(sch, lib, "ground", *pins[2])
    sch.directives = ".ac lin 1 1G 1G"
    s = simulate(build_circuit(sch, lib)).s.values[0]
    (a, b), (c, d) = s
    cosh = (1 - a * a + b * c) / (2 * c)  # of a symmetric line
    assert a == pytest.approx(d, abs=1e-9)
    travel = cmath.acosh(complex(cosh))
    travel = travel if travel.real > 0 else -travel
    angle = math.degrees(travel.imag) % 360
    assert angle == pytest.approx(found.lossy_angle % 360, abs=0.01)
    # the two losses add up, but for the little that the metal's inductance changes
    assert travel.real * 20 / math.log(10) == pytest.approx(found.conductor_loss + found.dielectric_loss, rel=0.01)
    z = 50 * np.sqrt(((1 + a) ** 2 - b * c) / ((1 - a) ** 2 - b * c))
    assert abs(z) == pytest.approx(found.lossy_impedance, rel=1e-4)


def test_what_can_be_typed():
    for text, meters in (("6", 6 * MIL), ("6mil", 6 * MIL), ("6 mil", 6 * MIL), ("35 µm", 35e-6), ("35u", 35e-6),
                         ("0.5in", 0.0127), ("1cm", 0.01), (".2mm", 2e-4)):
        assert read_length(text, "width", "mil") == pytest.approx(meters)
        assert read_length(with_unit(text, "mil"), "width", "mm") == pytest.approx(meters)
    assert [read_angle(t) for t in ("90", "90°", "45 deg")] == [90, 90, 45]
    assert read_length("0", "metal thickness", "mm", zero=True) == 0
    assert [written(6.00001 * MIL, "mil"), written(0.05, "mm"), written(100, "mm")] == ["6mil", "50mm", "100000mm"]
    for text in ("", "x", "0", "-3", "20in", "{w}"):
        with pytest.raises(SimulationError):
            read_length(text, "width", "mm")
    for text in ("", "x", "0", "-90"):
        with pytest.raises(SimulationError):
            read_angle(text)
    for text in ("", "x", "0.9"):
        with pytest.raises(SimulationError):
            read_number(text, "permittivity", 1)


@pytest.fixture
def window(qtbot, lib):
    win = SimulatorWindow(lib, "examples/rc_lowpass.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    return win


def retype(qtbot, box, text):
    box.clear()
    qtbot.keyClicks(box, text)


def placed(dialog):
    return {c.refdes: c.props for c in dialog.drawing.components.values()}


def test_dialog(window, qtbot):
    dialog = MicrostripDialog(window.library, window.doc.schematic)
    qtbot.addWidget(dialog)
    dialog.show()
    assert dialog.width.text() == "0.93487mm" and dialog.length.text() == "29.574mm"
    dialog.unit.setCurrentIndex(dialog.unit.findData("mil"))
    assert dialog.width.text() == "36.806mil" and dialog.boxes["h"].text() == "1mm"
    for key, text in (("er", "4"), ("h", "3.4"), ("t", "35 µm"), ("tand", "2e-3")):
        retype(qtbot, dialog.boxes[key], text)
    assert float(dialog.width.text().removesuffix("mil")) == pytest.approx(6, abs=0.01)  # the impedance stays
    retype(qtbot, dialog.width, "6")
    retype(qtbot, dialog.length, "100mm")
    assert dialog.impedance.text() == "50.0144" and dialog.angle.text() == "202.746"
    assert placed(dialog) == {"Subst1": {"t": "35um", "rho": "1.72e-8", "er": "4", "h": "3.4mil", "tand": "2e-3"},
                              "TL1": {"subst": "Subst1", "w": "6mil", "l": "100mm"}}
    retype(qtbot, dialog.boxes["er"], "4.4")  # now the width stays
    assert dialog.width.text() == "6" and float(dialog.impedance.text()) < 49
    dialog.unit.setCurrentIndex(dialog.unit.findData("mm"))
    assert dialog.width.text() == "6mil" and placed(dialog)["Subst1"]["h"] == "3.4mil"
    retype(qtbot, dialog.impedance, "1000")
    assert dialog.drawing is None and not dialog.place.isEnabled() and "No width gives" in dialog.message.text()
    assert dialog.width.text() == "" and dialog.length.text() == "100mm"
    retype(qtbot, dialog.boxes["h"], "1p")
    retype(qtbot, dialog.width, "50mm")
    assert dialog.drawing is None and "Check their units" in dialog.message.text()
    retype(qtbot, dialog.boxes["h"], "3.4mil")
    retype(qtbot, dialog.impedance, "75")
    assert dialog.place.isEnabled() and "outside their range" not in dialog.message.text()
    retype(qtbot, dialog.frequency, "500G")
    assert "outside their range" in dialog.message.text() and "other waves" in dialog.message.text()


def test_a_substrate_on_the_schematic(window, qtbot):
    sch = Schematic()
    board = place_component(sch, window.library, "msubstrate", 0, 0)
    board.props |= {"er": "{e}", "h": "3.4mil", "t": "35um", "tand": "2e-3"}
    sch.directives = ".param e=4"
    dialog = MicrostripDialog(window.library, sch)
    qtbot.addWidget(dialog)
    dialog.unit.setCurrentIndex(dialog.unit.findData("mil"))
    retype(qtbot, dialog.width, "6")
    assert dialog.impedance.text() == "50.0144" and not dialog.boxes["er"].isEnabled()
    assert placed(dialog) == {"TL1": {"subst": "Subst1", "w": "6mil", "l": dialog.length.text()}}
    dialog.substrate.setCurrentIndex(dialog.substrate.findData(NEW))
    assert dialog.boxes["er"].isEnabled() and placed(dialog)["TL1"]["subst"] == "Subst2"
    retype(qtbot, dialog.boxes["er"], "3")
    for name in ("Subst1", NEW):
        dialog.substrate.setCurrentIndex(dialog.substrate.findData(name))
    assert dialog.boxes["er"].text() == "3"
    sch.directives = ""  # nothing says what e is
    dialog.substrate.setCurrentIndex(0)
    assert dialog.drawing is None and "permittivity '{e}' is not a number" in dialog.message.text()


def test_place_from_the_tools_menu_and_undo(window, monkeypatch):
    before = window.doc.schematic.to_dict()
    monkeypatch.setattr(MicrostripDialog, "exec", lambda self: QDialog.Accepted)
    assert window.microstrip.action in window.tools_menu.actions()
    for count in (2, 1):  # the second line uses the first one's substrate
        window.microstrip.action.trigger()
        assert len(window.scene.selected_ids()[0]) == count
    lines = [c for c in window.doc.schematic.components.values() if c.symbol_id == "mline"]
    assert [(c.refdes, c.props["subst"]) for c in lines] == [("TL1", "Subst1"), ("TL2", "Subst1")]
    window.doc.undo()
    window.doc.undo()
    assert window.doc.schematic.to_dict() == before
