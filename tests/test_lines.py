"""The transmission line wizard: its values, the simulated line, and placing it from the window."""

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
from cktsim.core.lines import (
    COUPLED_MICROSTRIP,
    COUPLED_STRIPLINE,
    MICROSTRIP,
    STRIPLINE,
    Board,
    drawn,
    length_for,
    line,
    pair_for,
    read_angle,
    read_length,
    read_number,
    width_for,
    with_unit,
    written,
)
from cktsim.core.planar import ETA, MU0
from cktsim.ui.lines import KINDS, NEW, LineDialog
from cktsim.ui.main_window import SimulatorWindow

MIL = 25.4e-6
THIN = Board(4.0, 3.4 * MIL, 35e-6, 2e-3, 1.72e-8)
ALUMINA = Board(9.8, 1e-3, 35e-6, 2e-4, 1.72e-8)
PLANES = Board(2.2, 3e-3, 35e-6, 1e-3, 1.72e-8, True)
OFF_CENTER = Board(2.2, 3e-3, 35e-6, 1e-3, 1.72e-8, True, 0.8e-3)


def test_the_example_of_usimmics():
    """Its line calculator, version 5.9. Its conductor loss, 0.628 dB, differs: see the next test."""
    found = line(THIN, 6 * MIL, None, 0.1, 1e9)
    (mode,) = found.modes
    assert mode.impedance == pytest.approx(50.0143, rel=1e-4)
    assert found.angle == pytest.approx(202.982, rel=2e-3)
    assert mode.permittivity == pytest.approx(2.85727, rel=3e-3)
    assert mode.dielectric_loss == pytest.approx(0.026603, rel=1e-3)
    assert found.skin_depth / MIL == pytest.approx(0.0821773, rel=1e-4)
    assert found.one_mode_up_to == pytest.approx(401e9, rel=1e-3)


def test_conductor_loss_of_that_thick_strip_matches_the_numerical_solution():
    strip, step = replace(THIN.shape(6 * MIL), er=1.0), 0.01 * THIN.height

    def air(shape):
        return cross_section.microstrip(shape.width / shape.height, shape.thickness / shape.height, 1.0)[0][1]
    ohms = (1 / air(strip.recessed(step)) - 1 / air(strip.recessed(-step))) / (2 * step) / ETA  # Wheeler's rule
    hz = 1e9
    loss = math.sqrt(math.pi * hz * MU0 * 1.72e-8) * ohms / (2 * 50.0143) * 0.1 * 20 / math.log(10)
    assert line(THIN, 6 * MIL, None, 0.1, hz).modes[0].conductor_loss == pytest.approx(loss, rel=0.03)


@pytest.mark.parametrize("board", [THIN, ALUMINA, Board(1.0, 1e-3, 0.0, 0.0, 0.0), Board(4.4, 1.6e-3, 70e-6, 0.02, 1.72e-8), PLANES, OFF_CENTER])
@pytest.mark.parametrize("hz", [1e6, 1e9, 20e9])
def test_width_and_length_are_the_way_back(board, hz):
    for ohms in (20, 50, 100, 120):
        width = width_for(board, ohms, hz)
        found = line(board, width, None, length_for(board, width, None, 0.5, hz), hz)
        assert found.modes[0].impedance == pytest.approx(ohms, rel=1e-6) and found.angle == pytest.approx(0.5, rel=1e-6)
    with pytest.raises(SimulationError, match="No width gives 1000 Ω"):
        width_for(board, 1000, hz)


def test_stripline_from_a_textbook():
    """Pozar, Microwave Engineering: examples 3.5 and 7.7. The second was read from a chart."""
    assert width_for(Board(2.2, 3.2e-3, 0, 0, 0, True), 50, 10e9) == pytest.approx(2.66e-3, rel=0.01)
    width, gap = pair_for(Board(2.56, 1.58e-3, 0, 0, 0, True), 3e9, even=55.28, odd=45.23)
    assert width == pytest.approx(1.14e-3, rel=0.05) and gap == pytest.approx(0.54e-3, rel=0.1)


@pytest.mark.parametrize("board", [ALUMINA, THIN, PLANES])
@pytest.mark.parametrize("hz", [1e6, 10e9])
def test_any_two_of_a_pair_give_the_others(board, hz):
    for w, s in ((0.3, 0.2), (0.5, 1), (2, 0.1), (1, 3)):
        sizes = width, gap = w * board.height, s * board.height
        found = line(board, width, gap, 0.01, hz)
        even, odd = (m.impedance for m in found.modes)
        assert even > odd
        for given in ({"even": even, "odd": odd}, {"width": width, "odd": odd}, {"width": width, "even": even},
                      {"gap": gap, "odd": odd}, {"gap": gap, "even": even}, {"width": width, "gap": gap}):
            assert pair_for(board, hz, **given) == pytest.approx(sizes, rel=1e-5)
        assert line(board, width, gap, length_for(board, width, gap, 90, hz) if hz > 1e6 else 1.0, hz).angle > 0


def test_what_a_pair_cannot_have():
    for given, words in (({"even": 40, "odd": 60}, "must be higher"), ({"even": 50, "odd": 50}, "must be higher"),
                         ({"even": 500, "odd": 5}, "No width and spacing give 500 Ω even and 5 Ω odd here. The nearest"),
                         ({"width": 1e-3, "odd": 90}, "No spacing gives 90 Ω odd"), ({"gap": 1e-3, "even": 900}, "No width gives")):
        with pytest.raises(SimulationError, match=words):
            pair_for(ALUMINA, 1e9, **given)
    with pytest.raises(SimulationError, match="midway"):
        line(OFF_CENTER, 1e-3, 1e-3, 0.01, 1e9)
    with pytest.raises(SimulationError, match="does not fit"):
        Board(2.2, 1e-3, 35e-6, 0, 0, True, 0.98e-3)


@pytest.mark.parametrize("kind, board, width, gap, unit", [
    (MICROSTRIP, THIN, 6 * MIL, None, "mil"), (MICROSTRIP, ALUMINA, 0.93e-3, None, "mm"),
    (COUPLED_MICROSTRIP, ALUMINA, 0.9e-3, 0.6e-3, "mm"), (COUPLED_MICROSTRIP, THIN, 5 * MIL, 6 * MIL, "mil"),
    (STRIPLINE, PLANES, 2e-3, None, "mm"), (STRIPLINE, OFF_CENTER, 2e-3, None, "mm"),
    (COUPLED_STRIPLINE, PLANES, 1.5e-3, 0.5e-3, "mm")])
def test_the_simulation_agrees(lib, kind, board, width, gap, unit):
    found = line(board, width, gap, 0.05, 1e9)
    settings = {"t": written(board.thickness, "um"), "b" if kind.strip else "h": written(board.height, unit),
                "er": str(board.er), "tand": str(board.tand), "rho": str(board.resistivity)}
    if board.below:
        settings["h1"] = written(board.below, unit)
    sizes = {"w": written(width, unit), "l": written(0.05, unit)} | ({"s": written(gap, unit)} if gap else {})
    sch = drawn(kind, sizes, settings, lib, Schematic())
    (part,) = (c for c in sch.components.values() if c.symbol_id == kind.symbol)
    for n, (x, y) in part.pin_positions(lib.get(kind.symbol)).items():
        far = 200 * n
        port = place_component(sch, lib, "rfport", x + (far if x > 0 else -far), 200)
        port.props |= {"num": str(n), "z0": "50"}
        pins = port.pin_positions(lib.get("rfport"))
        add_wire_path(sch, [(x, y), (pins[1][0], y), pins[1]], lib)
        place_component(sch, lib, "ground", *pins[2])
    sch.directives = ".ac lin 1 1G 1G"
    s = simulate(build_circuit(sch, lib)).s.values[0]
    # 1-2 is one line and 4-3 the other. Of a symmetric pair, both or opposite voltages excite one mode only.
    ways = [(s[0, 0] + sign * s[0, 3], s[1, 0] + sign * s[1, 3]) for sign in (1, -1)] if gap else [(s[0, 0], s[1, 0])]
    for (a, c), mode in zip(ways, found.modes, strict=True):
        travel = cmath.acosh(complex((1 - a * a + c * c) / (2 * c)))
        travel = travel if travel.real > 0 else -travel
        assert math.degrees(travel.imag) % 360 == pytest.approx(mode.lossy_angle % 360, abs=0.01)
        # the two losses add up, but for the little that the metal's inductance changes
        assert travel.real * 20 / math.log(10) == pytest.approx(mode.conductor_loss + mode.dielectric_loss, rel=0.01)
        z = 50 * np.sqrt(((1 + a) ** 2 - c * c) / ((1 - a) ** 2 - c * c))
        assert abs(z) == pytest.approx(mode.lossy_impedance, rel=1e-4)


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
    dialog = LineDialog(window.library, window.doc.schematic)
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
    dialog = LineDialog(window.library, sch)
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


def choose(dialog, kind):
    dialog.kind.setCurrentIndex([k for k, _text in KINDS].index(kind))


def test_a_pair_in_the_dialog(window, qtbot):
    dialog = LineDialog(window.library, Schematic())
    qtbot.addWidget(dialog)
    dialog.show()
    choose(dialog, COUPLED_MICROSTRIP)
    assert dialog.gap.isVisible() and not dialog.impedance.isVisible() and not dialog.results["mode"].isVisible()
    assert (dialog.pair_width.text(), dialog.gap.text()) == ("0.91406mm", "0.67774mm")
    assert dialog.results["differential"].text() == "80 Ω" and dialog.results["common"].text() == "30 Ω"
    assert dialog.results["coupling"].text() == "-13.98 dB"
    retype(qtbot, dialog.gap, "0.5")  # with the odd impedance, which was given last
    assert dialog.odd.text() == "40" and dialog.even.text() not in ("", "60") and dialog.pair_width.text() != "0.91406mm"
    retype(qtbot, dialog.pair_width, "1")
    assert placed(dialog)["MS1"] == {"subst": "Subst1", "w": "1mm", "s": "0.5mm", "l": dialog.length.text()}
    even, odd = float(dialog.even.text()), float(dialog.odd.text())
    assert even > odd and dialog.results["differential"].text() == f"{2 * odd:.5g} Ω"
    retype(qtbot, dialog.odd, "400")
    assert dialog.drawing is None and dialog.gap.text() == "" and "No spacing gives 400 Ω odd" in dialog.message.text()
    choose(dialog, MICROSTRIP)  # which has its own width
    assert dialog.width.text() == "0.93487mm" and dialog.place.isEnabled() and not dialog.gap.isVisible()


def test_stripline_in_the_dialog(window, qtbot):
    sch = Schematic()
    place_component(sch, window.library, "msubstrate", 0, 0)
    dialog = LineDialog(window.library, sch)
    qtbot.addWidget(dialog)
    dialog.show()
    choose(dialog, STRIPLINE)
    assert dialog.substrate.count() == 1 and dialog.boxes["b"].isVisible() and not dialog.boxes["h"].isVisible()
    midway = dialog.width.text()
    retype(qtbot, dialog.boxes["h1"], "0.3")
    assert dialog.width.text() != midway and placed(dialog)["Subst2"]["h1"] == "0.3mm"
    retype(qtbot, dialog.boxes["er"], "3")
    choose(dialog, COUPLED_STRIPLINE)
    assert not dialog.boxes["h1"].isVisible() and placed(dialog)["Subst2"]["h1"] == "" and placed(dialog)["Subst2"]["er"] == "3"
    choose(dialog, MICROSTRIP)
    assert dialog.substrate.currentData() == "Subst1" and dialog.boxes["er"].text() == "9.8"
    choose(dialog, STRIPLINE)
    assert dialog.boxes["er"].text() == "3" and dialog.boxes["h1"].text() == "0.3mm"
    retype(qtbot, dialog.boxes["b"], "1p")  # while a value is typed it can be anything
    assert not dialog.place.isEnabled()
    retype(qtbot, dialog.boxes["b"], "1.6")
    retype(qtbot, dialog.boxes["h1"], "1.59")
    assert "does not fit" in dialog.message.text()


def test_place_from_the_tools_menu_and_undo(window, monkeypatch):
    before = window.doc.schematic.to_dict()
    monkeypatch.setattr(LineDialog, "exec", lambda self: QDialog.Accepted)
    assert window.line_wizard.action in window.tools_menu.actions()
    for count in (2, 1):  # the second line uses the first one's substrate
        window.line_wizard.action.trigger()
        assert len(window.scene.selected_ids()[0]) == count
    lines = [c for c in window.doc.schematic.components.values() if c.symbol_id == "mline"]
    assert [(c.refdes, c.props["subst"]) for c in lines] == [("TL1", "Subst1"), ("TL2", "Subst1")]
    window.doc.undo()
    window.doc.undo()
    assert window.doc.schematic.to_dict() == before
