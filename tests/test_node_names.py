import pytest
from PySide6.QtCore import QPointF, QSettings
from schemcap.core.edits import add_wire_path, move_items, place_component
from schemcap.core.model import Schematic
from schemcap.core.netlist import build_circuit

from cktsim.core.node_names import unnamed_pieces
from cktsim.ui.main_window import SimulatorWindow

KEY = SimulatorWindow.NODE_NAMES_KEY


@pytest.fixture
def open_window(qtbot, lib):
    settings = QSettings("schemcap", "schemcap")
    before = settings.value(KEY)
    settings.remove(KEY)

    def build(path=None):
        win = SimulatorWindow(lib, path, offer_recovery=False)
        qtbot.addWidget(win)
        win._confirm_discard = lambda: True
        return win
    yield build
    settings.remove(KEY) if before is None else settings.setValue(KEY, before)


@pytest.fixture
def sheet(lib):
    """Two resistors in a row, 100 apart, and helpers to label them."""
    sch = Schematic()
    parts = [place_component(sch, lib, "resistor", x, 0) for x in (0, 200)]
    pins = [p for c in parts for p in sorted(c.pin_positions(lib.get("resistor")).values())]

    def put(symbol, at, net=None):
        pin = lib.get(symbol).pins[0]
        comp = place_component(sch, lib, symbol, at[0] - pin.x, at[1] - pin.y)
        if net is not None:
            comp.props["net"] = net
    return sch, pins, put


def names(sch, lib):
    return [p.name for p in unnamed_pieces(sch, lib)]


def shown(win):
    return sorted(i.text for i in win.node_names.items)


def test_only_what_the_drawing_does_not_say(sheet, lib):
    sch, (a, b, c, d), put = sheet
    add_wire_path(sch, [b, c], lib)
    assert names(sch, lib) == ["N001", "N002", "N003"]
    put("netlabel", a, "IN")
    put("ground", d)
    assert names(sch, lib) == ["N001"]
    assert set(build_circuit(sch, lib).nets) == {"IN", "0", "N001"}


def test_a_node_with_two_labels_shows_the_one_that_is_used(sheet, lib):
    sch, (a, b, c, d), put = sheet
    put("netlabel", a, "B")
    put("netlabel", a, "A")
    put("netlabel", d, "B")  # joined to the first by name only
    assert names(sch, lib)[:2] == ["A", "A"]
    assert build_circuit(sch, lib).elements[1].net_of(2) == "A"


def test_labels_that_the_netlist_changes(sheet, lib):
    sch, (a, b, c, d), put = sheet
    put("netlabel", a, "V out")
    put("netlabel", d, "GND")
    put("ground", d)
    assert {"V_out", "0"} <= set(names(sch, lib))


@pytest.mark.parametrize("example", ["common_emitter", "rectifier", "coupled_inductors", "switch_hysteresis",
                                     "lowpass_s_parameters"])
def test_every_node_of_the_results_can_be_found(open_window, example):
    win = open_window(f"examples/{example}.schx")
    assert shown(win) == []  # off until asked for
    win.act_node_names.trigger()
    circuit = build_circuit(win.doc.schematic, win.library)
    labels = {c.props["net"] for c in win.doc.schematic.components.values() if "net" in c.props}
    assert set(shown(win)) | labels | {"0"} == set(circuit.nets)
    drawn = win.node_names._drawn()
    for item in win.node_names.items:
        assert not any(item.rect.intersects(other) for other in drawn), item.text
    win.act_node_names.trigger()
    assert shown(win) == []


def test_names_follow_edits_and_drags(open_window, lib):
    win = open_window()
    win.act_node_names.trigger()
    win.scene.place_at("resistor", QPointF(0, 0))
    assert shown(win) == ["N001", "N002"]
    before = [i.pos() for i in win.node_names.items]
    preview = win.doc.schematic.copy()
    move_items(preview, lib, list(preview.components), [], 100, 0)
    win.scene.render_schematic(preview)  # what a drag does
    assert [i.pos() - p for i, p in zip(win.node_names.items, before, strict=True)] == [QPointF(100, 0)] * 2
    win.doc.undo()
    assert shown(win) == []


def test_names_do_not_catch_the_mouse(open_window):
    win = open_window("examples/common_emitter.schx")
    win.act_node_names.trigger()
    for item in win.node_names.items:
        assert item not in win.scene.items(item.sceneBoundingRect().center())
    win.scene.select_all()
    assert not any(i.isSelected() for i in win.node_names.items)


def test_the_choice_is_remembered_and_in_the_view_menu(open_window):
    win = open_window("examples/rc_lowpass.schx")
    assert win.act_node_names.shortcut().toString() == "N"
    menu = next(m for m in win.menuBar().actions() if m.text() == "&View").menu()
    assert win.act_node_names in menu.actions()
    win.act_node_names.trigger()
    again = open_window("examples/common_emitter.schx")
    assert again.act_node_names.isChecked() and shown(again)


def test_exported_images_include_the_names(open_window, tmp_path):
    win = open_window()
    win.scene.place_at("resistor", QPointF(0, 0))
    files = [tmp_path / "off.svg", tmp_path / "on.svg"]
    win.render_image(str(files[0]), "svg")
    win.act_node_names.trigger()
    win.render_image(str(files[1]), "svg")
    assert ["N001" in f.read_text() for f in files] == [False, True]
