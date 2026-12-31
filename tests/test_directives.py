"""Directives made from forms, and those placed on the schematic."""

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtWidgets import QGraphicsSceneMouseEvent
from schemcap.core import fileio

from cktsim.core.directives import FORMS, TYPED, names_in, problem, read_line, split_panel, write_line
from cktsim.core.errors import SimulationError
from cktsim.ui.directives import DirectiveDialog
from cktsim.ui.main_window import SimulatorWindow

BY_WORD = {f.word: f for f in FORMS}


def write(word, **values):
    form = BY_WORD[word]
    return write_line(form, {**form.defaults(), **values})


@pytest.mark.parametrize("word, values, line", [
    (".ac", {"start": "10", "stop": "1Meg"}, ".ac dec 20 10 1Meg"),
    (".ac", {"kind": "lin", "points": "201", "start": "4G", "stop": "6G"}, ".ac lin 201 4G 6G"),
    (".tran", {"stop": "10m"}, ".tran 10u 10m"),
    (".tran", {"stop": "10M"}, ".tran 10k 10M"),  # a capital M is mega in a schematic
    (".tran", {"stop": "10m", "longest": "2u", "uic": "1"}, ".tran 10u 10m 0 2u uic"),
    (".tran", {"stop": "10m", "start": "5m", "step": "1u"}, ".tran 1u 10m 5m"),
    (".tran", {"stop": "{5 * Ra}"}, ".tran 0 {5 * Ra}"),
    (".dc", {"source": "V1", "start": "0", "stop": "5", "step": "0.1"}, ".dc V1 0 5 0.1"),
    (".dc", {"source": "V1", "start": "0", "stop": "5", "step": "0.1", "second": "1", "source2": "I1", "grid2": "list",
             "values2": "10u, 20u"}, ".dc V1 0 5 0.1 I1 list 10u 20u"),
    (".op", {}, ".op"),
    (".step", {"part": "R1", "start": "1k", "stop": "10k", "step": "1k"}, ".step R1 1k 10k 1k"),
    (".step", {"part": "C1", "grid": "dec", "start": "1n", "stop": "1u", "points": "3"}, ".step dec C1 1n 1u 3"),
    (".step", {"what": "param", "param": "Ra", "grid": "list", "values": "1k 2k"}, ".step param Ra list 1k 2k"),
    (".step", {"what": "model", "model": "2N3904", "key": "bf", "grid": "list", "values": "100 300"},
     ".step 2N3904(BF) list 100 300"),
    (".param", {"name": "Ra", "value": "1k"}, ".param Ra=1k"),
    (".param", {"name": "Rb", "value": "2*Ra"}, ".param Rb={2*Ra}"),
    (".model", {"name": "mine", "params": "IS=1e-14 RS=0.5"}, ".model mine D(IS=1e-14 RS=0.5)"),
    (".globalq", {"kind": "L", "q": "50", "freq": "10M"}, ".globalq L 50 10M"),
    ("", {"text": ".options reltol=1u"}, ".options reltol=1u"),
])
def test_forms_write_lines_and_read_them_back(word, values, line):
    assert write(word, **values) == line
    form, read = read_line(line)
    assert form is BY_WORD[word]
    assert write_line(form, read) == line


@pytest.mark.parametrize("line", [
    ".AC  DEC 20 10 1meg", ".tran 10m", ".tran 1u 10m UIC", ".step TL1.z0 list 50 75", ".step oct param x 1 8 1", ".op",
    ".dc V1 0 5 0.1 I1 10u 50u 10u", ".dc dec V1 1 10 5", ".param Ra = 1k", ".model Q NPN (BF=100, IS=1f)", ".step R1 list 1k, 2k"])
def test_lines_from_the_panel_open_in_their_form(line):
    form, values = read_line(line)
    assert form.word == line.split()[0].lower()
    write_line(form, values)


@pytest.mark.parametrize("line", [
    ".param a=1 b=2", ".dc V1 0 1 1 V2 0 1 1 V3 0 1 1", ".noise V(out) V1 dec 10 1 1k", ".ac dec 20", ".op now", "nonsense", ".tran",
    ".step NPN 2N3904(BF) 1 2 1", "{", ".model x VDMOS(Rg=3)"])
def test_other_lines_stay_as_typed(line):
    form, values = read_line(line)
    assert form is TYPED and values == {"text": line}


@pytest.mark.parametrize("word, values, words", [
    (".ac", {}, "Still needed: Start frequency (Hz), Stop frequency (Hz)."),
    (".ac", {"start": "ten", "stop": "1k"}, "'ten' is not a number"),
    (".ac", {"start": "1k", "stop": "10"}, "stop frequency not below the start"),
    (".tran", {"stop": "1m", "start": "2m"}, "stop time after the start"),
    (".dc", {"source": "V1", "start": "0", "stop": "5", "step": "-1"}, "Could not read"),
    (".dc", {"source": "V 1", "start": "0", "stop": "5", "step": "1"}, "has a space"),
    (".step", {"part": "R1", "grid": "list", "values": "1k x"}, "'x' is not a number"),
    (".param", {"name": "Ra"}, "Still needed: Value."),
    ("", {"text": "ac dec 1 1 1"}, "does not start with a dot"),
])
def test_what_is_wrong(word, values, words):
    with pytest.raises(SimulationError) as failure:
        write(word, **values)
    assert words in str(failure.value)


def test_problems_and_panel_lines():
    assert problem(".op") == problem(".ac dec {n} 1 {f}") == problem(".options x") == ""
    assert problem(".param Ra 1k") == 'The directive .param Ra 1k: the parameter Ra has no "=". Write it as: .param Ra=1k'
    assert "empty" in problem(" ")
    assert split_panel("* note\n.model d D(IS=1f\n+ RS=2)\n\n.op\n") == ([".model d D(IS=1f RS=2)", ".op"], "* note")


# -- in the window ------------------------------------------------------------------
@pytest.fixture
def window(qtbot, lib):
    win = SimulatorWindow(lib, "examples/rc_lowpass.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win._confirm_discard = lambda: True
    return win


def event(kind, x, y):
    ev = QGraphicsSceneMouseEvent(kind)
    ev.setButton(Qt.LeftButton)
    ev.setScenePos(QPointF(x, y))
    return ev


def answer(monkeypatch, line, asked=None):
    def run(dialog):
        if asked is not None:
            asked.append((dialog.form.word, dict(dialog.values[dialog.form.word])))
        dialog.line = line
        return line is not None
    monkeypatch.setattr(DirectiveDialog, "exec", run)


def lines(win):
    return [c.props["value"] for c in win.doc.schematic.components.values() if c.symbol_id == "directive"]


def place(win, qtbot, x, y):
    win.act_directive.trigger()
    assert win.scene._ghost.comp.refdes == ""
    win.scene.mousePressEvent(event(QEvent.GraphicsSceneMousePress, x, y))
    qtbot.waitUntil(lambda: win.scene.mode == "select")


def test_place_edit_and_undo(window, qtbot, monkeypatch):
    count = len(window.doc.schematic.components)
    answer(monkeypatch, None)
    place(window, qtbot, 0, 300)
    assert len(window.doc.schematic.components) == count and not window.doc.can_undo  # cancelled
    answer(monkeypatch, ".tran 1u 1m")
    place(window, qtbot, 0, 300)
    comp = list(window.doc.schematic.components.values())[-1]
    assert (comp.x, comp.y, comp.refdes, comp.props) == (0, 300, "", {"value": ".tran 1u 1m"})
    item = window.scene.component_item(comp.id)
    assert item._lines == [".tran 1u 1m"]  # what is drawn beside the symbol
    asked = []
    answer(monkeypatch, ".tran 1u 2m", asked)
    text = item.mapToScene(item.label_rects()[0].center())
    window.scene.mouseDoubleClickEvent(event(QEvent.GraphicsSceneMouseDoubleClick, text.x(), text.y()))
    assert asked[0][0] == ".tran" and asked[0][1]["stop"] == "1m"
    assert lines(window) == [".tran 1u 2m"]
    window.doc.undo()
    assert lines(window) == [".tran 1u 1m"]
    window.doc.undo()
    assert lines(window) == []


def test_dropped_from_the_symbols_list(window, qtbot, monkeypatch):
    answer(monkeypatch, ".op")
    window.scene.place_at("directive", QPointF(3, 298))
    qtbot.waitUntil(lambda: lines(window) == [".op"])
    window.scene.place_at("resistor", QPointF(0, 400))  # other parts as before
    assert list(window.doc.schematic.components.values())[-1].symbol_id == "resistor"


def test_simulate_netlist_and_save(window, qtbot, monkeypatch, tmp_path, lib):
    window.directives.text.setPlainText("")
    assert not window.simulate() and "Analysis Directive" in window.results.message.text()
    window.show_schematic()
    for n, line in enumerate((".ac dec 5 1 1M", ".step param Ra list 1k 2k", ".op")):
        answer(monkeypatch, line)
        place(window, qtbot, 0, 300 + 20 * n)
    part = next(c for c in window.doc.schematic.components.values() if c.refdes == "R1")
    window.doc.edit("Edit", lambda s: s.components[part.id].props.update(value="{Ra}"))
    assert window.simulate(), window.results.message.text()
    assert [label for label, _r in window.results.results.runs] == ["Ra=1k", "Ra=2k"]
    assert window.results.results.ac.freqs[-1] == pytest.approx(1e6)
    assert len(lines(window)) == 3 and window.run_checks() == []
    text = window._netlist_text("spice")
    assert ".ac dec 5 1 1Meg\n" in text and "directive" not in window._netlist_text("json").lower().replace("directives", "")
    window.annotate()
    window.scene.select_all()
    window.scene.duplicate()
    assert all(c.refdes == "" for c in window.doc.schematic.components.values() if c.symbol_id == "directive")
    window.doc.undo()
    fileio.save(window.doc.schematic, lib, tmp_path / "a.schx")
    again = SimulatorWindow(lib, str(tmp_path / "a.schx"), offer_recovery=False)
    qtbot.addWidget(again)
    again._confirm_discard = lambda: True
    assert again.simulate() and len(lines(again)) == 3


def test_checks_point_at_a_bad_directive(window, monkeypatch, qtbot):
    answer(monkeypatch, ".op")
    place(window, qtbot, 0, 300)
    comp = list(window.doc.schematic.components.values())[-1]
    window.doc.edit("Edit", lambda s: s.components[comp.id].props.update(value=".param Ra 1k"))  # as typed in Properties
    (issue,) = window.run_checks()
    assert issue.item_ids == (comp.id,) and "The directive .param Ra 1k:" in issue.message
    assert not window.simulate()
    window.doc.edit("Edit", lambda s: s.components[comp.id].props.update(value=".op\t {x}"))
    assert not window.simulate()
    assert window.results.message.text() == "The directive .op {x}: there is no parameter called x."


def test_move_lines_from_the_panel(window):
    panel, button = window.directives, window.placed_directives.move_button
    panel.text.setPlainText("* mine\n.ac dec 20 10 1Meg\n.model d D(IS=1f\n+ RS=2)")
    bottom = max(c.y for c in window.doc.schematic.components.values())
    button.click()
    assert lines(window) == [".ac dec 20 10 1Meg", ".model d D(IS=1f RS=2)"] and panel.text.toPlainText() == "* mine"
    assert not button.isEnabled()
    assert all(c.y > bottom for c in window.doc.schematic.components.values() if c.symbol_id == "directive")
    assert window.simulate(), window.results.message.text()
    window.doc.undo()
    assert lines(window) == [] and ".ac dec 20 10 1Meg" in panel.text.toPlainText()


def test_properties_panel_has_no_reference(window, qtbot, monkeypatch):
    answer(monkeypatch, ".op")
    place(window, qtbot, 0, 300)
    window.show()
    panel = window.props
    assert not panel._refdes.isVisible() and panel._fields["value"].isVisible()


# -- the form's window --------------------------------------------------------------
def test_dialog(window, qtbot):
    names = names_in(window.doc.schematic, window.library)
    assert "V1" in names["sources"] and {"R1", "C1", "V1"} & set(names["parts"]) >= {"R1", "C1"}
    dialog = DirectiveDialog(names=names, others=[".ac dec 20 10 1Meg"])
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.generate.click()
    assert dialog.isVisible() and "Still needed" in dialog.message.text()
    dialog.fields["start"].setText("10")
    dialog.fields["stop"].setText("1Meg")
    assert dialog.preview.text() == ".ac dec 20 10 1Meg" and "already has" in dialog.message.text()
    dialog.chooser.setCurrentIndex([f.word for f in FORMS].index(".dc"))
    fields = dialog.fields
    assert not fields["source2"].isVisible() and not fields["values"].isVisible()
    fields["source"].setCurrentText("V1")
    for key, text in (("start", "0"), ("stop", "5"), ("step", "1")):
        fields[key].setText(text)
    fields["second"].click()
    assert fields["source2"].isVisible() and dialog.line == ""
    fields["second"].click()
    dialog.chooser.setCurrentIndex(0)
    assert dialog.fields["stop"].text() == "1Meg"  # kept
    dialog.chooser.setCurrentIndex([f.word for f in FORMS].index(".dc"))
    qtbot.keyClick(dialog.fields["stop"], Qt.Key_Return)  # Enter generates, and does not cancel
    assert dialog.result() and dialog.line == ".dc V1 0 5 1"


def test_names_offered(make, lib, qtbot):
    win = SimulatorWindow(lib, "examples/common_emitter.schx", offer_recovery=False)
    qtbot.addWidget(win)
    win.doc.schematic.directives = ".param gain=2 Rx={2*gain}"
    part = next(c for c in win.doc.schematic.components.values() if c.refdes == "R1")
    part.props["value"] = "{sqrt(Ry)*1k + pi}"
    names = names_in(win.doc.schematic, lib)
    assert names["models"] == ["2N3904"] and names["parameters"] == ["Ry", "gain", "Rx"]
    assert names["parts"].index("R1") < names["parts"].index("R2")
