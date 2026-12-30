"""Analysis directives on the schematic: the window that makes one from a form, and placing, editing and moving them."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from schemcap.core.edits import place_component, set_properties
from schemcap.core.geometry import snap_point
from schemcap.core.model import Schematic
from schemcap.ui.items import JunctionItem, WirePreviewItem
from schemcap.ui.scene import PLACE, SELECT

from ..core import directives as core
from ..core.directives import FORMS, OFF, ON, SYMBOL, Field, Form, Values
from ..core.errors import SimulationError

ONLY_ONE = (".ac", ".tran", ".dc")
LINE_HEIGHT = 20  # between lines moved from the panel


class DirectiveDialog(QDialog):
    """A list of the directives, the fields of the chosen one, and the line they make."""

    def __init__(self, text: str = "", names: dict[str, list[str]] | None = None, others: list[str] = (), parent=None):
        """``names`` has what the fields can offer, and ``others`` the lines that the circuit already has."""
        super().__init__(parent)
        self.setWindowTitle("Edit Analysis Directive" if text else "Analysis Directive")
        self.names = names or {}
        self.others = {line.split()[0].lower() for line in others if line.split()}
        form, values = core.read_line(text) if text else (FORMS[0], {})
        self.values: dict[str, Values] = {f.word: f.defaults() for f in FORMS}  # kept while the user looks at other forms
        self.values[form.word].update(values)
        self.line = ""
        self.fields: dict[str, QWidget] = {}

        self.chooser = QComboBox()
        for f in FORMS:
            self.chooser.addItem(f"{f.word}   {f.name}" if f.word else f.name)
        self.chooser.setMaxVisibleItems(len(FORMS))
        self.chooser.setCurrentIndex(FORMS.index(form))
        self.help = QLabel()
        self.help.setWordWrap(True)
        self.help.setStyleSheet("color: #666;")
        self.host = QWidget()
        self.grid = QFormLayout(self.host)
        self.grid.setContentsMargins(0, 6, 0, 6)
        self.grid.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.preview = QLabel()
        mono = QFont("Monospace")
        mono.setStyleHint(QFont.TypeWriter)
        self.preview.setFont(mono)
        self.preview.setFrameShape(QFrame.StyledPanel)
        self.preview.setMargin(6)
        self.preview.setTextFormat(Qt.PlainText)
        self.preview.setWordWrap(True)
        self.preview.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.message = QLabel()
        self.message.setTextFormat(Qt.PlainText)
        self.message.setWordWrap(True)
        self.message.setMinimumHeight(2 * self.message.fontMetrics().lineSpacing())
        self.buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.generate = self.buttons.addButton("Generate Directive", QDialogButtonBox.AcceptRole)
        self.buttons.button(QDialogButtonBox.Cancel).setAutoDefault(False)  # Enter must not cancel
        self.generate.setDefault(True)
        self.buttons.accepted.connect(self._generate)
        self.buttons.rejected.connect(self.reject)
        top = QFormLayout()
        top.addRow("Directive", self.chooser)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.help)
        lay.addWidget(self.host)
        lay.addStretch(1)
        lay.addWidget(self.preview)
        lay.addWidget(self.message)
        lay.addWidget(self.buttons)
        self.setMinimumWidth(520)
        self.chooser.currentIndexChanged.connect(self._show_form)
        self._show_form()

    @property
    def form(self) -> Form:
        return FORMS[self.chooser.currentIndex()]

    # -- the fields --------------------------------------------------------------------
    def _show_form(self, *_args) -> None:
        while self.grid.rowCount():
            self.grid.removeRow(0)
        self.fields = {}
        values = self.values[self.form.word]
        self.help.setText(self.form.help)
        for field in self.form.fields:
            widget = self._widget(field, values[field.key])
            widget.setToolTip(field.tip)
            self.fields[field.key] = widget
            if field.kind == "check":
                self.grid.addRow(widget)
            else:
                self.grid.addRow(field.label, widget)
        self._update()
        first = next((w for w in self.fields.values() if isinstance(w, QLineEdit) or getattr(w, "isEditable", bool)()), None)
        if first:
            first.setFocus()

    def _widget(self, field: Field, value: str) -> QWidget:
        example = f"{'optional, ' if field.optional else ''}such as {field.example}"

        def changed(text: str) -> None:
            self.values[self.form.word][field.key] = text
            self._update()

        if field.kind == "check":
            box = QCheckBox(field.label)
            box.setChecked(value == ON)
            box.toggled.connect(lambda on: changed(ON if on else OFF))
        elif field.kind == "choice":
            box = QComboBox()
            for key, text in field.choices:
                box.addItem(text, key)
            box.setCurrentIndex(box.findData(value))
            box.currentIndexChanged.connect(lambda _i: changed(box.currentData()))
        elif self.names.get(field.names):
            box = QComboBox()
            box.setEditable(True)
            box.setInsertPolicy(QComboBox.NoInsert)
            box.addItems(self.names[field.names])
            box.lineEdit().setPlaceholderText(example)
            box.setCurrentIndex(-1)
            box.setEditText(value)
            box.editTextChanged.connect(changed)
        else:
            box = QLineEdit(value)
            box.setPlaceholderText(example)
            box.textChanged.connect(changed)
        return box

    def _update(self) -> None:
        """Show the fields that apply, and the line they make so far."""
        shown = {f.key for f in self.form.shown(self.values[self.form.word])}
        for key, widget in self.fields.items():
            self.grid.setRowVisible(widget, key in shown)
        try:
            self.line = core.write_line(self.form, self.values[self.form.word])
        except SimulationError as exc:
            self.line = ""
            self.preview.setText("")
            self._say(str(exc))
            return
        self.preview.setText(self.line)
        word = self.line.split()[0].lower()
        if word in ONLY_ONE and word in self.others:
            self._say(f"The circuit already has another {word} line. Only one can be used, so remove the other.")
        elif word not in core.KNOWN:
            self._say(f"cktsim does not use {word} lines. It only writes them to an exported netlist.")
        else:
            self._say("")

    def _say(self, text: str, wrong: bool = False) -> None:
        self.message.setText(text)
        self.message.setStyleSheet("color: #c0201f;" if wrong else "color: #666;")

    def _generate(self) -> None:
        if self.line:
            self.accept()
            return
        self._say(self.message.text(), wrong=True)
        values = self.values[self.form.word]
        empty = [f.key for f in self.form.shown(values) if f.kind != "check" and not f.optional and not values[f.key].strip()]
        if empty:
            self.fields[empty[0]].setFocus()


class Directives:
    """Lets the window place directives, open them with a double click, and take those typed in the panel."""

    def __init__(self, window):
        self.window, self.doc, self.scene = window, window.doc, window.scene
        edit, place_at, rebuild = self.doc.edit, self.scene.place_at, window.props._rebuild

        def edit_or_ask(description, fn):
            # a click with the directive symbol opens the form first, like a click with the text tool
            sid = self.scene._place_symbol
            if self.scene.mode == PLACE and self._is_symbol(sid) and description == f"Place {self.doc.library.get(sid).name}":
                x, y = self.scene._last_pos
                QTimer.singleShot(0, lambda: self.add(x, y, sid))
                return None

            def run(sch):
                parts = sch.components
                result = fn(sch)
                if sch.components is parts:
                    core.without_references(sch, self.doc.library)
                return result
            return edit(description, run)

        def place_or_ask(sid, pos):
            if self._is_symbol(sid):
                x, y = snap_point(pos.x(), pos.y())
                QTimer.singleShot(0, lambda: self.add(x, y, sid))  # after the drop has ended
            else:
                place_at(sid, pos)

        def rebuild_without_reference():
            rebuild()
            panel, parts = window.props, self.doc.schematic.components
            if panel._refdes is not None and all(core.is_directive(parts[i], self.doc.library) for i in panel.comp_ids):
                panel.form.setRowVisible(panel._refdes, False)
                panel.title.setText("Analysis directive")

        self.doc.edit, self.scene.place_at, window.props._rebuild = edit_or_ask, place_or_ask, rebuild_without_reference
        panel = window.directives
        self.add_button = QPushButton("Add Directive to Schematic…")
        self.add_button.setToolTip("Choose an analysis, fill in its values and place it on the schematic (S)")
        self.add_button.clicked.connect(self.start)
        self.move_button = QPushButton("Move These Lines to Schematic")
        self.move_button.setToolTip("Show the lines above on the schematic, below the drawing, where a double click edits them")
        self.move_button.clicked.connect(self.move_from_panel)
        panel.layout().addWidget(self.add_button)
        panel.layout().addWidget(self.move_button)
        panel.text.textChanged.connect(self._panel_changed)
        self._panel_changed()

    def _is_symbol(self, sid: str | None) -> bool:
        return bool(sid) and core.part_type(self.doc.library.get(sid)) == SYMBOL

    def start(self) -> None:
        """Let the next click on the schematic place a directive."""
        self.window._choose_symbol(SYMBOL)

    def is_directive(self, cid: str) -> bool:
        comp = self.doc.schematic.components.get(cid)
        return comp is not None and core.is_directive(comp, self.doc.library)

    def ask(self, text: str = "", but: str = "") -> str | None:
        """Show the form. Returns the line, or None when it was cancelled. ``but`` is the id of the symbol being edited."""
        sch, library = self.doc.schematic, self.doc.library
        others = core.split_panel(self.window.directives.text.toPlainText())[0]
        others += [core.line_of(c) for c in core.placed(sch, library) if c.id != but]
        dialog = DirectiveDialog(text, core.names_in(sch, library), others, self.window)
        return dialog.line if dialog.exec() else None

    def add(self, x: int, y: int, sid: str = SYMBOL) -> None:
        line = self.ask()
        self.scene.set_mode(SELECT)
        if line:
            comp = self.doc.edit("Add directive", lambda s: self._place(s, x, y, line, sid))
            self.scene.select_ids([comp.id])
        self.window.view.setFocus()

    def edit(self, cid: str) -> None:
        line = self.ask(self.doc.schematic.components[cid].props.get("value", ""), cid)
        if line and self.is_directive(cid):
            self.doc.edit("Edit directive", lambda s: set_properties(s, cid, props={"value": line}))
        self.window.view.setFocus()

    def _place(self, sch: Schematic, x: int, y: int, line: str, sid: str = SYMBOL):
        comp = place_component(sch, self.doc.library, sid, x, y)
        comp.props["value"] = line
        return comp

    def _panel_changed(self) -> None:
        self.move_button.setEnabled(bool(core.split_panel(self.window.directives.text.toPlainText())[0]))

    def move_from_panel(self) -> None:
        """Place the panel's lines in a column below the drawing, as one step to undo."""
        panel = self.window.directives
        lines, rest = core.split_panel(panel.text.toPlainText())
        if not lines:
            return
        panel._apply()  # what was typed in the last moment, so that undo brings it back
        area = QRectF()
        for item in self.scene.items():
            if item.isVisible() and not isinstance(item, (JunctionItem, WirePreviewItem)) and not getattr(item, "ghost", False):
                area = area.united(item.sceneBoundingRect())
        left, top = snap_point(area.left() + 10, area.bottom() + 30)

        def move(sch: Schematic) -> list[str]:
            sch.directives = rest
            return [self._place(sch, left, top + n * LINE_HEIGHT, line).id for n, line in enumerate(lines)]

        ids = self.doc.edit("Move directives to schematic", move)
        panel._timer.stop()
        panel.text.blockSignals(True)
        panel.text.setPlainText(self.doc.schematic.directives)
        panel.text.blockSignals(False)
        self._panel_changed()
        self.window.show_schematic()
        self.scene.select_ids(ids)
        self.window.view.fit_all()
