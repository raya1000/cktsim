"""Tools > Standard Values: one choice of series for all resistors, inductors and capacitors, with exemptions."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)
from schemcap.core.model import Schematic

from ..core.standard_values import EXACT
from ..core.standardize import choices_of, has_blocks, parts_of, standardize
from .wizard import choice_of_values

LABELS = {"R": "Resistors", "L": "Inductors", "C": "Capacitors"}
EXEMPT, PART, VALUE, USED, CHANGE = range(5)
HEADINGS = ["Exempt", "Part", "Exact value", "Value to use", "Change"]


class StandardValuesDialog(QDialog):
    def __init__(self, sch: Schematic, library, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Standard Values")
        self.resize(560, 520)
        self.parts = parts_of(sch, library)
        self.blocks = has_blocks(sch, library)
        form = QFormLayout()
        self.boxes = {}
        for kind, series in choices_of(self.parts).items():
            box = self.boxes[kind] = choice_of_values()
            box.setCurrentIndex(box.findData(series))
            box.setEnabled(any(p.kind == kind and not p.fixed for p in self.parts))
            form.addRow(LABELS[kind], box)
        hint = QLabel("Tick <b>Exempt</b> for a critical part that must keep its exact value.")
        self.table = QTableWidget(len(self.parts), len(HEADINGS))
        self.table.setHorizontalHeaderLabels(HEADINGS)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for row, part in enumerate(self.parts):
            for column, text in ((EXEMPT, ""), (PART, part.ref), (VALUE, part.exact), (USED, ""), (CHANGE, "")):
                item = QTableWidgetItem(text)
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable if not part.fixed else Qt.NoItemFlags)
                self.table.setItem(row, column, item)
            if part.fixed:
                self.table.item(row, USED).setText(part.exact)
                self.table.item(row, CHANGE).setText(part.fixed)
                self.table.item(row, CHANGE).setToolTip(f"{part.ref} {part.fixed}, so it is left as it is")
            else:
                item = self.table.item(row, EXEMPT)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if part.exempt else Qt.Unchecked)
        self.message = QLabel()
        self.message.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.apply_button = buttons.addButton("Apply to Schematic", QDialogButtonBox.AcceptRole)
        buttons.button(QDialogButtonBox.Cancel).setAutoDefault(False)  # Enter must not cancel
        self.apply_button.setDefault(True)
        self.apply_button.setEnabled(any(not p.fixed for p in self.parts))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        for widget in (hint, self.table, self.message, buttons):
            layout.addWidget(widget)
        self._update()
        for box in self.boxes.values():
            box.currentIndexChanged.connect(self._update)
        self.table.itemChanged.connect(lambda item: self._update() if item.column() == EXEMPT else None)

    def choices(self) -> dict[str, str]:
        return {kind: box.currentData() for kind, box in self.boxes.items()}

    def exempt(self) -> set[str]:
        return {p.id for row, p in enumerate(self.parts) if self.table.item(row, EXEMPT).checkState() == Qt.Checked}

    def _update(self, *_args) -> None:
        choices, exempt = self.choices(), self.exempt()
        changes = []
        for row, part in enumerate(self.parts):
            if part.fixed:
                continue
            series = EXACT if part.id in exempt else choices[part.kind]
            change = 100 * part.change(series)
            self.table.item(row, USED).setText(part.rounded(series))
            self.table.item(row, CHANGE).setText(f"{change:+.2f}%" if change else "")
            changes.append((abs(change), part.ref))
        off = [c for c in changes if c[0]]
        text = "The schematic has no resistors, inductors or capacitors." if not self.parts else "All parts have their exact values."
        if off:
            most, ref = max(off)
            text = f"{len(off)} of {len(self.parts)} parts differ from their exact values, {ref} the most, by {most:.2f}%."
        if self.blocks:
            text += " Parts inside blocks are not changed."
        self.message.setText(text)


def choose_standard_values(window) -> None:
    window.show_schematic()
    window.view.setFocus()  # take in a value that is still being typed in the Properties panel
    dialog = StandardValuesDialog(window.doc.schematic, window.library, window)
    if dialog.exec():
        count = window.doc.edit("Standard values", lambda s: standardize(s, dialog.parts, dialog.choices(), dialog.exempt()))
        window.statusBar().showMessage(f"{count} value{'s' * (count != 1)} changed. Undo brings them back.", 8000)
    dialog.deleteLater()
