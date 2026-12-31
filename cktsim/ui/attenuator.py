"""The attenuator wizard in the Tools menu."""

from __future__ import annotations

from itertools import product

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QVBoxLayout
from schemcap.core.document import Document
from schemcap.core.geometry import snap_point
from schemcap.core.model import Schematic
from schemcap.ui.render import BACKGROUND
from schemcap.ui.scene import SELECT, SchematicScene

from ..core import attenuator as core
from ..core.errors import SimulationError
from .common import drawn_areas

PREVIEW = 440, 200
TOPOLOGIES = ((core.PI, "Pi: shunt, series, shunt"), (core.T, "T: series, shunt, series"), (core.L, "L: series and shunt"))
SIDES = ((core.INPUT, "Input"), (core.OUTPUT, "Output"))
VALUES = ((core.EXACT, "Exact"), (core.ONE_PERCENT, "Standard 1% (E96)"), (core.FIVE_PERCENT, "Standard 5% (E24)"))
MARGIN = 15  # kept free around the placed parts
SEARCH = range(-1500, 1501, 50)


class AttenuatorDialog(QDialog):
    """Attenuation, impedance and topology, and the circuit that they give."""

    def __init__(self, library, others: Schematic, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Attenuator Wizard")
        self.library, self.others = library, others
        self.drawing: Schematic | None = None
        self.area = QRectF()

        self.db = QLineEdit("10")
        self.impedance = QLineEdit("50")
        self.topology = QComboBox()
        for key, text in TOPOLOGIES:
            self.topology.addItem(text, key)
        self.matched = QComboBox()
        for key, text in SIDES:
            self.matched.addItem(text, key)
        self.matched.setToolTip("An L attenuator has the impedance on one side only")
        self.values = QComboBox()
        for key, text in VALUES:
            self.values.addItem(text, key)
        self.values.setToolTip("Standard values are the nearest ones that are sold with this tolerance")
        self.form = QFormLayout()
        self.form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.form.addRow("Attenuation (dB)", self.db)
        self.form.addRow("Impedance (Ω)", self.impedance)
        self.form.addRow("Topology", self.topology)
        self.form.addRow("Matched side", self.matched)
        self.form.addRow("Resistor values", self.values)
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setFixedHeight(PREVIEW[1])
        self.message = QLabel()
        self.message.setTextFormat(Qt.PlainText)
        self.message.setWordWrap(True)
        self.message.setMinimumHeight(3 * self.message.fontMetrics().lineSpacing())
        self.buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.place = self.buttons.addButton("Place on Schematic", QDialogButtonBox.AcceptRole)
        self.buttons.button(QDialogButtonBox.Cancel).setAutoDefault(False)  # Enter must not cancel
        self.place.setDefault(True)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(self.form)
        for widget in (self.preview, self.message, self.buttons):
            lay.addWidget(widget)
        self.setMinimumWidth(480)
        for box in (self.db, self.impedance):
            box.textChanged.connect(self._update)
        for box in (self.topology, self.matched, self.values):
            box.currentIndexChanged.connect(self._update)
        self._update()
        self.db.setFocus()
        self.db.selectAll()

    def _update(self, *_args) -> None:
        topology, matched = self.topology.currentData(), self.matched.currentData()
        self.form.setRowVisible(self.matched, topology == core.L)
        try:
            found = core.design(core.read_db(self.db.text()), core.read_impedance(self.impedance.text()), topology, matched,
                                self.values.currentData())
        except SimulationError as exc:
            self.drawing = None
            self._say(str(exc), wrong=True)
        else:
            self.drawing = core.drawn(found, self.library, self.others)
            self._say(self._about(found, matched))
        self.place.setEnabled(self.drawing is not None)
        self._draw()

    def _about(self, found: core.Attenuator, matched: str) -> str:
        z = f"{found.impedance:.6g} Ω"
        if self.values.currentData() != core.EXACT:
            return (f"These values give {found.loss():.4g} dB between {z} and {z}. With {z} on the other side, the input looks like "
                    f"{found.looks_like(core.INPUT):.4g} Ω and the output like {found.looks_like(core.OUTPUT):.4g} Ω.")
        if found.topology != core.L:
            return f"{found.db:g} dB between {z} and {z}. Both sides are matched."
        other = core.OUTPUT if matched == core.INPUT else core.INPUT
        return (f"{found.db:g} dB between {z} and {z}. Only the {matched} is matched: with {z} on the {matched}, "
                f"the {other} looks like {found.looks_like(other):.4g} Ω.")

    def _say(self, text: str, wrong: bool = False) -> None:
        self.message.setText(text)
        self.message.setStyleSheet("color: #c0201f;" if wrong else "color: #666;")

    def _draw(self) -> None:
        width, height = PREVIEW
        ratio = self.devicePixelRatioF()
        picture = QPixmap(round(width * ratio), round(height * ratio))
        picture.setDevicePixelRatio(ratio)
        picture.fill(QColor(BACKGROUND))
        if self.drawing:
            scene = SchematicScene(Document(self.library, self.drawing))
            self.area = QRectF()
            for area in drawn_areas(scene):
                self.area = self.area.united(area)
            shown = self.area.adjusted(-10, -10, 10, 10)
            scale = min(width / shown.width(), height / shown.height(), 1.6)
            target = QRectF(0, 0, shown.width() * scale, shown.height() * scale)
            target.moveCenter(QPointF(width / 2, height / 2))
            painter = QPainter(picture)
            painter.setRenderHint(QPainter.Antialiasing)
            scene.render(painter, target, shown)
            painter.end()
        self.preview.setPixmap(picture)


class AttenuatorWizard:
    """Asks for the attenuator and puts its parts on the schematic."""

    def __init__(self, window):
        self.window = window
        self.action = window._action("Attenuator &Wizard…", self.start, None,
                                     "Work out a pi, T or L attenuator and place its resistors on the schematic")

    def start(self) -> None:
        window = self.window
        window.show_schematic()
        window.scene.set_mode(SELECT)
        dialog = AttenuatorDialog(window.library, window.doc.schematic, window)
        if dialog.exec() and dialog.drawing:
            dx, dy = self._free_place(dialog.area)
            parts, wires = window.doc.edit("Place attenuator", lambda s: core.add_drawing(s, dialog.drawing, dx, dy))
            window.scene.select_ids(parts, wires)
            window.view.ensureVisible(dialog.area.translated(dx, dy))
            window.statusBar().showMessage("Attenuator placed and selected. Drag it to where it belongs, then wire its ends.", 8000)
        window.view.setFocus()

    def _free_place(self, area: QRectF) -> tuple[int, int]:
        """How far to move the parts so that they touch nothing, as near the middle of the view as possible."""
        view = self.window.view
        middle = view.mapToScene(view.viewport().rect().center()) - area.center()
        x, y = snap_point(middle.x(), middle.y())
        taken = drawn_areas(self.window.scene)
        room = area.adjusted(-MARGIN, -MARGIN, MARGIN, MARGIN)
        for dx, dy in sorted(product(SEARCH, SEARCH), key=lambda d: d[0] ** 2 + d[1] ** 2):
            there = room.translated(x + dx, y + dy)
            if not any(there.intersects(t) for t in taken):
                return x + dx, y + dy
        below = max(t.bottom() for t in taken) - room.top()
        return x, snap_point(0, below + 10)[1]
