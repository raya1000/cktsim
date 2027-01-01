"""What the wizards in the Tools menu share: a form, a picture of the circuit, and placing it."""

from __future__ import annotations

from itertools import product

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QLabel,
    QScrollArea,
    QVBoxLayout,
)
from schemcap.core.document import Document
from schemcap.core.geometry import snap_point
from schemcap.core.model import Schematic
from schemcap.ui.render import BACKGROUND
from schemcap.ui.scene import SELECT, SchematicScene

from ..core.drawing import add_drawing
from ..core.standard_values import EXACT, FIVE_PERCENT, ONE_PERCENT, TWO_PERCENT
from .common import drawn_areas

VALUES = ((EXACT, "Exact"), (ONE_PERCENT, "Standard 1% (E96)"), (TWO_PERCENT, "Standard 2% (E48)"),
          (FIVE_PERCENT, "Standard 5% (E24)"))
SCALES = 0.8, 1.6  # of the picture: a circuit too long for the smallest one can be scrolled
MARGIN = 15  # kept free around the placed parts
SEARCH = range(-1500, 1501, 50)


def choice(options) -> QComboBox:
    """A list to choose from, made of (key, text) pairs."""
    box = QComboBox()
    for key, text in options:
        box.addItem(text, key)
    return box


def choice_of_values() -> QComboBox:
    box = choice(VALUES)
    box.setToolTip("Standard values are the nearest ones that are sold with this tolerance")
    return box


class WizardDialog(QDialog):
    """A subclass fills ``form`` and calls ``show_circuit`` or ``show_problem`` when something in it changes."""

    PREVIEW = 440, 200

    def __init__(self, title: str, library, others: Schematic, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.library, self.others = library, others
        self.drawing: Schematic | None = None
        self.area = QRectF()

        self.form = QFormLayout()
        self.form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignCenter)
        self.scroll = QScrollArea()
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setAlignment(Qt.AlignCenter)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setWidget(self.preview)
        self.scroll.setFixedHeight(self.PREVIEW[1] + self.scroll.horizontalScrollBar().sizeHint().height())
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
        for widget in (self.scroll, self.message, self.buttons):
            lay.addWidget(widget)
        self.setMinimumWidth(self.PREVIEW[0] + 40)

    def show_circuit(self, drawing: Schematic, about: str) -> None:
        self._show(drawing, about, "#666")

    def show_problem(self, text: str) -> None:
        self._show(None, text, "#c0201f")

    def _show(self, drawing: Schematic | None, text: str, color: str) -> None:
        self.drawing = drawing
        self.message.setText(text)
        self.message.setStyleSheet(f"color: {color};")
        self.place.setEnabled(drawing is not None)
        self._draw()

    def _draw(self) -> None:
        width, height = self.PREVIEW
        if self.drawing:
            scene = SchematicScene(Document(self.library, self.drawing))
            self.area = QRectF()
            for area in drawn_areas(scene):
                self.area = self.area.united(area)
            shown = self.area.adjusted(-10, -10, 10, 10)
            scale = min(max(SCALES[0], width / shown.width()), height / shown.height(), SCALES[1])
            width = max(width, round(shown.width() * scale))
        ratio = self.devicePixelRatioF()
        picture = QPixmap(round(width * ratio), round(height * ratio))
        picture.setDevicePixelRatio(ratio)
        picture.fill(QColor(BACKGROUND))
        if self.drawing:
            target = QRectF(0, 0, shown.width() * scale, shown.height() * scale)
            target.moveCenter(QPointF(width / 2, height / 2))
            painter = QPainter(picture)
            painter.setRenderHint(QPainter.Antialiasing)
            scene.render(painter, target, shown)
            painter.end()
        self.preview.setPixmap(picture)
        self.preview.resize(width, height)


class Wizard:
    """Asks for the circuit in a window and puts its parts on the schematic."""

    DIALOG: type[WizardDialog]
    NAME: str
    ADD = staticmethod(add_drawing)

    def __init__(self, window, text: str, tip: str, shortcut: str | None = None):
        self.window = window
        self.action = window._action(text, self.start, shortcut, tip)

    def dialog(self) -> WizardDialog | None:
        return self.DIALOG(self.window.library, self.window.doc.schematic, self.window)

    def start(self) -> bool:
        """Returns whether the circuit was placed."""
        window = self.window
        window.show_schematic()
        window.scene.set_mode(SELECT)
        dialog = self.dialog()
        done = bool(dialog and dialog.exec() and dialog.drawing)
        if done:
            window.view.setFocus()  # the Simulation panel does not show new lines while the user is typing in it
            dx, dy = self._free_place(dialog.area)
            ids = window.doc.edit(f"Place {self.NAME.lower()}", lambda s: self.ADD(s, dialog.drawing, dx, dy))
            window.scene.select_ids(*ids)
            placed, seen = dialog.area.translated(dx, dy), window.view.mapToScene(window.view.viewport().rect()).boundingRect()
            if placed.width() > seen.width() or placed.height() > seen.height():
                window.act_fit.trigger()
            else:
                window.view.ensureVisible(placed)
            window.statusBar().showMessage(f"{self.NAME} placed and selected. Drag it to where it belongs, then wire its ends.", 8000)
        window.view.setFocus()
        return done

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
