"""What is drawn over the plots, and the row of boxes that sets the markers."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from html import escape

import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QWidget,
)

MARKER_COLORS = {"M1": "#000000", "M2": "#d97000", "M3": "#8e44ad", "M4": "#00868b", "M5": "#c2185b", "M6": "#667a00"}


ZOOM_KEYS = {Qt.Key_Right: ("x", True), Qt.Key_Left: ("x", False), Qt.Key_Up: ("y", True), Qt.Key_Down: ("y", False)}  # axis, in
ZOOM_STEP, HELD_STEP = 1.25, 1.05  # for one press, and for each repeat while the key is held


class HoverPlot(pg.PlotWidget):
    """A plot that says when the mouse leaves it, and whose scales the arrow keys change."""

    mouseLeft = Signal()

    def enterEvent(self, event) -> None:  # noqa: N802 (Qt name)
        """The arrow keys go to the plot under the mouse, as the wheel does, unless someone is typing."""
        super().enterEvent(event)
        if not isinstance(QApplication.focusWidget(), QLineEdit | QPlainTextEdit):
            self.setFocus(Qt.MouseFocusReason)

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt name)
        if event.key() not in ZOOM_KEYS or event.modifiers() & ~Qt.KeypadModifier:
            super().keyPressEvent(event)
            return
        axis, closer = ZOOM_KEYS[event.key()]
        step = HELD_STEP if event.isAutoRepeat() else ZOOM_STEP
        view = self.getViewBox()
        mouse = self.mapToScene(self.mapFromGlobal(QCursor.pos()))
        center = view.mapSceneToView(mouse) if view.sceneBoundingRect().contains(mouse) else None  # none: the middle
        scale = 1 / step if closer else step
        view.scaleBy(center=center, **dict.fromkeys("xy" if view.state["aspectLocked"] else axis, scale))
        event.accept()

    def leaveEvent(self, event) -> None:  # noqa: N802 (Qt name)
        super().leaveEvent(event)
        self.mouseLeft.emit()


class Tag(pg.TextItem):
    """A marker's name above the plot. It can be dragged like the line, and tells two markers apart where they meet."""

    dragged = Signal(object)  # the drag event

    def hoverEvent(self, event) -> None:  # noqa: N802 (pyqtgraph name)
        if not event.isExit():
            event.acceptDrags(Qt.LeftButton)

    def mouseDragEvent(self, event) -> None:  # noqa: N802 (pyqtgraph name)
        if event.button() == Qt.LeftButton:
            event.accept()
            self.dragged.emit(event)


def cursor_html(title: str, rows: list[tuple[str, str, str]], height: float) -> str:
    """The text beside the cursor: the name, color and value of as many curves as fit in the height."""
    fits = max(1, int(height / 18) - 2)
    lines = [f"<b>{escape(title)}</b>"]
    lines += [f'<span style="color:{color}">●</span> {escape(name)} <b>{escape(text)}</b>' for name, color, text in rows[:fits]]
    if len(rows) > fits:
        lines.append(f"and {len(rows) - fits} more")
    return "<br>".join(lines)


class Pointer:
    """A vertical line on one plot, with a dot on every curve.

    It goes straight into the view box, so it is no curve of the plot and does not change the automatic range.
    """

    def __init__(self, plot: pg.PlotWidget, pen):
        self.line = pg.InfiniteLine(angle=90, pen=pen)
        self.dots = pg.ScatterPlotItem(size=8)
        for z, item in ((10, self.line), (11, self.dots)):
            plot.getViewBox().addItem(item, ignoreBounds=True)
            item.setZValue(z)
        self.set_visible(False)

    def set_visible(self, on: bool) -> None:
        self.line.setVisible(on)
        self.dots.setVisible(on)

    def show(self, at: float, points: list[tuple[float, object, object]]) -> None:
        """``points`` has the height, pen and brush of each dot."""
        self.line.setPos(at)
        self.dots.setData([at] * len(points), [y for y, _p, _b in points],
                          pen=[p for _y, p, _b in points], brush=[b for _y, _p, b in points])
        self.set_visible(True)


class Overlay:
    """The markers and the cursor of one plot. Their texts are placed in pixels, on top of the plot."""

    def __init__(self, plot: pg.PlotWidget, moved: Callable[[str, float], None]):
        """``moved`` is called with a marker's name and new position while it is dragged."""
        self.plot, self.view, self.moved = plot, plot.getViewBox(), moved
        self._grip = 0.0  # from the mouse to the line, in pixels, while a tag is dragged
        self.markers = {name: Pointer(plot, pg.mkPen(color, style=Qt.DotLine, width=1.5)) for name, color in MARKER_COLORS.items()}
        self.tags = {name: self._text(color) for name, color in MARKER_COLORS.items()}
        plot.getPlotItem().layout.setContentsMargins(1, 20, 1, 1)  # room above the plot for the tags
        for name, tag in self.tags.items():
            tag.setHtml(f"<b>{name}</b>")
            tag.setCursor(Qt.SizeHorCursor)
            tag.dragged.connect(partial(self._tag_dragged, name))
            line = self.markers[name].line
            line.setMovable(True)
            line.setCursor(Qt.SizeHorCursor)
            glow = pg.mkColor(MARKER_COLORS[name])
            glow.setAlpha(70)
            line.setHoverPen(pg.mkPen(glow, width=8))  # its width also makes the line easier to catch
            line.sigDragged.connect(lambda dragged, name=name: self.moved(name, dragged.value()))
        self.cursor = Pointer(plot, pg.mkPen("#4a90c2", style=Qt.DashLine))
        self.box = self._text("#a0b0c0")
        self.view.sigRangeChanged.connect(self._place_tags)
        self.view.sigResized.connect(self._place_tags)

    def _text(self, border: str) -> pg.TextItem:
        item = Tag(color="#000000" if border.startswith("#a") else border, fill=pg.mkBrush(255, 255, 255, 235), border=border)
        item.setParentItem(self.plot.getPlotItem())
        item.setZValue(20)
        item.setVisible(False)
        return item

    def _tag_dragged(self, name: str, event) -> None:
        def x(at: float) -> float:
            return self.view.mapViewToScene(QPointF(at, 0)).x()

        if event.isStart():
            self._grip = x(self.markers[name].line.value()) - event.buttonDownScenePos().x()
        self.moved(name, self.view.mapSceneToView(QPointF(event.scenePos().x() + self._grip, 0)).x())

    def _pixel(self, at: float) -> float:
        return self.view.mapFromViewToItem(self.plot.getPlotItem(), QPointF(at, 0)).x()

    def _area(self):
        return self.view.mapRectToItem(self.plot.getPlotItem(), self.view.rect())

    def show_marker(self, name: str, at: float | None, heights: list[float]) -> None:
        if at is None:
            self.markers[name].set_visible(False)
        else:
            self.markers[name].show(at, [(y, pg.mkPen(MARKER_COLORS[name], width=2), pg.mkBrush("w")) for y in heights])
        self._place_tags()

    def _place_tags(self, *_args) -> None:
        """Each tag goes above its line, or a little to the right where markers are close together."""
        area, free = self._area(), 0.0
        lines = {name: self._pixel(m.line.value()) for name, m in self.markers.items() if m.line.isVisible()}
        for name, tag in self.tags.items():
            tag.setVisible(name in lines and area.left() - 1 <= lines[name] <= area.right() + 1)
        for name in sorted(lines, key=lines.get):
            if self.tags[name].isVisible():
                size = self.tags[name].boundingRect()
                left = max(lines[name] - size.width() / 2, free)
                self.tags[name].setPos(left, area.top() - size.height())
                free = left + size.width() + 1

    def hide_cursor(self) -> None:
        self.cursor.set_visible(False)
        self.box.setVisible(False)

    def show_cursor(self, at: float, title: str, rows: list[tuple[str, str, float, str]]) -> None:
        """``rows`` has the name, color, height and text of each curve."""
        self.cursor.show(at, [(y, pg.mkPen("w"), pg.mkBrush(color)) for _name, color, y, _text in rows])
        area = self._area()
        self.box.setHtml(cursor_html(title, [(name, color, text) for name, color, _y, text in rows], area.height()))
        width, x = self.box.boundingRect().width() + 8, self._pixel(at)
        self.box.setPos(x - width if x + width > area.right() and x - width > area.left() else x + 8, area.top() + 2)
        self.box.setVisible(area.left() <= x <= area.right())


class MarkerBar(QWidget):
    """Boxes M1 to M6, and a quick way to fill one with a level."""

    changed = Signal()

    def __init__(self, example: str, level: str, unit: str, parent=None):
        super().__init__(parent)
        self.boxes: dict[str, QLineEdit] = {}
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Markers:"))
        for name, color in MARKER_COLORS.items():
            tag = QLabel(name)
            tag.setStyleSheet(f"color: {color}; background: white; font-weight: bold; padding: 1px 3px;")
            box = self.boxes[name] = QLineEdit()
            box.setToolTip(f"{example}\nEmpty the box to remove the marker.")
            box.setMinimumWidth(40)
            box.setMaximumWidth(110)
            box.editingFinished.connect(partial(self._edited, box))
            row.addWidget(tag)
            row.addWidget(box, 1)
        self.curve = QComboBox()
        self.curve.setMinimumWidth(70)
        self.level = QLineEdit(level)
        self.level.setFixedWidth(50)
        self.level.returnPressed.connect(self.add_level)
        self.add_button = QPushButton("Add")
        self.add_button.setToolTip("Put a marker where the curve crosses this level. Press again for the next place.")
        self.add_button.clicked.connect(self.add_level)
        self.clear_button = QPushButton("Clear")
        self.clear_button.setToolTip("Remove all markers")
        self.clear_button.clicked.connect(self.clear)
        for button in (self.add_button, self.clear_button):
            button.setMinimumWidth(50)
        row.setSpacing(4)
        row.addSpacing(8)
        for w in (QLabel("Level:"), self.curve, QLabel("at"), self.level, QLabel(unit), self.add_button, self.clear_button):
            row.addWidget(w)
        row.addStretch(1)

    def _edited(self, box: QLineEdit) -> None:
        if box.isModified():  # a box also "finishes" when it loses the focus, even while its window is being deleted
            box.setModified(False)
            self.changed.emit()

    def texts(self) -> dict[str, str]:
        """The boxes that are filled in."""
        return {name: box.text().strip() for name, box in self.boxes.items() if box.text().strip()}

    def set_curves(self, names: list[str]) -> None:
        chosen = self.curve.currentText()
        self.curve.clear()
        self.curve.addItems(names)
        self.curve.setCurrentIndex(max(0, self.curve.findText(chosen)))

    def free_box(self) -> QLineEdit | None:
        return next((box for box in self.boxes.values() if not box.text().strip()), None)

    def add_level(self) -> None:
        free = self.free_box()
        if free is None or not self.curve.currentText() or not self.level.text().strip():
            return
        text, n = f"{self.curve.currentText()}={self.level.text().strip()}", 1
        used = set(self.texts().values())
        while (new := text if n == 1 else f"{text}:{n}") in used:
            n += 1
        free.setText(new)
        self.changed.emit()

    def clear(self) -> None:
        for box in self.boxes.values():
            box.clear()
        self.changed.emit()
