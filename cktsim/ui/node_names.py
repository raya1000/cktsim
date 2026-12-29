"""The netlist's node names, drawn beside the wires of the schematic."""

from __future__ import annotations

from collections.abc import Iterator

from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPainterPath
from schemcap.core.model import Schematic
from schemcap.ui.items import JunctionItem
from schemcap.ui.render import TEXT_FONT, draw_text
from schemcap.ui.scene import SchematicScene

from ..core.node_names import Unnamed, unnamed_pieces

COLOR = QColor("#8a2be2")  # unlike wires, parts and typed text
GAP = 2.0


class NodeName(JunctionItem):
    """Like a junction dot, it follows from the drawing: it cannot be selected, and exported images include it."""

    def __init__(self, text: str, rect: QRectF):
        super().__init__(rect.x(), rect.y())
        self.text = text
        self.rect = rect

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt name)
        return QRectF(-1, -2, self.rect.width() + 2, self.rect.height() + 4)  # room for tails, as in "g"

    def shape(self) -> QPainterPath:
        return QPainterPath()  # clicks go to what is underneath

    def paint(self, painter: QPainter, _option, _widget=None) -> None:
        draw_text(painter, 0, self.rect.height() / 2, self.text, "l", COLOR)


def places(piece: Unnamed, w: float, h: float) -> Iterator[QRectF]:
    """Where a name of this size could go, best first: along the longest wires, else around a pin."""
    def length(wire):
        return abs(wire.x2 - wire.x1) + abs(wire.y2 - wire.y1)

    for wire in sorted(piece.wires, key=lambda wire: (wire.y1 != wire.y2, -length(wire), wire.a, wire.b)):
        for part in (0.5, 0.25, 0.75, 0, 1):
            x, y = wire.x1 + part * (wire.x2 - wire.x1), wire.y1 + part * (wire.y2 - wire.y1)
            if wire.x1 == wire.x2:
                yield QRectF(x + GAP, y - h / 2, w, h)
                yield QRectF(x - GAP - w, y - h / 2, w, h)
            else:
                yield QRectF(x - w / 2, y - GAP - h, w, h)
                yield QRectF(x - w / 2, y + GAP, w, h)
    for x, y in piece.points:
        for left in (x + GAP, x - GAP - w):
            for top in (y - GAP - h, y + GAP):
                yield QRectF(left, top, w, h)


class NodeNames:
    """Keeps the names on a scene up to date with every edit, also while parts are dragged."""

    def __init__(self, scene: SchematicScene):
        self.scene = scene
        self.on = False
        self.items: list[NodeName] = []
        self._render = scene.render_schematic
        scene.render_schematic = self._render_with_names

    def set_on(self, on: bool) -> None:
        if on != self.on:
            self.on = on
            self.scene.refresh()

    def _render_with_names(self, sch: Schematic) -> None:
        for item in self.items:
            self.scene.removeItem(item)
        self.items = []
        self._render(sch)
        if not self.on:
            return
        fm = QFontMetricsF(TEXT_FONT)
        taken = self._drawn()
        for piece in unnamed_pieces(sch, self.scene.lib):
            rect = self._free_place(piece, fm.horizontalAdvance(piece.name), fm.ascent(), taken)
            taken.append(rect)
            item = NodeName(piece.name, rect)
            self.scene.addItem(item)
            self.items.append(item)

    def _drawn(self) -> list[QRectF]:
        """What a name should not cover."""
        scene, rects = self.scene, []
        for item in scene._comp_items.values():
            rects.append(item.mapRectToScene(item._body.boundingRect()))
            rects += [item.mapRectToScene(r) for r in item.label_rects()]
        rects += [item.mapRectToScene(item.text_rect()) for item in scene._note_items.values()]
        for item in scene._wire_items.values():
            line = item.line()
            rects.append(QRectF(line.p1(), line.p2()).normalized().adjusted(-1, -1, 1, 1))
        return rects

    @staticmethod
    def _free_place(piece: Unnamed, w: float, h: float, taken: list[QRectF]) -> QRectF:
        """The first place that covers nothing, else the one that covers least."""
        best, least = QRectF(), float("inf")
        for rect in places(piece, w, h):
            covered = 0.0
            for other in taken:
                if rect.intersects(other):
                    both = rect.intersected(other)
                    covered += both.width() * both.height()
            if covered < least:
                best, least = rect, covered
            if not covered:
                break
        return best
