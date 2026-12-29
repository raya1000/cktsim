"""The Smith chart in the S-parameters tab."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt

from ..core import smith
from .markers import MARKER_COLORS, HoverPlot, Tag, cursor_html

REACH = 25  # pixels from a curve within which the cursor reads it
MAX_TAGS = 4  # curves on which a marker shows its name; with .step there can be many


class SmithChart(HoverPlot):
    """Reflection coefficients over lines of constant resistance and reactance."""

    def __init__(self, moved: Callable[[str, float], None], parent=None):
        """``moved`` is called with a marker's name and new position while it is dragged."""
        super().__init__(parent, background="w")
        self.moved = moved
        self.traces: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # curve -> positions and reflection coefficients
        self.items: list[pg.PlotDataItem] = []
        self.view = self.getViewBox()
        self.view.setAspectLocked(True)
        for side in ("left", "bottom"):
            self.hideAxis(side)
        self.legend = self.addLegend(offset=(-10, 10), brush=pg.mkBrush(255, 255, 255, 200), labelTextColor="#000000")
        self.legend.hide()
        self._draw_grid()
        self.hint = pg.TextItem("Tick a reflection, such as S11, to show it here.", color="#333333", fill="w", anchor=(0.5, 0.5))
        self.hint.setZValue(5)
        self.view.addItem(self.hint, ignoreBounds=True)
        self.dots = {name: self._dots(11) for name in MARKER_COLORS}
        self.tags = {name: [self._tag(name, i) for i in range(MAX_TAGS)] for name in MARKER_COLORS}
        self._grip = QPointF()  # from the mouse to the dot, in pixels, while a tag is dragged
        self.cursor = self._dots(13)
        self.box = pg.TextItem(color="#000000", fill=pg.mkBrush(255, 255, 255, 235), border="#a0b0c0")
        self.box.setParentItem(self.getPlotItem())
        self.box.setZValue(20)
        self.box.hide()

    def _draw_grid(self) -> None:
        def line(points: np.ndarray, pen) -> None:
            self.view.addItem(pg.PlotCurveItem(points.real, points.imag, pen=pen), ignoreBounds=True)

        def text(label: str, at: complex, anchor: tuple[float, float]) -> None:
            item = pg.TextItem(label, color="#555555", anchor=anchor)
            item.setPos(at.real, at.imag)
            self.view.addItem(item, ignoreBounds=True)

        thin, thick = pg.mkPen("#cccccc"), pg.mkPen("#888888", width=1.5)
        for value in smith.GRID:
            line(smith.resistance_circle(value), thin)
            text(f"{value:g}", complex(smith.reflection(value)), (1, 0))
            for x in (value, -value):
                line(smith.reactance_arc(x), thin)
                at = complex(smith.reflection(1j * x))
                text(f"{'-' if x < 0 else ''}j{value:g}", at * 1.02, ((1 - at.real) / 2, (1 + at.imag) / 2))
        line(np.array([-1, 1 + 0j]), thin)
        line(smith.resistance_circle(0), thick)
        text("0", -1.02 + 0j, (1, 0.5))
        text("∞", 1.02 + 0j, (0, 0.5))
        edge = 1.12 * smith.resistance_circle(0)  # not seen: it keeps the chart and its labels in the automatic range
        self.view.addItem(pg.PlotCurveItem(edge.real, edge.imag, pen=pg.mkPen(None)))

    def _dots(self, z: int) -> pg.ScatterPlotItem:
        item = pg.ScatterPlotItem(size=9)
        item.setZValue(z)
        self.view.addItem(item, ignoreBounds=True)
        return item

    def _tag(self, name: str, i: int) -> Tag:
        tag = Tag(color=MARKER_COLORS[name], fill=pg.mkBrush(255, 255, 255, 235), border=MARKER_COLORS[name], anchor=(-0.25, 1.25))
        tag.setHtml(f"<b>{name}</b>")
        tag.setCursor(Qt.SizeAllCursor)
        tag.setZValue(12)
        tag.dragged.connect(partial(self._tag_dragged, name, i))
        tag.hide()
        self.view.addItem(tag, ignoreBounds=True)
        return tag

    def _tag_dragged(self, name: str, i: int, event) -> None:
        if event.isStart():
            self._grip = self.view.mapViewToScene(self.tags[name][i].pos()) - event.buttonDownScenePos()
        if i < len(self.traces):
            point = self.view.mapSceneToView(event.scenePos() + self._grip)
            self.moved(name, smith.nearest(*list(self.traces.values())[i], complex(point.x(), point.y()))[0])

    def show_traces(self, traces: dict[str, tuple[np.ndarray, np.ndarray]], colors: dict[str, str], z0: list[float], legend: bool) -> None:
        for item in self.items:
            self.removeItem(item)
        self.traces = traces
        self.items = [self.plot(g.real, g.imag, pen=pg.mkPen(colors[name], width=2), name=name if legend else None)
                      for name, (_at, g) in traces.items()]
        self.legend.setVisible(legend and bool(traces))
        self.hint.setVisible(not traces)
        same = f"{z0[0]:g} Ω" if len(set(z0)) == 1 else "each port's own impedance"
        self.setTitle(f"Impedance divided by {same}" if z0 else None, color="#333333", size="9pt")

    def position(self, pos: QPointF) -> float | None:
        """Where the curve under the mouse was simulated, along the frequency axis."""
        if not self.traces or not self.view.sceneBoundingRect().contains(pos):
            return None
        point = self.view.mapSceneToView(pos)
        at, away = min((smith.nearest(*t, complex(point.x(), point.y())) for t in self.traces.values()), key=lambda found: found[1])
        return at if away <= REACH * self.view.viewPixelSize()[0] else None

    def show_marker(self, name: str, points: list[complex]) -> None:
        self.dots[name].setData([p.real for p in points], [p.imag for p in points],
                                pen=pg.mkPen(MARKER_COLORS[name], width=2), brush=pg.mkBrush("w"))
        for i, tag in enumerate(self.tags[name]):
            tag.setVisible(i < len(points))
            if i < len(points):
                tag.setPos(points[i].real, points[i].imag)

    def show_cursor(self, title: str, rows: list[tuple[str, str, complex, str]]) -> None:
        """``rows`` has the name, color, place and text of each curve. Without rows there is no cursor."""
        self.cursor.setData([p.real for _n, _c, p, _t in rows], [p.imag for _n, _c, p, _t in rows],
                            pen=pg.mkPen("w"), brush=[pg.mkBrush(c) for _n, c, _p, _t in rows])
        self.box.setVisible(bool(rows))
        if rows:
            area = self.view.mapRectToItem(self.getPlotItem(), self.view.rect())
            self.box.setHtml(cursor_html(title, [(n, c, t) for n, c, _p, t in rows], area.height()))
            self.box.setPos(area.left() + 4, area.top() + 2)  # in the corner, where it hides least of the chart
