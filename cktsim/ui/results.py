"""The Results panel: waveforms, AC response, S-parameters and the operating point."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolTip,
    QVBoxLayout,
    QWidget,
)
from schemcap.core.values import format_value
from scipy.interpolate import CubicSpline

from ..core.analysis import OperatingPoint, Results, SParameters, TranResult
from ..core.errors import SimulationError
from ..core.markers import MarkerError, marker_position
from ..core.touchstone import touchstone
from .markers import MARKER_COLORS, HoverPlot, MarkerBar, Overlay

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]
FLOOR = 1e-15  # -300 dB: keeps a zero on the plot


class Line(NamedTuple):
    """One line on a plot. A curve has one or two, such as its magnitude and phase."""

    plot: pg.PlotWidget
    heading: str
    y: np.ndarray
    text: Callable[[float], str]  # a value with its unit


class CurvePlots(QWidget):
    """Two plots that share a horizontal axis, with a list of curves to tick, markers and a cursor."""

    def __init__(self, x_label: str, left_label: str, right_label: str, x_name: str, x_unit: str, markers: MarkerBar, parent=None):
        super().__init__(parent)
        self.x = np.array([])
        self.log = False
        self.x_name, self.x_unit = x_name, x_unit
        self.curves: dict[str, np.ndarray] = {}
        self.lines: dict[str, list[Line]] = {}  # those of the ticked curves
        self.traces = QListWidget()
        self.traces.itemChanged.connect(self._draw)
        self.left = HoverPlot(background="w")
        self.right = HoverPlot(background="w")
        self.markers = markers
        self.markers.changed.connect(self._show_markers)
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.hide()
        self._mouse: tuple[HoverPlot, QPointF] | None = None
        self._overlays: dict[HoverPlot, Overlay] = {}
        for plot, label in ((self.left, left_label), (self.right, right_label)):
            plot.setLabel("left", label)
            plot.setLabel("bottom", x_label)
            plot.showGrid(x=True, y=True, alpha=0.3)
            self._overlays[plot] = Overlay(plot, self._move_marker)
            plot.scene().sigMouseMoved.connect(partial(self._mouse_moved, plot))
            plot.scene().sigMouseClicked.connect(partial(self._clicked, plot))
            plot.mouseLeft.connect(partial(self._mouse_moved, None))
            plot.getViewBox().sigRangeChanged.connect(self._show_cursor)
        self.right.setXLink(self.left)
        split = QSplitter(Qt.Horizontal)
        for w in (self.traces, self.left, self.right):
            split.addWidget(w)
        split.setSizes([140, 500, 500])
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(0, 0, 0, 0)
        self.box.addWidget(self.markers)
        self.box.addWidget(split, 1)
        self.box.addWidget(self.table)

    def shown(self) -> list[str]:
        items = [self.traces.item(i) for i in range(self.traces.count())]
        return [i.text() for i in items if i.checkState() == Qt.Checked]

    def clear(self) -> None:
        """Remove the curves but remember which were ticked, and the markers."""
        self.curves = {}
        self._draw()

    def show_curves(self, x: np.ndarray, curves: dict[str, np.ndarray], first_shown: set[str]) -> None:
        had = {self.traces.item(i).text() for i in range(self.traces.count())}
        chosen = set(self.shown())
        self.x, self.curves = x, curves
        self.traces.blockSignals(True)
        self.traces.clear()
        for i, name in enumerate(curves):
            item = QListWidgetItem(name)
            item.setForeground(pg.mkColor(COLORS[i % len(COLORS)]))
            on = name in chosen if name in had else name in first_shown
            item.setCheckState(Qt.Checked if on else Qt.Unchecked)
            self.traces.addItem(item)
        self.traces.blockSignals(False)
        self._draw()

    def _draw(self, *_args) -> None:
        self.left.clear()
        self.right.clear()
        shown = set(self.shown())
        self.colors = {name: COLORS[i % len(COLORS)] for i, name in enumerate(self.curves)}
        self.lines = {name: self._lines(name) for name in self.curves if name in shown}
        for name, lines in self.lines.items():
            for line in lines:
                line.plot.plot(self.x, line.y, pen=pg.mkPen(self.colors[name], width=2))
        self._pos = np.log10(self.x) if self.log else self.x  # as pyqtgraph places it
        if self.curves:
            self.markers.set_curves(list(self.lines))
        self._show_markers()
        self._show_cursor()

    def _lines(self, name: str) -> list[Line]:
        """What to plot for a curve. A level marker looks at the first line."""
        raise NotImplementedError

    def _derived(self, name: str, at: float) -> list[tuple[str, str]]:
        """More to say about a curve at a marker, as (heading, value)."""
        return []

    # -- reading values ------------------------------------------------------------------
    def _x_text(self, at: float) -> str:
        return readable(10**at if self.log else at, self.x_unit, 6)

    def _value(self, line: Line, at: float) -> float:
        """On the straight line drawn between the simulated points."""
        return float(np.interp(at, self._pos, line.y))

    def _show_markers(self) -> None:
        rows = []  # for each marker: its name, the text in its box, and the values by heading or what is wrong
        texts = self.markers.texts() if self.curves else {}
        for name in MARKER_COLORS:
            at, problem = None, ""
            if name in texts:
                try:
                    at = marker_position(texts[name], self._pos, list(self.curves), lambda n: self._lines(n)[0].y, self.log)
                except MarkerError as exc:
                    problem = str(exc)
                values = {self.x_name: problem or self._x_text(at)}
                if at is not None:
                    for curve, lines in self.lines.items():
                        values.update((line.heading, line.text(self._value(line, at))) for line in lines)
                        values.update(self._derived(curve, at))
                rows.append((name, texts[name], values, problem))
            for plot, overlay in self._overlays.items():
                overlay.show_marker(name, at, [] if at is None else [
                    self._value(line, at) for lines in self.lines.values() for line in lines if line.plot is plot])
        self._fill_table(rows)

    def _fill_table(self, rows: list[tuple[str, str, dict[str, str], str]]) -> None:
        headings = ["Marker", "Set by", *dict.fromkeys(h for _n, _t, values, _p in rows for h in values)]
        self.table.clear()
        self.table.setColumnCount(len(headings))
        self.table.setHorizontalHeaderLabels(headings)
        self.table.setRowCount(len(rows))
        for i, (name, text, values, problem) in enumerate(rows):
            for j, cell_text in enumerate([name, text, *(values.get(h, "") for h in headings[2:])]):
                cell = QTableWidgetItem(cell_text)
                cell.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(i, j, cell)
            if problem:
                self.table.item(i, 2).setForeground(pg.mkColor("#d62728"))
        self.table.resizeColumnsToContents()
        self.table.setVisible(bool(rows))
        header = self.table.horizontalHeader()
        bar = self.table.horizontalScrollBar().sizeHint().height() if header.length() > self.width() else 0
        self.table.setFixedHeight(header.sizeHint().height() + 22 * min(len(rows), 4) + bar + 4)

    def _mouse_moved(self, plot: HoverPlot | None, pos: QPointF | None = None) -> None:
        self._mouse = (plot, pos) if plot else None
        self._show_cursor()

    def _position(self, plot: HoverPlot, pos: QPointF) -> float | None:
        """Where a point in the plot's scene lies along the axis, if there are results there."""
        view = plot.getViewBox()
        if not self.lines or not view.sceneBoundingRect().contains(pos):
            return None
        x = view.mapSceneToView(pos).x()
        return x if self._pos[0] <= x <= self._pos[-1] else None

    def _clicked(self, plot: HoverPlot, event) -> None:
        """A double click puts the next free marker there."""
        at = self._position(plot, event.scenePos()) if event.double() and event.button() == Qt.LeftButton else None
        if at is None:
            return
        box = self.markers.free_box()
        if box is None:
            QToolTip.showText(event.screenPos().toPoint(), "All six markers are in use. Drag one here, or empty its box first.", plot)
            return
        box.setText(self._x_text(at).replace(" ", ""))
        self._show_markers()

    def _move_marker(self, name: str, at: float) -> None:
        at = float(np.clip(at, self._pos[0], self._pos[-1]))
        self.markers.boxes[name].setText(self._x_text(at).replace(" ", ""))
        self._show_markers()

    def _show_cursor(self, *_args) -> None:
        at = self._position(*self._mouse) if self._mouse else None
        for plot, overlay in self._overlays.items():
            here = [(name, line) for name, lines in self.lines.items() for line in lines if line.plot is plot]
            if at is None or not here:
                overlay.hide_cursor()
                continue
            overlay.show_cursor(at, self._x_text(at), [(line.heading, self.colors[name], y, line.text(y))
                                                       for name, line in here for y in [self._value(line, at)]])


class ResponsePlots(CurvePlots):
    """Magnitude and phase against frequency."""

    def __init__(self, unit: str, example: str, parent=None):
        bar = MarkerBar(f"A frequency such as 1k or 10MHz, or a level such as {example}=-3.\n"
                        f"{example}=-3:2 is the second place where the curve crosses it.", "-3", unit)
        super().__init__("Frequency (Hz)", f"Magnitude ({unit})", "Phase (deg)", "Frequency", "Hz", bar, parent)
        self.unit = unit

    def _draw(self, *_args) -> None:
        f = self.x
        self.log = bool(len(f) > 1 and f[0] > 0 and f[-1] / f[0] >= 10)
        for plot in (self.left, self.right):
            plot.setLogMode(x=self.log, y=False)
        super()._draw()

    def _lines(self, name):
        y = self.curves[name]
        return [Line(self.left, name, 20 * np.log10(np.maximum(np.abs(y), FLOOR)), lambda v: f"{v:z.3f} {self.unit}"),
                Line(self.right, "∠" + name, np.degrees(np.unwrap(np.angle(y))), lambda v: f"{v:z.2f}°")]


class SParameterPlots(ResponsePlots):
    """S-parameters, whose markers also give the VSWR and input impedance at a port, and the delay between ports."""

    def __init__(self, parent=None):
        super().__init__("dB", "S21", parent)
        self.reflections: dict[str, tuple[int, float]] = {}  # curve -> its port and that port's impedance

    def show_s(self, s: SParameters) -> None:
        dot = "," if max(s.ports) > 9 else ""
        self.reflections = {f"S{p}{dot}{p}": (p, z0) for p, z0 in zip(s.ports, s.z0, strict=True)}
        curves = {f"S{a}{dot}{b}": s.values[:, i, j] for j, b in enumerate(s.ports) for i, a in enumerate(s.ports)}
        self.show_curves(s.freqs, curves, {f"S{a}{dot}{s.ports[0]}" for a in s.ports})

    def _derived(self, name, at):
        magnitude, phase = self.lines[name]
        if name not in self.reflections:
            return [(f"Delay {name}", self._delay(phase.y, at))]
        port, z0 = self.reflections[name]
        size = 10 ** (self._value(magnitude, at) / 20)
        gamma = size * np.exp(1j * np.radians(self._value(phase, at)))
        vswr = f"{(1 + size) / (1 - size):.4g}" if size < 1 - 1e-9 else "∞"
        if abs(1 - gamma) < 1e-9:
            return [(f"VSWR {port}", vswr), (f"Zin {port}", "∞")]
        z = z0 * (1 + gamma) / (1 - gamma)
        return [(f"VSWR {port}", vswr), (f"Zin {port}", f"{z.real:.4g} {'-' if z.imag < 0 else '+'} j{abs(z.imag):.4g} Ω")]


    def _delay(self, phase: np.ndarray, at: float) -> str:
        """The slope of a smooth curve through the phase, or a dash where the points are too far apart to tell."""
        i = int(np.searchsorted(self._pos, at))
        near = phase[max(0, i - 4):i + 4]
        if len(near) < 4 or np.abs(np.diff(near)).max() > 90:
            return "—"
        slope = float(CubicSpline(self._pos, phase)(at, 1))  # degrees per Hz, or per decade
        return readable(-slope / 360 / (10**at * np.log(10) if self.log else 1), "s", 4)


class WaveformPlots(CurvePlots):
    """Voltages and currents against time."""

    def __init__(self, parent=None):
        bar = MarkerBar("A time such as 2.5m, or a level such as OUT=5.\n"
                        "OUT=5:2 is the second time the curve crosses it.", "0", "V or A")
        super().__init__("Time", "Voltage", "Current", "Time", "s", bar, parent)
        for plot, label, unit in ((self.left, "Voltage", "V"), (self.right, "Current", "A")):
            plot.setLabel("left", label, units=unit)
            plot.setLabel("bottom", "Time", units="s")
        self.currents: set[str] = set()

    def show_waveforms(self, tran: TranResult, first_shown: set[str]) -> None:
        amps = {name if "(" in name else f"I({name})": i for name, i in tran.currents.items()}
        self.currents = set(amps)
        self.show_curves(tran.times, {**tran.voltages, **amps}, first_shown)

    def _draw(self, *_args) -> None:
        super()._draw()
        shown = set(self.shown())
        self.right.setVisible(bool(shown & self.currents))  # an empty plot would only take up room
        self.left.setVisible(bool(shown - self.currents) or not shown)

    def _lines(self, name):
        plot, unit = (self.right, "A") if name in self.currents else (self.left, "V")
        return [Line(plot, name, self.curves[name], lambda v: readable(v, unit))]


def labelled(nets) -> set[str]:
    """The nets the user named, or all of them when none has a name. Those inside subcircuits and ports are left out."""
    outer = {n for n in nets if ":" not in n and "#" not in n}
    return {n for n in outer if not (n[0] == "N" and n[1:].isdigit())} or outer or set(nets)


def op_rows(op: OperatingPoint) -> list[tuple[str, str, float, str]]:
    """(item, quantity, value, unit): nets, then devices, then branch currents."""
    rows = [(net, "Voltage", v, "V") for net, v in op.voltages.items()]
    rows += [(ref, name, v, "A" if name.startswith("I") else "V") for ref, d in op.devices.items() for name, v in d.items()]
    return rows + [(name, "Current", i, "A") for name, i in op.currents.items()]


def readable(value: float, unit: str, digits: int = 5) -> str:
    if abs(value) < 1e-15:
        return f"0 {unit}"
    text = format_value(float(f"{value:.{digits}g}"))
    suffix = text.lstrip("+-.0123456789")
    if suffix.startswith("e"):
        return f"{text} {unit}"
    return f"{text[:len(text) - len(suffix)]} {'M' if suffix == 'Meg' else suffix}{unit}"


class ResultsPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.results: Results | None = None
        self.title = ""
        self.message = QLabel("Press F9 to simulate.")
        self.message.setWordWrap(True)
        self.tran = WaveformPlots()
        self.ac = ResponsePlots("dBV", "OUT")
        self.s = SParameterPlots()
        self.save_button = QPushButton("Save Touchstone File…")
        self.save_button.clicked.connect(self.save_touchstone)
        self.s.box.addWidget(self.save_button, 0, Qt.AlignLeft)
        self.op = QTableWidget(0, 3)
        self.op.setHorizontalHeaderLabels(["Item", "Quantity", "Value"])
        self.op.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.op.verticalHeader().hide()
        self.op.setColumnWidth(0, 200)
        self.op.verticalHeader().setDefaultSectionSize(24)
        self.op.setColumnWidth(2, 140)
        self.tabs = QTabWidget()
        for widget, name in ((self.tran, "Transient"), (self.ac, "AC"), (self.s, "S-parameters"), (self.op, "Operating point")):
            self.tabs.addTab(widget, name)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.message)
        lay.addWidget(self.tabs, 1)
        self._set_available()

    def _set_available(self) -> None:
        r = self.results
        have = [r is not None and part is not None for part in ((r.tran, r.ac, r.s, r.op) if r else (None,) * 4)]
        for i, on in enumerate(have):
            self.tabs.setTabVisible(i, on)
        if any(have) and not have[self.tabs.currentIndex()]:
            self.tabs.setCurrentIndex(have.index(True))

    def show_error(self, text: str) -> None:
        """Clear everything, so old results are never read as the answer for a changed circuit."""
        self.results = None
        self.message.setText(text)
        for plots in (self.tran, self.ac, self.s):
            plots.clear()
        self.op.setRowCount(0)
        self._set_available()

    def show_results(self, results: Results, title: str = "") -> None:
        self.results, self.title = results, title
        done = []
        if results.tran:
            self.tran.show_waveforms(results.tran, labelled(results.tran.voltages))
            done.append(f"Transient analysis: {len(results.tran.times)} time points")
        if results.ac:
            self.ac.show_curves(results.ac.freqs, results.ac.voltages, labelled(results.ac.voltages))
            done.append(f"AC analysis: {len(results.ac.freqs)} frequencies")
        if results.s:
            self.s.show_s(results.s)
            done.append("S-parameters: " + ("1 port" if len(results.s.ports) == 1 else f"{len(results.s.ports)} ports"))
        rows = op_rows(results.op) if results.op else []
        self.op.setRowCount(len(rows))
        for i, (item, quantity, value, unit) in enumerate(rows):
            for j, text in enumerate((item, quantity, readable(value, unit))):
                cell = QTableWidgetItem(text)
                if j == 2:
                    cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.op.setItem(i, j, cell)
        if results.op:
            done.append("Operating point found")
        self.message.setText("\n".join([". ".join(done) + ".", *results.notes]))
        self._set_available()

    def save_touchstone(self) -> None:
        if not self.results or not self.results.s:
            return
        suffix = f".s{len(self.results.s.ports)}p"
        path, _ = QFileDialog.getSaveFileName(self, "Save Touchstone File", (self.title or "circuit") + suffix,
                                              f"Touchstone (*{suffix});;All files (*)")
        if not path:
            return
        try:
            Path(path).write_text(touchstone(self.results.s, self.title), encoding="utf-8")
        except (SimulationError, OSError) as exc:
            self.message.setText(f"Could not save the Touchstone file. {exc}")
        else:
            self.message.setText(f"Saved {path}")
