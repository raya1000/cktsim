"""The Results tab: waveforms, AC response, S-parameters and the operating point."""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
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

from ..core import smith
from ..core.analysis import DCResult, OperatingPoint, Results, SParameters, TranResult
from ..core.errors import SimulationError
from ..core.markers import MarkerError, marker_position
from ..core.sweeps import SEPARATOR
from ..core.touchstone import touchstone
from .markers import MARKER_COLORS, HoverPlot, MarkerBar, Overlay
from .response_table import Column, ResponseTable
from .smith import SmithChart

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]
FLOOR = 1e-15  # -300 dB: keeps a zero on the plot
MAX_LEGEND = 16  # lines; beyond that it would cover the plot, and the cursor names them
NUMBER_FORMATS = {"dB / angle": "DB", "Magnitude / angle": "MA", "Real / imaginary": "RI"}  # with their Touchstone names


def base(name: str) -> str:
    """The curve's name without the step it belongs to: OUT for "OUT @ R1=1k"."""
    return name.split(SEPARATOR)[0]


class Line(NamedTuple):
    """One line on a plot. A curve has one or two, such as its magnitude and phase."""

    plot: pg.PlotWidget
    heading: str
    y: np.ndarray
    text: Callable[[float], str]  # a value with its unit


class CurvePlots(QWidget):
    """Two plots that share a horizontal axis, with a list of curves to tick, markers and a cursor.

    The curves of a stepped run share one line in the list, and a legend tells them apart.
    """

    def __init__(self, x_label: str, left_label: str, right_label: str, x_name: str, x_unit: str, markers: MarkerBar, parent=None):
        super().__init__(parent)
        self.x = np.array([])
        self.log = False
        self.stepped = False
        self.x_name, self.x_unit = x_name, x_unit
        self.curves: dict[str, np.ndarray] = {}
        self.lines: dict[str, list[Line]] = {}  # those of the ticked curves
        self.traces = QListWidget()
        self.traces.itemChanged.connect(self._draw)
        self.all_button = QPushButton("Display all")
        self.all_button.clicked.connect(lambda: self.tick_all(True))
        self.none_button = QPushButton("Display none")
        self.none_button.clicked.connect(lambda: self.tick_all(False))
        chooser = QWidget()
        column = QVBoxLayout(chooser)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(2)
        for w in (self.all_button, self.none_button, self.traces):
            column.addWidget(w)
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
        self.placed: dict[str, float] = {}  # where each marker that could be placed is, along the axis
        self._overlays: dict[HoverPlot, Overlay] = {}
        for plot, label in ((self.left, left_label), (self.right, right_label)):
            plot.setLabel("left", label)
            plot.setLabel("bottom", x_label)
            plot.showGrid(x=True, y=True, alpha=0.3)
            plot.addLegend(offset=(-10, 10), brush=pg.mkBrush(255, 255, 255, 200), labelTextColor="#000000").hide()
            self._overlays[plot] = Overlay(plot, self._move_marker)
            self._watch(plot)
        self.right.setXLink(self.left)
        self.split = QSplitter(Qt.Horizontal)
        for w in (chooser, self.left, self.right):
            self.split.addWidget(w)
        self.split.setSizes([140, 500, 500])
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(0, 0, 0, 0)
        self.box.addWidget(self.markers)
        self.box.addWidget(self.split, 1)
        self.box.addWidget(self.table)

    def _watch(self, plot: HoverPlot) -> None:
        """Follow the mouse over a plot."""
        plot.scene().sigMouseMoved.connect(partial(self._mouse_moved, plot))
        plot.scene().sigMouseClicked.connect(partial(self._clicked, plot))
        plot.mouseLeft.connect(partial(self._mouse_moved, None))
        plot.getViewBox().sigRangeChanged.connect(self._show_cursor)

    def shown(self) -> list[str]:
        items = [self.traces.item(i) for i in range(self.traces.count())]
        return [i.text() for i in items if i.checkState() == Qt.Checked]

    def tick_all(self, on: bool) -> None:
        """Tick every curve in the list, or none, and draw once."""
        self.traces.blockSignals(True)
        for i in range(self.traces.count()):
            self.traces.item(i).setCheckState(Qt.Checked if on else Qt.Unchecked)
        self.traces.blockSignals(False)
        self.traces.viewport().update()  # the list did not hear of the changes either
        self._draw()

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
        self.stepped = any(SEPARATOR in name for name in curves)
        for i, name in enumerate(dict.fromkeys(map(base, curves))):
            item = QListWidgetItem(name)
            if not self.stepped:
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
        self.lines = {name: self._lines(name) for name in self.curves if base(name) in shown}
        self.colors = {name: COLORS[i % len(COLORS)] for i, name in enumerate(self.lines if self.stepped else self.curves)}
        if self.stepped and len(self.lines) > len(COLORS):
            self.colors = {name: pg.intColor(i, hues=len(self.lines), maxHue=300, maxValue=190).name() for i, name in enumerate(self.lines)}
        legend = self.stepped and len(self.lines) <= MAX_LEGEND
        for plot in (self.left, self.right):
            plot.getPlotItem().legend.setVisible(legend and any(line.plot is plot for lines in self.lines.values() for line in lines))
        for name, lines in self.lines.items():
            for line in lines:
                line.plot.plot(self.x, line.y, pen=pg.mkPen(self.colors[name], width=2), name=line.heading if legend else None)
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
        self.placed = {}
        for name in MARKER_COLORS:
            at, problem = None, ""
            if name in texts:
                try:
                    at = marker_position(texts[name], self._pos, list(self.curves), lambda n: self._lines(n)[0].y, self.log)
                except MarkerError as exc:
                    problem = str(exc)
                values = {self.x_name: problem or self._x_text(at)}
                if at is not None:
                    self.placed[name] = at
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
        self._read_curves(self._position(*self._mouse) if self._mouse else None)

    def _read_curves(self, at: float | None) -> None:
        """Show the cursor at a position on every plot, or nowhere."""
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
    """S-parameters, whose markers also give the VSWR and input impedance at a port, and the delay between ports.

    A Smith chart can take the place of the phase plot, or of both plots. A table can take the place of them all.
    """

    def __init__(self, parent=None):
        self.reflections: dict[str, tuple[int, float]] = {}  # curve -> its port and that port's impedance
        self.smith = SmithChart(self._move_marker)
        self.numbers = ResponseTable()
        self.number_format = QComboBox()
        self.number_format.addItems(list(NUMBER_FORMATS))
        self.number_format.setToolTip("How the table shows each S-parameter")
        self.number_format.currentIndexChanged.connect(self._fill_numbers)
        super().__init__("dB", "S21", parent)
        self._watch(self.smith)
        self.split.addWidget(self.smith)
        self.split.addWidget(self.numbers)
        for i in range(self.split.count()):
            self.split.setStretchFactor(i, min(i, 1))  # the list keeps its width when the window grows
        self.display = QComboBox()
        self.displays = {"Magnitude and phase": (self.left, self.right), "Magnitude and Smith chart": (self.left, self.smith),
                         "Smith chart": (self.smith,), "Table": (self.numbers,)}
        self.display.addItems(list(self.displays))
        self.display.currentIndexChanged.connect(self._show_display)
        self.options = QHBoxLayout()
        self.options.addWidget(QLabel("Display:"))
        self.options.addWidget(self.display)
        self.options.addWidget(self.number_format)
        self.options.addStretch(1)
        self.box.insertLayout(0, self.options)
        self._show_display()

    def _show_display(self, *_args) -> None:
        chosen = self.displays[self.display.currentText()]
        views = (self.left, self.right, self.smith, self.numbers)
        for view in views:
            view.setVisible(view in chosen)
        self.number_format.setVisible(self.numbers in chosen)
        each = max(1, (self.split.width() - 140) // len(chosen))
        self.split.setSizes([140] + [each] * len(views))  # a hidden view takes no room

    def show_s(self, runs: list[tuple[str, SParameters]]) -> None:
        """``runs`` has the step's name, or nothing, and its S-parameters."""
        first = runs[0][1]
        dot = "," if max(first.ports) > 9 else ""
        suffixes = [SEPARATOR + label if label else "" for label, _s in runs]
        self.reflections = {f"S{p}{dot}{p}{suffix}": (p, z0) for suffix, (_label, s) in zip(suffixes, runs, strict=True)
                            for p, z0 in zip(s.ports, s.z0, strict=True)}
        curves = {f"S{a}{dot}{b}{suffix}": s.values[:, i, j] for j, b in enumerate(first.ports) for i, a in enumerate(first.ports)
                  for suffix, (_label, s) in zip(suffixes, runs, strict=True)}
        self.show_curves(first.freqs, curves, {f"S{a}{dot}{first.ports[0]}" for a in first.ports})

    def _derived(self, name, at):
        if name not in self.reflections:
            return [(f"Delay {name}", self._delay(self.lines[name][1].y, at))]
        port, z0 = self.reflections[name]
        port = f"{port}{name[len(base(name)):]}"  # with the step, if there is one
        gamma = self._gamma(name, at)
        size = abs(gamma)
        vswr = f"{(1 + size) / (1 - size):.4g}" if size < 1 - 1e-9 else "∞"
        return [(f"VSWR {port}", vswr), (f"Zin {port}", ohms(smith.impedance(gamma, z0)))]

    # -- the Smith chart -----------------------------------------------------------------
    def _gamma(self, name: str, at: float) -> complex:
        return complex(smith.polar(*(self._value(line, at) for line in self.lines[name])))

    def _reflected(self) -> list[str]:
        """The ticked curves that belong on a Smith chart."""
        return [name for name in self.lines if name in self.reflections]

    def _draw(self, *_args) -> None:
        self.smith.traces = {}  # the old ones have no place among the new results
        super()._draw()
        names = self._reflected()
        traces = {name: smith.trace(self._pos, *(line.y for line in self.lines[name])) for name in names}
        self.smith.show_traces(traces, self.colors, [self.reflections[name][1] for name in names], self.stepped and len(names) <= MAX_LEGEND)
        self._fill_numbers()

    def _fill_numbers(self, *_args) -> None:
        form = NUMBER_FORMATS[self.number_format.currentText()]
        columns = []
        for name, (size, phase) in self.lines.items():
            y = self.curves[name]
            if form == "RI":
                columns += [Column(f"{name} (real)", y.real, "#.5g"), Column(f"{name} (imag)", y.imag, "#.5g")]
                continue
            columns += [Column(f"{name} ({self.unit})", size.y, ".3f") if form == "DB" else Column(f"{name} (mag)", np.abs(y), "#.5g"),
                        Column(f"{phase.heading} (deg)", phase.y, ".2f")]
        self.numbers.show_columns(self.x, columns)

    def _position(self, plot, pos):
        return self.smith.position(pos) if plot is self.smith else super()._position(plot, pos)

    def _show_markers(self) -> None:
        super()._show_markers()
        for name in MARKER_COLORS:
            self.smith.show_marker(name, [self._gamma(curve, self.placed[name]) for curve in self._reflected()] if name in self.placed else [])

    def _read_curves(self, at) -> None:
        super()._read_curves(at)
        rows = []
        for name in self._reflected() if at is not None else []:
            gamma = self._gamma(name, at)
            text = f"{abs(gamma):.3g}∠{np.degrees(np.angle(gamma)):.1f}°, {ohms(smith.impedance(gamma, self.reflections[name][1]))}"
            rows.append((name, self.colors[name], gamma, text))
        self.smith.show_cursor(self._x_text(at) if rows else "", rows)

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
        self._show(tran.times, tran.voltages, amps, first_shown)

    def _show(self, x: np.ndarray, volts: dict[str, np.ndarray], amps: dict[str, np.ndarray], first_shown: set[str]) -> None:
        self.currents = set(map(base, amps))
        self.show_curves(x, {**volts, **amps}, first_shown)

    def _draw(self, *_args) -> None:
        super()._draw()
        shown = set(self.shown())
        self.right.setVisible(bool(shown & self.currents))  # an empty plot would only take up room
        volts = bool(shown - self.currents) or not shown
        self.left.setVisible(volts)
        if volts == (self.right.getViewBox().linkedView(pg.ViewBox.XAxis) is None):
            self.right.setXLink(self.left if volts else None)  # a hidden plot has no range to share
            if not volts:
                self.right.enableAutoRange()

    def _lines(self, name):
        plot, unit = (self.right, "A") if base(name) in self.currents else (self.left, "V")
        return [Line(plot, name, self.curves[name], lambda v: readable(v, unit))]


class SweepPlots(WaveformPlots):
    """Voltages and currents against the source that .dc sweeps."""

    def show_sweep(self, dc: DCResult, first_shown: set[str]) -> None:
        self.x_name, self.x_unit = dc.source, dc.unit
        for plot in (self.left, self.right):
            plot.setLabel("bottom", dc.source, units=dc.unit)
        self._show(dc.values, dc.voltages, dc.currents, first_shown)

    def __init__(self, parent=None):
        super().__init__(parent)
        for box in self.markers.boxes.values():
            box.setToolTip("A value of the swept source such as 2.5, or a level such as OUT=5.\n"
                           "OUT=5:2 is the second place where the curve crosses it.\nEmpty the box to remove the marker.")


def labelled(curves) -> set[str]:
    """The nets the user named, or all of them when none has a name. Those inside subcircuits and ports are left out.

    With steps there is a line for each of them, so then only the outputs are chosen, if any net is called that.
    """
    nets = set(map(base, curves))
    outer = {n for n in nets if ":" not in n and "#" not in n}
    named = {n for n in outer if not (n[0] == "N" and n[1:].isdigit())} or outer or nets
    outputs = {n for n in named if n.lower().startswith("out")} if any(SEPARATOR in name for name in curves) else set()
    return outputs or named


def op_rows(op: OperatingPoint) -> list[tuple[str, str, float, str]]:
    """(item, quantity, value, unit): nets, then devices, then branch currents."""
    rows = [(net, "Voltage", v, "V") for net, v in op.voltages.items()]
    rows += [(ref, name, v, "A" if name.startswith("I") else "V") for ref, d in op.devices.items() for name, v in d.items()]
    return rows + [(name, "Current", i, "A") for name, i in op.currents.items()]


def ohms(z: complex | None) -> str:
    return "∞" if z is None else f"{z.real:.4g} {'-' if z.imag < 0 else '+'} j{abs(z.imag):.4g} Ω"


def readable(value: float, unit: str, digits: int = 5) -> str:
    if abs(value) < 1e-15:
        return f"0 {unit}"
    text = format_value(float(f"{value:.{digits}g}"))
    suffix = text.lstrip("+-.0123456789")
    if suffix.startswith("e"):
        return f"{text} {unit}"
    return f"{text[:len(text) - len(suffix)]} {'M' if suffix == 'Meg' else suffix}{unit}"


class ResultsPanel(QWidget):
    NOTHING_YET = "Press F9 to simulate."

    def __init__(self, parent=None):
        super().__init__(parent)
        self.results: Results | None = None
        self.title = ""
        self.message = QLabel(self.NOTHING_YET)
        self.message.setWordWrap(True)
        self.tran = WaveformPlots()
        self.ac = ResponsePlots("dBV", "OUT")
        self.s = SParameterPlots()
        self.save_button = QPushButton("Save Touchstone File…")
        self.save_button.clicked.connect(self.save_touchstone)
        self.file_format = QComboBox()
        for name, form in NUMBER_FORMATS.items():
            self.file_format.addItem(f"{form} ({name})", form)
        self.file_format.setCurrentIndex(self.file_format.findData("RI"))
        self.file_format.setToolTip("How the Touchstone file holds each S-parameter")
        for widget in (QLabel("File format:"), self.file_format, self.save_button):
            self.s.options.addWidget(widget)
        self.dc = SweepPlots()
        self.op = QTableWidget(0, 3)
        self.op.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.op.verticalHeader().hide()
        self.op.verticalHeader().setDefaultSectionSize(24)
        self.tabs = QTabWidget()
        for widget, name in ((self.tran, "Transient"), (self.ac, "AC"), (self.dc, "DC sweep"), (self.s, "S-parameters"), (self.op, "Operating point")):
            self.tabs.addTab(widget, name)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.message)
        lay.addWidget(self.tabs, 1)
        self._set_available()

    def _set_available(self) -> None:
        r = self.results
        one = self._runs()[0][1] if r else None  # with steps, these two are in the runs only
        have = [part is not None for part in ((r.tran, r.ac, r.dc, one.s, one.op) if r else (None,) * 5)]
        for i, on in enumerate(have):
            self.tabs.setTabVisible(i, on)
        if any(have) and not have[self.tabs.currentIndex()]:
            self.tabs.setCurrentIndex(have.index(True))

    def _runs(self) -> list[tuple[str, Results]]:
        return self.results.runs or [("", self.results)]

    def clear(self) -> None:
        """For another circuit: as before the first simulation."""
        self.show_error(self.NOTHING_YET)

    def show_error(self, text: str) -> None:
        """Clear everything, so old results are never read as the answer for a changed circuit."""
        self.results = None
        self.message.setText(text)
        for plots in (self.tran, self.ac, self.dc, self.s):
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
        if results.dc:
            self.dc.show_sweep(results.dc, labelled(results.dc.voltages))
            done.append(f"DC sweep: {len(results.dc.values)} values of {results.dc.source}")
        runs = self._runs()
        ports = [(label, r.s) for label, r in runs if r.s]
        if ports:
            self.s.show_s(ports)
            count = len(ports[0][1].ports)
            done.append("S-parameters: " + ("1 port" if count == 1 else f"{count} ports"))
        points = [(label, op_rows(r.op)) for label, r in runs if r.op]
        self._show_points(points)
        if points:
            done.append("Operating point found")
        if results.runs:
            done.append(f"Steps: {len(runs)} runs")
        self.message.setText("\n".join([". ".join(done) + ".", *results.notes]))
        self._set_available()

    def _show_points(self, points: list[tuple[str, list[tuple[str, str, float, str]]]]) -> None:
        """A row for each voltage and current, and with .step a column for each run."""
        rows = points[0][1] if points else []
        self.op.setColumnCount(2 + max(1, len(points)))
        self.op.setHorizontalHeaderLabels(["Item", "Quantity", *([label or "Value" for label, _rows in points] or ["Value"])])
        self.op.setRowCount(len(rows))
        for i, (item, quantity, _value, _unit) in enumerate(rows):
            for j, text in enumerate((item, quantity, *(readable(*table[i][2:]) for _label, table in points))):
                cell = QTableWidgetItem(text)
                if j > 1:
                    cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.op.setItem(i, j, cell)
        self.op.setColumnWidth(0, 200)
        for j in range(2, self.op.columnCount()):
            self.op.setColumnWidth(j, 140)

    def save_touchstone(self) -> None:
        """One file, or with .step one for each run, with the step in its name."""
        runs = [(label, r.s) for label, r in self._runs() if r.s] if self.results else []
        if not runs:
            return
        suffix = f".s{len(runs[0][1].ports)}p"
        path, _ = QFileDialog.getSaveFileName(self, "Save Touchstone File", (self.title or "circuit") + suffix,
                                              f"Touchstone (*{suffix});;All files (*)")
        if not path:
            return
        try:
            for label, s in runs:
                file = Path(path)
                if label:
                    file = file.with_name(f"{file.stem}_{re.sub(r'[^A-Za-z0-9.=+-]+', '_', label)}{file.suffix or suffix}")
                file.write_text(touchstone(s, f"{self.title} {label}".strip(), self.file_format.currentData()), encoding="utf-8")
        except (SimulationError, OSError) as exc:
            self.message.setText(f"Could not save the Touchstone file. {exc}")
        else:
            self.message.setText(f"Saved {path}" if len(runs) == 1 else
                                 f"Saved {len(runs)} files next to {path}, each with its step in the name.")
