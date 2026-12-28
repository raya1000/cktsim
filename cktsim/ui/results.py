"""The Results panel: waveforms, AC response, S-parameters and the operating point."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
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
    QVBoxLayout,
    QWidget,
)
from schemcap.core.values import format_value

from ..core.analysis import OperatingPoint, Results, TranResult
from ..core.errors import SimulationError
from ..core.touchstone import touchstone

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]
FLOOR = 1e-15  # -300 dB: keeps a zero on the plot


class CurvePlots(QWidget):
    """Two plots that share a horizontal axis, with a list of curves to tick."""

    def __init__(self, x_label: str, left_label: str, right_label: str, parent=None):
        super().__init__(parent)
        self.x = np.array([])
        self.curves: dict[str, np.ndarray] = {}
        self.traces = QListWidget()
        self.traces.itemChanged.connect(self._draw)
        self.left = pg.PlotWidget(background="w")
        self.right = pg.PlotWidget(background="w")
        for plot, label in ((self.left, left_label), (self.right, right_label)):
            plot.setLabel("left", label)
            plot.setLabel("bottom", x_label)
            plot.showGrid(x=True, y=True, alpha=0.3)
        self.right.setXLink(self.left)
        split = QSplitter(Qt.Horizontal)
        for w in (self.traces, self.left, self.right):
            split.addWidget(w)
        split.setSizes([140, 500, 500])
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(0, 0, 0, 0)
        self.box.addWidget(split, 1)

    def shown(self) -> list[str]:
        items = [self.traces.item(i) for i in range(self.traces.count())]
        return [i.text() for i in items if i.checkState() == Qt.Checked]

    def clear(self) -> None:
        """Remove the curves but remember which were ticked."""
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
        for i, (name, y) in enumerate(self.curves.items()):
            if name in shown:
                self._add(name, y, pg.mkPen(COLORS[i % len(COLORS)], width=2))

    def _add(self, name: str, y: np.ndarray, pen) -> None:
        raise NotImplementedError


class ResponsePlots(CurvePlots):
    """Magnitude and phase against frequency."""

    def __init__(self, unit: str, parent=None):
        super().__init__("Frequency (Hz)", f"Magnitude ({unit})", "Phase (deg)", parent)

    def _draw(self, *_args) -> None:
        f = self.x
        log = bool(len(f) > 1 and f[0] > 0 and f[-1] / f[0] >= 10)
        for plot in (self.left, self.right):
            plot.setLogMode(x=log, y=False)
        super()._draw()

    def _add(self, name, y, pen):
        self.left.plot(self.x, 20 * np.log10(np.maximum(np.abs(y), FLOOR)), pen=pen)
        self.right.plot(self.x, np.degrees(np.unwrap(np.angle(y))), pen=pen)


class WaveformPlots(CurvePlots):
    """Voltages and currents against time."""

    def __init__(self, parent=None):
        super().__init__("Time", "Voltage", "Current", parent)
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

    def _add(self, name, y, pen):
        (self.right if name in self.currents else self.left).plot(self.x, y, pen=pen)


def labelled(nets) -> set[str]:
    """The nets the user named, or all of them when none has a name. Those inside subcircuits and ports are left out."""
    outer = {n for n in nets if ":" not in n and "#" not in n}
    return {n for n in outer if not (n[0] == "N" and n[1:].isdigit())} or outer or set(nets)


def op_rows(op: OperatingPoint) -> list[tuple[str, str, float, str]]:
    """(item, quantity, value, unit): nets, then devices, then branch currents."""
    rows = [(net, "Voltage", v, "V") for net, v in op.voltages.items()]
    rows += [(ref, name, v, "A" if name.startswith("I") else "V") for ref, d in op.devices.items() for name, v in d.items()]
    return rows + [(name, "Current", i, "A") for name, i in op.currents.items()]


def readable(value: float, unit: str) -> str:
    if abs(value) < 1e-15:
        return f"0 {unit}"
    text = format_value(float(f"{value:.5g}"))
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
        self.ac = ResponsePlots("dBV")
        self.s = ResponsePlots("dB")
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
            s, dot = results.s, "," if max(results.s.ports) > 9 else ""
            curves = {f"S{a}{dot}{b}": s.values[:, i, j] for j, b in enumerate(s.ports) for i, a in enumerate(s.ports)}
            first = {f"S{a}{dot}{s.ports[0]}" for a in s.ports}
            self.s.show_curves(s.freqs, curves, first)
            done.append("S-parameters: " + ("1 port" if len(s.ports) == 1 else f"{len(s.ports)} ports"))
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
