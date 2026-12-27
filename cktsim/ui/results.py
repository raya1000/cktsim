"""The Results panel: AC response, S-parameters and the operating point."""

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

from ..core.analysis import OperatingPoint, Results
from ..core.errors import SimulationError
from ..core.touchstone import touchstone

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]
FLOOR = 1e-15  # -300 dB: keeps a zero on the plot


class ResponsePlots(QWidget):
    """Magnitude and phase against frequency, with a list of curves to tick."""

    def __init__(self, unit: str, parent=None):
        super().__init__(parent)
        self.freqs = np.array([])
        self.curves: dict[str, np.ndarray] = {}
        self.traces = QListWidget()
        self.traces.itemChanged.connect(self._draw)
        self.magnitude = pg.PlotWidget(background="w")
        self.phase = pg.PlotWidget(background="w")
        for plot, label in ((self.magnitude, f"Magnitude ({unit})"), (self.phase, "Phase (deg)")):
            plot.setLabel("left", label)
            plot.setLabel("bottom", "Frequency (Hz)")
            plot.showGrid(x=True, y=True, alpha=0.3)
        self.phase.setXLink(self.magnitude)
        split = QSplitter(Qt.Horizontal)
        for w in (self.traces, self.magnitude, self.phase):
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

    def show_curves(self, freqs: np.ndarray, curves: dict[str, np.ndarray], first_shown: set[str]) -> None:
        had = {self.traces.item(i).text() for i in range(self.traces.count())}
        chosen = set(self.shown())
        self.freqs, self.curves = freqs, curves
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
        self.magnitude.clear()
        self.phase.clear()
        f = self.freqs
        log = bool(len(f) > 1 and f[0] > 0 and f[-1] / f[0] >= 10)
        for plot in (self.magnitude, self.phase):
            plot.setLogMode(x=log, y=False)
        shown = set(self.shown())
        for i, (name, v) in enumerate(self.curves.items()):
            if name in shown:
                pen = pg.mkPen(COLORS[i % len(COLORS)], width=2)
                self.magnitude.plot(f, 20 * np.log10(np.maximum(np.abs(v), FLOOR)), pen=pen)
                self.phase.plot(f, np.degrees(np.unwrap(np.angle(v))), pen=pen)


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
        for widget, name in ((self.ac, "AC"), (self.s, "S-parameters"), (self.op, "Operating point")):
            self.tabs.addTab(widget, name)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.message)
        lay.addWidget(self.tabs, 1)
        self._set_available()

    def _set_available(self) -> None:
        r = self.results
        have = [r is not None and part is not None for part in ((r.ac, r.s, r.op) if r else (None,) * 3)]
        for i, on in enumerate(have):
            self.tabs.setTabVisible(i, on)
        if any(have) and not have[self.tabs.currentIndex()]:
            self.tabs.setCurrentIndex(have.index(True))

    def show_error(self, text: str) -> None:
        """Clear everything, so old results are never read as the answer for a changed circuit."""
        self.results = None
        self.message.setText(text)
        self.ac.clear()
        self.s.clear()
        self.op.setRowCount(0)
        self._set_available()

    def show_results(self, results: Results, title: str = "") -> None:
        self.results, self.title = results, title
        done = []
        if results.ac:
            volts = results.ac.voltages
            named = {n for n in volts if not (n[0] == "N" and n[1:].isdigit())} or set(volts)
            self.ac.show_curves(results.ac.freqs, volts, named)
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
