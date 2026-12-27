"""The Results panel: magnitude and phase of the chosen nets against frequency."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QListWidget, QListWidgetItem, QSplitter, QVBoxLayout, QWidget

from ..core.analysis import ACResult

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]
FLOOR = 1e-15  # -300 dB: keeps a zero voltage on the plot


class ResultsPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.result: ACResult | None = None
        self.message = QLabel("Press F9 to simulate.")
        self.message.setWordWrap(True)
        self.traces = QListWidget()
        self.traces.itemChanged.connect(self._draw)
        self.magnitude = pg.PlotWidget(background="w")
        self.phase = pg.PlotWidget(background="w")
        for plot, label, unit in ((self.magnitude, "Magnitude", "dBV"), (self.phase, "Phase", "deg")):
            plot.setLabel("left", f"{label} ({unit})")
            plot.setLabel("bottom", "Frequency (Hz)")
            plot.showGrid(x=True, y=True, alpha=0.3)
        self.phase.setXLink(self.magnitude)
        split = QSplitter(Qt.Horizontal)
        for w in (self.traces, self.magnitude, self.phase):
            split.addWidget(w)
        split.setSizes([140, 500, 500])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.message)
        lay.addWidget(split, 1)

    def shown(self) -> list[str]:
        items = [self.traces.item(i) for i in range(self.traces.count())]
        return [i.text() for i in items if i.checkState() == Qt.Checked]

    def show_error(self, text: str) -> None:
        """Clear the plots, so old curves are never read as the answer for a changed circuit."""
        self.result = None
        self.message.setText(text)
        self._draw()

    def show_result(self, result: ACResult) -> None:
        had = {self.traces.item(i).text() for i in range(self.traces.count())}
        chosen = set(self.shown())
        self.result = result
        self.message.setText(f"AC analysis: {len(result.freqs)} frequencies")
        named = {n for n in result.voltages if not (n[0] == "N" and n[1:].isdigit())} or set(result.voltages)
        self.traces.blockSignals(True)
        self.traces.clear()
        for i, net in enumerate(result.voltages):
            item = QListWidgetItem(net)
            item.setForeground(pg.mkColor(COLORS[i % len(COLORS)]))
            on = net in chosen if net in had else net in named
            item.setCheckState(Qt.Checked if on else Qt.Unchecked)
            self.traces.addItem(item)
        self.traces.blockSignals(False)
        self._draw()

    def _draw(self, *_args) -> None:
        self.magnitude.clear()
        self.phase.clear()
        if self.result is None:
            return
        freqs = self.result.freqs
        log = len(freqs) > 1 and freqs[0] > 0 and freqs[-1] / freqs[0] >= 10
        for plot in (self.magnitude, self.phase):
            plot.setLogMode(x=bool(log), y=False)
        shown = set(self.shown())
        for i, (net, v) in enumerate(self.result.voltages.items()):
            if net in shown:
                pen = pg.mkPen(COLORS[i % len(COLORS)], width=2)
                self.magnitude.plot(freqs, 20 * np.log10(np.maximum(np.abs(v), FLOOR)), pen=pen)
                self.phase.plot(freqs, np.degrees(np.unwrap(np.angle(v))), pen=pen)
