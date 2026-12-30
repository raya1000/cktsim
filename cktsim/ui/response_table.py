"""The table of simulated values in the S-parameters tab."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtWidgets import QTableView


class Column(NamedTuple):
    heading: str
    values: np.ndarray
    spec: str  # how to write a value, such as ".3f"


def frequency_texts(freqs: np.ndarray) -> list[str]:
    """Each frequency with its unit, and digits enough to tell it from the next one."""
    steps = np.abs(np.diff(freqs))
    steps = steps[steps > 0]
    finest = steps.min() / np.abs(freqs).max() if len(steps) else 1
    digits = int(np.clip(2 - np.floor(np.log10(finest)), 6, 12))
    texts = []
    for f in freqs:
        scale, unit = next(((s, u) for s, u in ((1e9, "GHz"), (1e6, "MHz"), (1e3, "kHz")) if f >= s * (1 - 1e-12)), (1, "Hz"))
        texts.append(f"{f / scale:.{digits}g} {unit}")
    return texts


class ResponseModel(QAbstractTableModel):
    """A row for each frequency. Texts are made as they come into view, so a long sweep costs nothing."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows: list[str] = []
        self.columns: list[Column] = []

    def fill(self, rows: list[str], columns: list[Column]) -> None:
        self.beginResetModel()
        self.rows, self.columns = rows, columns
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:  # noqa: N802, B008 (Qt name and signature)
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()) -> int:  # noqa: N802, B008 (Qt name and signature)
        return 0 if parent.isValid() else len(self.columns)

    def data(self, index, role=Qt.DisplayRole):
        if role == Qt.DisplayRole:
            column = self.columns[index.column()]
            return format(float(column.values[index.row()]), "z" + column.spec)
        return int(Qt.AlignRight | Qt.AlignVCenter) if role == Qt.TextAlignmentRole else None

    def headerData(self, section, orientation, role=Qt.DisplayRole):  # noqa: N802 (Qt name)
        if role == Qt.DisplayRole:
            return self.columns[section].heading if orientation == Qt.Horizontal else self.rows[section]
        if role == Qt.TextAlignmentRole and orientation == Qt.Vertical:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        return None


class ResponseTable(QTableView):
    """The frequencies are the row headings, so they stay in view while the columns scroll sideways."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.values = ResponseModel(self)
        self.setModel(self.values)
        self.setAlternatingRowColors(True)
        self.verticalHeader().setDefaultSectionSize(22)

    def show_columns(self, freqs: np.ndarray, columns: list[Column]) -> None:
        self.values.fill(frequency_texts(freqs) if columns else [], columns)
        self.resizeColumnsToContents()
