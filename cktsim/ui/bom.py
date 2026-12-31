"""Tools > Bill of Materials: the list of parts as text to select, and as a .csv file."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QFont, QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QVBoxLayout,
)
from schemcap.core.model import Schematic

from ..core.bom import as_csv, as_text, bill, table
from ..core.errors import SimulationError
from .common import APP_NAME


class BomDialog(QDialog):
    def __init__(self, sch: Schematic, library, csv_path: Path, parent=None):
        """``csv_path`` is the file name to offer. Raises SimulationError when a block cannot be read."""
        super().__init__(parent)
        self.setWindowTitle("Bill of Materials")
        self.resize(760, 480)
        self.sch, self.library, self.csv_path = sch, library, csv_path
        self.lines: list[list[str]] = []
        self.group = QCheckBox("One row for equal parts")
        self.group.setChecked(True)
        self.everything = QCheckBox("Include sources, RF ports and printed lines")
        self.everything.setToolTip("Also controlled sources, inductor couplings and substrates: what is not bought as a part")
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        mono = QFont("Monospace")
        mono.setStyleHint(QFont.TypeWriter)
        self.text.setFont(mono)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        self.copy_button = buttons.addButton("&Copy All", QDialogButtonBox.ActionRole)
        self.save_button = buttons.addButton("&Save as CSV…", QDialogButtonBox.ActionRole)
        self.copy_button.clicked.connect(lambda: QGuiApplication.clipboard().setText(self.text.toPlainText()))
        self.save_button.clicked.connect(self.save_csv)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        for widget in (self.group, self.everything, self.text, self.summary, buttons):
            layout.addWidget(widget)
        self._update()
        self.group.toggled.connect(self._update)
        self.everything.toggled.connect(self._update)

    def _update(self, *_args) -> None:
        found = bill(self.sch, self.library, self.group.isChecked(), self.everything.isChecked())
        self.lines = table(found.rows, self.group.isChecked())
        self.text.setPlainText(as_text(self.lines) if found.rows else "")
        self.copy_button.setEnabled(bool(found.rows))
        self.save_button.setEnabled(bool(found.rows))
        count = f"{found.count} part{'s' * (found.count != 1)}."
        self.summary.setText(f"{count} Left out: {', '.join(found.left_out)}." if found.left_out else count)

    def save_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Bill of Materials", str(self.csv_path), "CSV files (*.csv);;All files (*)")
        if not path:
            return
        target = Path(path) if Path(path).suffix else Path(path + ".csv")
        if str(target) != path and target.exists() and QMessageBox.question(
                self, APP_NAME, f"{target.name} already exists. Replace it?") != QMessageBox.Yes:
            return
        try:
            target.write_text(as_csv(self.lines), encoding="utf-8-sig", newline="")  # Excel needs the mark to read Ω
        except OSError as exc:
            QMessageBox.critical(self, APP_NAME, f"Could not save {target}:\n\n{exc.strerror or exc}")
            return
        self.csv_path = target


def show_bom(window) -> None:
    window.directives._apply()  # take in a .param line typed within the last moment
    path = window.doc.path
    folder = Path(path).parent if path else Path(window.settings.value("lastDir", str(Path.home())))
    try:
        dialog = BomDialog(window.doc.schematic, window.library, folder / f"{Path(path).stem if path else 'schematic'}-bom.csv", window)
    except SimulationError as exc:
        QMessageBox.critical(window, APP_NAME, str(exc))
        return
    dialog.exec()
    dialog.deleteLater()
