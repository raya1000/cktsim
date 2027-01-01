"""A window for SPICE netlists: the text above, its results below. No schematic is involved."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAction, QCloseEvent, QFont, QKeySequence, QTextCursor
from PySide6.QtWidgets import QFileDialog, QMainWindow, QMessageBox, QPlainTextEdit, QSplitter

from ..core.analysis import simulate
from ..core.errors import Cancelled, SimulationError
from ..core.spice import EXTENSIONS, NetlistError, read_netlist, read_text
from .common import ABOUT, APP_NAME, WINDOW_NAME, Progress
from .results import ResultsPanel

FILE_FILTER = f"SPICE netlists ({' '.join('*' + e for e in EXTENSIONS)});;All files (*)"
_open: set[NetlistWindow] = set()  # Qt does not keep a window alive that only Python refers to


def is_netlist(path: str) -> bool:
    return Path(path).suffix.lower() in EXTENSIONS


def show_netlist(path: str) -> NetlistWindow | None:
    """Open a netlist in a window of its own, or say why it cannot be read."""
    win = NetlistWindow()
    if not win.open_path(path):
        return None
    _open.add(win)
    win.show()
    return win


class NetlistWindow(QMainWindow):
    def __init__(self, path: str | None = None):
        super().__init__()
        self.path: Path | None = None
        self.settings = QSettings("schemcap", "schemcap")  # for the folder last used, shared with the editor
        self._on_disk = ""  # the file's text when it was last read or saved
        self.text = QPlainTextEdit()
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        mono = QFont("Monospace")
        mono.setStyleHint(QFont.TypeWriter)
        self.text.setFont(mono)
        self.results = ResultsPanel()
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.text)
        split.addWidget(self.results)
        split.setSizes([330, 470])
        self.setCentralWidget(split)
        self.resize(1200, 850)
        self._build_actions()
        self.text.cursorPositionChanged.connect(self._show_position)
        self.text.document().modificationChanged.connect(self.setWindowModified)
        self._show("", None)
        if path:
            self.open_path(path)

    def _build_actions(self) -> None:
        def add(menu, text, slot, shortcut=None) -> QAction:
            action = menu.addAction(text)
            action.triggered.connect(lambda _checked=False: slot())
            if shortcut:
                action.setShortcut(QKeySequence(shortcut))
            return action

        menu = self.menuBar().addMenu("&File")
        self.act_open = add(menu, "&Open Netlist…", self.open_file, QKeySequence.Open)
        self.act_save = add(menu, "&Save", self.save_file, QKeySequence.Save)
        self.act_save_as = add(menu, "Save &As…", self.save_file_as, QKeySequence.SaveAs)
        menu.addSeparator()
        add(menu, "&Close", self.close, QKeySequence.Close)
        self.act_simulate = add(self.menuBar().addMenu("Si&mulate"), "&Simulate", self.simulate, "F9")
        add(self.menuBar().addMenu("&Help"), "&About", self.show_about)
        bar = self.addToolBar("Main")
        bar.addActions([self.act_open, self.act_save])
        bar.addSeparator()
        bar.addAction(self.act_simulate)

    def _show(self, text: str, path: Path | None) -> None:
        self.path, self._on_disk = path, text
        self.text.setPlainText(text)
        self.text.document().setModified(False)
        self._name()

    def _name(self) -> None:
        self.setWindowTitle(f"{self.path.name if self.path else 'Untitled'}[*] — {WINDOW_NAME}")
        self._show_position()

    def _show_position(self) -> None:
        self.statusBar().showMessage(f"Line {self.text.textCursor().blockNumber() + 1}")

    # -- files ---------------------------------------------------------------------------
    def open_file(self) -> None:
        if not self._may_discard():
            return
        start = str(self.path.parent) if self.path else self.settings.value("lastDir", str(Path.home()))
        path, _ = QFileDialog.getOpenFileName(self, "Open Netlist", start, FILE_FILTER)
        if path:
            self.open_path(path)

    def open_path(self, path: str) -> bool:
        try:
            text = read_text(Path(path))
        except OSError as exc:
            QMessageBox.critical(self, APP_NAME, f"Could not open {path}:\n\n{exc.strerror or exc}")
            return False
        self._show(text, Path(path))
        self.results.show_error("Press F9 to simulate.")
        self.settings.setValue("lastDir", str(Path(path).parent))
        return True

    def save_file(self) -> bool:
        if self.path is None:
            return self.save_file_as()
        if self._changed_on_disk() is not None:
            answer = QMessageBox.question(self, APP_NAME, f"{self.path.name} was changed by another program. Replace it "
                                          "with the text in this window?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return False
        return self._save_to(self.path)

    def save_file_as(self) -> bool:
        start = self.path or Path(self.settings.value("lastDir", str(Path.home()))) / "untitled.cir"
        path, _ = QFileDialog.getSaveFileName(self, "Save Netlist", str(start), FILE_FILTER)
        if not path:
            return False
        return self._save_to(Path(path))

    def _save_to(self, path: Path) -> bool:
        text = self.text.toPlainText()
        try:
            path.write_text(text, encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(self, APP_NAME, f"Could not save {path}:\n\n{exc.strerror or exc}")
            return False
        self.path, self._on_disk = path, text
        self.text.document().setModified(False)
        self._name()
        return True

    def _changed_on_disk(self) -> str | None:
        """The file's text, if another program has changed it."""
        try:
            text = read_text(self.path) if self.path else self._on_disk
        except OSError:
            return None
        return text if text != self._on_disk else None

    def _may_discard(self) -> bool:
        if not self.text.document().isModified():
            return True
        answer = QMessageBox.question(self, APP_NAME, "Save changes to the netlist?",
                                      QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
        return self.save_file() if answer == QMessageBox.Save else answer == QMessageBox.Discard

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 (Qt name)
        if self._may_discard():
            _open.discard(self)
            event.accept()
        else:
            event.ignore()

    # -- simulation ----------------------------------------------------------------------
    def simulate(self) -> bool:
        """Run the text as it is in the window; it need not be saved."""
        newer = self._changed_on_disk()
        if newer is not None and not self.text.document().isModified():
            self._show(newer, self.path)  # edited in another program
        folder = self.path.parent if self.path else None
        try:
            netlist = read_netlist(self.text.toPlainText(), folder)
            with Progress(self) as progress:
                result = simulate(netlist.circuit, folder, progress, netlist.with_params)
        except (SimulationError, Cancelled) as exc:
            self.results.show_error(str(exc) or "The simulation was stopped.")
            if isinstance(exc, NetlistError) and exc.line:
                self._select_line(exc.line)
            return False
        result.notes[:0] = netlist.notes
        self.results.show_results(result, netlist.circuit.title)
        return True

    def _select_line(self, number: int) -> None:
        cursor = QTextCursor(self.text.document().findBlockByNumber(number - 1))
        cursor.movePosition(QTextCursor.EndOfBlock, QTextCursor.KeepAnchor)
        self.text.setTextCursor(cursor)
        self.text.setFocus()

    def show_about(self) -> None:
        QMessageBox.about(self, f"About {APP_NAME}", ABOUT)
