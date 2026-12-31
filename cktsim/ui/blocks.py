"""Blocks in the Library menu: making one from the schematic, opening its circuit, and updating those already placed."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)
from schemcap.core.modes import part_type
from schemcap.core.symbols import SymbolDef
from schemcap.ui import userlib
from schemcap.ui.palette import SID_ROLE
from schemcap.ui.render import BACKGROUND, draw_symbol, symbol_bounds

from ..core import block_maker
from ..core.block_maker import SIDES, Choice, Terminal, Value
from ..core.blocks import TYPE, contents, update_placed
from ..core.directives import SOURCES
from ..core.errors import SimulationError
from .common import APP_NAME

PREVIEW = 420, 190


class BlockDialog(QDialog):
    """The block's name, and which nodes are its pins."""

    def __init__(self, choice: Choice, name: str, folder: Path | None = None, parent=None, earlier: dict | None = None):
        """``earlier`` is the netlist entry of the block that this one replaces: the same values are ticked."""
        super().__init__(parent)
        self.setWindowTitle("New Block from Schematic")
        self.choice = choice
        self.folder = folder
        self.data: dict | None = None
        self.terminals = block_maker.terminals(choice)
        self.values = block_maker.values(choice, earlier)

        self.name = QLineEdit(name)
        self.name.setPlaceholderText("such as 10 dB pad")
        what = QLabel(self._what())
        what.setWordWrap(True)
        self.table = QTableWidget(len(self.terminals), 4)
        self.table.setHorizontalHeaderLabels(["Node", "Pin name", "Side", "Connects to"])
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.sides: list[QComboBox] = []
        for row, t in enumerate(self.terminals):
            node = QTableWidgetItem(t.net)
            node.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            node.setCheckState(Qt.Checked if t.used else Qt.Unchecked)
            parts = QTableWidgetItem(t.parts)
            parts.setFlags(Qt.ItemIsEnabled)
            parts.setToolTip(t.parts)
            side = QComboBox()
            for s in SIDES:
                side.addItem(s.capitalize(), s)
            side.setCurrentIndex(SIDES.index(t.side))
            side.currentIndexChanged.connect(self._update)
            self.sides.append(side)
            self.table.setItem(row, 0, node)
            self.table.setItem(row, 1, QTableWidgetItem(t.name))
            self.table.setCellWidget(row, 2, side)
            self.table.setItem(row, 3, parts)
        self.value_table = QTableWidget(len(self.values), 3)
        self.value_table.setHorizontalHeaderLabels(["Value", "Name on the block", "Starts as"])
        self.value_table.verticalHeader().hide()
        self.value_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for row, v in enumerate(self.values):
            for column, text in enumerate((v.label, v.key, f"{v.default} {v.unit}".strip())):
                item = QTableWidgetItem(text)
                item.setFlags(Qt.ItemIsEnabled | (Qt.ItemIsUserCheckable if column == 0 else Qt.NoItemFlags))
                self.value_table.setItem(row, column, item)
            self.value_table.item(row, 0).setCheckState(Qt.Checked if v.used else Qt.Unchecked)
        value_hint = QLabel("Tick the values that each placed copy can change. The others stay as they are in the circuit.")
        value_hint.setWordWrap(True)
        hint = QLabel("Tick the nodes that become pins. Ground is shared with the schematic, so it needs no pin.")
        hint.setWordWrap(True)
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setFixedHeight(PREVIEW[1])
        self.message = QLabel()
        self.message.setTextFormat(Qt.PlainText)
        self.message.setWordWrap(True)
        self.message.setStyleSheet("color: #b3261e;")
        self.message.setMinimumHeight(2 * self.message.fontMetrics().lineSpacing())
        self.buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.create = self.buttons.addButton("Create Block", QDialogButtonBox.AcceptRole)
        self.buttons.button(QDialogButtonBox.Cancel).setAutoDefault(False)
        self.create.setDefault(True)
        self.buttons.accepted.connect(self._create)
        self.buttons.rejected.connect(self.reject)
        top = QFormLayout()
        top.addRow("Block name", self.name)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        for widget in (what, hint, self.table, value_hint, self.value_table, self.preview, self.message, self.buttons):
            lay.addWidget(widget)
        lay.setStretchFactor(self.table, 1)
        lay.setStretchFactor(self.value_table, 1)
        self.resize(640, 720)
        self.name.textChanged.connect(self._update)
        self.table.itemChanged.connect(self._update)
        self._update()

    def _what(self) -> str:
        names = self.choice.names
        text = ("The whole schematic" if self.choice.whole else "The selected parts") + ": " + ", ".join(names[:20])
        text += f" and {len(names) - 20} more." if len(names) > 20 else "."
        if self.choice.whole:
            text += " To use only some of the parts, cancel and select them first."
        if sources := self.choice.of_type(*SOURCES):
            text += f" The sources {', '.join(sources)} will be inside the block." if len(sources) > 1 else \
                f" The source {sources[0]} will be inside the block."
        return text

    def pins(self) -> list[Terminal]:
        """The ticked nodes, as the user named them."""
        return [replace(t, name=self.table.item(row, 1).text().strip(), side=self.sides[row].currentData())
                for row, t in enumerate(self.terminals) if self.table.item(row, 0).checkState() == Qt.Checked]

    def own_values(self) -> list[Value]:
        return [v for row, v in enumerate(self.values) if self.value_table.item(row, 0).checkState() == Qt.Checked]

    def _update(self, *_args) -> None:
        self.message.clear()
        pins = self.pins()
        width, height = PREVIEW
        ratio = self.devicePixelRatioF()
        picture = QPixmap(round(width * ratio), round(height * ratio))
        picture.setDevicePixelRatio(ratio)
        picture.fill(QColor(BACKGROUND))
        if pins:
            sym = SymbolDef.from_dict(block_maker.symbol(" ".join(self.name.text().split()), pins))
            box: QRectF = symbol_bounds(sym).adjusted(-10, -10, 10, 10)
            scale = min(width / box.width(), height / box.height(), 1.6)
            painter = QPainter(picture)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.translate(width / 2, height / 2)
            painter.scale(scale, scale)
            painter.translate(-box.center())
            draw_symbol(painter, sym)
            painter.end()
        self.preview.setPixmap(picture)

    def _create(self) -> None:
        try:
            self.data = block_maker.make(self.choice, self.name.text(), self.pins(), self.folder, self.own_values())
        except SimulationError as exc:
            self.message.setText(str(exc))
        else:
            self.accept()


class Blocks:
    """The block commands of the main window."""

    def __init__(self, window):
        self.window = window
        self.library = window.library
        self.act_new = window._action("New &Block from Schematic…", self.new, "Ctrl+B",
                                      "Make a part from the selected parts, or from the whole schematic")
        self.act_open = window._action("Open Block's &Circuit…", self.open, None, "Show the schematic inside a block")
        self.act_update = window._action("&Update Placed Blocks", self.update, None,
                                         "Change the blocks on the schematic to their newest versions")
        menu = next(m for m in window.menuBar().findChildren(QMenu) if window.act_sym_editor in m.actions())
        after = menu.actions()[menu.actions().index(window.act_sym_editor) + 1]
        menu.insertSeparator(after)
        menu.insertActions(after, [self.act_new, self.act_open, self.act_update])

    def new(self) -> Path | None:
        window = self.window
        window.show_schematic()
        window.directives._apply()  # take in a .param line typed within the last moment
        sch = window.doc.schematic
        parts, wires, _notes = window.scene.selected_ids()
        choice = block_maker.choose(sch, self.library, parts, wires)
        if not choice.parts:
            QMessageBox.information(window, APP_NAME, "Draw the block's circuit first. RF ports and directives do not count: "
                                                      "they stay out of a block.")
            return None
        name = sch.title if choice.whole and sch.title != "Untitled" else ""
        folder = Path(window.doc.path).parent if window.doc.path else None
        sid = self._free_id(block_maker.symbol_id(name))
        old = self.library.get(sid) if sid in self.library else None
        dialog = BlockDialog(choice, name, folder, window, old.netlist if old and part_type(old) == TYPE else None)
        while dialog.exec():
            if path := self._save(dialog.data):
                return path
        return None

    def _free_id(self, sid: str) -> str:
        """The id for a block, which is another one when a part that is not a block has it, such as schemcap's attenuator."""
        while sid in self.library and part_type(self.library.get(sid)) != TYPE:
            sid += "_block"
        return sid

    def _save(self, data: dict) -> Path | None:
        """Write the symbol file and list the block. Returns nothing when the user wants another name."""
        window, sid = self.window, self._free_id(data["id"])
        data["netlist"]["spice"] = data["netlist"]["spice"].removesuffix(data["id"]) + sid
        data["id"] = sid
        folder = userlib.default_symbol_dir()
        if sid in self.library:
            old, path = self.library.get(sid), self.library.paths.get(sid)
            if QMessageBox.question(window, APP_NAME, f"Replace the block {old.name}? Changes made to its symbol are lost.\n\n"
                                    "Blocks already placed stay as they are until you choose Library > Update Placed Blocks.",
                                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return None
            folder = path.parent if path else folder
        path = folder / f"{sid}.json"
        if sid not in self.library and path.exists():
            QMessageBox.warning(window, APP_NAME, f"There is already a file {path}, but no symbol from it is in use. "
                                                  "Give the block another name.")
            return None
        try:
            folder.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(window, APP_NAME, f"Could not save {path}:\n\n{exc}")
            return None
        window.reload_library()
        self._show_in_list(sid)
        window.statusBar().showMessage(f"{data['name']} is under {data['category']} in the Symbols list. Saved as {path}", 15000)
        return path

    def _show_in_list(self, sid: str) -> None:
        palette = self.window.palette
        palette.search.clear()
        for top in (palette.tree.topLevelItem(i) for i in range(palette.tree.topLevelItemCount())):
            for item in (top.child(i) for i in range(top.childCount())):
                if item.data(0, SID_ROLE) == sid:
                    palette.tree.setCurrentItem(item)
                    palette.tree.scrollToItem(item)

    def open(self) -> bool:
        """Open a copy of the circuit inside a block. Making the block again under the same name replaces it."""
        window = self.window
        selected = [window.doc.schematic.components[i].symbol_id for i in window.scene.selected_ids()[0]]
        chosen = next((s for s in selected if part_type(self.library.get(s)) == TYPE), None)
        if chosen is None:
            blocks = sorted((s for s in self.library if part_type(s) == TYPE and not s.is_kept_copy), key=lambda s: s.name.lower())
            if not blocks:
                QMessageBox.information(window, APP_NAME, "There are no blocks yet. Make one with Library > New Block from Schematic.")
                return False
            labels = [f"{s.name}  [{s.id}]" for s in blocks]
            current = window._current_symbol_id()
            start = next((i for i, s in enumerate(blocks) if s.id == current), 0)
            label, ok = QInputDialog.getItem(window, "Open Block's Circuit", "Block:", labels, start, False)
            if not ok:
                return False
            chosen = blocks[labels.index(label)].id
        name, netlist = self.library.get(chosen).name, self.library.get(chosen).netlist
        window.directives._apply()  # what was typed there last belongs to the old drawing
        window.directives._timer.stop()
        if not window._confirm_discard():
            return False
        try:
            sch, _warnings = contents(netlist, self.library)
        except (KeyError, TypeError, ValueError) as exc:
            QMessageBox.critical(window, APP_NAME, f"The circuit in {name} cannot be read:\n\n{exc}")
            return False
        window.doc.replace(sch)
        window._watch_file()
        window.palette.rebuild()
        window.issues.clear()
        QTimer.singleShot(0, window.view.fit_all)
        window.statusBar().showMessage(f"This is a copy of the circuit in {name}. To change the block, edit it and choose "
                                       "Library > New Block from Schematic with the same name.", 15000)
        return True

    def update(self) -> int:
        window = self.window
        window.show_schematic()
        count = window.doc.edit("Update blocks", lambda sch: update_placed(sch, self.library))
        window.statusBar().showMessage(f"{count} block{'s' * (count != 1)} updated. Check that the wires still meet the pins."
                                       if count else "Every placed block is the newest version.", 8000)
        return count
