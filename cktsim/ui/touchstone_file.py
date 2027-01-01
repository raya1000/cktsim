"""A button that chooses the Touchstone file of an S-parameter part, resistor, capacitor or inductor, under the part's file name in its properties."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QFileDialog, QPushButton
from schemcap.core.modes import part_type
from schemcap.ui.properties import PropertyPanel

from ..core.devices import PARTS, capacitor, inductor, resistor, s_parameter_part


def file_setting(path: str, schematic: str | None) -> str:
    """Relative to the schematic's folder when it is in there, so that the two can move together."""
    chosen = Path(path)
    folder = Path(schematic).resolve().parent if schematic else None
    if folder and chosen.resolve().is_relative_to(folder):
        chosen = chosen.resolve().relative_to(folder)
    return chosen.as_posix()


def add_file_button(panel: PropertyPanel, settings) -> None:
    """For the Properties panel, and for the window that a double-click on a part opens."""
    def choose(*ports: int) -> None:
        schematic = panel.doc.path
        start = Path(schematic).parent if schematic else Path(settings.value("lastDir", str(Path.home())))
        now = start / panel._fields["file"].text().strip()
        path, _ = QFileDialog.getOpenFileName(panel, "Choose Touchstone File", str(now if now.is_file() else start),
                                              f"Touchstone, {' or '.join(map(str, ports))} port{'s' * (ports != (1,))} "
                                              f"({' '.join(f'*.s{n}p *.S{n}P' for n in ports)} *.ts);;All files (*)")
        if path:
            panel._apply("file", file_setting(path, schematic))
            panel._refresh_values()

    def add() -> None:
        part = panel.doc.schematic.components.get(panel.comp_ids[0]) if panel.comp_ids else None
        if part is None or "file" not in panel._fields:
            return
        symbol = panel.doc.library.get(part.symbol_id)
        known = PARTS.get(part_type(symbol))
        if known is not None and known.stamp is s_parameter_part:
            ports = (len(symbol.pins) - 1,)
        elif known is not None and known.stamp in (resistor, capacitor, inductor):
            ports = (1, 2)
        else:
            return
        button = QPushButton("Choose File…")
        button.setAutoDefault(False)  # Enter in a box must not press it
        button.clicked.connect(lambda: choose(*ports))
        row, _role = panel.form.getWidgetPosition(panel._fields["file"])
        panel.form.insertRow(row + 1, "", button)

    rebuild = panel._rebuild

    def rebuilt() -> None:
        rebuild()
        add()

    panel._rebuild = rebuilt
    add()
