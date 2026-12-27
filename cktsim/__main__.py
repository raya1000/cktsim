"""Start the simulator: ``python -m cktsim [file.schx]``."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from schemcap.ui.userlib import load_library

    from .ui.main_window import SimulatorWindow

    app = QApplication(argv)
    app.setApplicationName("cktsim")
    app.setOrganizationName("cktsim")
    # the symbol folders are shared with schemcap, so custom symbols show up here too
    library = load_library(QSettings("schemcap", "schemcap"))
    win = SimulatorWindow(library, argv[1] if len(argv) > 1 else None)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
