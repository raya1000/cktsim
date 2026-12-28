"""Start the simulator: ``python -m cktsim [file.schx or file.cir]``. A SPICE netlist opens in its own window.

``python -m cktsim --self-test file report.txt`` simulates a file without
showing a window and writes "ok" or what went wrong. The Windows build uses it,
because a windowed program has no console to print to.
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    if len(argv) == 4 and argv[1] == "--self-test":
        return _self_test(argv[2], argv[3])
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from schemcap.ui.userlib import load_library

    from .ui.main_window import SimulatorWindow
    from .ui.netlist_window import is_netlist, show_netlist

    app = QApplication(argv)
    app.setApplicationName("cktsim")
    app.setOrganizationName("cktsim")
    if len(argv) > 1 and is_netlist(argv[1]):
        return app.exec() if show_netlist(argv[1]) else 1
    # the symbol folders are shared with schemcap, so custom symbols show up here too
    library = load_library(QSettings("schemcap", "schemcap"))
    win = SimulatorWindow(library, argv[1] if len(argv) > 1 else None)
    win.show()
    return app.exec()


def _self_test(file: str, report: str) -> int:
    import faulthandler
    import os
    import traceback

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    stuck = open(report, "w", encoding="utf-8")  # noqa: SIM115 (stays open to say where it got stuck)
    faulthandler.enable(stuck)
    faulthandler.dump_traceback_later(60, exit=True, file=stuck)
    try:
        from PySide6.QtWidgets import QApplication
        from schemcap.core.symbols import load_builtin_library

        from .ui.main_window import SimulatorWindow
        from .ui.netlist_window import NetlistWindow, is_netlist

        app = QApplication([])
        win = NetlistWindow(file) if is_netlist(file) else SimulatorWindow(load_builtin_library(), file, offer_recovery=False)
        text = "ok" if win.simulate() else win.results.message.text()
        win.grab()  # draws the plots
        app.processEvents()
    except Exception:  # noqa: BLE001 (whatever it was, the report must say so)
        text = traceback.format_exc()
    faulthandler.cancel_dump_traceback_later()
    faulthandler.disable()
    stuck.close()
    with open(report, "w", encoding="utf-8") as fh:
        fh.write(text)
    return 0 if text == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
