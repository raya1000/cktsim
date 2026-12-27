"""The one-file build runs with neither package importable from disk."""

import subprocess
import sys
from pathlib import Path

import build_single_file
import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    return build_single_file.build(tmp_path_factory.mktemp("dist") / "cktsim_app.py")


def run(code, cwd):
    return subprocess.run([sys.executable, "-c", code], cwd=cwd, capture_output=True, text=True, timeout=60)


def test_simulates_a_transistor_circuit(bundle, tmp_path):
    out = run(f"""
import os, runpy, sys
os.environ["QT_QPA_PLATFORM"] = "offscreen"
ns = runpy.run_path({str(bundle)!r}, run_name="bundle")
ns["_install"]()
from PySide6.QtWidgets import QApplication
app = QApplication([])
from schemcap.core.symbols import load_builtin_library
from cktsim.ui.main_window import SimulatorWindow
win = SimulatorWindow(load_builtin_library(), {str(ROOT / "examples" / "common_emitter.schx")!r}, offer_recovery=False)
assert win.simulate(), win.results.message.text()
assert "coupling" in win.library
for name, module in list(sys.modules.items()):
    if name.split(".")[0] in ("schemcap", "cktsim"):
        assert module.__file__.startswith({str(bundle)!r}), (name, module.__file__)
print("simulated")
""", tmp_path)
    assert out.stdout.strip() == "simulated", out.stderr


def test_missing_libraries_are_named(bundle, tmp_path):
    out = run(f"""
import runpy, sys
sys.modules["scipy"] = None
sys.exit(runpy.run_path({str(bundle)!r}, run_name="bundle")["main"](["cktsim_app.py"]))
""", tmp_path)
    assert out.returncode == 1 and "pip install scipy" in out.stderr and "Traceback" not in out.stderr


def test_committed_copy_is_current():
    assert build_single_file.is_current(), "run python tools/build_single_file.py and commit dist/cktsim_app.py"
