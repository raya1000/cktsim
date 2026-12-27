"""Run a circuit in ngspice, as the reference for the tests."""

import re
import shutil
import subprocess

import numpy as np
import pytest
from schemcap.core.writers import get_writer

from cktsim.library import FOLDER

MODELS = FOLDER / "semiconductors.lib"
needs_ngspice = pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")


def _run(circuit, folder, commands: str, edit, options: str = "reltol=1e-7 vntol=1e-10 abstol=1e-15") -> None:
    deck = edit(get_writer("spice").write(circuit))
    preamble = f'.include "{MODELS}"\n.options {options}\n'
    deck = re.sub(r"\.end\n$", lambda _m: f"{preamble}.control\nset wr_singlescale\nset numdgt=12\n{commands}\n.endc\n.end\n", deck)
    path = folder / "t.cir"
    path.write_text(deck)
    done = subprocess.run(["ngspice", "-b", str(path)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr


def _nets(circuit) -> list[str]:
    return sorted(n for n in circuit.nets if n != "0")


def ac(circuit, folder, edit=lambda deck: deck):
    """Frequencies, and the complex voltage of every net."""
    nets, out = _nets(circuit), folder / "ac.txt"
    _run(circuit, folder, f"run\nwrdata {out} {' '.join(f'v({n})' for n in nets)}", edit)
    data = np.loadtxt(out)
    return data[:, 0], {n: data[:, 1 + 2 * i] + 1j * data[:, 2 + 2 * i] for i, n in enumerate(nets)}


def op(circuit, folder, edit=lambda deck: deck):
    """The DC voltage of every net."""
    nets, out = _nets(circuit), folder / "op.txt"
    _run(circuit, folder, f"op\nwrdata {out} {' '.join(f'v({n})' for n in nets)}", edit)
    data = np.atleast_2d(np.loadtxt(out))
    return {n: data[0, 1 + i] for i, n in enumerate(nets)}


def tran(circuit, folder, edit=lambda deck: deck):
    """Times, and the voltage of every net. Give .tran a short maximum step: this is the reference."""
    nets, out = _nets(circuit), folder / "tran.txt"
    _run(circuit, folder, f"run\nwrdata {out} {' '.join(f'v({n})' for n in nets)}", edit, "reltol=1e-5 vntol=1e-8 abstol=1e-11")
    data = np.loadtxt(out)
    return data[:, 0], {n: data[:, 1 + i] for i, n in enumerate(nets)}
