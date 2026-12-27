# Notes for Claude

- `cktsim/core` has no Qt; `cktsim/ui` extends schemcap's window. The editor is
  the schemcap package pinned in `pyproject.toml`; do not copy its code here.
- To add a part, write a stamp function in `cktsim/core/devices.py`. Test it
  against ngspice, or against a formula when it has no SPICE line.
- With every delivery, raise `__version__` and `__date__` in
  `cktsim/__init__.py`, run `python tools/build_single_file.py`, commit
  `dist/cktsim_app.py`, and give that file to the user.
- New data files go in `cktsim/library/` and are read through
  `cktsim.library.data_files`, so the one-file build carries them.
- Checks: `ruff check .` and `pytest -q` (ngspice tests need ngspice installed).
