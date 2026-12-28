# Circuit simulator (working name: cktsim)

Draw a circuit, press F9, and read the results in the same window. The editor
is [schemcap](https://github.com/WB6TPU/schematic-capture), used as a library.

**What works:** AC analysis, S-parameters, transient analysis and the DC operating point, for
resistors, capacitors, inductors, potentiometers, switches, crystals,
transformers, coupled inductors, ideal op-amps, controlled and independent
sources, RF ports, transmission lines, stubs, coupled line pairs, diodes,
bipolar transistors, MOSFETs and JFETs. Other parts can be drawn, and Simulate
names them as not supported yet. See the [user guide](docs/user-guide.md).

To couple inductors, place **Inductor coupling (K)** from Passives and list the
inductors by name, such as `L1 L2`. Pin 1 of each inductor is the dotted end.

## Windows program

The *Windows app* workflow on GitHub runs the tests on Windows, builds
`cktsim.exe`, simulates every example with it, and keeps it as the
`cktsim-windows` download on the workflow run's page. It needs no Python.

## Run the one-file copy

[`dist/cktsim_app.py`](dist/cktsim_app.py) is the whole program in one file.
With Python 3.11 or later:

```bash
python -m pip install PySide6 numpy scipy pyqtgraph
python cktsim_app.py
```

## Install from source

Python 3.11 or later and git are required.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cktsim examples/rc_lowpass.schx
```

The analysis is a line in the Simulation panel, such as `.ac dec 20 10 1Meg`
or `.tran 1u 10m`. A source takes part when its AC magnitude is set.
Add an `.op` line to see the DC operating point of a linear circuit too;
circuits with diodes or transistors always show it.

**S-parameters** appear when the circuit has RF ports, numbered 1, 2 and so on.
They can be saved as a Touchstone file.

**Device models.** Diodes and transistors name a model, such as `2N3904`. The
names that schemcap's symbols start with have approximate built-in models in
`cktsim/library/semiconductors.lib`. For design work, list the maker's model
file under Model files in the Simulation panel. `.model` lines are read
(diode, Gummel-Poon, MOSFET level 1 and JFET); `.subckt` and VDMOS models are
not supported yet. Everything runs at 27 °C.

## Layout

```
cktsim/core/   equations, parts and analyses (no Qt)
cktsim/library/ symbols added to schemcap's, and default device models
cktsim/ui/     schemcap's window plus the Results panel
tools/         one-file builder
tests/         closed-form, ngspice and window tests
```

To add a part, write a stamp function in `cktsim/core/devices.py`.

Checks: `ruff check .` and `pytest -q`. The ngspice tests are skipped when
ngspice is not installed. Users do not need it.

Licensed under the GNU GPL v3 or later.
