# Circuit simulator (working name: cktsim)

Draw a circuit, press F9, and read the results in the same window. The editor
is [schemcap](https://github.com/WB6TPU/schematic-capture), used as a library.

**Status: AC analysis of linear circuits.** Supported parts: resistors,
capacitors, inductors, potentiometers, switches, crystals, transformers,
coupled inductors, ideal op-amps, controlled and independent sources, RF ports,
transmission lines, stubs and coupled line pairs. Other parts can be drawn, and
Simulate names them as not supported yet.

To couple inductors, place **Inductor coupling (K)** from Passives and list the
inductors by name, such as `L1 L2`. Pin 1 of each inductor is the dotted end.

## Install and run

Python 3.11 or later and git are required.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cktsim examples/rc_lowpass.schx
```

The analysis is the `.ac` line in the Simulation panel, such as
`.ac dec 20 10 1Meg`. A source takes part when its AC magnitude is set.

## Layout

```
cktsim/core/   equations, parts and analyses (no Qt)
cktsim/library/ symbols added to schemcap's library
cktsim/ui/     schemcap's window plus the Results panel
tests/         closed-form, ngspice and window tests
```

To add a part, write a stamp function in `cktsim/core/devices.py`.

Checks: `ruff check .` and `pytest -q`. The ngspice tests are skipped when
ngspice is not installed. Users do not need it.

Licensed under the GNU GPL v3 or later.
