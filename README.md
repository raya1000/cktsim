# cktsim: circuit simulator

Draw a circuit, press F9, and read the results in the same window. The editor
is [schemcap](https://github.com/WB6TPU/schematic-capture), used as a library.

![A half-wave rectifier in the Schematic tab](docs/rectifier-schematic.png)

![Its waveforms in the Results tab](docs/rectifier.png)

## Download

**Windows:** get the `.zip` file from the
[latest release](https://github.com/raya1000/cktsim/releases/latest), unzip it
and run `cktsim.exe`. Nothing else needs installing. The program is not
signed, so Windows may ask you to confirm.

**Any system with Python 3.11 or later:** get `cktsim_app.py` from the same
page, then:

```bash
python -m pip install PySide6 numpy scipy pyqtgraph
python cktsim_app.py
```

The [user guide](docs/user-guide.md) starts from a blank page.

**From a SPICE netlist:** choose **File > Open SPICE Netlist**, or start the
program with a `.cir` file, and press F9. No schematic is needed. Try
`examples/op_amp_filter.cir`.

## What it does

**What works:** AC analysis, S-parameters, transient analysis, DC sweeps and the DC operating point, for
resistors, capacitors, inductors, potentiometers, switches, controlled switches, crystals,
transformers, coupled inductors, ideal op-amps, controlled and independent
sources, RF ports, transmission lines, stubs, coupled line pairs, single and coupled
microstrip and stripline, microstrip junctions, S-parameter data from Touchstone files, diodes,
bipolar transistors, MOSFETs and JFETs. Other parts can be drawn, and Simulate
names them as not supported yet. The Symbols list shows only the supported
parts; set "Symbols for" to General to see them all. See the [user guide](docs/user-guide.md).

To couple inductors, place **Inductor coupling (K)** from Passives and list the
inductors by name, such as `L1 L2`. Pin 1 of each inductor is the dotted end.

**File > Import Design** adds a `.schx` design from the RF Filter Designer or the Diplexer to the open schematic.

**Tools > Standard Values** rounds all resistors, inductors and capacitors to E96, E48 or E24 values, except those you exempt.

**Tools > Bill of Materials** lists the parts with their values and reference designators, as text to copy or a `.csv` file.

Capacitors and inductors can have ESR, ESL or Q: double-click the part. Blank means an ideal part.
A `.globalq C 200 10Meg` or `.globalq L 50 10Meg` directive gives every capacitor or inductor a Q at one frequency.

## Install from source

Python 3.11 or later and git are required.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cktsim examples/rc_lowpass.schx
```

The analysis is a directive on the schematic, such as `.ac dec 20 10 1Meg` or
`.tran 1u 10m`. Press **S**, click on the schematic and fill in the form;
double-click the directive to change it. Lines typed in the Simulation panel
work too. A source takes part when its AC magnitude is set.
Add an `.op` line to see the DC operating point of a linear circuit too;
circuits with diodes or transistors always show it.

`.dc V1 0 5 0.1` sweeps a source, and `.step R1 1k 10k 1k` repeats the other
analyses for each value of a part. Try `examples/switch_hysteresis.schx`.

In a schematic `2M` is 2 million, the same as `2Meg`, and `2m` is 2 thousandths.
Netlists and model files keep the SPICE meaning, where `M` is milli.

`.param Ra=1k` names a value, and `{Ra}` or `{2*Ra}` uses it as a part's value.

**Blocks.** Draw a circuit, such as an attenuator, and choose **Library > New
Block from Schematic** to make it a part that can be placed again and again,
each copy with its own values. Try `examples/attenuator_values.schx`.

**Attenuators.** Choose **Tools > Attenuator Wizard**, give the attenuation, the
impedance and pi, T or L, and the resistors are placed on the schematic.

**Filters.** Choose **Tools > Filter Wizard** for a Butterworth or Chebyshev LC
filter: lowpass, highpass, bandpass or bandstop, as a pi or a T.

**Transmission lines.** Choose **Tools > Transmission Line Wizard** for
microstrip or stripline, single or coupled. It works out the dimensions from the
impedance or the impedance from the dimensions, and places the line with its
substrate on the schematic.

**S-parameters** appear when the circuit has RF ports, numbered 1, 2 and so on.
They can be shown on a Smith chart or in a table, and saved as a
Touchstone file, with the numbers as dB and angle, magnitude and angle, or real and imaginary part.

**Touchstone data in a circuit.** Place an **S-parameter** part with 1 to 8 ports and
choose its `.sNp` file. It works in AC and transient analysis. Try
`examples/s2p_amplifier.schx` and `examples/s2p_pulse.schx`.

**Resistors, inductors and capacitors from a file.** Double-click one and choose its
`.s1p` or `.s2p` file, such as a maker's, to simulate that in the place of the value. Try
`examples/lowpass_from_files.schx`.

**Markers and cursor.** Move the mouse over a plot to read its curves. Type a
frequency, a time or a level such as `OUT=-3` in the boxes M1 to M6 to place
markers, whose values are listed below the plots.

**Device models.** Diodes and transistors name a model, such as `2N3904`. The
names that schemcap's symbols start with have approximate built-in models in
`cktsim/library/semiconductors.lib`. For design work, list the maker's model
file under Model files in the Simulation panel. `.model` lines are read
(diode, Gummel-Poon, MOSFET level 1 and JFET); VDMOS models are not supported
yet, and `.subckt` models work in netlists only. Everything runs at 27 °C.

## Layout

```
cktsim/core/   equations, parts and analyses (no Qt)
cktsim/library/ symbols added to schemcap's, and default device models
cktsim/ui/     schemcap's window plus the Results tab
tools/         one-file builder and release packaging
tests/         closed-form, ngspice and window tests
```

## Releases

The *Windows app* workflow runs the tests on Windows, builds `cktsim.exe` and
simulates every example with it on each push. Started by hand from the Actions
page with **Draft a release** ticked, it also puts the files on a draft release
with the notes from `docs/release-notes.md`. A draft is visible only to the
repository's owners until someone publishes it.

`cktsim/core/spice.py` turns a netlist into the same `Circuit` that a schematic
gives, so both use the same equations. `cktsim/core/blocks.py` puts a block's
parts in its place before they are worked out.

To add a part, write a stamp function in `cktsim/core/devices.py`.

Checks: `ruff check .` and `pytest -q`. The ngspice tests are skipped when
ngspice is not installed. Users do not need it.

Licensed under the GNU GPL v3 or later.
