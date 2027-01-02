The first public release of cktsim, a circuit simulator with a built-in schematic editor. Draw a circuit, press **F9**, and read the results in the same window.

## Download

- **Windows:** `cktsim-VERSION-windows.zip`. Unzip it and run `cktsim.exe`; nothing else needs installing. The program is not signed, so Windows may show "Windows protected your PC". Choose **More info**, then **Run anyway**, if you trust this page.
- **Any system with Python 3.11 or later:** `cktsim_app.py`. Run `python -m pip install PySide6 numpy scipy pyqtgraph` once, then `python cktsim_app.py`.

The zip also has the user guide and sixteen example schematics and four example netlists. Start with `rectifier.schx`.

## What it does

- AC analysis with magnitude and phase plots
- Transient analysis with waveform plots
- DC operating point and DC sweeps
- Parameters (`.param`) and expressions as part values, in schematics and netlists
- Repeated runs with different part values (`.step`)
- Blocks: a circuit made into a part of its own, to place as often as needed, each copy with its own values
- An attenuator wizard: resistor values for a pi, T or L attenuator from its attenuation and impedance, exact or standard 1%, 2% and 5% ones, placed on the schematic
- A filter wizard: Butterworth and Chebyshev LC filters, lowpass, highpass, bandpass or bandstop, as a pi or T, with exact or standard 1%, 2% and 5% values, placed on the schematic
- A transmission line wizard for microstrip and stripline, single and coupled: the dimensions from the impedance or the impedance from the dimensions, the length from the angle or the angle from the length, and the loss, placed on the schematic with its substrate
- Designs from the RF Filter Designer and the Diplexer (`.schx`) added to the open schematic
- Standard 1%, 2% or 5% values for all resistors, inductors and capacitors of a schematic, with exemptions for critical parts
- A bill of materials with part names, values and references, as text to copy or a `.csv` file
- Analysis directives made by filling in a form, and shown on the schematic
- A cursor that reads every curve under the mouse, and six markers set by frequency, time or level
- Plots that zoom with the mouse wheel or the arrow keys
- Node names on the schematic, the same as in the netlist and the results
- SPICE netlists (`.cir`), opened and simulated without a schematic, with subcircuits, parameters and included files
- S-parameters from RF ports, with a Smith chart, a table of values and Touchstone export, both as dB and angle, magnitude and angle, or real and imaginary part
- Resistors, capacitors, inductors, voltage- and current-controlled switches, coupled inductors, transformers, transmission lines, sources, ideal op-amps, diodes, bipolar transistors, MOSFETs and JFETs
- ESR, ESL and Q for capacitors and inductors, and one Q for all capacitors or all inductors of a design
- Microstrip and stripline by their dimensions, single and coupled, with loss, and microstrip junctions: open end, gap, step, bends, tee, cross and radial stub
- S-parameter parts with 1 to 8 ports, from Touchstone files, in every analysis
- Resistors, inductors and capacitors described by a maker's `.s1p` or `.s2p` file
- SPICE `.model` files for diodes and transistors

Results are compared with ngspice, or with formulas, in the automatic tests.

## Known limits

- VDMOS models are not supported, which rules out many makers' power MOSFET files. `.subckt` models work in netlists only.
- Netlists cannot use behavioral sources yet.
- The built-in device models are approximate. Use the maker's model file for design work.
- Transmission lines are lossless, except microstrip and stripline in AC analysis, and op-amps are ideal.
- There is no noise analysis.
- Sources in a schematic have no AC phase setting.
- Transient analysis of circuits with many transistors is slow.

## License

GNU GPL, version 3 or later. The source code is in the archives below; `cktsim_app.py` contains the complete source of both cktsim and its editor, schemcap. `THIRD-PARTY-LICENSES.txt` in the zip covers the libraries inside `cktsim.exe`.
