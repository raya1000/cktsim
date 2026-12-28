# cktsim user guide

Draw a circuit, say what to simulate, and press **F9**.

## Start the program

- **Windows program:** double-click `cktsim.exe`. Nothing else needs installing. The first start can take several seconds. The program is not signed, so Windows may show a "Windows protected your PC" message; choose **More info**, then **Run anyway**, if you trust where the file came from.
- **One Python file:** with Python 3.11 or later, run `python -m pip install PySide6 numpy scipy pyqtgraph` once, then `python cktsim_app.py`.

## Draw a circuit

1. Click a part in the **Symbols** list, then click on the canvas. Press **R** to rotate, **Esc** to stop placing.
2. Press **W**, or click a pin, to draw a wire.
3. Double-click a part to change its values. `4.7k`, `100n` and `2.2Meg` all work. As in SPICE, `m` is milli and `Meg` is mega.
4. Place at least one ground (**G**).
5. Place net labels (**L**) on the points you care about. Labelled nets are plotted first.

The list shows the parts cktsim can simulate. To draw with every symbol, set **Symbols for**, above the list, to **General**. Run Checks (**F7**) and **F9** then still work, and **F9** names any part it cannot simulate.

## Say what to simulate

Type one or more of these lines in the **Simulation** panel:

| Line | What it does |
| --- | --- |
| `.ac dec 20 10 1Meg` | Frequency response, 20 points per decade from 10 Hz to 1 MHz. `oct` and `lin` also work. |
| `.tran 1u 10m` | Waveforms from 0 to 10 ms. The first number does not set the time step, which is chosen for accuracy. |
| `.tran 1u 10m 5m 2u` | The same, showing results from 5 ms on, with time steps no longer than 2 µs. |
| `.tran 1u 10m uic` | Starts from the initial values typed on capacitors and inductors instead of the DC operating point. |
| `.op` | DC operating point. Circuits with diodes or transistors show it with `.ac` as well. |

### Which source settings are used

| Analysis | Sine source | Pulse and points sources | DC sources |
| --- | --- | --- | --- |
| `.ac` | AC magnitude | Zero | AC magnitude, blank for zero |
| `.op`, and the bias for `.ac` | Offset | First value | Value |
| `.tran` | Offset, amplitude, frequency, phase | The full waveform | Value |

In `.tran`, an RF port acts as a resistor of its impedance.

A new RF port takes its port number from its reference, so P3 is port 3. The number follows when the reference changes, unless you have typed a different one.

## Read the results

- **Transient:** tick the curves to show. Voltages and currents get a plot each. A source's current is positive when it flows into its + pin.
- **AC:** magnitude in dB relative to 1 V, and phase.
- **S-parameters:** shown when the circuit has RF ports numbered 1, 2 and so on, with an `.ac` line. **Save Touchstone File** writes an `.sNp` file.
- **Operating point:** every DC voltage, and each device's bias.

Drag to pan a plot, use the wheel to zoom, and right-click for more, including export.

## Special parts

- **Coupled inductors:** place **Inductor coupling (K)** from Passives and name the inductors, such as `L1 L2`. Pin 1 of each inductor is the dotted end.
- **Diodes and transistors:** each names a model, such as `2N3904`. The built-in models are approximate. For design work, get the maker's SPICE model file and list it under **Model files** in the Simulation panel; its folder is taken from where the schematic is saved.

- **Your own symbols:** a copy of a built-in part, made from the **Library** menu, simulates as that part. For another symbol, open the symbol editor's SPICE tab and type a part such as `resistor` under **Simulate as**. The pins must have the same numbers as that part's.

## Limits

- `.model` lines for diodes, bipolar transistors, level 1 MOSFETs and JFETs are read. `.subckt` and VDMOS models are not, which rules out many makers' power MOSFET files.
- Op-amps are ideal: no bandwidth, supply or slew limit.
- Transmission lines are lossless.
- Everything is at 27 °C. There is no noise analysis.
- Sources have no AC phase setting.

## When it does not work

| Message | What to do |
| --- | --- |
| These nets have no path to ground | Connect them, or for an isolated transformer winding, ground one end or add a large resistor to ground. |
| These nets have no DC path to ground | A net is reached only through capacitors. Add a large resistor to ground. |
| Could not find a DC operating point | Check the supplies and the bias, and that op-amps have negative feedback. |
| The transient analysis got stuck | Add a small capacitance or resistance where something switches instantly. |

## License

cktsim is free software under the GNU GPL, version 3 or later. If you pass the program on, the people you give it to are entitled to its source code.
