# cktsim user guide

Draw a circuit, say what to simulate, and press **F9**.

## Start the program

- **Windows program:** double-click `cktsim.exe`. Nothing else needs installing. The first start can take several seconds. The program is not signed, so Windows may show a "Windows protected your PC" message; choose **More info**, then **Run anyway**, if you trust where the file came from.
- **One Python file:** with Python 3.11 or later, run `python -m pip install PySide6 numpy scipy pyqtgraph` once, then `python cktsim_app.py`.

The title bar shows the revision number after the program's name. **Help > About** also gives its date.

## Draw a circuit

1. Click a part in the **Symbols** list, then click on the canvas. Press **R** to rotate, **Esc** to stop placing.
2. Press **W**, or click a pin, to draw a wire.
3. Double-click a part to change its values. `4.7k`, `100n` and `2.2M` all work. `M` and `Meg` are both mega, and `m` is milli.
4. Place at least one ground (**G**).
5. Place net labels (**L**) on the points you care about. Labelled nets are plotted first.

The list shows the parts cktsim can simulate. To draw with every symbol, set **Symbols for**, above the list, to **General**. Run Checks (**F7**) and **F9** then still work, and **F9** names any part it cannot simulate.

### Capital M

In a schematic, and in the marker boxes, `2M` is the same as `2Meg`: two million. `2m` is two thousandths. This holds for part values, expressions and the lines in the Simulation panel.

- **Netlists and model files** keep the SPICE meaning: `M` and `m` are both milli, and mega is `Meg`. So do `.model` lines in the Simulation panel, which often come from a maker's file.
- **Show or export a netlist**, and `M` is written as `Meg`, so other programs read the same value.
- **Schematics from version 0.10 or earlier** that have a capital `M` for milli now give mega. Change it to `m`.

### Show node names

Press **N**, or choose **View > Node Names**, to show the name of every node in purple on the schematic. These are the names in the netlist (**F8**) and in the results, such as `N001`. Press **N** again to hide them.

- A node whose net label already shows its name gets no second one. Ground symbols are node `0`.
- When a node has two different labels, the netlist uses one of them, and that name is shown in purple.
- cktsim numbers the nodes without a label from top to bottom, so a number can change when you edit the drawing. Give a node a net label to keep its name.
- Exported images include the names while they are shown. The choice is remembered.

## Say what to simulate

Place one or more **analysis directives** on the schematic. You do not need to know their syntax.

1. Press **S**, or click **Analysis Directive** in the toolbar, then click on the schematic. The symbol is also in the **Symbols** list, under Analysis.
2. Choose the directive from the list and fill in its fields. The line they make is shown below the fields, with what is still missing.
3. Click **Generate Directive**. The line appears on the schematic.

- **Double-click** a directive to change it. The form opens with its values.
- Directives can be moved, copied, deleted and undone like parts. They are saved in the file and are in exported images and netlists.
- A field for a source, part, parameter or model lists those in your schematic. You can also type a name.
- Every field for a number takes an expression in braces, such as `{5*Ra*1u}`.
- For a line that has no form, choose **Type the line yourself**.

You can still type lines in the **Simulation** panel. They work together with those on the schematic, so do not give the same analysis in both. **Move These Lines to Schematic** turns the typed lines into symbols below the drawing.

These are the lines and what they do:

| Line | What it does |
| --- | --- |
| `.ac dec 20 10 1Meg` | Frequency response, 20 points per decade from 10 Hz to 1 MHz. `oct` and `lin` also work. |
| `.tran 1u 10m` | Waveforms from 0 to 10 ms. The first number does not set the time step, which is chosen for accuracy. |
| `.tran 1u 10m 5m 2u` | The same, showing results from 5 ms on, with time steps no longer than 2 µs. |
| `.tran 1u 10m uic` | Starts from the initial values typed on capacitors and inductors instead of the DC operating point. |
| `.dc V1 0 5 0.1` | Sweeps the DC value of source V1 from 0 to 5 V in steps of 0.1 V. |
| `.dc V1 0 5 0.1 I1 10u 50u 10u` | The same, with a curve for each value of a second source, such as the curves of a transistor. |
| `.op` | DC operating point. Circuits with diodes or transistors show it with `.ac` as well. |

### Repeat with different values

A `.step` line repeats every analysis for each value of a part:

| Line | What it does |
| --- | --- |
| `.step R1 1k 10k 1k` | R1 from 1k to 10k in steps of 1k. |
| `.step R1 list 1k 3k 10k` | R1 at these values. |
| `.step dec C1 1n 1u 3` | C1 from 1 nF to 1 µF, with three values per decade. `oct` also works. |
| `.step V1 0 5 1` | The DC value of a source. |
| `.step TL1.z0 list 50 75` | One setting of a part that has several. When the setting is missing, the message lists those you can use. |
| `.step 2N3904(BF) list 100 300` | A model's parameter, for every part that uses the model. |
| `.step param Ra list 1k 2k 5k` | A parameter, described below. |

Two `.step` lines give every combination. At most 200 runs are possible.

### Use a parameter as a part's value

A `.param` line gives a value a name. Type the name in braces wherever a part takes a number:

| Where | What to type |
| --- | --- |
| A directive | `.param Ra=1k` |
| R1's value | `{Ra}` |
| Another part's value | `{2*Ra}` or `{1/(2*pi*Ra*1u)}` |

- The `=` is required. Without it, cktsim says which parameter lacks it.
- One line can hold several: `.param Ra=1k Rb={2*Ra}`. Capital and small letters are the same.
- The braces also work in analysis lines, such as `.tran 1u {5*Ra*1u}`, and in `.model` lines.
- With `.step param Ra ...`, the `.param` line for Ra can be left out.
- Netlists use parameters in the same way.

### Which source settings are used

| Analysis | Sine source | Pulse and points sources | DC sources |
| --- | --- | --- | --- |
| `.ac` | AC magnitude | Zero | AC magnitude, blank for zero |
| `.op`, and the bias for `.ac` | Offset | First value | Value |
| `.dc` | The swept value, or the same as `.op` when it is not swept | The same | The same |
| `.tran` | Offset, amplitude, frequency, phase | The full waveform | Value |

In `.tran`, an RF port acts as a resistor of its impedance.

A new RF port takes its port number from its reference, so P3 is port 3. The number follows when the reference changes, unless you have typed a different one.

## Simulate a SPICE netlist instead

A netlist (`.cir`, `.net`, `.sp` and similar) can be simulated without a schematic.

1. Choose **File > Open SPICE Netlist** (Ctrl+Shift+O), or start the program with the file: `python cktsim_app.py circuit.cir`. It opens in a window of its own, with the text above and the results below.
2. Press **F9**. You can edit the text and press **F9** again without saving. If you edit the file in another program, **F9** picks up the new version.

When something cannot be read, the message names the line and the window selects it. Nothing that would change the circuit is skipped silently.

| In the netlist | What is read |
| --- | --- |
| Parts | R, C, L, K, V, I, E, F, G, H, D, Q, J, M, T, S and W (switches), and X (subcircuits, also nested, with parameters) |
| Sources | DC, AC with phase, SIN, PULSE, PWL, EXP and SFFM |
| Analyses | `.ac`, `.dc`, `.tran` and `.op`, also when they stand in a `.control` section |
| S-parameters | Voltage sources with `portnum 1 z0 50`, and an `.ac` or `.sp` line |
| Other lines | `.step`, `.globalq`, `.model`, `.param` and `{expressions}`, `.subckt`, `.include`, `.lib`, `.global`, and `.ic` together with `uic` |

- The first line is always the title, as in SPICE. cktsim warns when it looks like a part.
- The part R1 inside X2 is shown as `X2:R1`, and its node 5 as `X2:5`. Curves inside subcircuits start unticked.
- Included files are looked up from the folder of the file that names them.
- A model that the netlist does not define is taken from cktsim's approximate ones, if it is there, and the results say so.
- SFFM is read as in SPICE3: offset, amplitude, carrier frequency, modulation index, signal frequency. Recent ngspice versions swap the two frequencies.
- `M` is milli, in capitals too, as in every SPICE. Write `Meg` for mega.
- `4k7` is read as 4.7k, as in LTspice. ngspice reads it as 4k.
- Not supported yet: `.noise`, `.measure`, temperature sweeps, behavioral sources (B, and E or G with a formula or table), and digital parts.

**Export SPICE netlist** in the Netlist menu writes a schematic as a `.cir` file, which can be opened this way. Its RF ports are recognized and give S-parameters. The file does not hold port numbers, so P2 becomes port 2 even if you had typed a different number.

## Read the results

The window has two tabs: **Schematic** and **Results**. **F9** opens **Results**. Click a tab to switch, or press **Ctrl+1** for the schematic and **Ctrl+2** for the results. The Simulation and Properties panels stay beside both, so you can change a value and press **F9** again without leaving the plots. The keys and buttons that edit the drawing work only while the schematic is showing.

Starting a new schematic, opening one or importing a design clears the results, so that the Results tab never shows those of another circuit. Press **F9** to simulate the new one.

- **Transient:** tick the curves to show. Voltages and currents get a plot each. A source's current is positive when it flows into its + pin.
- **AC:** magnitude in dB relative to 1 V, and phase.
- **DC sweep:** voltages and currents against the swept source.
- **S-parameters:** shown when the circuit has RF ports numbered 1, 2 and so on, with an `.ac` line. **Save Touchstone File** writes an `.sNp` file, in the **File format** chosen beside the button: DB (dB and angle), MA (magnitude and angle) or RI (real and imaginary part).
- **Operating point:** every DC voltage, and each device's bias.

Tick a node in the list beside the plots to show its curve, or untick it to hide it. **Display all** and **Display none** above the list tick or untick every node at once, including those inside subcircuits. Your choice is kept when you simulate again.

With `.step`, one tick shows a curve for each value, and a legend tells them apart. The operating point has a column for each value. **Save Touchstone File** writes a file for each, with the value added to the name you type, and replaces files that have those names.

### Smith chart

In the S-parameters tab, set **Display** to **Magnitude and Smith chart**, or to **Smith chart** alone for a larger one.

- The chart shows the ticked reflections, such as S11 and S22. Others, such as S21, stay in the magnitude plot.
- The numbers on the chart are impedances divided by the port's impedance, which is written above it. When ports differ, each curve uses its own port's.
- **Move the mouse** near a curve to read the frequency, the reflection coefficient and the impedance. The magnitude plot shows the same frequency.
- **Markers** M1 to M6 are on the chart too. Double-click a curve to place one, and drag its tag to move it along the curve.
- If a curve has corners, ask for more frequencies in the `.ac` line.

### Table of S-parameters

In the S-parameters tab, set **Display** to **Table** to read the numbers.

- There is a row for each simulated frequency, and two columns for each ticked curve. Tick or untick curves in the list to add or remove columns.
- The box beside **Display** sets what the two columns hold: **dB / angle**, **Magnitude / angle** or **Real / imaginary**. Angles are in degrees. This does not change the format of a saved Touchstone file, which has its own box.
- The frequencies and the headings stay in view while you scroll.
- The phase is the same as in the phase plot: it runs on past ±180° instead of jumping.
- With `.step`, each value has its own columns.
- Markers still show their values below the table.

### Cursor and markers

Move the mouse over a plot to read every ticked curve at that frequency or time. The values are on the lines drawn between the simulated points, so ask for more points per decade if you need them closer.

Markers **M1** to **M6** stay in place, with their values in a table below the plots.

- **Double-click** a plot to put the next free marker there.
- **Drag** a marker by its line, or by its tag above the plot, to move it. The table follows. A marker that was set by a level then stays at the frequency or time you leave it at.
- **Empty** a marker's box to remove it.

To place one exactly, type in a box and press Enter:

| In the box | Where the marker goes |
| --- | --- |
| `1k`, `10M` or `10MHz` | At that frequency. In the Transient tab, `2.5m` is 2.5 ms. `M` is mega, the same as `Meg`. |
| `OUT=-3` | At the first place, from the left, where OUT crosses -3. This is dB in the AC and S-parameters tabs, and volts or amperes in the Transient tab. |
| `OUT=-3:2` | At the second place. |

- **Level**, to the right of the boxes, fills the next empty box for you. Press **Add** again for the next place the curve crosses the level.
- After another **F9**, a level marker moves to where the new curve crosses the level.
- For S-parameters the table also gives the VSWR and input impedance (Zin) of a port when its reflection, such as S11, is ticked, and the group delay of the others, such as S21. The delay shows a dash where the phase changes too fast between points to tell.
- Markers are not saved with the schematic.

### Zoom and pan

Drag to pan a plot, use the wheel to zoom, and right-click for more, including export.

Without a wheel, point at a plot and use the arrow keys. Hold a key to keep zooming.

| Key | What it does |
| --- | --- |
| **→** and **←** | Zoom the horizontal axis in and out |
| **↑** and **↓** | Zoom the vertical axis in and out |

- The plot zooms around the mouse, or around its middle when the mouse is elsewhere.
- After typing in a box, click the plot first. Until then the arrow keys move in the text.
- A Smith chart keeps its shape, so each key zooms the whole chart.
- To see the whole curves again, click the small **A** in the plot's lower left corner. It shows while the mouse is over the plot.

## Special parts

- **Coupled inductors:** place **Inductor coupling (K)** from Passives and name the inductors, such as `L1 L2`. Pin 1 of each inductor is the dotted end.
- **Controlled switches:** **Voltage-controlled switch** and **Current-controlled switch** are under Controlled sources. A switch closes when its control rises above threshold + hysteresis, and opens when it falls below threshold - hysteresis. Between the two it keeps its state. The switches under other headings are set by hand and do not move during a simulation.
- **Diodes and transistors:** each names a model, such as `2N3904`. The built-in models are approximate. For design work, get the maker's SPICE model file and list it under **Model files** in the Simulation panel; its folder is taken from where the schematic is saved.

- **Your own symbols:** a copy of a built-in part, made from the **Library** menu, simulates as that part. For another symbol, open the symbol editor's SPICE tab and type a part such as `resistor` under **Simulate as**. The pins must have the same numbers as that part's.

## Loss in capacitors and inductors

Double-click a capacitor or an inductor to give it series resistance, series inductance or Q. All of these are blank at first, which makes an ideal part.

| Setting | What it does |
| --- | --- |
| Series resistance ESR | A resistance in series. Blank is 0. |
| Series inductance ESL | An inductance in series. Blank is 0. In an inductor it adds to the value, and an **Inductor coupling (K)** does not couple it. |
| Q, in the place of ESR | The reactance of the part's value divided by its series resistance. Type ESR or Q, not both. |
| Frequency of that Q | The frequency where the Q holds. |

- **With a frequency**, Q is turned into one fixed resistance, as if you had typed it as ESR. For an inductor of 10u with a Q of 50 at 1M it is 1.26 Ω. An inductor also has this resistance at DC.
- **Without a frequency**, the part has the same Q at every frequency in AC analysis. Transient analysis and the operating point then leave the loss out, and so does an exported SPICE netlist.
- **One Q for the whole design:** place the directive **Q of all capacitors or all inductors**, described below.
- `.step C1.esr list 0 10m 100m` compares values. The other settings are `C1.esl`, `C1.q` and `C1.fq`.
- Capacitors and inductors in schematics from earlier versions get these settings when you open the schematic. In a block, make the block again.
- In a netlist, write `Rser=` and `Lser=` after a capacitor's value, or `Rser=` after an inductor's, as in LTspice. An exported netlist has separate resistors and inductors instead, which every SPICE reads.

### One Q for all capacitors or all inductors

Press **S**, click on the schematic and choose **.globalq**. Choose capacitors or inductors, and type the Q and its frequency. Place one line for each kind:

| Line | What it does |
| --- | --- |
| `.globalq C 200 10Meg` | Every capacitor has a Q of 200 at 10 MHz. |
| `.globalq L 50 10Meg` | Every inductor has a Q of 50 at 10 MHz. |

- **A part's own ESR or Q comes first.** To keep one part ideal, type `0` as its ESR. A part that has only an ESL gets the global Q as well.
- Each part gets the fixed series resistance that gives this Q at that frequency, in every analysis. Inductors have it at DC too, which can shift a bias.
- Parts inside blocks are included. Crystals and transformers are not.
- To compare values, type `.globalq L {QL} 10Meg` and `.step param QL list 30 50 100`.
- An exported SPICE netlist has the resistances as parts, and the line itself as a comment. In a netlist that you open in cktsim, the line works too.

## Design an attenuator

1. Choose **Tools > Attenuator Wizard**.
2. Type the attenuation in dB and the impedance, and choose the topology: **Pi**, **T** or **L**. The picture shows the resistors and their values.
3. Under **Resistor values**, choose **Exact**, **Standard 1%**, **Standard 2%** or **Standard 5%**.
4. Click **Place on Schematic**. The resistors, their wires and grounds appear in a free place, selected. Drag them to where they belong, and wire the two ends.

- The input is on the left and the output on the right.
- **Pi and T** have the impedance on both sides.
- **L** has only two resistors, so it can have the impedance on one side only. Choose which under **Matched side**. The attenuation is right when the source and the load both have the impedance, and the wizard says what the other side looks like.
- **Standard values** are the nearest ones in the E96 series (1%), the E48 series (2%) or the E24 series (5%). The wizard shows the attenuation and the impedances that they give, which differ a little from what you typed. The tolerance of real resistors comes on top of that.
- One **Undo** removes the whole attenuator.
- To use it as a single part, leave it selected and make a block from it, as described next.

## Design an LC filter

1. Choose **Tools > Filter Wizard**.
2. Choose the **Response** (lowpass, highpass, bandpass or bandstop) and the **Type** (Butterworth or Chebyshev). For Chebyshev, type the ripple in dB.
3. Type the cutoff frequency, or the lower and upper frequency of a bandpass or bandstop filter. `10M` and `10 MHz` are the same. A small `m` is milli.
4. Type the impedance and choose the order, from 1 to 10, and the topology.
5. Under **Part values**, choose **Exact**, **Standard 1%** (E96), **Standard 2%** (E48) or **Standard 5%** (E24). The picture shows the parts and their values.
6. Click **Place on Schematic**. The filter appears in a free place, selected. Drag it to where it belongs, and wire the two ends.

- The input is on the left and the output on the right.
- **Pi** starts with a branch to ground, and **T** with one in series. Both have the same response.
- **Order** is the number of branches. In a bandpass or bandstop filter each branch is an inductor and a capacitor, so order 3 has six parts.
- **The frequencies you type** are where a Butterworth filter has lost 3 dB, and where the ripple of a Chebyshev filter ends. The wizard also says where the Chebyshev filter has lost 3 dB.
- **Chebyshev filters of even order** need a load that differs from the source. The wizard says which. Choose an odd order for the same impedance on both sides.
- **The center** of a bandpass or bandstop filter is the geometric mean of the two frequencies, so 9 MHz and 11 MHz have their center at 9.95 MHz.
- **Standard values** are the nearest ones in the series, for both the inductors and the capacitors. The wizard shows where the loss is 3 dB with them, and the most loss in the passband that you typed. A narrow bandpass or bandstop filter can end up far off, and the wizard says so.
- The response shown is that of parts without tolerance or loss. Real parts have both, which matters most in narrow filters.
- To see the response, put an RF port on each end, set the ports' impedance to that of the source and the load, and add an `.ac` line.
- One **Undo** removes the whole filter.

## Work out a transmission line

1. Choose **Tools > Transmission Line Wizard**, and the **Line type**: microstrip, coupled microstrip, stripline or coupled stripline.
2. Under **Substrate**, type the board's values, or choose a substrate that is already on the schematic.
3. Type the frequency. `1G` and `1 GHz` are the same.
4. Type the **Impedance** to get the width, or the **Width** to get the impedance. Type the **Angle** to get the length, or the **Length** to get the angle. The values that are worked out are blue and slanted.
   For a coupled pair, type any two of the width, the spacing, the even impedance and the odd impedance.
5. Click **Place on Schematic**. The line appears in a free place, with its substrate if that is a new one.

- **What stays when you change something else:** the value you typed last. After typing 50 Ω, a new substrate height changes the width. After typing a width, it changes the impedance. For a coupled pair, the last two you typed stay.
- **Coupled pairs:** the even impedance is that of one strip when both have the same voltage, and the odd one when they have opposite voltages. For a differential impedance of 100 Ω, type an odd impedance of 50 Ω and the width or the spacing you want. The angle is the mean of the two modes, which differ in microstrip.
- **Coupling at 90°** is that of a coupler made of the pair, where it is a quarter wave long.
- **Stripline** lies midway between the planes unless you type **H1**, the distance from the lower plane to the strip. Coupled striplines are always midway.
- **Lengths in** is the unit of the lengths that are worked out, and of those you type without a unit. You can always type one, such as `35um` or `3.4mil`.
- **Impedance, angle and effective permittivity** are those of the line without loss at that frequency. **Simulated, with loss** is what the simulation will have. It is slightly higher, because the current goes a little way into the metal. The difference is largest for thin substrates and low frequencies.
- **Conductor and dielectric loss** are for the whole length. Metal is taken as smooth, and there is no loss by radiation.
- **Conductor loss can be lower than in other calculators.** cktsim counts the current in the sides of the strip too, which matters when the metal is thick compared with the width.
- **Single mode up to** is the frequency above which other waves can travel along a single line. It is not shown for coupled pairs.
- The wizard uses the same equations as the simulation. See "Microstrip and stripline" below for how exact they are.

## Import a filter or diplexer design

The RF Filter Designer and the Diplexer save their designs as `.schx` files. To add one to the schematic that is open:

1. Choose **File > Import Design** (Ctrl+I) and pick the file.
2. The picture shows the design. **Include the RF ports** is ticked unless the schematic already has ports. Without them, the ends of the design are left open for you to wire.
3. Click **Place on Schematic**. The design appears in a free place, selected. Drag it to where it belongs.

- **To see a design on its own**, import it into a new schematic and press F9, or open the file with **File > Open**.
- **Names** that the schematic already uses are changed: L1 to L5 become L6 to L10, for example. The window says which. Net labels get an ending such as `_2`, so that two designs are not connected by accident.
- **Directives and comments** of the design appear below it, selected with it, so deleting the selected design removes them too. An `.ac`, `.tran` or `.dc` line stays out if the schematic has its own, so check that yours covers the design's frequencies.
- One **Undo** removes the whole design.
- **The results** of the last simulation are cleared when the design is placed. Press **F9** for new ones.

### Q in an imported design

A design file can give Q in either of these ways. A design without Q is simulated with ideal parts.

- **For each part:** `q` and `fq` beside `value` in the part's `props`, such as `"props": {"value": "67.8716n", "q": "100", "fq": "1G"}`. `fq` is the frequency of that Q; without it the part has the same Q at every frequency. `esr` and `esl` work as well. The values are text, and the symbols in the file need no change.
- **For all of them:** the lines `.globalq L 100 1G` and `.globalq C 400 1G` in the file's `directives`. The import writes these into the design's own parts, so that they do not change the rest of the schematic.

## Make a part from a circuit

A block is a circuit that you place as one part. An attenuator made of three resistors, for example, becomes a box with an input and an output.

1. Draw the circuit. Put a net label, such as `IN`, on each node that will be a pin, or let a wire stick out there. RF ports and directives can stay on the drawing: they are left out of the block, and a node with a port becomes a pin.
2. To use only some of the parts, select them. With nothing selected, the block gets the whole schematic.
3. Choose **Library > New Block from Schematic** (Ctrl+B). Type a name, and check which nodes are ticked as pins, their names, and the side each one goes on.
4. Under **Value**, tick the numbers that each placed copy can change, such as R1.
5. Press **Create Block**. The block is now under **Blocks** in the Symbols list. Place it like any other part.

Try `examples/pi_attenuator.schx`, which has the same 10 dB attenuator twice.

- **Ground is shared.** A ground symbol in the block is the ground of the whole schematic, so it needs no pin. Other labels inside a block have no connection to the same names outside.
- **Names:** R1 inside X2 is `X2:R1` in results and in lines such as `.step X2:R1 list 50 100`. Its node MID is `X2:MID`.
- **Blocks can contain blocks.**
- **A block is complete in itself.** It keeps the `.param` lines of the schematic it was made from, and the models its parts use.
- **A saved schematic holds its blocks**, so you can send it to someone who does not have them. The blocks themselves are files in your symbol folder: **Library > Open Symbol Folder**.
- **The look:** choose **Library > Edit Symbol** to redraw the box or move its pins. Leave the SPICE tab as it is, because it says which pin is which node.
- **An exported SPICE netlist** has a `.subckt` for each block.

### Give each copy its own values

The values that you ticked are properties of the block. Double-click a placed copy to change them, as you would a resistor's. They start as they were in the circuit, and an empty one goes back to that.

A parameter can set several parts at once. `examples/attenuator_values.schx` has an attenuator block with these lines, and the property **dB** on each copy:

| In the block's circuit | What to type |
| --- | --- |
| A directive | `.param dB=10 Z0=50` |
| A directive | `.param K={pow(10, dB/20)}` |
| R1 and R2 | `{Z0*(K+1)/(K-1)}` |
| R3 | `{Z0*(K*K-1)/(2*K)}` |

- Parameters that the parts use are ticked for you. Values that are worked out from others, such as `K`, are not offered, because they follow.
- A copy's value can be an expression with the schematic's own parameters, such as `{loss/2}`.
- `.step X1.dB list 3 6 10` changes a value of X1.
- In an exported SPICE netlist these values are numbers, and copies with different values get a `.subckt` each. A `.step` line in that file cannot change them.
- A block made with version 0.20 has no such values. Make it again to tick some.

### Change a block's circuit


1. Choose **Library > Open Block's Circuit**. It opens a copy, in the place of the schematic you have open.
2. Edit it, and choose **New Block from Schematic** again with the same name. The same values are ticked as before. This also draws the box anew.
3. Blocks already placed keep the earlier circuit. Open the schematic that has them and choose **Library > Update Placed Blocks**. Values you typed on a copy stay. If pins have moved, reconnect the wires.

## Use standard values in the whole schematic

1. Choose **Tools > Standard Values**.
2. For the resistors, the inductors and the capacitors, choose **Exact**, **Standard 1%** (E96), **Standard 2%** (E48) or **Standard 5%** (E24).
3. Tick **Exempt** beside each critical part that must keep its exact value. The list shows the value each part will have and how far it is from the exact one.
4. Click **Apply to Schematic**. The simulation, the netlist and the bill of materials use the values that the schematic then shows.

- **Exact values are remembered**, and saved with the schematic. To go back, choose **Exact**. To try another series, choose it: the rounding starts from the exact value again. One **Undo** also takes the whole change back.
- **Exemptions are remembered** too, until you remove the tick.
- **Parts you add or change later** are not rounded by themselves. Open the window again and click **Apply to Schematic**. A value you type over a rounded one becomes that part's exact value.
- **Parts that a wizard placed with standard values** have those as their exact values. To be able to go back to the calculated ones, choose **Exact** in the wizard and round here.
- **Left as they are:** values that are expressions, such as `{Ra}`, parts with a Touchstone file, and parts inside blocks. To round the parts in a block, open the block's own circuit.

## List the parts (bill of materials)

Choose **Tools > Bill of Materials**. Each row has the quantity, the component's name, its value and its reference designators.

- **As text:** select what you need and press Ctrl+C, or click **Copy All**.
- **As a file:** click **Save as CSV**. Excel and other spreadsheets open it.
- **One row for equal parts** is ticked at first. Without it, every part has its own row. `1k` and `1000` count as equal.
- **Sources, RF ports and printed lines are left out**, because they are not parts you buy. So are controlled sources, inductor couplings and substrates. Their references are named below the list. Tick the box above the list to include them.
- **Parts inside blocks** are listed for each copy, such as `X2:R1`.
- **A value that is an expression** is listed as its number. A parameter that a `.step` line changes has its first value.
- **The value** is what the schematic shows beside the part. A part with a Touchstone file has the file's name too. ESR, ESL and Q are not listed. A potentiometer has its total resistance.

## Microstrip and stripline

These parts are drawn by their dimensions. cktsim works out their impedance, delay and loss from closed-form equations.

| Part | Where | Pins |
| --- | --- | --- |
| Microstrip line on a substrate | Microstrip | One line between two pins |
| Microstrip coupled lines | Microstrip | 1-2 is one line, 4-3 the other |
| Microstrip line | Microstrip | A simple one, with its own permittivity and height. It has no metal thickness and no loss. |
| Microstrip open end | Microstrip | Goes on the end of a line that stops |
| Microstrip gap, step | Microstrip | Between two line ends. Each width belongs to the pin with the same number. |
| Microstrip bend, mitered bend | Microstrip | A right-angle corner |
| Microstrip T-junction | Microstrip | 1-2 is the through line, 3 the branch |
| Microstrip cross | Microstrip | Left, top, right, bottom |
| Microstrip radial stub | Microstrip | A fan. Its width at the pin is the inner radius times the angle. |
| Stripline | Stripline | One line between two pins |
| Stripline coupled lines | Stripline | 1-2 is one line, 4-3 the other |

1. Place a **Microstrip substrate** or a **Stripline substrate** and type its values. It has no pins.
2. Place the lines. Each one's **Substrate** is the name of that part, such as `Subst1`.
3. Add RF ports and an `.ac` line for S-parameters. Try `examples/microstrip_filter.schx`, `examples/microstrip_feed.schx` and `examples/stripline_coupler.schx`.

- **Type lengths with a unit:** `3mm`, `20mil`, `35um`, `1cm` or `0.5in`. A plain `3` is 3 meters. cktsim refuses widths, spacings and thicknesses above 0.1 m, and lines longer than 10 m.
- **The ground planes are node 0.** They have no pins, so the circuit needs a ground symbol somewhere.
- **A strip that is not midway** between its planes: type the distance from the lower plane to the strip as **h1** of the stripline substrate. Coupled striplines must be midway.
- **`.step` and `.param` work** on dimensions, such as `.step TL1.w list 1m 2m 3m` or `.step Subst1.er list 4.2 4.4 4.6`. In a `.step` line `1m` is 1 mm; do not use `cm` or `in` there or inside braces.
- **Put a Microstrip open end on every line that stops.** The field beyond the end makes the line act longer, by roughly 0.4 times the substrate height. Without this part, a pin left open gives a "not connected" warning and the line acts too short.
- **Where to measure lines from:** a line ends where the junction begins. At a bend, T-junction or cross, that is the edge of the square where the lines meet, not its middle. At a step, gap or open end, it is the end of the metal.

How closely the low-frequency impedance agrees with a numerical solution of the cross-section:

| Part | Within |
| --- | --- |
| Microstrip line | 0.3% |
| Coupled microstrip | 2.2% |
| Stripline, midway | 0.7% |
| Stripline, a fifth or a tenth of the way up | 1.2% or 2.5% |
| Coupled stripline | 3% |

How closely the microstrip junctions agree with a numerical solution at low frequency, for metal without thickness:

| Part | Equations | Agreement |
| --- | --- | --- |
| Open end | Kirschning, Jansen and Koster | 6% |
| Gap | Kirschning, Jansen and Koster | About 15% for a gap from 0.2 to 0.5 of the height, on a substrate with a permittivity near 10 |
| Step | Fitted to the numerical solution, because the published equations were up to twofold off | 15% for the capacitance, 10% for the inductance |
| Bend | Kirschning, Jansen and Koster | On a 1 mm substrate, 0.08 nH and roughly 10% of the capacitance |
| Mitered bend | Kirschning, Jansen and Koster | Not compared |
| T-junction | Hammerstad | As if each line were up to 0.35 times the height longer or shorter |
| Cross | Garg and Bahl, adapted here to other permittivities | On a 1 mm substrate, 0.006 pF and 0.03 nH |
| Radial stub | A line that gets wider, with an open end | 10% for the capacitance |

How the junctions change with frequency has not been compared. The equations for bends were made for up to 12 GHz on a 1 mm substrate, and up to 24 GHz on a 0.5 mm one.

The Results tab says when a part's dimensions, or the frequency, are outside the range the equations were made for.

- **AC and S-parameters** include the loss of metal and dielectric, and the way microstrip changes with frequency. Metal is taken as smooth, so rough copper loses more than shown.
- **Transient analysis and the operating point** leave out loss and that change with frequency. Bends, T-junctions and crosses are plain connections there, and a radial stub is an inductor and a capacitor. Very short lines make transient analysis slow, because the time step cannot be longer than the shortest line's delay.
- **An exported SPICE netlist** has an ideal lossless line in the place of each single line. Open ends, gaps, steps and radial stubs become capacitors and inductors, and bends, T-junctions and crosses plain connections. Coupled lines are left out, with a comment that says so.
- There are no junctions for stripline. Lines couple only when they are drawn as a coupled part.

## Use a Touchstone file as a part

A maker's or measured `.s1p` to `.s8p` file can stand for an amplifier, a filter, a transistor or any other linear part.

1. Place an **S-parameter** part with the same number of ports as the file, from S-Parameters in the Symbols list.
2. Double-click it and press **Choose File…**. A file in the schematic's folder, or in a folder inside it, is stored without the rest of its path, so you can move them together.
3. Connect the ports, and the **gnd** pin, which is the common reference of all ports. It can go to ground or to another node, such as an inductor for a transistor's source lead.
4. Add an `.ac` line, and RF ports if you want the S-parameters of the whole circuit.

Try `examples/s2p_amplifier.schx` for S-parameters and `examples/s2p_pulse.schx` for a pulse through a filter. Their files were calculated, not measured.

- **Formats:** S-, Y- or Z-parameters as DB, MA or RI, in Touchstone version 1. The usual version 2 keywords are read too, such as `[Reference]` with an impedance for each port. Mixed-mode, H- and G-parameters are not.
- **Reference impedance:** the one in the file is used. The part's own setting counts only when the file gives none, and the Results tab says when the two differ.
- **Between the file's frequencies** a smooth curve goes through its points. Sharp resonances need enough points in the file.
- **Outside the file's frequencies** its first or last values are used, and the Results tab says so. Do not trust that part of the plot.
- **At DC**, for `.op`, `.dc` and the bias of diodes and transistors, the real part of the file's lowest frequency is used. Keep a part with amplifier data away from bias voltages with capacitors, as on the bench.
- **Transient analysis** uses a model in time that cktsim fits to the file; see below.
- **Noise:** noise data in the file and the **Noise figure** setting are not used.
- **In a block**, the file is looked for in the folder of the schematic that uses the block.
- **An exported SPICE netlist** has a comment in the place of the part, because SPICE has no such part.

### Resistors, inductors and capacitors from a file

A resistor, inductor or capacitor can take its behavior from a `.s1p` or `.s2p` file, such as the ones that makers publish for their parts. Double-click the part and press **Choose File…** under **Touchstone file**. Clear the box to go back to the plain part. Without a file nothing changes. Try `examples/lowpass_from_files.schx`.

- **The file replaces** the part's value, ESR, ESL and Q, and the initial current of an inductor. The value stays on the schematic as a label, and is used only where the next points say so.
- **A `.s2p` file** has port 1 at pin 1, port 2 at pin 2, and ground as the reference of both. What the part has to ground in the file is therefore simulated too. To swap the ports, turn the part around.
- **A `.s1p` file** is the part from pin 1 to pin 2.
- **A `.s2p` file of a part that was measured from the line to ground** (shunt) is recognized. The part itself is taken from it and used between the two pins, and the Results tab says so.
- **Below the file's first frequency** the kind of part says how it goes on, and the Results tab shows with what. A capacitor keeps its capacitance and blocks DC. An inductor keeps its inductance and becomes its resistance at DC. A resistor keeps its resistance. When the file starts too high to show the capacitance or inductance, the part's own value is used, so type the right one.
- **Above its last frequency** the last values are used in AC analysis, as for S-parameter parts.
- **Transient analysis** works as described below. The file of a large inductor needs several points around its self-resonance.
- **An Inductor coupling (K)** cannot use an inductor with a file, and `.globalq` skips parts with a file.
- **An exported SPICE netlist** has the plain value, with a comment that says so.

### S-parameter parts in transient analysis

A file says what a part does at each frequency, not in time. For a `.tran` line cktsim finds a sum of decaying responses (poles) that has the same S-parameters, and simulates that. The Results tab says how many poles it took and how far the model is from the file at worst: 0.001 is very good, and 0.05 is 5% of a full reflection. When nothing comes within 0.1, the run stops with a message.

- **The file should cover the signal.** A pulse with a rise time of 1 ns has content to about 350 MHz, and sharp corners have more. Above the file's highest frequency the model is a guess.
- **Low frequencies matter too.** The operating point, slow edges and the level of a long pulse need data near 0 Hz. Below the file's lowest frequency the model continues its curves, so the DC level can differ from that of `.op` and `.dc`, which use the lowest frequency itself. An amplifier's file says nothing about its bias or supply.
- **Enough points:** the phase should turn by less than about 90 degrees from one frequency to the next. Long cables need closely spaced points, and at most about 80 turns over the whole range can be modeled.
- **A passive part stays passive.** The model never gives back more power than it gets, so it cannot make a circuit oscillate by itself. The model of an amplifier can oscillate with some loads, as an amplifier can.
- **Files with many ports or much noise** can take some seconds to model. That happens once for each file, until it changes.
- **An amplifier never clips** here, because S-parameters are for small signals.

## Limits

- `.model` lines for diodes, bipolar transistors, level 1 MOSFETs and JFETs are read. VDMOS models are not, which rules out many makers' power MOSFET files. `.subckt` models work in netlists, not in schematics.
- Op-amps are ideal: no bandwidth, supply or slew limit.
- Transmission lines are lossless, except microstrip and stripline in AC analysis.
- Everything is at 27 °C. There is no noise analysis.
- Sources in a schematic have no AC phase setting. In a netlist they do.

## When it does not work

| Message | What to do |
| --- | --- |
| These nets have no path to ground | Connect them, or for an isolated transformer winding, ground one end or add a large resistor to ground. |
| These nets have no DC path to ground | A net is reached only through capacitors. Add a large resistor to ground. |
| Could not find a DC operating point | Check the supplies and the bias, and that op-amps have negative feedback. |
| A switch that keeps opening and closing | It controls itself. Give it some hysteresis, or a capacitor at its control. |
| Could not read the Touchstone file | The message shows where it was looked for. Press **Choose File…** again, or save the schematic in the folder of the file. |
| The transient analysis got stuck | Add a small capacitance or resistance where something switches instantly. |

## License

cktsim is free software under the GNU GPL, version 3 or later. If you pass the program on, the people you give it to are entitled to its source code.
