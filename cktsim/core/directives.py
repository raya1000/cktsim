"""Analysis directives: the values each one takes, writing and reading its line, and those placed on a schematic."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

from schemcap.core.model import Component, Schematic, SymbolSource
from schemcap.core.modes import part_type
from schemcap.core.values import format_value, parse_value

from .analysis import parse_ac, parse_tran
from .errors import SimulationError
from .global_q import WORD as GLOBAL_Q
from .global_q import parse_global_q
from .mega import meg, meg_directives
from .parameters import BRACES, ON_SCHEMATIC, WORDS, words_of
from .spice import cards_of, param_line
from .sweeps import own_setting, parse_dc, parse_step

SYMBOL = "directive"
SOURCES = ("vdc", "vsin", "vpulse", "vpwl", "idc")

Values = dict[str, str]
Condition = tuple[str, tuple[str, ...]]


# -- the forms ----------------------------------------------------------------------
@dataclass(frozen=True)
class Field:
    key: str
    label: str
    example: str = ""
    kind: str = "number"  # or "numbers", "name", "text", "choice" and "check"
    choices: tuple[tuple[str, str], ...] = ()  # (value, what the user sees)
    default: str = ""
    optional: bool = False
    when: tuple[Condition, ...] = ()  # shown only while these other fields have one of these values
    names: str = ""  # what the schematic can offer: "sources", "parts", "parameters" or "models"
    tip: str = ""

    def shown(self, values: Values) -> bool:
        return all(values.get(key, "") in wanted for key, wanted in self.when)


@dataclass(frozen=True)
class Form:
    word: str  # ".ac", or nothing for a line that the user types
    name: str
    help: str
    fields: tuple[Field, ...]
    write: Callable[[Values], str]  # gets the shown fields only
    read: Callable[[list[str]], Values]  # gets the words after the first; may fail or be wrong, see read_line

    def defaults(self) -> Values:
        return {f.key: f.default for f in self.fields}

    def shown(self, values: Values) -> list[Field]:
        return [f for f in self.fields if f.shown(values)]


ON, OFF = "1", ""
GRIDS = (("lin", "Equal steps"), ("dec", "Points per decade"), ("oct", "Points per octave"), ("list", "List of values"))


def _grid_fields(n: str = "", when: tuple[Condition, ...] = ()) -> tuple[Field, ...]:
    """The values of a sweep. ``n`` keeps those of a second sweep apart."""
    def on(*grids: str) -> tuple[Condition, ...]:
        return (*when, (f"grid{n}", grids))

    return (
        Field(f"grid{n}", "Spacing", kind="choice", choices=GRIDS, default="lin", when=when),
        Field(f"start{n}", "Start value", "0", when=on("lin", "dec", "oct")),
        Field(f"stop{n}", "Stop value", "5", when=on("lin", "dec", "oct")),
        Field(f"step{n}", "Increment", "0.1", when=on("lin")),
        Field(f"points{n}", "Points per decade or octave", "10", when=on("dec", "oct")),
        Field(f"values{n}", "Values", "1k 2k 5k", "numbers", when=on("list"), tip="With spaces between them"),
    )


def _write_grid(v: Values, target: str, n: str = "") -> str:
    grid = v[f"grid{n}"]
    if grid == "list":
        return f"{target} list {v[f'values{n}']}"
    third = v[f"step{n}" if grid == "lin" else f"points{n}"]
    return f"{'' if grid == 'lin' else grid + ' '}{target} {v[f'start{n}']} {v[f'stop{n}']} {third}"


def _read_grid(words: list[str], grid: str, n: str = "") -> Values:
    if words[0].lower() == "list":
        return {f"grid{n}": "list", f"values{n}": " ".join(words[1:])}
    start, stop, third = words[:3]
    return {f"grid{n}": grid, f"start{n}": start, f"stop{n}": stop, f"step{n}" if grid == "lin" else f"points{n}": third}


def _pop_grid(words: list[str]) -> str:
    return words.pop(0).lower() if words[0].lower() in ("lin", "dec", "oct") else "lin"


def _read_ac(words):
    kind, points, start, stop = words
    return {"kind": kind.lower(), "points": points, "start": start, "stop": stop}


def _print_step(stop: str) -> str:
    """A step for a .tran line that has none. SPICE needs one, although it does not set the time steps here."""
    value = parse_value(meg(stop))
    return format_value(value / 1000) if value else "0"


def _write_tran(v):
    words = [".tran", v["step"] or _print_step(v["stop"]), v["stop"]]
    if v["start"] or v["longest"]:
        words.append(v["start"] or "0")
    if v["longest"]:
        words.append(v["longest"])
    return " ".join(words + ["uic"] * (v["uic"] == ON))


def _read_tran(words):
    uic = words[-1].lower() == "uic"
    numbers = words[:-1] if uic else words
    if len(numbers) == 1:
        numbers = ["", *numbers]
    step, stop, start, longest = numbers + [""] * (4 - len(numbers))
    return {"step": step, "stop": stop, "start": start, "longest": longest, "uic": ON if uic else OFF}


def _write_dc(v):
    return ".dc " + _write_grid(v, v["source"]) + (f" {_write_grid(v, v['source2'], '2')}" if v["second"] == ON else "")


def _read_dc(words):
    values: Values = {"second": OFF}
    for n in ("", "2"):
        grid = _pop_grid(words)
        source = words.pop(0)
        if words[0].lower() == "list":
            count = next((i for i, w in enumerate(words[1:], 1) if not is_number(w)), len(words))
        else:
            count = 3
        values |= {f"source{n}": source, **_read_grid(words[:count], grid, n)}
        words = words[count:]
        if not words:
            break
        values["second"] = ON
    return values


def _write_step(v):
    target = {"part": v.get("part"), "param": f"param {v.get('param')}",
              "model": f"{v.get('model')}({v.get('key', '').upper()})"}[v["what"]]
    return ".step " + _write_grid(v, target)


def _read_step(words):
    grid = _pop_grid(words)
    if words[0].lower() == "param":
        return {"what": "param", "param": words[1], **_read_grid(words[2:], grid)}
    model = re.fullmatch(r"(\S+?)\((\w+)\)", words[0])
    target = {"what": "model", "model": model[1], "key": model[2]} if model else {"what": "part", "part": words[0]}
    return {**target, **_read_grid(words[1:], grid)}


def _write_param(v):
    value = v["value"]
    plain = is_number(value) or value[0] in "{'\""
    return f".param {v['name']}={value if plain else '{' + value + '}'}"


def _read_param(words):
    ((name, value),) = param_line(cards_of([".param " + " ".join(words)], 1)[0]).items()
    typed = re.match(r"\w+", words[0])[0]  # param_line gives small letters
    return {"name": typed if typed.lower() == name else name, "value": value}


def _write_model(v):
    return f".model {v['name']} {v['kind']}({v['params']})"


def _read_model(words):
    name, kind, params = re.fullmatch(r"(\S+) ([A-Za-z]+) ?\(?(.*?)\)?", " ".join(words)).groups()
    return {"name": name, "kind": kind.upper(), "params": params.strip()}


def _read_global_q(words):
    kind, q, freq = words
    return {"kind": kind.upper(), "q": q, "freq": freq}


MODEL_KINDS = (("D", "D: diode"), ("NPN", "NPN: bipolar transistor"), ("PNP", "PNP: bipolar transistor"),
               ("NMOS", "NMOS: MOSFET, level 1"), ("PMOS", "PMOS: MOSFET, level 1"), ("NJF", "NJF: N-channel JFET"),
               ("PJF", "PJF: P-channel JFET"))
TYPED = Form("", "Type the line yourself", "For a line that the other choices do not cover.",
             (Field("text", "Directive", ".op", "text"),), lambda v: v["text"], lambda words: {"text": " ".join(words)})
FORMS = (
    Form(".ac", "AC analysis (frequency response)",
         "Magnitude and phase against frequency. With RF ports, also the S-parameters.",
         (Field("kind", "Spacing", kind="choice", default="dec", choices=(
             ("dec", "Points per decade"), ("oct", "Points per octave"), ("lin", "Equal steps, points in total"))),
          Field("points", "Number of points", "20", default="20", tip="For each decade or octave, or in total"),
          Field("start", "Start frequency (Hz)", "10"), Field("stop", "Stop frequency (Hz)", "1Meg")),
         lambda v: f".ac {v['kind']} {v['points']} {v['start']} {v['stop']}", _read_ac),
    Form(".tran", "Transient analysis (waveforms)", "Voltages and currents against time.",
         (Field("stop", "Stop time (s)", "10m"),
          Field("start", "Show results from (s)", "0", optional=True, tip="The simulation always starts at 0"),
          Field("longest", "Longest time step (s)", "1u", optional=True,
                tip="cktsim chooses the time steps for accuracy. Set a limit here for a smoother curve."),
          Field("step", "Printing step (s)", "1u", optional=True,
                tip="SPICE wants this number. It does not set the time steps. Leave it empty for a thousandth of the stop time."),
          Field("uic", "Start from the initial values of capacitors and inductors (uic)", kind="check")),
         _write_tran, _read_tran),
    Form(".dc", "DC sweep", "DC voltages and currents while the value of a source changes.",
         (Field("source", "Source", "V1", "name", names="sources"), *_grid_fields(),
          Field("second", "Repeat for each value of a second source", kind="check"),
          Field("source2", "Second source", "V2", "name", names="sources", when=(("second", (ON,)),)),
          *_grid_fields("2", (("second", (ON,)),))),
         _write_dc, _read_dc),
    Form(".op", "DC operating point", "The DC voltages, currents and bias. It needs no values.", (),
         lambda v: ".op", lambda words: {}),
    Form(".step", "Repeat with different values", "Runs the other analyses again for each value of a part, a parameter or a model.",
         (Field("what", "What changes", kind="choice", default="part", choices=(
             ("part", "A part or source"), ("param", "A parameter"), ("model", "A model's parameter"))),
          Field("part", "Part", "R1", "name", names="parts", when=(("what", ("part",)),),
                tip="R1, or TL1.z0 for one setting of a part that has several"),
          Field("param", "Parameter", "Ra", "name", names="parameters", when=(("what", ("param",)),)),
          Field("model", "Model", "2N3904", "name", names="models", when=(("what", ("model",)),)),
          Field("key", "Model's parameter", "BF", "name", when=(("what", ("model",)),)),
          *_grid_fields()),
         _write_step, _read_step),
    Form(".param", "Parameter (a named value)", "Type the name in braces, such as {Ra}, wherever a part takes a number.",
         (Field("name", "Name", "Ra", "name", names="parameters"),
          Field("value", "Value", "1k", "text", tip="A number, or an expression such as 2*Rb")),
         _write_param, _read_param),
    Form(GLOBAL_Q, "Q of all capacitors or all inductors",
         "Place one line for each kind. A part with its own ESR or Q keeps that.",
         (Field("kind", "Parts", kind="choice", default="C", choices=(("C", "All capacitors"), ("L", "All inductors"))),
          Field("q", "Q", "200"),
          Field("freq", "Frequency of that Q (Hz)", "10Meg", tip="Each part gets the fixed series resistance that gives this Q here")),
         lambda v: f"{GLOBAL_Q} {v['kind']} {v['q']} {v['freq']}", _read_global_q),
    Form(".model", "Device model", "A diode's or transistor's parameters. Type its name as the part's model.",
         (Field("name", "Name", "MyDiode", "name"), Field("kind", "Type", kind="choice", choices=MODEL_KINDS, default="D"),
          Field("params", "Parameters", "IS=1e-14 RS=0.5", "text", optional=True,
                tip="As in a maker's model file, where M is milli and Meg is mega")),
         _write_model, _read_model),
    TYPED,
)


def is_number(text: str) -> bool:
    """A number, or an expression in braces."""
    return bool(re.fullmatch(r"\{[^{}]+\}", text)) or parse_value(meg(text)) is not None


def write_line(form: Form, values: Values) -> str:
    """The directive. Raises SimulationError with what is missing or wrong."""
    shown = form.shown(values)
    clean = {f.key: " ".join(values.get(f.key, "").replace(",", " " if f.kind == "numbers" else ",").split()) for f in shown}
    missing = [f.label for f in shown if not clean[f.key] and not f.optional and f.kind != "check"]
    if missing:
        raise SimulationError("Still needed: " + ", ".join(missing) + ".")
    for f in shown:
        text = clean[f.key]
        bad = [w for w in (words_of(text) if f.kind == "numbers" else [text]) if not is_number(w)] if text else []
        if bad and f.kind in ("number", "numbers"):
            raise SimulationError(f"{f.label}: '{bad[0]}' is not a number. Write it as 4.7k, 100n or 2.2Meg, or as an "
                                  "expression in braces.")
        if f.kind == "choice" and text not in dict(f.choices):
            raise SimulationError(f"{f.label}: '{text}' is not one of the choices.")
        if f.kind == "name" and len(words_of(text)) > 1:
            raise SimulationError(f"{f.label}: '{text}' has a space in it.")
    line = form.write(clean)
    if wrong := problem(line):
        raise SimulationError(wrong)
    return line


def read_line(text: str) -> tuple[Form, Values]:
    """The form for a line and its values. A line that no form can give back unchanged is one to type."""
    words = words_of(text)
    form = next((f for f in FORMS if words and f.word == words[0].lower()), TYPED)
    if form is not TYPED:
        try:
            values = {**form.defaults(), **form.read(words[1:])}
            again = write_line(form, values)
            if form.word == ".tran" and not values["step"]:
                again = again.replace(f" {again.split()[1]}", "", 1)
            if _same(again) == _same(text):
                return form, values
        except (SimulationError, ValueError, IndexError, TypeError, AttributeError):
            pass
    return TYPED, {"text": text.strip()}


def _same(text: str) -> str:
    return re.sub(r"\s*([(),=])\s*", r"\1", " ".join(text.replace(",", " ").split())).lower().replace("()", "")


def problem(text: str) -> str:
    """What is wrong with a line, or nothing. Expressions are not worked out here: they may use other lines."""
    if not text.strip():
        return "This directive is empty."
    line = meg_directives(text.strip())
    if not line.startswith("."):
        return f"'{text.strip()}' does not start with a dot, as in .op"
    word = line.split()[0].lower()
    try:
        if word in WORDS:
            param_line(cards_of([line], 0, f"The directive {text.strip()}")[0])
        elif word == ".model":
            if len(line.replace("(", " ").split()) < 3:
                return f"Could not read '{text.strip()}'. Write it as: .model MyDiode D(IS=1e-14 RS=0.5)"
        elif word in _PARSERS and not BRACES.search(line):
            _PARSERS[word](line)
    except SimulationError as exc:
        return str(exc)
    return ""


_PARSERS = {".ac": parse_ac, ".tran": parse_tran, ".dc": parse_dc, ".step": parse_step, GLOBAL_Q: parse_global_q}
KNOWN = {f.word for f in FORMS if f.word} | set(WORDS)


# -- on the schematic ---------------------------------------------------------------
def is_directive(comp: Component, symbols: SymbolSource) -> bool:
    return part_type(symbols.get(comp.symbol_id)) == SYMBOL


def placed(sch: Schematic, symbols: SymbolSource) -> list[Component]:
    return [c for c in sch.components.values() if is_directive(c, symbols)]


def line_of(comp: Component) -> str:
    return " ".join(comp.props.get("value", "").split())


def without_references(sch: Schematic, symbols: SymbolSource) -> None:
    """The editor numbers everything it places, but a directive needs no name."""
    for comp in placed(sch, symbols):
        comp.refdes = ""


def collected(sch: Schematic, symbols: SymbolSource, leave_out: Iterable[str] = ()) -> Schematic:
    """The schematic for the simulator: the lines placed on it follow those of the Simulation panel, and their symbols are gone.

    ``leave_out`` has the ids of symbols whose lines are not wanted.
    """
    symbols_of_lines = placed(sch, symbols)
    if not symbols_of_lines:
        return sch
    ids, skipped = {c.id for c in symbols_of_lines}, set(leave_out)
    lines = [line_of(c) for c in symbols_of_lines if c.id not in skipped and line_of(c)]
    text = "\n".join(filter(None, [sch.directives.rstrip(), "\n".join([ON_SCHEMATIC, *lines]) if lines else ""]))
    return replace(sch, components={i: c for i, c in sch.components.items() if i not in ids}, directives=text)


def split_panel(text: str) -> tuple[list[str], str]:
    """The directives in the Simulation panel's text, one a line, and the text that is left: its comments."""
    lines, rest = [], []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("+") and lines:
            lines[-1] += " " + line[1:].strip()
        elif line.startswith("."):
            lines.append(line)
        elif line:
            rest.append(raw)
    return lines, "\n".join(rest)


def names_in(sch: Schematic, symbols: SymbolSource) -> dict[str, list[str]]:
    """What the forms can offer for the fields that take a name."""
    found: dict[str, dict[str, None]] = {"sources": {}, "parts": {}, "parameters": {}, "models": {}}
    drawn = collected(sch, symbols)
    for comp in sorted(drawn.components.values(), key=lambda c: _natural(c.refdes)):
        symbol = symbols.get(comp.symbol_id)
        if not symbol.is_element or not comp.refdes:
            continue
        if part_type(symbol) in SOURCES:
            found["sources"][comp.refdes] = None
        if comp.props.get("model", "").strip():
            found["models"][comp.props["model"].strip()] = None
        keys = [k for k, v in comp.props.items() if v.strip() and is_number(v.strip())]
        if own_setting(comp.props):
            found["parts"][comp.refdes] = None
        else:
            found["parts"].update(dict.fromkeys(f"{comp.refdes}.{k}" for k in keys))
        for text in comp.props.values():
            for braces in BRACES.findall(text):  # a name that is used may still need its value
                names = re.findall(r"(?<![\w.])[A-Za-z_]\w*(?!\w*\s*\()", braces)
                found["parameters"].update(dict.fromkeys(n for n in names if n.lower() != "pi"))
    known = {n.lower() for n in found["parameters"]}
    for line in split_panel(drawn.directives)[0]:
        if line.split()[0].lower() in WORDS:
            names = [m for m in re.findall(r"([A-Za-z_]\w*)\s*=", line) if m.lower() not in known]
            found["parameters"].update(dict.fromkeys(names))
    return {kind: list(names) for kind, names in found.items()}


def _natural(text: str) -> list:
    return [int(w) if w.isdecimal() else w for w in re.split(r"([0-9]+)", text)]
