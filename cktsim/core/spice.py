"""Reading a SPICE netlist (.cir) into the same Circuit that a schematic gives.

The file is read in two passes. The first joins continuation lines, follows
``.include`` and ``.lib``, and sorts the lines into subcircuit definitions,
parameters and models. The second goes through the parts, works out
expressions, and puts the contents of each subcircuit in the place of its X line;
the part R1 inside X2 becomes ``X2:R1``, and its node 5 becomes ``X2:5``.

As in SPICE, the first line of the file is its title, names are the same in upper
and lower case, and node 0 (or ``gnd``) is ground.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from schemcap.core.netlist import GROUND, Circuit, Element, Net
from schemcap.core.values import parse_value

from ..library import data_files
from .errors import SimulationError
from .expressions import ExpressionError, evaluate
from .models import FAMILY, ModelLibrary
from .sweeps import parse_step

EXTENSIONS = (".cir", ".net", ".ckt", ".sp", ".spi", ".spice")
MAX_DEPTH = 30  # of files inside each other
MAX_PARTS = 100_000
MAX_ERRORS = 8  # shown at once
MAX_FAILURES = 100  # then it gives up
SMALLEST_OHMS = 1e-3  # stands in for zero ohms, as in ngspice

# lines that ask for output or tune another program's solver: nothing is lost without them
SILENT = {".end", ".print", ".plot", ".probe", ".save", ".width", ".title", ".options", ".option", ".opt", ".backanno"}
ANALYSES = {".ac", ".tran", ".op", ".sp", ".dc"}
GLOBAL_Q = ".globalq"  # cktsim's own line, see global_q.py
CHOICES = {".if", ".elseif", ".else", ".endif", ".func"}  # the circuit is not the same without them


class NetlistError(SimulationError):
    """``line`` is where the first problem is, counted from 1, or None when it is in an included file."""

    def __init__(self, message: str, line: int | None = None):
        super().__init__(message)
        self.line = line


@dataclass
class Netlist:
    circuit: Circuit
    notes: list[str]
    with_params: Callable[[dict[str, float]], Circuit]  # the circuit with other values for these parameters, for .step


@dataclass(frozen=True)
class Card:
    """One line of the netlist, with its continuation lines joined on."""

    text: str
    line: int  # 0 for a line that stands alone, which ``file`` then describes
    file: str = ""  # the name of an included file

    def error(self, message: str) -> NetlistError:
        where = f"{self.file} line {self.line}" if self.file else f"Line {self.line}"
        if not self.line:
            where = self.file
        return NetlistError(f"{where}: {message}", None if self.file else self.line)

    @property
    def word(self) -> str:
        return self.text.split(None, 1)[0].lower()


@dataclass
class Definition:
    """A subcircuit, or the whole netlist."""

    name: str = ""
    ports: list[str] = field(default_factory=list)
    params: dict[str, tuple[str, Card]] = field(default_factory=dict)
    cards: list[Card] = field(default_factory=list)
    models: dict[str, Card] = field(default_factory=dict)
    subckts: dict[str, Definition] = field(default_factory=dict)


@dataclass(eq=False)
class Instance:
    """A definition put to use, with its own parameter values and nodes."""

    definition: Definition
    prefix: str = ""
    nodes: dict[str, str] = field(default_factory=dict)  # port -> the net outside
    caller: Instance | None = None
    home: Instance | None = None  # the instance that the definition stands in
    values: dict[str, float] = field(default_factory=dict)
    looked_up: set[str] = field(default_factory=set)
    pending: set[str] = field(default_factory=set)

    def param(self, name: str) -> float:
        """Looked up here, then in the callers, as ngspice does."""
        self.looked_up.add(name)
        if name in self.values:
            return self.values[name]
        if name not in self.definition.params:
            if self.caller is None:
                raise ExpressionError(f"there is no parameter called {name}")
            return self.caller.param(name)
        if name in self.pending:
            raise ExpressionError(f"the parameter {name} depends on itself")
        self.pending.add(name)
        try:
            text, card = self.definition.params[name]
            self.values[name] = evaluate(_bare(text), self.param)
        except ExpressionError as exc:
            raise ExpressionError(f"parameter {name}: {exc}") from exc
        finally:
            self.pending.discard(name)
        return self.values[name]

    def homes(self):
        """This instance and those whose definitions enclose it: where models and subcircuits are looked up."""
        instance: Instance | None = self
        while instance:
            yield instance
            instance = instance.home


# -- first pass: lines, files and definitions ----------------------------------------
_COMMENT = re.compile(r";|(?<=\s)(?:\$(?=\s|$)|//)|^\$")
_ASSIGNMENT = re.compile(r"([A-Za-z_]\w*)\s*=(?!=)\s*")
_FILE = re.compile(r"""^\.\w+\s+(?:"([^"]+)"|'([^']+)'|(\S+))\s*(\S+)?\s*$""")


def read_text(path: Path) -> str:
    """A netlist's text. Older programs write µ in a Windows character set, and LTspice may write UTF-16."""
    data = Path(path).read_bytes()
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace").replace("\r\n", "\n")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def cards_of(lines: list[str], first: int, file: str = "") -> list[Card]:
    cards: list[Card] = []
    for number, raw in enumerate(lines, first):
        if raw.lstrip().startswith("*"):
            continue
        text = _COMMENT.split(raw, maxsplit=1)[0].strip()
        if text.startswith("+"):
            if not cards:
                raise Card(text, number, file).error("this line continues another one, but there is none before it.")
            last = cards[-1]
            cards[-1] = Card(f"{last.text} {text[1:].strip()}", last.line, file)
        elif text:
            cards.append(Card(text, number, file))
    return cards


def _bare(text: str) -> str:
    """An expression without the braces or quotes around it."""
    text = text.strip()
    while len(text) > 1 and text[0] + text[-1] in ("{}", "''", '""'):
        text = text[1:-1].strip()
    return text


def _assignments(text: str) -> dict[str, str]:
    """``a=1 b = {2*a}`` as a dictionary, with the names in lower case."""
    found = [m for m in _ASSIGNMENT.finditer(text) if not _inside_braces(text, m.start())]
    ends = [m.start() for m in found[1:]] + [len(text)] * bool(found)
    return {m.group(1).lower(): text[m.end():end].strip().rstrip(",") for m, end in zip(found, ends, strict=True)}


_QUOTED = re.compile(r"\{[^{}]*\}|'[^']*'|\"[^\"]*\"")
_NEXT_NAME = re.compile(r"(?<=[\w)])[\s,]+([A-Za-z_]\w*)(?:\s+[\w.(+-]\S*)?\s*$")


def param_line(card: Card) -> dict[str, str]:
    """The parameters of a .param line. A name without "=" is an error: skipping it would only fail somewhere else."""
    rest = card.text.split(None, 1)[1].strip() if len(card.text.split()) > 1 else ""

    def missing(name: str, value: str) -> NetlistError:
        return card.error(f"the parameter {name} has no \"=\". Write it as: .param {name}={value or '1k'}")

    found = _assignments(rest)
    first = _ASSIGNMENT.search(rest)
    before = (rest[:first.start()] if first else rest).replace(",", " ").split()
    if before and re.fullmatch(r"[A-Za-z_]\w*", before[0]):
        raise missing(before[0], " ".join(before[1:]))
    if before or not found:
        raise card.error("could not read this .param line. Write it as: .param Ra=1k")
    for name, value in found.items():
        if not value:
            raise card.error(f"the parameter {name} has no value. Write it as: .param {name}=1k")
        # in "a=1k b 2k" the value of a runs on to the end
        m = _NEXT_NAME.search(_QUOTED.sub(lambda q: "0" * len(q.group()), value))
        if m:
            raise missing(m.group(1), value[m.end(1):].strip())
    return found


def _inside_braces(text: str, position: int) -> bool:
    before = text[:position]
    return before.count("{") > before.count("}") or before.count("'") % 2 == 1


def _split_params(text: str) -> tuple[list[str], dict[str, str]]:
    """The plain words of an X or .subckt line, and the parameters after them."""
    m = _ASSIGNMENT.search(text)
    words = re.sub(r"\bparams:", " ", text[:m.start()] if m else text, flags=re.IGNORECASE).split()
    return words, _assignments(text[m.start():]) if m else {}


class _Files:
    """Gathers the cards of a netlist and of everything it includes."""

    def __init__(self) -> None:
        self.reading: list[tuple[Path, str]] = []

    def follow(self, cards: list[Card], folder: Path) -> list[Card]:
        out, script = [], False
        for card in cards:
            word = card.word
            if word in (".control", ".endc"):
                script = word == ".control"
                out.append(card)
            elif script:
                out.append(card)
            elif word == ".end":
                break
            elif word in (".include", ".inc", ".incl", ".lib"):
                out += self._include(card, folder)
            elif word != ".endl":
                out.append(card)
        return out

    def _include(self, card: Card, folder: Path) -> list[Card]:
        m = _FILE.match(card.text)
        if not m:
            raise card.error("could not read the file name. Put it in quotes, such as: .include \"models.lib\"")
        name, section = m.group(1) or m.group(2) or m.group(3), (m.group(4) or "").lower()
        path = (folder / name.replace("\\", "/")).expanduser()
        if (path, section) in self.reading or len(self.reading) > MAX_DEPTH:
            raise card.error(f"{name} includes itself.")
        try:
            lines = read_text(path).split("\n")
        except OSError as exc:
            raise card.error(f"could not read {path}: {exc.strerror or exc}.") from exc
        self.reading.append((path, section))
        inner = cards_of(lines, 1, path.name)
        if section:
            inner = self._section(inner, section, card, name)
        out = self.follow(inner, path.parent)
        self.reading.pop()
        return out

    @staticmethod
    def _section(cards: list[Card], section: str, asked: Card, name: str) -> list[Card]:
        """What stands between ``.lib section`` and ``.endl`` in a library file."""
        out, found, inside = [], False, False
        for card in cards:
            words = card.text.lower().split()
            if words[0] == ".lib" and len(words) == 2 and not inside:
                inside = words[1].strip("'\"") == section
                found = found or inside
            elif words[0] == ".endl":
                inside = False
            elif inside:
                out.append(card)
        if not found:
            raise asked.error(f"{name} has no section called {section}.")
        return out


def _define(cards: list[Card]) -> tuple[Definition, list[Card], list[Card]]:
    """The whole netlist as nested definitions, its other dot lines, and the lines of its .control section."""
    top = Definition()
    stack, opened = [top], []
    dots, script, in_script = [], [], False
    for card in cards:
        word, here = card.word, stack[-1]
        if word in (".control", ".endc"):
            in_script = word == ".control"
        elif in_script:
            script.append(card)
        elif word == ".subckt":
            words, params = _split_params(card.text)
            if len(words) < 2:
                raise card.error(".subckt needs a name.")
            new = Definition(words[1], [w.lower() for w in words[2:]], {k: (v, card) for k, v in params.items()})
            here.subckts.setdefault(words[1].lower(), new)
            stack.append(new)
            opened.append(card)
        elif word == ".ends":
            if len(stack) == 1:
                raise card.error(".ends has no .subckt before it.")
            stack.pop()
            opened.pop()
        elif word in (".param", ".params", ".parameter"):
            here.params.update({k: (v, card) for k, v in param_line(card).items()})
        elif word == ".model":
            words = card.text.split()
            if len(words) < 3:
                raise card.error("a .model line needs a name and a type, such as: .model D1 D(IS=1n)")
            here.models.setdefault(words[1].lower(), card)
        elif word.startswith("."):
            dots.append(card)
        else:
            here.cards.append(card)
    if opened:
        raise opened[-1].error("this .subckt has no .ends.")
    return top, dots, script


# -- second pass: parts ----------------------------------------------------------------
_BRACES = re.compile(r"\{([^{}]*)\}|'([^']*)'")
_FORMULA = re.compile(r"\S+\s+\S+\s+\S+\s+(value|vol|cur|table|laplace)\b", re.IGNORECASE)
_WAVES = {"sin": "vsin", "sine": "vsin", "pulse": "vpulse", "pwl": "vpwl", "exp": "exp", "sffm": "sffm"}
_WAVE_KEYS = {
    "vsin": ("offset", "amplitude", "freq", "td", "damping", "phase"),
    "vpulse": ("v1", "v2", "td", "tr", "tf", "pw", "per"),
    "exp": ("v1", "v2", "td1", "tau1", "td2", "tau2"),
    "sffm": ("offset", "amplitude", "freq", "index", "signal"),
}
_WAVE_NEEDS = {"vsin": 2, "vpulse": 2, "exp": 2, "sffm": 5}
_NOT_SUPPORTED = {
    "a": "XSPICE code models", "b": "behavioral sources", "n": "Verilog-A devices", "o": "lossy transmission lines",
    "p": "coupled transmission lines", "u": "RC lines and digital parts",
    "y": "lossy transmission lines", "z": "MESFETs and IGBTs",
}


def expand(text: str, lookup: Callable[[str], float]) -> str:
    """The text with each expression in braces or quotes replaced by its value."""
    return _BRACES.sub(lambda m: repr(evaluate(m.group(m.lastindex), lookup)), text)


class _Words:
    """The words of a part's line: names, then values, then ``key=value`` pairs."""

    def __init__(self, card: Card, text: str):
        self.card = card
        text = re.sub(r"\s*=\s*", "=", re.sub(r"[(),]", " ", text))
        words = text.split()
        self.name, self.plain = words[0], [w for w in words[1:] if "=" not in w]
        self.pairs = dict(w.lower().split("=", 1) for w in words[1:] if "=" in w)

    def number(self, text: str, what: str = "") -> float:
        value = parse_value(text)
        if value is None:
            raise self.card.error(f"{self.name}: {what + ' ' if what else ''}'{text}' is not a number.")
        return value

    def take(self, key: str, default: float | None = None) -> float | None:
        return self.number(self.pairs.pop(key), key) if key in self.pairs else default

    def count(self) -> float:
        """How many of the part there are in parallel."""
        many = self.take("m", 1.0)
        if many <= 0:
            raise self.card.error(f"{self.name}: the multiplier M must be greater than zero.")
        return many

    def nodes(self, count: int, also: str = "") -> list[str]:
        """Take ``count`` nodes from the front; ``also`` says what must follow them."""
        if len(self.plain) < count + bool(also):
            raise self.card.error(f"{self.name} needs {count} nodes{f' and {also}' if also else ''}.")
        nodes, self.plain = self.plain[:count], self.plain[count:]
        return nodes

    def done(self) -> None:
        """Complain about anything that was not understood: it would make a difference to the results."""
        left = [f"{k}={v}" for k, v in self.pairs.items()] + self.plain
        if left:
            raise self.card.error(f"{self.name}: '{' '.join(left)}' is not supported.")


class _Reader:
    def __init__(self, top: Definition, params: dict[str, float]):
        self.top = Instance(top, values=dict(params))
        self.elements: list[Element] = []
        self.refs: set[str] = set()  # in lower case
        self.nets: dict[str, str] = {GROUND: GROUND, "gnd": GROUND}
        self.shared: set[str] = set()  # nodes named by .global
        self.errors: dict[str, NetlistError] = {}
        self.failures = 0
        self.models: dict[str, str] = {}  # name -> its .model line
        self.notes: list[str] = []
        self.borrowed: dict[str, str] = {}  # built-in models used
        self.dropped_ic: list[str] = []
        self.shorted: list[str] = []
        self.currents: list[tuple[Element, list[str], Card]] = []  # sources controlled by the current in others
        self.stop: float | None = None  # of the .tran line
        self.start_volts: dict[str, float] = {}  # from .ic, by net in lower case
        self.built_in = ModelLibrary()
        for text in data_files(".lib").values():
            self.built_in.read(text)

    # -- names and numbers ---------------------------------------------------------------
    def net(self, name: str, at: Instance) -> str:
        key = name.lower()
        if key in (GROUND, "gnd"):
            return GROUND
        if key in at.nodes:
            return at.nodes[key]
        if key in self.shared:
            return self.nets.setdefault(key, name)
        return self.nets.setdefault((at.prefix + name).lower(), at.prefix + name)

    def expand(self, card: Card, at: Instance, text: str | None = None) -> str:
        """The line with each expression in braces or quotes replaced by its value."""
        try:
            return expand(card.text if text is None else text, at.param)
        except ExpressionError as exc:
            raise card.error(f"{exc}.") from exc

    def name(self, ref: str, card: Card) -> None:
        if ref.lower() in self.refs:
            raise card.error(f"the name {ref} is used more than once.")
        if len(self.refs) >= MAX_PARTS:
            raise NetlistError(f"The netlist has more than {MAX_PARTS:,} parts.")
        self.refs.add(ref.lower())

    def add(self, w: _Words, at: Instance, part: str, nodes: list[str], **props: float | str | None) -> Element:
        ref = at.prefix + w.name
        self.name(ref, w.card)
        pins = [(n, str(n), self.net(node, at)) for n, node in enumerate(nodes, 1)]
        texts = {k: v if isinstance(v, str) else repr(float(v)) for k, v in props.items() if v is not None}
        element = Element(ref, ref, part, w.name[0].upper(), pins, texts, {"type": part})
        self.elements.append(element)
        return element

    # -- the parts -----------------------------------------------------------------------
    def read(self, at: Instance) -> None:
        for card in at.definition.cards:
            letter = card.text[0].lower()
            try:
                if letter == "x":
                    self.subcircuit(card, at)
                    continue
                handler: Callable | None = getattr(self, f"part_{letter}", None)
                if handler is None:
                    name = card.text.split()[0]
                    raise card.error(f"{name}: {_NOT_SUPPORTED[letter]} are not supported yet." if letter in _NOT_SUPPORTED
                                     else f"'{name}' does not start with the letter of a part.")
                if letter in "eg" and _FORMULA.match(card.text):
                    raise card.error(f"{card.text.split()[0]}: sources defined by a formula, a table or a transfer function "
                                     "are not supported yet.")
                text = self.expand(card, at)
                if letter in "dqjm":  # their initial values are lists
                    text, found = re.subn(r"\bic\s*=\s*[^\s,=]+(\s*,\s*[^\s,=]+)*", " ", text, flags=re.IGNORECASE)
                    if found:
                        self.dropped_ic.append(at.prefix + card.text.split()[0])
                words = _Words(card, text)
                handler(words, at)
                words.done()
            except NetlistError as exc:
                self.fail(exc)

    def fail(self, error: NetlistError) -> None:
        """Keep the error and go on, to show several at once."""
        self.errors.setdefault(str(error), error)  # a subcircuit used twice has each error twice
        self.failures += 1
        if self.failures > MAX_FAILURES:
            self.check()

    def check(self) -> None:
        if not self.errors:
            return
        shown = list(self.errors)[:MAX_ERRORS]
        if len(self.errors) > MAX_ERRORS:
            shown.append(f"and {len(self.errors) - MAX_ERRORS} more.")
        raise NetlistError("\n".join(shown), next(iter(self.errors.values())).line)

    def subcircuit(self, card: Card, at: Instance) -> None:
        words, given = _split_params(card.text)
        name = words[0]
        words = [w for w in re.sub(r"[(),]", " ", " ".join(words[1:])).split() if w != "/"]
        if not words:
            raise card.error(f"{name} does not name a subcircuit.")
        kind = words.pop().lower()
        home = next((h for h in at.homes() if kind in h.definition.subckts), None)
        if home is None:
            raise card.error(f"{name}: there is no .subckt called '{kind}'. Add it, or an .include line for the file that has it.")
        definition = home.definition.subckts[kind]
        if len(words) != len(definition.ports):
            raise card.error(f"{name} connects {len(words)} nodes, but {definition.name} has {len(definition.ports)}.")
        caller: Instance | None = at
        while caller:
            if caller.definition is definition:
                raise card.error(f"{name}: the subcircuit {definition.name} contains itself.")
            caller = caller.caller
        prefix = f"{at.prefix}{name}:"
        self.name(prefix[:-1], card)
        nodes = dict(zip(definition.ports, (self.net(w, at) for w in words), strict=True))
        inner = Instance(definition, prefix, nodes, at, home)
        for key, text in given.items():
            try:
                inner.values[key] = evaluate(_bare(text), at.param)
            except ExpressionError as exc:
                raise card.error(f"{name}: {exc}.") from exc
        if "m" in given and "m" not in definition.params and inner.values["m"] != 1:
            raise card.error(f"{name}: a multiplier on a subcircuit is not supported.")
        self.read(inner)

    def _value(self, w: _Words, key: str) -> float:
        if key in w.pairs:
            return w.take(key)
        if not w.plain:
            raise w.card.error(f"{w.name} has no value.")
        text = w.plain.pop(0)
        value = parse_value(text)
        if value is None:
            raise w.card.error(f"{w.name}: '{text}' is not a number. Models for this part are not supported.")
        return value

    def part_r(self, w: _Words, at: Instance) -> None:
        nodes = w.nodes(2)
        ohms = self._value(w, "r") / w.count()
        for key in ("tc", "tc1", "tc2", "noisy", "noise"):  # everything runs at 27 C
            if w.pairs.pop(key, None) and key == "tc" and w.plain:
                w.plain.pop()
        if ohms == 0:
            ohms = SMALLEST_OHMS
            self.shorted.append(at.prefix + w.name)
        self.add(w, at, "resistor", nodes, value=ohms)

    def part_c(self, w: _Words, at: Instance) -> None:
        nodes, farads, many = w.nodes(2), self._value(w, "c"), w.count()
        extra = {name: w.take(key) / many for name, key in (("esr", "rser"), ("esl", "lser")) if key in w.pairs}
        self.add(w, at, "capacitor", nodes, value=farads * many, ic=w.take("ic"), **extra)

    def part_l(self, w: _Words, at: Instance) -> None:
        nodes, henries, many = w.nodes(2), self._value(w, "l"), w.count()
        self.add(w, at, "inductor", nodes, value=henries / many, ic=w.take("ic"), **({"esr": w.take("rser") / many} if "rser" in w.pairs else {}))

    def part_k(self, w: _Words, at: Instance) -> None:
        if "k" in w.pairs:
            w.plain.append(w.pairs.pop("k"))
        if len(w.plain) < 3:
            raise w.card.error(f"{w.name} needs two or more inductors and a coupling factor.")
        *coils, k = w.plain
        w.plain = []
        self.add(w, at, "coupling", [], inductors=" ".join(at.prefix + c for c in coils), k=w.number(k))

    def part_v(self, w: _Words, at: Instance) -> None:
        nodes, props = w.nodes(2), self._source(w)
        port, z0 = props.pop("port", None), props.pop("z0", 50.0)
        if port is None:
            self.add(w, at, "vdc", nodes, **props)
            return
        if port != int(port) or port < 1:
            raise w.card.error(f"{w.name}: the port number must be 1 or more.")
        ac = {k: props.pop(k) for k in ("ac", "ac_phase") if k in props}
        if props.get("waveform") or props.get("value"):
            # the port only knows its AC level, so what it does in time is a source in series
            inside = f"{w.name}#source"
            level = _Words(w.card, inside)
            self.add(level, at, "vdc", [inside, nodes[1]], **props)
            nodes = [nodes[0], inside]
        self.add(w, at, "rfport", nodes, num=str(int(port)), z0=z0, **ac)

    def part_i(self, w: _Words, at: Instance) -> None:
        nodes, props = w.nodes(2), self._source(w)
        if "port" in props:
            raise w.card.error(f"{w.name}: only a voltage source can be a port.")
        self.add(w, at, "idc", nodes, **{k: v for k, v in props.items() if k != "z0"})

    def _source(self, w: _Words) -> dict[str, float | str]:
        """The DC level, AC level, waveform and port of an independent source."""
        props: dict[str, float | str] = {}
        words, w.plain = [x.lower() for x in w.plain], []

        def numbers(most: int = 1_000_000) -> list[float]:
            found: list[float] = []
            while words and len(found) < most and parse_value(words[0]) is not None:
                found.append(parse_value(words.pop(0)))
            return found

        for key, name in (("dc", "dc"), ("ac", "ac"), ("portnum", "port"), ("z0", "z0")):
            if key in w.pairs:
                props[name] = w.take(key)
        if "ac" in props:
            props["ac_phase"] = (numbers(1) or [0.0])[0]
        while words:
            word = words[0]
            if parse_value(word) is not None and "dc" not in props:
                props["dc"] = numbers(1)[0]
                continue
            words.pop(0)
            if word == "dc" and "dc" not in props:
                props["dc"] = (numbers(1) or [0.0])[0]
            elif word == "ac" and "ac" not in props:
                given = numbers(2)
                props["ac"], props["ac_phase"] = given + [1.0, 0.0][len(given):]
            elif word in ("portnum", "z0") and words:
                props["port" if word == "portnum" else word] = w.number(words.pop(0), word)
            elif word in _WAVES and "waveform" not in props:
                props.update(self._wave(w, _WAVES[word], numbers()))
            else:
                raise w.card.error(f"{w.name}: '{word}' is not supported here.")
        if "waveform" not in props:
            props["value"] = props.pop("dc", 0.0)
        elif props["waveform"] == "vpwl" and "td" in w.pairs:
            props["td"] = w.take("td")
        return props

    def _wave(self, w: _Words, kind: str, values: list[float]) -> dict[str, float | str]:
        if kind == "vpwl":
            if len(values) < 2 or len(values) % 2 or any(b <= a for a, b in zip(values[::2], values[2::2], strict=False)):
                raise w.card.error(f"{w.name}: PWL needs time and value pairs with rising times, such as: PWL(0 0 1m 1)")
            return {"waveform": kind, "points": " ".join(map(repr, values))}
        keys = _WAVE_KEYS[kind]
        if not _WAVE_NEEDS[kind] <= len(values) <= len(keys):
            raise w.card.error(f"{w.name}: this waveform needs {_WAVE_NEEDS[kind]} to {len(keys)} numbers, and has {len(values)}.")
        props: dict[str, float | str] = {"waveform": kind, **dict(zip(keys, values, strict=False))}
        if kind == "vsin" and not props.get("freq"):
            props["freq"] = 1 / self.stop if self.stop else 0.0  # SPICE's default: one cycle in the run
        if kind == "vpulse" and not props.get("pw") and self.stop:
            props["pw"] = self.stop  # zero also stands for SPICE's default, the length of the run
        return props

    # -- controlled sources ----------------------------------------------------------------
    def part_e(self, w: _Words, at: Instance) -> None:
        self._controlled(w, at, "linear_voltage", by_current=False)

    def part_g(self, w: _Words, at: Instance) -> None:
        self._controlled(w, at, "linear_current", by_current=False)

    def part_h(self, w: _Words, at: Instance) -> None:
        self._controlled(w, at, "linear_voltage", by_current=True)

    def part_f(self, w: _Words, at: Instance) -> None:
        self._controlled(w, at, "linear_current", by_current=True)

    def _controlled(self, w: _Words, at: Instance, kind: str, by_current: bool) -> None:
        nodes, each = w.nodes(2, "what controls it"), 1 if by_current else 2
        first, count = w.plain[0].lower(), 1
        if first == "poly":
            count = int(w.number(w.plain[1])) if len(w.plain) > 1 else 0
            w.plain = w.plain[2:]
        controls = w.nodes(count * each, "a gain") if count > 0 else []
        numbers = [w.number(x) for x in w.plain]
        w.plain = []
        constant = 0.0
        if first != "poly":
            if len(numbers) != 1:
                raise w.card.error(f"{w.name} needs one gain, and has {len(numbers)}.")
        elif not controls:
            raise w.card.error(f"{w.name}: could not read the POLY.")
        elif not (count == 1 and len(numbers) == 1):  # a lone number for one input is its gain, not the constant
            constant, *numbers = numbers
        gains = (numbers + [0.0] * count)[:count]
        if any(numbers[count:]):
            raise w.card.error(f"{w.name}: a POLY with squares or products of its inputs is not supported yet.")
        scale = w.count() if kind == "linear_current" else 1.0
        texts = {"gains": " ".join(repr(g * scale) for g in gains), "constant": constant * scale}
        if by_current:
            self.currents.append((self.add(w, at, kind, nodes, **texts), [at.prefix + c for c in controls], w.card))
        else:
            self.add(w, at, kind, nodes + controls, **texts)

    # -- lines and semiconductors ------------------------------------------------------------
    def part_t(self, w: _Words, at: Instance) -> None:
        nodes, z0 = w.nodes(4), w.take("z0", w.take("zo"))
        freq, length, delay = w.take("f"), w.take("nl", 0.25), w.take("td")
        if delay is None and freq:
            delay = length / freq
        if z0 is None or delay is None:
            raise w.card.error(f"{w.name} needs an impedance and a delay, such as: Z0=50 TD=1n")
        self.add(w, at, "tline", nodes, z0=z0, td=delay)

    def _find_model(self, name: str, at: Instance) -> tuple[str, str] | None:
        """The model's full name and its kind, such as NPN."""
        for home in at.homes():
            card = home.definition.models.get(name.lower())
            if card:
                full = home.prefix + card.text.split()[1]
                text = self.expand(card, home).split(None, 2)[2]
                self.models.setdefault(full.lower(), f".model {full} {text}")
                return full, re.split(r"[\s(]", text, maxsplit=1)[0].upper()
        try:
            return name, self.built_in.lookup(name).kind
        except KeyError:
            return None

    def _device(self, w: _Words, at: Instance, kinds: tuple[str, ...], fewest: int, most: int):
        """The nodes, model name and kind of a semiconductor's line, and how many devices it stands for."""
        w.plain = [x for x in w.plain if x.lower() != "off"]
        found = None
        for i in range(fewest, min(most + 1, len(w.plain))):
            found = self._find_model(w.plain[i], at)
            if found:
                break
        if not found:
            if len(w.plain) <= fewest:
                raise w.card.error(f"{w.name} needs {fewest} nodes and a model.")
            i = most if len(w.plain) > most and parse_value(w.plain[most]) is None else fewest
            raise w.card.error(f"{w.name}: there is no model called '{w.plain[i]}'. Add its .model line, or an .include "
                               "line for the file that has it.")
        name, kind = found
        if kind not in kinds:
            raise w.card.error(f"{w.name}: {w.plain[i]} is a {kind} model, "
                               + (f"but this part needs {' or '.join(kinds)}." if kind in FAMILY else "which is not supported yet."))
        if name.lower() not in self.models:
            self.borrowed[name.lower()] = name
        nodes = w.plain[:i]
        w.plain = w.plain[i + 1:]
        count = w.count()
        if kinds[0] != "NMOS":
            count *= w.take("area", w.number(w.plain.pop(0), "area") if w.plain else 1.0)
        for key in ("temp", "dtemp"):
            if w.take(key, 0.0 if key == "dtemp" else 27.0) != (0 if key == "dtemp" else 27):
                raise w.card.error(f"{w.name}: {key} is not supported. Everything runs at 27 °C.")
        return nodes, {"model": name, "area": count}, kind

    def part_d(self, w: _Words, at: Instance) -> None:
        nodes, props, _kind = self._device(w, at, ("D",), 2, 2)
        self.add(w, at, "diode", nodes, **props)

    def part_q(self, w: _Words, at: Instance) -> None:
        nodes, props, kind = self._device(w, at, ("NPN", "PNP"), 3, 4)
        if len(nodes) == 4:
            self.add(w, at, "bipolar_with_substrate", nodes, kind=kind, **props)
        else:
            self.add(w, at, kind.lower(), nodes, **props)

    def part_j(self, w: _Words, at: Instance) -> None:
        nodes, props, kind = self._device(w, at, ("NJF", "PJF"), 3, 3)
        self.add(w, at, kind.lower(), nodes, **props)

    def part_m(self, w: _Words, at: Instance) -> None:
        nodes, props, kind = self._device(w, at, ("NMOS", "PMOS"), 3, 4)
        if len(nodes) == 3:
            raise w.card.error(f"{w.name} needs four nodes: drain, gate, source and body.")
        keys = {"w": "width", "l": "length", "ad": "drain_area", "as": "source_area", "pd": "drain_edge",
                "ps": "source_edge", "nrd": "drain_squares", "nrs": "source_squares"}
        size = {name: w.take(key) for key, name in keys.items()}
        self.add(w, at, "mosfet_with_body", nodes, kind=kind, **props, **size)

    # -- switches ----------------------------------------------------------------------------
    def _switch(self, w: _Words, at: Instance, kinds: tuple[str, str]) -> dict[str, str]:
        name, start = w.plain.pop(0), "off"
        if w.plain and w.plain[0].lower() in ("on", "off"):
            start = w.plain.pop(0).lower()
        found = self._find_model(name, at)
        if not found:
            raise w.card.error(f"{w.name}: there is no model called '{name}'. Add a line such as: .model {name} "
                               f"{kinds[0]}({'VT=1 VH=0.1' if kinds[0] == 'SW' else 'IT=1m IH=0.1m'} RON=1 ROFF=1Meg)")
        if found[1] not in kinds:
            raise w.card.error(f"{w.name}: {name} is a {found[1]} model, but this part needs {' or '.join(kinds)}.")
        return {"model": found[0], "kind": found[1], "start": start}

    def part_s(self, w: _Words, at: Instance) -> None:
        nodes = w.nodes(4, "a model")
        self.add(w, at, "switch_with_model", nodes, **self._switch(w, at, ("SW", "VSWITCH")))

    def part_w(self, w: _Words, at: Instance) -> None:
        nodes, source = w.nodes(2), w.nodes(1, "a model")
        element = self.add(w, at, "switch_with_model", nodes, **self._switch(w, at, ("CSW", "ISWITCH")))
        self.currents.append((element, [at.prefix + source[0]], w.card))

    # -- afterwards --------------------------------------------------------------------------
    def connect_currents(self) -> None:
        """F and H sources name a voltage source, which may come later in the file."""
        kinds = {e.refdes.lower(): e for e in self.elements}
        for element, names, card in self.currents:
            found = [kinds.get(n.lower()) for n in names]
            for name, source in zip(names, found, strict=True):
                if source is None or source.symbol_id not in ("vdc", "rfport"):
                    self.fail(card.error(f"{element.refdes}: there is no voltage source called {name}."))
                    break
            else:
                element.props["sources"] = " ".join(s.refdes for s in found)

    def join_ports(self) -> list[str]:
        """Find the RF ports of an exported schematic, and return their names.

        schemcap writes the port P1 as a resistor RP1 to a node P1_s, and a source VP1 from there. The port's
        number is not in the file, so it is taken from the name, which is what a new port gets.
        """
        parts = {e.refdes.lower(): e for e in self.elements}
        uses = Counter(net for e in self.elements for _n, _name, net in e.pins)
        controlling = {name for e in self.elements for name in e.props.get("sources", "").split()}
        found = []
        for source in [e for e in self.elements if e.symbol_id == "vdc"]:
            name = source.refdes[1:]
            resistor = parts.get(f"r{name}".lower())
            digits = re.search(r"\d+$", name)
            inner = source.pins[0][2]
            if (not resistor or not digits or inner.lower() != f"{name}_s".lower() or resistor.pins[1][2] != inner
                    or uses[inner] != 2 or source.refdes in controlling or name.lower() in parts
                    or "waveform" in source.props or float(source.props["value"]) or float(resistor.props["value"]) <= 0):
                continue
            pins = [(1, "1", resistor.pins[0][2]), (2, "2", source.pins[1][2])]
            props = {"num": str(int(digits.group())), "z0": resistor.props["value"],
                     **{k: v for k, v in source.props.items() if k in ("ac", "ac_phase")}}
            port = Element(name, name, "rfport", "P", pins, props, {"type": "rfport"})
            self.elements[self.elements.index(resistor)] = port
            self.elements.remove(source)
            found.append(name)
        return found

    def start_from(self, volts: dict[str, float]) -> None:
        """With uic, .ic node voltages charge every capacitor that has no initial value of its own."""
        for e in self.elements:
            if e.symbol_id == "capacitor" and "ic" not in e.props:
                a, b = (volts.get(net.lower(), 0.0) for _n, _name, net in e.pins)
                if a != b:
                    e.props["ic"] = repr(a - b)


_NODE_VOLTAGE = re.compile(r"v\s*\(\s*([^\s()]+)\s*\)\s*=\s*(\S+)", re.IGNORECASE)


def _analyses(dots: list[Card], script: list[Card], reader: _Reader) -> tuple[list[str], list[str]]:
    """The analysis lines to run, and notes on the lines that were left out."""
    lines, skipped, notes = [], [], []
    from_script = [Card(f".{c.text}", c.line, c.file) for c in script if f".{c.word}" in ANALYSES]
    if from_script and not any(c.word in ANALYSES for c in dots):
        dots = dots + from_script
        notes.append("From the .control section, only the analysis lines were used.")
    elif script:
        notes.append("The .control section was not used.")
    for card in dots:
        word = card.word
        if word in CHOICES:
            raise card.error(f"{word} is not supported yet.")
        text = reader.expand(card, reader.top)
        if word in ANALYSES:
            words = text.split()
            lines.append(" ".join([".ac" if word == ".sp" else word, *words[1:]]))
            if word == ".sp":
                lines[-1] = " ".join(lines[-1].split()[:5])
        elif word in (".step", GLOBAL_Q):
            lines.append(text)
        elif word == ".global":
            pass  # already seen
        elif word in (".temp", ".options", ".option", ".opt"):
            pairs = {k: parse_value(v) for k, v in _assignments(text).items()}
            if word == ".temp" and text.split()[1:] != ["27"] or pairs.get("temp", 27) != 27:
                notes.append("The temperature setting was not used: everything runs at 27 °C.")
            sizes = sorted({"scale", "defw", "defl", "defad", "defas"} & pairs.keys())
            if sizes:
                raise card.error(f"the option {', '.join(sizes)} is not supported. Give each MOSFET its own sizes.")
        elif word == ".ic":
            reader.start_volts.update({n.lower(): v for n, t in _NODE_VOLTAGE.findall(text)
                                       if (v := parse_value(t)) is not None})
        elif word not in SILENT:
            skipped.append(word)
    if skipped:
        notes.append(f"These lines are not supported and were left out: {', '.join(dict.fromkeys(skipped))}.")
    return lines, notes


def _title_note(title: str) -> list[str]:
    """People forget that the first line is the title, and SPICE says nothing."""
    words = title.split()
    part = len(words) >= 4 and re.fullmatch(r"[A-Za-z]\w*\d\w*", words[0]) and (
        parse_value(words[3]) is not None or words[0][0].lower() in "vi" and words[3].lower() in ("dc", "ac"))
    if part or title.lower().startswith((".ac ", ".tran ", ".model ", ".param ", ".include ", ".lib ", ".subckt ")):
        return [f"The first line of a netlist is its title, so '{title}' was not used. Put a title above it."]
    return []


def read_netlist(text: str, folder: Path | None = None) -> Netlist:
    """Read a netlist. Files it includes are looked up in ``folder``."""
    lines = text.replace("\r\n", "\n").lstrip("\ufeff").split("\n")
    title = lines[0].strip()
    cards = _Files().follow(cards_of(lines[1:], 2), folder or Path())
    top, dots, script = _define(cards)
    # .step param lines come first: the parts need a value for the parameter, whether .param gives one or not
    first: dict[str, float] = {}
    for card in dots:
        if card.word == ".step" and "param" in card.text.lower().split()[1:3]:
            try:
                step = parse_step(_Reader(top, first).expand(card, Instance(top, values=dict(first))))
            except NetlistError:
                raise
            except SimulationError as exc:
                raise card.error(str(exc)) from exc
            first[step.target.lower()] = step.values[0]
    circuit, notes = _expand(title, top, dots, script, first)

    def with_params(params: dict[str, float]) -> Circuit:
        return _expand(title, top, dots, script, {k.lower(): v for k, v in params.items()})[0]

    return Netlist(circuit, notes, with_params)


def _expand(title: str, top: Definition, dots: list[Card], script: list[Card], params: dict[str, float]) -> tuple[Circuit, list[str]]:
    reader = _Reader(top, params)
    for card in dots:
        if card.word == ".global":
            reader.shared.update(w.lower() for w in card.text.split()[1:])
    directives, notes = _analyses(dots, script, reader)
    tran = next((d.split() for d in directives if d.lower().startswith(".tran")), [])
    times = [v for v in map(parse_value, tran[1:]) if v is not None]
    reader.stop = times[min(1, len(times) - 1)] if times else None
    reader.read(reader.top)
    reader.connect_currents()
    ports = reader.join_ports()
    reader.check()
    notes = _title_note(title) + notes
    if not reader.elements:
        raise NetlistError("\n".join(["The netlist has no parts.", *notes]))
    nets = {net for e in reader.elements for _n, _name, net in e.pins}
    if GROUND not in nets:
        raise NetlistError("The netlist has no node 0, which is ground.")
    if all(d.lower().startswith((".step", GLOBAL_Q)) for d in directives):
        raise NetlistError("The netlist does not say what to run. Add a line such as .ac dec 20 10 1Meg for a frequency "
                           "response, .tran 1u 10m for waveforms, or .dc V1 0 5 0.1 for a sweep.")
    if reader.start_volts:
        if tran and tran[-1].lower() == "uic":
            reader.start_from(reader.start_volts)
        else:
            notes.append("The .ic line was not used. Add uic to the end of the .tran line to start from it.")
    if reader.dropped_ic:
        notes.append(f"The initial values of {', '.join(reader.dropped_ic)} were not used: only those of capacitors and "
                     "inductors are.")
    if ports:
        notes.append(f"Read as RF ports, numbered by their names: {', '.join(ports)}.")
    if reader.shorted:
        notes.append(f"Zero ohms was taken as 1 mΩ in {', '.join(reader.shorted)}.")
    if reader.borrowed:
        notes.append(f"The netlist has no .model line for {', '.join(reader.borrowed.values())}, so cktsim's own "
                     "approximate model was used.")
    title = title.lstrip("*").strip() or "Netlist"
    circuit = Circuit(title, reader.elements, {n: Net(n) for n in nets}, "\n".join([*directives, *reader.models.values()]))
    unused = sorted(params.keys() - reader.top.looked_up)
    if unused:
        raise NetlistError(f"The .step line changes the parameter {unused[0]}, but nothing in the netlist uses it.")
    return circuit, notes
