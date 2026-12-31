"""SPICE ``.model`` lines: reading them, and finding the one a part names."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path

from schemcap.core.values import parse_value

from ..library import data_files
from .errors import SimulationError

ALIASES = {
    "D": {"CJ0": "CJO", "CJ": "CJO", "PB": "VJ", "MJ": "M", "IK": "IKF", "VB": "BV"},
    "NPN": {"VA": "VAF", "VB": "VAR", "IK": "IKF", "PE": "VJE", "ME": "MJE", "PC": "VJC", "MC": "MJC",
            "CCS": "CJS", "PS": "VJS", "MS": "MJS"},
    "NMOS": {"VT0": "VTO", "U0": "UO"},
    "SW": {"VTH": "VT", "IT": "VT", "ITH": "VT", "IH": "VH", "ION": "VON", "IOFF": "VOFF"},  # amperes for a current
    "NJF": {"VT0": "VTO", "CGSO": "CGS", "CGDO": "CGD"},
}
FAMILY = {"D": "D", "NPN": "NPN", "PNP": "NPN", "NMOS": "NMOS", "PMOS": "NMOS", "NJF": "NJF", "PJF": "NJF",
          "SW": "SW", "VSWITCH": "SW", "CSW": "SW", "ISWITCH": "SW"}

USED = {
    "D": "IS N RS CJO VJ M TT BV IBV NBV FC IKF ISR NR",
    "NPN": "IS BF NF VAF IKF ISE NE BR NR VAR IKR ISC NC RB IRB RBM RE RC CJE VJE MJE TF XTF VTF ITF "
           "CJC VJC MJC XCJC TR CJS VJS MJS FC",
    "NMOS": "LEVEL VTO KP GAMMA PHI LAMBDA RD RS CBD CBS IS PB CGSO CGDO CGBO TOX NSUB UO LD FC",
    "SW": "VT VH RON ROFF VON VOFF",
    "NJF": "VTO BETA B LAMBDA RD RS CGS CGD PB IS FC",
}
# no effect here: noise, temperature laws (everything runs at 27 C), and catalogue data
# read here, but they only matter for a MOSFET whose netlist line gives its junction areas
PER_AREA = {"NMOS": "CJ MJ CJSW MJSW JS RSH".split()}
HARMLESS = set("KF AF EG XTI XTB TBV1 TBV2 TRS1 TRS2 TIKF TRE1 TRC1 TRB1 VTOTC BETATCE LEVEL "
               "MFG TYPE IAVE VPK IRMS ICRATING VCEO VDS RON QG T_MEASURED T_ABS W L "
               # per-area terms of a diode or JFET line, which has no such areas
               "CJ CJSW MJ MJSW JS JSSW RSH NRD NRS".split())


# for devices in parallel: what goes up with their number, what goes down, and the defaults of those that have one
SCALED = {
    "D": ("IS ISR IKF CJO IBV", "RS"),
    "NPN": ("IS ISE ISC IKF IKR IRB ITF CJE CJC CJS", "RB RBM RC RE"),
    "NMOS": ("COUNT IS CBD CBS", "RD RS RSH"),
    "NJF": ("BETA IS CGS CGD", "RD RS"),
}
DEFAULTS = {"D": {"IS": 1e-14, "IBV": 1e-3}, "NPN": {"IS": 1e-16}, "NMOS": {"IS": 1e-14, "COUNT": 1.0},
            "NJF": {"IS": 1e-14, "BETA": 1e-4}}


@dataclass
class Model:
    name: str
    kind: str  # "D", "NPN", "PNP", "NMOS", ...
    params: dict[str, float]
    ignored: list[str] = field(default_factory=list)  # parameters that would matter but are not modeled

    def get(self, key: str, default: float = 0.0) -> float:
        return self.params.get(key, default)

    def scaled(self, count: float) -> Model:
        """The model of ``count`` such devices in parallel."""
        if count == 1:
            return self
        if count <= 0:
            raise SimulationError(f"A device with the model {self.name} has an area or multiplier that is not above zero.")
        more, less = SCALED[FAMILY[self.kind]]
        params = {**DEFAULTS[FAMILY[self.kind]], **self.params}
        for keys, factor in ((more, count), (less, 1 / count)):
            params.update({k: params[k] * factor for k in keys.split() if k in params})
        return replace(self, params=params)


def _logical_lines(text: str) -> list[str]:
    lines: list[str] = []
    for raw in text.splitlines():
        line = re.split(r";|\s\$", raw, maxsplit=1)[0].strip()
        if not line or line.startswith("*"):
            continue
        if line.startswith("+") and lines:
            lines[-1] += " " + line[1:]
        else:
            lines.append(line)
    return lines


_MODEL = re.compile(r"^\.model\s+(\S+?)\s+([A-Za-z]+)\b(.*)$", re.IGNORECASE)
_PARAM = re.compile(r"([A-Za-z_]\w*)\s*=\s*([^\s,()]+)")


def _file_text(path: Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise SimulationError(f"Could not read the model file {path}: {exc.strerror or exc}.") from exc


class ModelLibrary:
    def __init__(self) -> None:
        self._models: dict[str, Model] = {}
        self._subckts: set[str] = set()
        self._other: dict[str, str] = {}  # models of a kind that is not supported

    def read(self, text: str) -> None:
        """Add the models in ``text``. A name that is already known keeps its first definition."""
        for line in _logical_lines(text):
            if line.lower().startswith(".subckt") and len(line.split()) > 1:
                self._subckts.add(line.split()[1].upper())
            m = _MODEL.match(line)
            if not m:
                continue
            name, kind = m.group(1).upper(), m.group(2).upper()
            if kind not in FAMILY:
                self._other.setdefault(name, kind)
                continue
            family = FAMILY[kind]
            params, ignored = {}, []
            for key, value in _PARAM.findall(m.group(3)):
                key = ALIASES[family].get(key.upper(), key.upper())
                number = parse_value(value)
                if key in USED[family].split() + PER_AREA.get(family, []) and number is not None:
                    params[key] = number
                elif key == "TNOM" and number == 27 or key in HARMLESS and key not in USED[family].split():
                    continue
                elif number != 0:
                    ignored.append(key)
            self._models.setdefault(name, Model(m.group(1), kind, params, ignored))

    def change(self, name: str, key: str, value: float) -> None:
        """Give a model's parameter another value, for .step."""
        model = self._models.get(name.strip().upper())
        if model is None:
            raise SimulationError(f"The .step line changes {name}({key}), but there is no model called {name}.")
        family = FAMILY[model.kind]
        key = ALIASES[family].get(key, key)
        if key not in USED[family].split() + PER_AREA.get(family, []):
            raise SimulationError(f"The .step line changes {name}({key}), but {model.kind} models have no parameter {key} here.")
        self._models[name.strip().upper()] = replace(model, params={**model.params, key: value})

    def read_file(self, path: Path) -> None:
        self.read(_file_text(path))

    def lookup(self, name: str) -> Model:
        return self._models[name.strip().upper()]

    def find(self, refdes: str, name: str, kind: str) -> Model:
        key = name.strip().upper()
        model = self._models.get(key)
        if model is None:
            if key in self._subckts:
                raise SimulationError(f"{refdes}: {name} is a .subckt model, which is not supported yet. "
                                      "Use a file that has a .model line for it.")
            if key in self._other:
                raise SimulationError(f"{refdes}: {name} is a {self._other[key]} model, which is not supported yet.")
            raise SimulationError(f"{refdes}: there is no model called '{name}'. List the file that has it under "
                                  "Model files in the Simulation panel.")
        if model.kind != kind:
            raise SimulationError(f"{refdes}: {name} is a {model.kind} model, but this part needs {kind}.")
        if model.get("LEVEL", 1) != 1:
            raise SimulationError(f"{refdes}: {name} is a level {model.get('LEVEL'):g} model. Only level 1 is supported.")
        return model


def load_models(files: list[str], directives: str = "", folder: Path | None = None) -> ModelLibrary:
    """Models typed in the Simulation panel win over the listed files, which win over the built-in ones."""
    library = ModelLibrary()
    library.read(directives)
    for name in files:
        library.read_file((folder or Path()) / name)
    for text in data_files(".lib").values():
        library.read(text)
    return library


def model_lines(files: list[str], directives: str = "", folder: Path | None = None) -> dict[str, str]:
    """The ``.model`` line of every model, by its name in capitals. The first one wins, as in ``load_models``."""
    texts = [directives, *(_file_text((folder or Path()) / name) for name in files)]
    found: dict[str, str] = {}
    for text in [*texts, *data_files(".lib").values()]:
        for line in _logical_lines(text):
            if m := _MODEL.match(line):
                found.setdefault(m.group(1).upper(), line)
    return found
