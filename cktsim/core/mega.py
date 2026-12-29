"""A capital M is mega in what is typed into a schematic, and ``m`` is milli.

SPICE does not tell capitals from small letters, so in netlists and model files M is milli. The two
meanings meet here only: a schematic's M is rewritten as Meg before anything reads or exports it.
"""

from __future__ import annotations

import re

_SCALE = re.compile(r"(?<![\w.])(?<![vViI]\()"  # not inside a name, nor the node of V(1M)
                    r"((?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)M(?!(?i:eg|il))(?=[A-Za-zΩω°]*(?![\w.]))")
_AS_POINT = re.compile(r"(?<![\w.])(\d+)M(\d+)(?=[A-Za-zΩω°]*(?![\w.]))")  # 4M7
_NAMES = {"model", "file", "subst"}  # settings that hold a name: 10M may be the start of one
_SPICE_LINES = (".model", ".include", ".incl", ".inc", ".lib")


def meg(text: str) -> str:
    """The text with ``2M`` written as ``2Meg``."""
    return _SCALE.sub(r"\1Meg", _AS_POINT.sub(r"\1.\2Meg", text))


def meg_props(props: dict[str, str]) -> dict[str, str]:
    return {k: v if k in _NAMES else meg(v) for k, v in props.items()}


def meg_directives(directives: str) -> str:
    """The Simulation panel's lines. Its .model lines are usually a maker's, so they stay as SPICE has them."""
    lines, spice = [], False
    for line in directives.splitlines():
        words = line.split(None, 1)
        if words and words[0].startswith("*"):
            lines.append(line)
            continue
        if words and not words[0].startswith("+"):
            spice = words[0].lower() in _SPICE_LINES
        lines.append(line if spice else meg(line))
    return "\n".join(lines)
