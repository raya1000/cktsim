"""``.param`` lines and ``{expressions}`` in a schematic. Netlists have theirs worked out as they are read."""

from __future__ import annotations

import re
from dataclasses import replace

from schemcap.core.netlist import Circuit

from .errors import SimulationError
from .expressions import ExpressionError
from .mega import meg_directives, meg_props
from .spice import Card, Definition, Instance, NetlistError, cards_of, expand, param_line
from .sweeps import parse_step

PANEL = "Simulation panel"
ON_SCHEMATIC = "* Directives on the schematic"  # the lines after this one are those placed on the drawing
BRACES = re.compile(r"\{[^{}]*\}")  # quotes mean nothing in a schematic
WORDS = (".param", ".params", ".parameter")


def words_of(text: str) -> list[str]:
    """Split at spaces, but not inside braces."""
    return re.findall(r"(?:\{[^{}]*\}|[^\s{}]|[{}])+", text)


class Parameters:
    """The parameters that the Simulation panel defines.

    ``given`` replaces some of their values. Without it, those that a ``.step param`` line
    steps have their first value, so they need no ``.param`` line.
    """

    def __init__(self, directives: str, given: dict[str, float] | None = None):
        lines = meg_directives(directives).splitlines()
        end = lines.index(ON_SCHEMATIC) if ON_SCHEMATIC in lines else len(lines)
        cards = cards_of(lines[:end], 1, PANEL)
        for line in lines[end + 1:]:
            cards += cards_of([line], 0, f"The directive {line}")
        table: dict[str, tuple[str, Card]] = {}
        for card in cards:
            if card.word in WORDS:
                table.update({k: (v, card) for k, v in param_line(card).items()})
        self.given = {k.lower(): v for k, v in (given or {}).items()}
        self.top = Instance(Definition(params=table), values=dict(self.given))
        self.lines = [card for card in cards if card.word not in WORDS]
        if given is None:
            for card in self.lines:
                if card.word == ".step" and "param" in card.text.lower().split()[1:3]:
                    try:
                        step = parse_step(self._line(card))
                    except NetlistError:
                        raise
                    except SimulationError as exc:
                        raise card.error(str(exc)) from exc
                    self.given[step.target.lower()] = step.values[0]
                    self.top = Instance(self.top.definition, values=dict(self.given))

    def _line(self, card: Card) -> str:
        try:
            return self.text(card.text)
        except ExpressionError as exc:
            raise card.error(f"{exc}.") from exc

    def text(self, text: str) -> str:
        """The text with each expression in braces replaced by its value. Raises ExpressionError."""
        return BRACES.sub(lambda m: expand(m.group(), self.top.param), text)

    def props(self, props: dict[str, str]) -> dict[str, str]:
        """A part's settings as the simulator reads them. Raises ExpressionError."""
        return {k: self.text(v) for k, v in meg_props(props).items()}

    def apply(self, circuit: Circuit) -> Circuit:
        """The circuit with numbers in the place of its expressions."""
        elements = []
        for e in circuit.elements:
            try:
                elements.append(replace(e, props=self.props(e.props)))
            except ExpressionError as exc:
                raise SimulationError(f"{e.refdes}: {exc}.") from exc
        directives = "\n".join(map(self._line, self.lines))
        unused = sorted(self.given.keys() - self.top.looked_up)
        if unused:
            raise SimulationError(f"The .step line changes the parameter {unused[0]}, but nothing in the schematic uses it. "
                                  f"To use it, type {{{unused[0]}}} as a part's value.")
        return replace(circuit, elements=elements, directives=directives)
