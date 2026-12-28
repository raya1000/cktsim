"""Arithmetic in SPICE netlists: ``{2*pi*f0}`` and ``.param`` values."""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable

from schemcap.core.values import parse_value

_NUMBER = re.compile(r"(?<![\w.])(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?[A-Za-zµμ]*")
_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
              ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCTIONS = {"sqrt": math.sqrt, "exp": math.exp, "ln": math.log, "log": math.log, "log10": math.log10, "sin": math.sin,
              "cos": math.cos, "tan": math.tan, "atan": math.atan, "atan2": math.atan2, "arctan": math.atan,
              "abs": abs, "min": min, "max": max, "pow": math.pow, "int": math.trunc}
_CONSTANTS = {"pi": math.pi}


class ExpressionError(ValueError):
    pass


def evaluate(text: str, lookup: Callable[[str], float]) -> float:
    """The value of ``text``. ``lookup`` gives a parameter's value by its lower-case name, or raises ExpressionError."""
    def number(m: re.Match) -> str:
        value = parse_value(m.group())
        if value is None:
            raise ExpressionError(f"'{m.group()}' is not a number")
        return repr(value)

    def value(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            return node.value
        if isinstance(node, ast.Name):
            name = node.id.lower()
            return _CONSTANTS[name] if name in _CONSTANTS else lookup(name)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](value(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            function = _FUNCTIONS.get(node.func.id.lower())
            if function:
                return float(function(*map(value, node.args)))
            raise ExpressionError(f"the function {node.func.id} is not supported")
        raise ExpressionError(f"could not work out '{text.strip()}'")

    try:
        result = value(ast.parse(_NUMBER.sub(number, text.strip()).replace("^", "**"), mode="eval").body)
    except ExpressionError:
        raise
    except (SyntaxError, ArithmeticError, ValueError, TypeError, RecursionError) as exc:
        raise ExpressionError(f"could not work out '{text.strip()}'") from exc
    if isinstance(result, complex) or not math.isfinite(result):
        raise ExpressionError(f"'{text.strip()}' has no finite real value")
    return result
