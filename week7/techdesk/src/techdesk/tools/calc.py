"""Safe AST-based calculator tool (FR-9, UC-04).

Ported from ``week5/day1/core.py`` and hardened. The week 5 version had three holes:

- ``pow`` was an allowed *function*, which skipped the exponent check:
  ``pow(9, pow(9, 9))`` would hang the process.
- Only the exponent was limited, so ``((10**999)**999)**999`` still built a huge integer.
- ``True``/``False`` passed the number check (``bool`` is a subclass of ``int``).

Here every power goes through one guarded function that estimates the result size
*before* computing it, every intermediate result is size-checked, and input length is
capped (deep nesting can't blow the parser's recursion limit). Nothing is ever passed
to ``eval``. Errors come back as a value, never as an exception (TC-CALC-05).
"""

import ast
import math
import operator
from collections.abc import Callable
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

MAX_EXPRESSION_CHARS = 300
MAX_MAGNITUDE = 1e15  # results bigger than this are rejected (no hardware math needs more)

Expression = Annotated[
    str,
    Field(
        min_length=1,
        max_length=MAX_EXPRESSION_CHARS,
        description=(
            "Arithmetic expression, e.g. '4.5 / 5 * 1000' or 'sqrt(2) * 3'. Supports + - * / "
            "// % ** ^, parentheses, pi, e and sqrt, abs, round, log, log10, exp, sin, cos, "
            "tan, min, max."
        ),
    ),
]


class CalculatorInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expression: Expression


class CalcResult(BaseModel):
    expression: str
    result: float | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class CalcError(ValueError):
    """An expression we refuse or cannot evaluate. The message is shown to the user."""


def _check(value: float) -> float:
    if isinstance(value, complex) or not math.isfinite(value) or abs(value) > MAX_MAGNITUDE:
        raise CalcError("result too large or not a real number")
    return value


def _safe_pow(base: float, exponent: float) -> float:
    if base == 0 and exponent < 0:
        raise CalcError("division by zero")
    if abs(base) > 1 and exponent * math.log10(abs(base)) > math.log10(MAX_MAGNITUDE):
        raise CalcError("result too large")  # decided *before* computing anything
    return _check(operator.pow(base, exponent))


def _div(a: float, b: float) -> float:
    if b == 0:
        raise CalcError("division by zero")
    return a / b


def _floordiv(a: float, b: float) -> float:
    if b == 0:
        raise CalcError("division by zero")
    return a // b


def _mod(a: float, b: float) -> float:
    if b == 0:
        raise CalcError("division by zero")
    return a % b


_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: _div,
    ast.FloorDiv: _floordiv,
    ast.Mod: _mod,
    ast.Pow: _safe_pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_FUNCS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "min": min,
    "max": max,
    # no "pow": it would bypass _safe_pow (week 5 bug)
}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int | float)
        and not isinstance(node.value, bool)
    ):
        return _check(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _check(_BIN_OPS[type(node.op)](_eval(node.left), _eval(node.right)))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCS
        and not node.keywords
    ):
        args = [_eval(a) for a in node.args]
        try:
            return _check(_FUNCS[node.func.id](*args))
        except (TypeError, ValueError, OverflowError) as exc:
            if isinstance(exc, CalcError):
                raise
            raise CalcError(f"{node.func.id}(): {exc}") from None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in _FUNCS:
            raise CalcError(f"{node.func.id}() takes positional arguments only")
        raise CalcError(f"function '{node.func.id}' is not allowed")
    if isinstance(node, ast.Name):
        raise CalcError(f"unknown name '{node.id}'")
    raise CalcError(f"unsupported syntax: {type(node).__name__}")


def calculate(expression: str) -> CalcResult:
    """Evaluate an arithmetic expression safely. Never raises; errors are in ``error``."""
    expr = expression.strip()
    if not expr:
        return CalcResult(expression=expression, error="empty expression")
    if len(expr) > MAX_EXPRESSION_CHARS:
        return CalcResult(
            expression=expr[:50] + "…", error=f"expression longer than {MAX_EXPRESSION_CHARS}"
        )
    expr = expr.replace("^", "**")  # people (and LLMs) often write ^ for power
    try:
        tree = ast.parse(expr, mode="eval")
        value = _eval(tree)
    except CalcError as exc:
        return CalcResult(expression=expr, error=str(exc))
    except SyntaxError:
        return CalcResult(expression=expr, error="malformed expression")
    except (OverflowError, RecursionError, MemoryError):
        return CalcResult(expression=expr, error="result too large")
    result = float(value)
    return CalcResult(expression=expr, result=round(result, 10))
