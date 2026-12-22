"""Safe calculator (TC-CALC-01…05) plus the week 5 holes that were fixed."""

import time

import pytest
from pydantic import ValidationError

from techdesk.tools.calc import MAX_EXPRESSION_CHARS, CalculatorInput, calculate


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2.25 * 4 + 1", 10.0),  # TC-CALC-01
        ("10 / (450 / 1000 * 5)", 4.4444444444),  # UC-04: hours on a 10 Wh battery
        ("7 // 2", 3.0),
        ("7 % 4", 3.0),
        ("-3 + +2", -1.0),
        ("2 ** 10", 1024.0),
        ("2 ^ 10", 1024.0),  # ^ is read as power
        ("sqrt(16)", 4.0),  # TC-CALC-02
        ("round(2.567, 2)", 2.57),
        ("round(pi, 4)", 3.1416),
        ("max(1, 5, 3) - min(4, 2)", 3.0),
        ("abs(-2.5)", 2.5),
        ("log10(1000)", 3.0),
        ("  1 + 1  ", 2.0),
    ],
)
def test_valid_expressions(expression: str, expected: float) -> None:
    out = calculate(expression)
    assert out.ok, out.error
    assert out.result == pytest.approx(expected)


@pytest.mark.parametrize(
    ("expression", "error"),
    [
        ("__import__('os').system('ls')", "unsupported syntax"),  # TC-CALC-03: attribute call
        ("__import__('os')", "function '__import__' is not allowed"),
        ("eval('1')", "function 'eval' is not allowed"),
        ("open('/etc/passwd').read()", "unsupported syntax"),
        ("().__class__.__bases__[0].__subclasses__()", "unsupported syntax"),
        ("x + 1", "unknown name 'x'"),
        ("lambda: 1", "unsupported syntax"),
        ("[1, 2]", "unsupported syntax"),
        ("'a' * 3", "unsupported syntax"),
        ("True + 1", "unsupported syntax"),  # bools are not numbers (week 5 hole)
        ("1 / 0", "division by zero"),  # TC-CALC-05
        ("1 // 0", "division by zero"),
        ("1 % 0", "division by zero"),
        ("0 ** -1", "division by zero"),
        ("sqrt(-1)", "sqrt(): math domain error"),
        ("round(1, 2, 3)", "round():"),
        ("sqrt(x=4)", "positional arguments only"),
        ("2 +", "malformed expression"),
        ("", "empty expression"),
        ("   ", "empty expression"),
    ],
)
def test_rejected_cleanly(expression: str, error: str) -> None:
    out = calculate(expression)
    assert not out.ok
    assert out.result is None
    assert out.error is not None and error in out.error


@pytest.mark.parametrize(
    "bomb",
    [
        "9**9**9",  # TC-CALC-04
        "pow(9, pow(9, 9))",  # week 5 hole: pow() skipped the exponent check
        "((10**999)**999)**999",  # week 5 hole: only the exponent was limited
        "10**16",
        "exp(1000)",
        "99999999 * 99999999 * 99999999",
        "(-10) ** 17",
    ],
)
def test_bombs_rejected_fast(bomb: str) -> None:
    start = time.perf_counter()
    out = calculate(bomb)
    assert not out.ok
    assert time.perf_counter() - start < 0.1  # decided before computing anything big


def test_negative_base_fractional_power_is_rejected() -> None:
    out = calculate("(-8) ** 0.5")  # complex result
    assert not out.ok


def test_deep_nesting_and_length_limits() -> None:
    assert not calculate("(" * 200 + "1" + ")" * 200).ok  # parser recursion stays safe
    long = "1+" * MAX_EXPRESSION_CHARS + "1"
    out = calculate(long)
    assert out.error is not None and "longer than" in out.error
    assert len(out.expression) < 60  # the echo is truncated too


def test_input_model_validation() -> None:
    assert CalculatorInput(expression="1+1").expression == "1+1"
    with pytest.raises(ValidationError):
        CalculatorInput(expression="")
    with pytest.raises(ValidationError):
        CalculatorInput(expression="1", extra="x")  # type: ignore[call-arg]
