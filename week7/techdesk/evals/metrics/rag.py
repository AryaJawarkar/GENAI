"""Fact-level metrics that need no LLM (quality-and-safety.md Part C.2).

- :func:`fact_in_text`: does a text contain a required fact? Strings match
  case-insensitively with whitespace normalised; numbers match any number in the text
  within the fact's tolerance (``"6.0 V"``, ``"6 V"`` and ``"6.00V"`` all contain 6.0).
- :func:`fact_recall`: the share of required facts found in a text.

Used now for *context* fact recall (are the facts in what retrieval returned?) and in
Phase 8 for answer correctness (are the facts in what the LLM said?). TC-MET-05.
"""

import re
from collections.abc import Sequence

from evals.datasets import Fact

_NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?")
_SPACE_RE = re.compile(r"\s+")


def numbers_in(text: str) -> list[float]:
    """All numbers in a text. Thousands separators are allowed (``115,200``)."""
    return [float(n.replace(",", "")) for n in _NUMBER_RE.findall(text)]


def _normalise(text: str) -> str:
    return _SPACE_RE.sub(" ", text).strip().lower()


def fact_in_text(fact: Fact, text: str) -> bool:
    if isinstance(fact.value, str):
        return _normalise(fact.value) in _normalise(text)
    target = float(fact.value)
    return any(abs(n - target) <= fact.tol + 1e-9 for n in numbers_in(text))


def fact_recall(facts: Sequence[Fact], text: str) -> float:
    """Share of facts present in ``text`` (1.0 when there are no facts to find)."""
    if not facts:
        return 1.0
    return sum(fact_in_text(f, text) for f in facts) / len(facts)
