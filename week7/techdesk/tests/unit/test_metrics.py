"""Eval metrics against hand-calculated values (TC-MET-01…05).

A wrong metric is worse than no metric, so every expected value below was worked out by
hand. The worked example:

    ranked hits:  1:[a]  2:[x]  3:[b, c]  4:[y]  5:[a]      labels: a=2, b=1, d=2
"""

import math

import pytest
from evals.datasets import Fact
from evals.metrics import retrieval as m
from evals.metrics.rag import fact_in_text, fact_recall, numbers_in

HITS = [["a"], ["x"], ["b", "c"], ["y"], ["a"]]
GRADES = {"a": 2, "b": 1, "d": 2}


# ------------------------------------------------------------- TC-MET-01


def test_hit_at_k() -> None:
    assert m.hit_at_k(HITS, GRADES, 1) == 1.0
    assert m.hit_at_k([["x"], ["b"]], GRADES, 1) == 0.0
    assert m.hit_at_k([["x"], ["b"]], GRADES, 2) == 1.0
    assert m.hit_at_k([], GRADES, 3) == 0.0


def test_precision_at_k() -> None:
    assert m.precision_at_k(HITS, GRADES, 5) == pytest.approx(3 / 5)  # ranks 1, 3, 5
    assert m.precision_at_k(HITS, GRADES, 2) == pytest.approx(1 / 2)
    assert m.precision_at_k([["a"]], GRADES, 5) == pytest.approx(1 / 5)  # short list = misses


def test_recall_at_k() -> None:
    assert m.recall_at_k(HITS, GRADES, 5) == pytest.approx(2 / 3)  # a and b of {a, b, d}
    assert m.recall_at_k(HITS, GRADES, 1) == pytest.approx(1 / 3)
    assert m.recall_at_k(HITS, {}, 5) == 0.0


def test_duplicate_section_hits_count_once_for_recall() -> None:
    assert m.recall_at_k([["a"], ["a"], ["a"]], GRADES, 3) == pytest.approx(1 / 3)


# ------------------------------------------------------------- TC-MET-02


def test_reciprocal_rank() -> None:
    assert m.reciprocal_rank(HITS, GRADES) == 1.0
    assert m.reciprocal_rank([["x"], ["y"], ["b"]], GRADES) == pytest.approx(1 / 3)
    assert m.reciprocal_rank([["x"]], GRADES) == 0.0


def test_ndcg_worked_example() -> None:
    # DCG: rank1 a (2^2-1)/log2(2) = 3 ; rank3 b (2^1-1)/log2(4) = 0.5 ; rank5 a already credited
    # IDCG: grades [2, 2, 1] -> 3/1 + 3/log2(3) + 1/log2(4)
    expected = 3.5 / (3 + 3 / math.log2(3) + 0.5)
    assert m.ndcg_at_k(HITS, GRADES, 5) == pytest.approx(expected)
    assert m.ndcg_at_k(HITS, GRADES, 5) == pytest.approx(0.649015, abs=1e-6)  # 3.5 / 5.392789


def test_ndcg_perfect_and_empty() -> None:
    perfect = [["a"], ["d"], ["b"]]
    assert m.ndcg_at_k(perfect, GRADES, 3) == pytest.approx(1.0)
    assert m.ndcg_at_k([["x"]], GRADES, 3) == 0.0
    assert m.ndcg_at_k([["x"]], {}, 3) == 0.0


def test_ndcg_prefers_higher_grade_first() -> None:
    assert m.ndcg_at_k([["a"], ["b"]], GRADES, 2) > m.ndcg_at_k([["b"], ["a"]], GRADES, 2)


# ------------------------------------------------------------- TC-MET-03


def test_context_precision_worked_example() -> None:
    # relevant at ranks 1, 3, 5 -> mean(p@1, p@3, p@5) = mean(1, 2/3, 3/5)
    assert m.context_precision_at_k(HITS, GRADES, 5) == pytest.approx((1 + 2 / 3 + 3 / 5) / 3)


def test_context_precision_rewards_relevant_first() -> None:
    first = [["a"], ["x"], ["y"]]
    last = [["x"], ["y"], ["a"]]
    assert m.context_precision_at_k(first, GRADES, 3) == 1.0
    assert m.context_precision_at_k(last, GRADES, 3) == pytest.approx(1 / 3)
    assert m.context_precision_at_k([["x"]], GRADES, 3) == 0.0


# ------------------------------------------------------------- TC-MET-04


def test_version_leakage() -> None:
    versions = [["2.1"], ["all"], ["1.4"], ["2.0", "2.1"]]
    assert m.version_leakage(versions, "2.1") == pytest.approx(1 / 4)  # only the 1.4 hit
    assert m.version_leakage(versions, None) == 0.0
    assert m.version_leakage([], "2.1") == 0.0


def test_best_threshold() -> None:
    # candidates: just below .3, .45, .65, .75 -> accuracies 2/4, 3/4, 2/4, 3/4 -> first best
    threshold, accuracy = m.best_threshold([0.8, 0.6], [0.3, 0.7])
    assert threshold == pytest.approx(0.45)
    assert accuracy == pytest.approx(0.75)
    t, acc = m.best_threshold([0.9], [0.1])
    assert t == pytest.approx(0.5)
    assert acc == 1.0
    assert m.best_threshold([], []) == (0.0, 0.0)


# ------------------------------------------------------------- TC-MET-05


def test_numbers_in() -> None:
    assert numbers_in("6.0 V, range 4.75-5.5 V, 115,200 baud") == [6.0, 4.75, 5.5, 115200.0]
    assert numbers_in("error E42 and v2") == []  # digits glued to letters are not numbers
    assert numbers_in("firmware 3.2.0") == [3.2]


@pytest.mark.parametrize(
    ("fact", "text", "expected"),
    [
        (Fact(value=6.0, unit="V"), "absolute maximum is 6 V", True),
        (Fact(value=6.0, unit="V"), "the limit is 6.00V", True),
        (Fact(value=6.0, unit="V"), "the limit is 5.5 V", False),
        (Fact(value=115200), "115,200 baud", True),
        (Fact(value=3.8, tol=0.1), "about 3.75 hours", True),
        (Fact(value=3.8, tol=0.1), "about 3.9 hours", True),
        (Fact(value=3.8, tol=0.1), "about 4.0 hours", False),
        (Fact(value=42), "error E42", False),
        (Fact(value='device="npu"'), 'rt = Runtime(device="npu", power_mode="balanced")', True),
        (Fact(value="AttributeError"), "it raises an attributeerror", True),
        (Fact(value="level shifter"), "use a level\n  shifter", True),
        (Fact(value="P2"), "open a P3 ticket", False),
    ],
)
def test_fact_in_text(fact: Fact, text: str, expected: bool) -> None:
    assert fact_in_text(fact, text) is expected


def test_fact_recall() -> None:
    facts = [Fact(value=12), Fact(value="1.5G")]
    assert fact_recall(facts, "keep batch at 12 or below") == 0.5
    assert fact_recall(facts, 'batch 12 or npu_memory_pool="1.5G"') == 1.0
    assert fact_recall([], "anything") == 1.0
