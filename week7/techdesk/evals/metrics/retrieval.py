"""Retrieval metrics (quality-and-safety.md Part C.1).

Every function takes the *ranked* retrieval result for one query, where each hit is the
list of section ids that chunk belongs to (a chunk can touch several sections), plus the
graded relevance labels ``{section_id: grade}`` (grade 2 = answers it, 1 = partially).

A hit is *relevant* if any of its sections is labelled. A relevant section is credited
once, the first time it appears, so several chunks of the same section can't inflate a
score. Each function is unit-tested against hand-calculated values (TC-MET-01…04).
"""

import itertools
import math
from collections.abc import Sequence

Hits = Sequence[Sequence[str]]
Grades = dict[str, int]


def _is_relevant(hit: Sequence[str], grades: Grades) -> bool:
    return any(section in grades for section in hit)


def hit_at_k(hits: Hits, grades: Grades, k: int) -> float:
    """1.0 if at least one of the top-k hits is relevant."""
    return 1.0 if any(_is_relevant(h, grades) for h in hits[:k]) else 0.0


def precision_at_k(hits: Hits, grades: Grades, k: int) -> float:
    """Relevant hits in the top k, divided by k (missing results count as misses)."""
    return sum(_is_relevant(h, grades) for h in hits[:k]) / k


def recall_at_k(hits: Hits, grades: Grades, k: int) -> float:
    """Distinct relevant sections found in the top k, divided by all relevant sections."""
    if not grades:
        return 0.0
    found = {s for h in hits[:k] for s in h if s in grades}
    return len(found) / len(grades)


def reciprocal_rank(hits: Hits, grades: Grades) -> float:
    """1 / rank of the first relevant hit (0 if none). MRR is the mean over queries."""
    for rank, hit in enumerate(hits, 1):
        if _is_relevant(hit, grades):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(hits: Hits, grades: Grades, k: int) -> float:
    """Normalised DCG with gain 2^grade - 1; each relevant section is credited once."""
    credited: set[str] = set()
    dcg = 0.0
    for rank, hit in enumerate(hits[:k], 1):
        new = [s for s in hit if s in grades and s not in credited]
        if new:
            best = max(new, key=lambda s: grades[s])
            credited.add(best)
            dcg += (2 ** grades[best] - 1) / math.log2(rank + 1)
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(rank + 1) for rank, g in enumerate(ideal, 1))
    return dcg / idcg if idcg else 0.0


def context_precision_at_k(hits: Hits, grades: Grades, k: int) -> float:
    """Rank-weighted precision: mean of precision@i over the ranks i that hold a relevant hit.

    Rewards putting relevant chunks *above* the noise (RAGAS-style context precision).
    """
    relevant_ranks = [i for i, h in enumerate(hits[:k], 1) if _is_relevant(h, grades)]
    if not relevant_ranks:
        return 0.0
    return sum(precision_at_k(hits, grades, i) for i in relevant_ranks) / len(relevant_ranks)


def version_leakage(hit_versions: Sequence[Sequence[str]], version: str | None) -> float:
    """Share of hits whose versions match neither the filtered version nor ``all``."""
    if version is None or not hit_versions:
        return 0.0
    wrong = sum(1 for v in hit_versions if version not in v and "all" not in v)
    return wrong / len(hit_versions)


def best_threshold(positive: Sequence[float], negative: Sequence[float]) -> tuple[float, float]:
    """Score cut-off that best separates answerable (positive) from unanswerable queries.

    Returns ``(threshold, accuracy)``: a query is predicted answerable when its top score is
    >= threshold. Candidates are the midpoints between sorted scores. Ties favour the lower
    threshold, which refuses less.
    """
    scores = sorted({*positive, *negative})
    if not scores:
        return 0.0, 0.0
    candidates = [scores[0] - 1e-9] + [(a + b) / 2 for a, b in itertools.pairwise(scores)]
    total = len(positive) + len(negative)
    best = (candidates[0], -1.0)
    for t in candidates:
        correct = sum(p >= t for p in positive) + sum(n < t for n in negative)
        accuracy = correct / total
        if accuracy > best[1]:
            best = (t, accuracy)
    return best
