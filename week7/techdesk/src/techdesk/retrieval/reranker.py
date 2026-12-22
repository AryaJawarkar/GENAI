"""Cross-encoder reranker, switchable by config (FR-7, quality-and-safety.md R4).

A bi-encoder (the dense embedder) encodes query and chunk *separately* and compares
vectors. A cross-encoder reads them *together* and outputs one relevance score, which
ranks better but costs one model pass per candidate. So we retrieve ~20 candidates
cheaply, rerank only those, and keep the top 5.

- :class:`CrossEncoderReranker`: ``Xenova/ms-marco-MiniLM-L-6-v2`` via fastembed (ONNX,
  ~80 MB). Raw outputs are logits; we squash them with a sigmoid so scores are 0-1 and a
  score floor means the same thing for every query.
- :class:`FakeReranker`: share of query words found in the text, for tests.
"""

import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

_WORD_RE = re.compile(r"\w+")


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """One relevance score per text, higher = more relevant."""
        ...


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)  # stable for large negative logits
    return z / (1.0 + z)


class CrossEncoderReranker:
    """Real cross-encoder. The model loads lazily on first use."""

    def __init__(
        self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2", cache_dir: Path | None = None
    ) -> None:
        self.model_name = model_name
        self._cache_dir = cache_dir
        self._model: TextCrossEncoder | None = None

    def _get_model(self) -> "TextCrossEncoder":
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder  # heavy, deferred

            cache = str(self._cache_dir) if self._cache_dir else None
            self._model = TextCrossEncoder(model_name=self.model_name, cache_dir=cache)
        return self._model

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        return [_sigmoid(float(s)) for s in self._get_model().rerank(query, list(texts))]


class FakeReranker:
    """Fraction of the query's distinct words that appear in the text."""

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        q = set(_WORD_RE.findall(query.lower()))
        if not q:
            return [0.0 for _ in texts]
        return [len(q & set(_WORD_RE.findall(t.lower()))) / len(q) for t in texts]
