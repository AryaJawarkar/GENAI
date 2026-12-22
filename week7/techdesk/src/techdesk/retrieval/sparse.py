"""BM25 sparse vectors for hybrid search (FR-7).

A sparse vector maps a token id to a weight. Documents store term-frequency weights;
Qdrant applies the IDF part itself (``Modifier.IDF`` on the collection), so adding or
removing documents never means re-embedding the others.

- :class:`FastEmbedSparse`: fastembed's ``Qdrant/bm25`` (English stemming + stop words,
  a tiny download, no neural network).
- :class:`FakeSparseEmbedder`: hashed lower-case words with raw counts, for tests.

Why bother: dense embeddings blur exact tokens. ``E42`` vs ``E57`` or ``GPIO_17`` look
alike to MiniLM, but BM25 matches them exactly. (Phase 2: error-code MRR was 0.71.)
"""

import hashlib
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from fastembed import SparseTextEmbedding

_WORD_RE = re.compile(r"\w+")


@dataclass(frozen=True)
class SparseVector:
    indices: list[int]
    values: list[float]

    def __post_init__(self) -> None:
        if len(self.indices) != len(self.values):
            raise ValueError("indices and values must have the same length")


class SparseEmbedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]: ...

    def embed_query(self, text: str) -> SparseVector: ...


class FastEmbedSparse:
    """Real BM25 term weights. The model loads lazily on first use."""

    def __init__(self, model_name: str = "Qdrant/bm25", cache_dir: Path | None = None) -> None:
        self.model_name = model_name
        self._cache_dir = cache_dir
        self._model: SparseTextEmbedding | None = None

    def _get_model(self) -> "SparseTextEmbedding":
        if self._model is None:
            from fastembed import SparseTextEmbedding  # heavy import, deferred

            cache = str(self._cache_dir) if self._cache_dir else None
            self._model = SparseTextEmbedding(model_name=self.model_name, cache_dir=cache)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        if not texts:
            return []
        return [
            SparseVector([int(i) for i in e.indices], [float(v) for v in e.values])
            for e in self._get_model().embed(list(texts))
        ]

    def embed_query(self, text: str) -> SparseVector:
        e = next(iter(self._get_model().query_embed(text)))
        return SparseVector([int(i) for i in e.indices], [float(v) for v in e.values])


def _token_id(word: str) -> int:
    return int.from_bytes(hashlib.blake2b(word.encode(), digest_size=4).digest(), "big")


class FakeSparseEmbedder:
    """Word counts keyed by a stable hash. Exact-token matching, like BM25 without stemming."""

    def _vector(self, text: str, *, binary: bool) -> SparseVector:
        counts = Counter(_token_id(w) for w in _WORD_RE.findall(text.lower()))
        ids = sorted(counts)
        return SparseVector(ids, [1.0 if binary else float(counts[i]) for i in ids])

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        return [self._vector(t, binary=False) for t in texts]

    def embed_query(self, text: str) -> SparseVector:
        return self._vector(text, binary=True)
