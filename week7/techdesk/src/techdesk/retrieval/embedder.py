"""Text embedders.

- :class:`FastEmbedEmbedder`: the real model (all-MiniLM-L6-v2 via ONNX, no PyTorch).
  Downloads ~90 MB on first use, then works offline from the cache.
- :class:`FakeEmbedder`: deterministic hashed bag-of-words vectors for tests. Texts that
  share words get similar vectors, so retrieval tests behave sensibly without a model.
"""

import hashlib
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from fastembed import TextEmbedding

_WORD_RE = re.compile(r"\w+")


class Embedder(Protocol):
    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    """Real embeddings. The model loads lazily on first use (no work at construction)."""

    def __init__(self, model_name: str, dim: int, cache_dir: Path | None = None) -> None:
        self.model_name = model_name
        self._dim = dim
        self._cache_dir = cache_dir
        self._model: TextEmbedding | None = None

    @property
    def dim(self) -> int:
        return self._dim

    def _get_model(self) -> "TextEmbedding":
        if self._model is None:
            from fastembed import TextEmbedding  # heavy import, deferred

            cache = str(self._cache_dir) if self._cache_dir else None
            self._model = TextEmbedding(model_name=self.model_name, cache_dir=cache)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = [[float(x) for x in v] for v in self._get_model().embed(list(texts))]
        self._check(vectors)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        vector = [float(x) for x in next(iter(self._get_model().query_embed(text)))]
        self._check([vector])
        return vector

    def _check(self, vectors: list[list[float]]) -> None:
        if vectors and len(vectors[0]) != self._dim:
            raise ValueError(
                f"{self.model_name} returned {len(vectors[0])}-d vectors, settings say {self._dim}"
            )


class FakeEmbedder:
    """Hashed bag-of-words, L2-normalised. Identical text gives an identical vector."""

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for word in _WORD_RE.findall(text.lower()):
            digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self._dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[index] += sign
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0:
            vec[0] = 1.0  # empty text still gets a valid unit vector
            return vec
        return [x / norm for x in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
