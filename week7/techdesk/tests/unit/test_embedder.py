"""Embedders: the fake used by tests, and the real one's checks without loading a model."""

import math
from typing import Any

import pytest

from techdesk.retrieval.embedder import FakeEmbedder, FastEmbedEmbedder


def _cos(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_fake_embedder_is_deterministic_normalised_and_sized() -> None:
    emb = FakeEmbedder(dim=64)
    a, b = emb.embed_documents(["max input voltage", "max input voltage"])
    assert a == b
    assert len(a) == 64
    assert math.isclose(math.sqrt(sum(x * x for x in a)), 1.0)
    assert emb.embed_query("max input voltage") == a


def test_fake_embedder_similarity_tracks_shared_words() -> None:
    emb = FakeEmbedder()
    q = emb.embed_query("input voltage range")
    close = emb.embed_query("the input voltage range is 4.75 to 5.5 V")
    far = emb.embed_query("camera ribbon cable orientation")
    assert _cos(q, close) > _cos(q, far)


def test_fake_embedder_handles_empty_text() -> None:
    vec = FakeEmbedder(dim=8).embed_query("")
    assert vec[0] == 1.0


class _StubModel:
    def __init__(self, dim: int) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> Any:
        return ([0.5] * self.dim for _ in texts)

    def query_embed(self, text: str) -> Any:
        return iter([[0.25] * self.dim])


def test_fastembed_wrapper_converts_and_checks_dim() -> None:
    emb = FastEmbedEmbedder("stub", dim=4)
    emb._model = _StubModel(4)  # type: ignore[assignment]
    assert emb.embed_documents([]) == []
    assert emb.embed_documents(["a", "b"]) == [[0.5] * 4, [0.5] * 4]
    assert emb.embed_query("q") == [0.25] * 4
    assert emb.dim == 4


def test_fastembed_wrapper_rejects_wrong_dim() -> None:
    emb = FastEmbedEmbedder("stub", dim=384)
    emb._model = _StubModel(3)  # type: ignore[assignment]
    with pytest.raises(ValueError, match="3-d vectors"):
        emb.embed_query("q")


def test_fastembed_construction_does_no_work() -> None:
    """Creating the embedder must not download or load anything (NFR-6)."""
    emb = FastEmbedEmbedder("sentence-transformers/all-MiniLM-L6-v2", dim=384)
    assert emb._model is None
