"""Factories that wire settings to stores and embedders."""

from techdesk.config import Settings
from techdesk.retrieval import collection_for, open_store, real_embedder


def test_collection_per_strategy(settings: Settings) -> None:
    assert collection_for(settings, "heading") == "kestrel_docs__heading"
    assert collection_for(settings, "parent") != collection_for(settings, "heading")


def test_open_store_uses_settings_path(settings: Settings) -> None:
    store = open_store(settings, "heading")
    try:
        assert store.collection == "kestrel_docs__heading"
        assert settings.qdrant_path.exists()
        assert store.payload_indexes is False
    finally:
        store.close()


def test_real_embedder_is_lazy(settings: Settings) -> None:
    emb = real_embedder(settings)
    assert emb.dim == 384
    assert emb.model_name == settings.embedding_model
