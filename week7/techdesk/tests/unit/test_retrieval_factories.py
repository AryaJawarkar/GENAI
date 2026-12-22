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


def test_optional_stage_factories_are_lazy(settings: Settings) -> None:
    from techdesk.retrieval import real_reranker, real_sparse_embedder

    sparse = real_sparse_embedder(settings)
    reranker = real_reranker(settings)
    assert sparse.model_name == "Qdrant/bm25"
    assert reranker.model_name == settings.reranker_model
    assert sparse._model is None and reranker._model is None  # nothing loaded yet (NFR-6)


def test_build_retriever_follows_settings(settings: Settings) -> None:
    from techdesk.retrieval import build_retriever

    store = open_store(settings, "heading")
    try:
        assert store.sparse  # production collections always keep BM25 vectors
        assert build_retriever(settings, store).config.name == "hybrid"  # Phase 3 default
        dense = build_retriever(settings.model_copy(update={"retrieval_mode": "dense"}), store)
        assert dense.config.name == "dense"
        assert dense.sparse_embedder is None and dense.reranker is None
        full = build_retriever(
            settings.model_copy(update={"retrieval_mode": "hybrid", "rerank": True}), store
        )
        assert full.config.name == "hybrid+rerank"
        assert full.config.candidates == settings.rerank_candidates
        assert full.sparse_embedder is not None and full.reranker is not None
    finally:
        store.close()
