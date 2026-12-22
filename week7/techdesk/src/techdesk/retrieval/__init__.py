"""Retrieval: embeddings, sparse vectors, reranking and the Qdrant store.

The factories below wire :class:`~techdesk.config.Settings` to real components. They
do no I/O until a model or store is actually used (NFR-6).
"""

from pathlib import Path

from techdesk.config import Settings
from techdesk.retrieval.embedder import FastEmbedEmbedder
from techdesk.retrieval.pipeline import RetrievalConfig, Retriever
from techdesk.retrieval.reranker import CrossEncoderReranker
from techdesk.retrieval.sparse import FastEmbedSparse
from techdesk.retrieval.store import VectorStore


def collection_for(settings: Settings, strategy: str) -> str:
    """One collection per chunking strategy, so strategies can be compared side by side."""
    return f"{settings.collection_name}__{strategy}"


def open_store(settings: Settings, strategy: str, path: Path | None = None) -> VectorStore:
    """Production collections always keep BM25 vectors, so hybrid can be switched on by
    config without re-ingesting."""
    return VectorStore.open_local(
        path or settings.qdrant_path,
        collection_for(settings, strategy),
        settings.embedding_dim,
        sparse=True,
    )


def real_embedder(settings: Settings) -> FastEmbedEmbedder:
    return FastEmbedEmbedder(
        settings.embedding_model, settings.embedding_dim, cache_dir=settings.model_cache_dir
    )


def real_sparse_embedder(settings: Settings) -> FastEmbedSparse:
    return FastEmbedSparse(settings.sparse_model, cache_dir=settings.model_cache_dir)


def real_reranker(settings: Settings) -> CrossEncoderReranker:
    return CrossEncoderReranker(settings.reranker_model, cache_dir=settings.model_cache_dir)


def retrieval_config(settings: Settings) -> RetrievalConfig:
    return RetrievalConfig(
        mode=settings.retrieval_mode,
        rerank=settings.rerank,
        top_k=settings.top_k,
        candidates=settings.rerank_candidates,
        min_score=settings.min_score,
    )


def build_retriever(settings: Settings, store: VectorStore) -> Retriever:
    """The production pipeline as configured. Optional stages get real models only if on."""
    config = retrieval_config(settings)
    return Retriever(
        store,
        real_embedder(settings),
        config,
        sparse_embedder=real_sparse_embedder(settings) if config.mode != "dense" else None,
        reranker=real_reranker(settings) if config.rerank else None,
    )
