"""Retrieval: embeddings, sparse vectors, reranking and the Qdrant store."""

from pathlib import Path

from techdesk.config import Settings
from techdesk.retrieval.embedder import FastEmbedEmbedder
from techdesk.retrieval.store import VectorStore


def collection_for(settings: Settings, strategy: str) -> str:
    """One collection per chunking strategy, so strategies can be compared side by side."""
    return f"{settings.collection_name}__{strategy}"


def open_store(settings: Settings, strategy: str, path: Path | None = None) -> VectorStore:
    return VectorStore.open_local(
        path or settings.qdrant_path, collection_for(settings, strategy), settings.embedding_dim
    )


def real_embedder(settings: Settings) -> FastEmbedEmbedder:
    return FastEmbedEmbedder(
        settings.embedding_model, settings.embedding_dim, cache_dir=settings.model_cache_dir
    )
