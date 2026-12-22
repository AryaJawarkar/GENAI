"""Sparse vectors in Qdrant and hybrid retrieval end to end, with fake models
(TC-HYB-01, sparse store paths)."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from techdesk.ingest.chunkers import HeadingChunker
from techdesk.ingest.pipeline import ingest_folder
from techdesk.retrieval.embedder import FakeEmbedder
from techdesk.retrieval.pipeline import RetrievalConfig, Retriever
from techdesk.retrieval.reranker import FakeReranker
from techdesk.retrieval.sparse import FakeSparseEmbedder, SparseVector
from techdesk.retrieval.store import SPARSE, SearchFilters, StoreError, VectorStore

ERROR_DOC = """---
title: Error Codes
product: kestrel-k1
versions: [all]
doc_type: runbook
---

# Error Codes

## Overview

The board reports problems as short codes on the serial console and the status LED.

## E42

Firmware mismatch between the NPU and the SDK. Update the NPU firmware.

## E57

The NPU ran out of memory. Lower the batch size.

## E63

The camera did not respond on the CSI bus. Reseat the ribbon cable.
"""


class MisleadingEmbedder:
    """Dense model that is useless at exact codes: every query lands nearest the *non*-E42
    chunks, and the E42 chunk is the farthest away. Mimics MiniLM blurring E42 / E57."""

    dim = 2

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.0] if "E42" in t else [0.0, 1.0] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0, 1.0]


@pytest.fixture
def error_docs(tmp_path: Path) -> Path:
    folder = tmp_path / "errdocs"
    folder.mkdir()
    (folder / "errors.md").write_text(ERROR_DOC)
    return folder


@pytest.fixture
def sparse_store(tmp_path: Path):
    vs = VectorStore.open_local(tmp_path / "q", "hyb", 2, sparse=True)
    yield vs
    vs.close()


def test_bm25_rescues_exact_error_code(error_docs, sparse_store) -> None:  # TC-HYB-01
    emb, sparse = MisleadingEmbedder(), FakeSparseEmbedder()
    ingest_folder(error_docs, HeadingChunker(), emb, sparse_store, sparse)

    dense = Retriever(sparse_store, emb, RetrievalConfig(mode="dense", top_k=2))
    assert all("E42" not in h.section for h in dense.retrieve("what is E42"))

    hybrid = Retriever(
        sparse_store,
        emb,
        RetrievalConfig(mode="hybrid", top_k=2),
        sparse_embedder=sparse,
    )
    top = hybrid.retrieve("what is E42")
    assert top[0].section.endswith("E42")


def test_sparse_store_schema_and_search(error_docs, sparse_store) -> None:
    ingest_folder(error_docs, HeadingChunker(), FakeEmbedder(2), sparse_store, FakeSparseEmbedder())
    info = sparse_store.client.get_collection(sparse_store.collection)
    assert SPARSE in (info.config.params.sparse_vectors or {})
    hits = sparse_store.search_sparse(FakeSparseEmbedder().embed_query("camera CSI"), 3)
    assert hits[0].section.endswith("E63")
    assert sparse_store.search_sparse(SparseVector([], []), 3) == []  # no terms, no hits
    filtered = SearchFilters(product="kestrel-sdk")
    assert sparse_store.search_sparse(FakeSparseEmbedder().embed_query("camera"), 3, filtered) == []


def test_sparse_store_requires_sparse_vectors(error_docs, sparse_store) -> None:
    with pytest.raises(ValueError, match="no sparse embedder"):
        ingest_folder(error_docs, HeadingChunker(), FakeEmbedder(2), sparse_store)
    sparse_store.ensure_collection()
    chunks = HeadingChunker().chunk(
        __import__("techdesk.ingest.loader", fromlist=["load_document"]).load_document(
            error_docs / "errors.md", error_docs
        )
    )
    with pytest.raises(ValueError, match="one sparse vector per chunk"):
        sparse_store.upsert(chunks, [[1.0, 0.0]] * len(chunks), "h")


def test_dense_only_store_refuses_sparse_search(tmp_path: Path) -> None:
    vs = VectorStore.open_local(tmp_path / "q", "dense_only", 2)
    try:
        vs.ensure_collection()
        with pytest.raises(StoreError, match="without BM25"):
            vs.search_sparse(SparseVector([1], [1.0]), 3)
        # Re-opening the same collection as sparse is a schema mismatch.
        vs.sparse = True
        with pytest.raises(StoreError, match="--rebuild"):
            vs.ensure_collection()
    finally:
        vs.close()


def test_verify_reports_missing_collection(tmp_path: Path) -> None:
    vs = VectorStore.open_local(tmp_path / "q", "nothing_here", 2)
    try:
        with pytest.raises(StoreError, match="run techdesk ingest"):
            vs.verify()
    finally:
        vs.close()


def test_hybrid_rerank_on_fixture_corpus(fixture_docs, tmp_path: Path) -> None:
    vs = VectorStore.open_local(tmp_path / "q", "fx", 384, sparse=True)
    try:
        emb, sparse = FakeEmbedder(384), FakeSparseEmbedder()
        ingest_folder(fixture_docs, HeadingChunker(), emb, vs, sparse)
        r = Retriever(
            vs,
            emb,
            RetrievalConfig(mode="hybrid", rerank=True, top_k=2, candidates=10),
            sparse_embedder=sparse,
            reranker=FakeReranker(),
        )
        hits = r.retrieve("absolute maximum input voltage")
        assert len(hits) == 2
        assert hits[0].source == "widget-datasheet.md"
        assert 0.0 <= hits[0].score <= 1.0  # reranker scores, not RRF
    finally:
        vs.close()
