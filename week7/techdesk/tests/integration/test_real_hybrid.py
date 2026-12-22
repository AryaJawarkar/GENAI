"""Real BM25 + cross-encoder smoke tests. Marked slow: needs the cached models
(Qdrant/bm25 is tiny; the reranker is ~80 MB on first run).

Run with:  uv run pytest -m slow
"""

import pytest

from techdesk.config import PROJECT_ROOT
from techdesk.ingest.chunkers import HeadingChunker
from techdesk.ingest.pipeline import ingest_folder
from techdesk.retrieval.embedder import FastEmbedEmbedder
from techdesk.retrieval.pipeline import RetrievalConfig, Retriever
from techdesk.retrieval.reranker import CrossEncoderReranker
from techdesk.retrieval.sparse import FastEmbedSparse
from techdesk.retrieval.store import SearchFilters, VectorStore
from tests.conftest import REAL_DOCS

pytestmark = [pytest.mark.slow, pytest.mark.network]
CACHE = PROJECT_ROOT / ".cache" / "models"


@pytest.fixture(scope="module")
def models():
    return (
        FastEmbedEmbedder("sentence-transformers/all-MiniLM-L6-v2", 384, cache_dir=CACHE),
        FastEmbedSparse("Qdrant/bm25", cache_dir=CACHE),
        CrossEncoderReranker("Xenova/ms-marco-MiniLM-L-6-v2", cache_dir=CACHE),
    )


@pytest.fixture(scope="module")
def hybrid_store(models, tmp_path_factory: pytest.TempPathFactory):
    embedder, sparse, _ = models
    store = VectorStore.open_local(tmp_path_factory.mktemp("q"), "real_hybrid", 384, sparse=True)
    ingest_folder(REAL_DOCS, HeadingChunker(), embedder, store, sparse)
    yield store
    store.close()


def test_bm25_vectors_are_sparse_term_weights(models) -> None:
    _, sparse, _ = models
    doc, query = (
        sparse.embed_documents(["Error E42 means an NPU firmware mismatch"])[0],
        (sparse.embed_query("E42")),
    )
    assert doc.indices and len(doc.indices) == len(doc.values)
    assert set(query.indices) <= set(doc.indices)  # the code survives tokenisation
    assert query.values == [1.0]  # query side is binary; IDF is applied by Qdrant


def test_bm25_finds_exact_error_code(models, hybrid_store) -> None:
    _, sparse, _ = models
    hits = hybrid_store.search_sparse(sparse.embed_query("E57"), 3)
    assert any("E57" in h.text for h in hits[:1])


def test_cross_encoder_scores_relevant_text_higher(models) -> None:
    _, _, reranker = models
    good, bad = reranker.score(
        "What is the absolute maximum input voltage?",
        [
            "The K1 accepts 4.75 to 5.5 V. The absolute maximum input is 6.0 V.",
            "The camera connects through the CSI ribbon cable.",
        ],
    )
    assert 0.0 <= bad < good <= 1.0


@pytest.mark.parametrize(
    ("question", "filters", "expected_section"),
    [
        ("What is the max input voltage of the K1?", None, "k1-datasheet.md#power/input-voltage"),
        (
            "How do I enable the NPU?",
            SearchFilters(version="1.4"),
            "sdk-v1-getting-started.md#enabling-the-npu",
        ),
        (
            "E42 still happens after updating the firmware",
            None,
            "runbook-e42-npu-firmware.md#if-e42-persists-after-the-update",
        ),
    ],
)
def test_hybrid_rerank_pipeline(models, hybrid_store, question, filters, expected_section) -> None:
    embedder, sparse, reranker = models
    retriever = Retriever(
        hybrid_store,
        embedder,
        RetrievalConfig(mode="hybrid", rerank=True, top_k=3),
        sparse_embedder=sparse,
        reranker=reranker,
    )
    hits = retriever.retrieve(question, filters=filters)
    found = [sid for h in hits for sid in h.section_ids]
    assert any(sid.endswith(expected_section) for sid in found), found
