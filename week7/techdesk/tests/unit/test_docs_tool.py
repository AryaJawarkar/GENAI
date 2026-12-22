"""search_docs tool over the fixture corpus with fake models (FR-5, FR-6)."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import ValidationError

from techdesk.ingest.chunkers import HeadingChunker
from techdesk.ingest.pipeline import ingest_folder
from techdesk.retrieval.embedder import FakeEmbedder
from techdesk.retrieval.pipeline import RetrievalConfig, Retriever
from techdesk.retrieval.sparse import FakeSparseEmbedder
from techdesk.retrieval.store import VectorStore
from techdesk.tools.docs import NO_RESULTS, DocsSearcher, SearchDocsInput


@pytest.fixture
def retriever(fixture_docs: Path, tmp_path: Path) -> Iterator[Retriever]:
    store = VectorStore.open_local(tmp_path / "q", "docs", 384, sparse=True)
    emb, sparse = FakeEmbedder(), FakeSparseEmbedder()
    ingest_folder(fixture_docs, HeadingChunker(), emb, store, sparse)
    yield Retriever(store, emb, RetrievalConfig(mode="hybrid"), sparse_embedder=sparse)
    store.close()


def test_search_returns_cited_results(retriever: Retriever) -> None:
    tool = DocsSearcher(lambda: retriever, max_context_tokens=1500)
    out = tool.search(SearchDocsInput(query="absolute maximum input voltage", top_k=3))
    assert out.found
    assert 1 <= len(out.results) <= 3
    top = out.results[0]
    assert top.source == "widget-datasheet.md"
    assert top.citation == f"{top.source} § {top.section}"
    assert "5.5 V" in "".join(r.text for r in out.results)


def test_version_filter_reaches_the_store(retriever: Retriever) -> None:
    tool = DocsSearcher(lambda: retriever, max_context_tokens=1500)
    v1 = tool.search(SearchDocsInput(query="enable the accelerator", version="1.0"))
    assert {r.source for r in v1.results} <= {"widget-sdk-v1.md", "widget-datasheet.md"}


def test_nothing_found_reports_no_results(retriever: Retriever) -> None:  # FR-6
    tool = DocsSearcher(lambda: retriever, max_context_tokens=1500)
    out = tool.search(SearchDocsInput(query="anything", doc_type="faq"))  # no faq docs
    assert not out.found
    assert out.results == []
    assert out.message == NO_RESULTS


def test_token_budget_limits_results(retriever: Retriever) -> None:
    tool = DocsSearcher(lambda: retriever, max_context_tokens=40)
    out = tool.search(SearchDocsInput(query="widget power input", top_k=10))
    assert sum(len(r.text.split()) for r in out.results) <= 40


def test_retriever_is_built_once_and_lazily(retriever: Retriever) -> None:
    calls: list[int] = []

    def factory() -> Retriever:
        calls.append(1)
        return retriever

    tool = DocsSearcher(factory, max_context_tokens=500)
    assert calls == []  # nothing built at construction
    tool.search(SearchDocsInput(query="power"))
    tool.search(SearchDocsInput(query="input"))
    assert calls == [1]


@pytest.mark.parametrize(
    "bad",
    [
        {"query": ""},
        {"query": "x" * 501},
        {"query": "q", "top_k": 0},
        {"query": "q", "top_k": 11},
        {"query": "q", "version": "latest"},
        {"query": "q", "product": "kestrel-k2"},
        {"query": "q", "doc_type": "blog"},
    ],
)
def test_input_validation(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SearchDocsInput.model_validate(bad)
