"""Retrieval pipeline pieces: RRF, reranking, the Retriever's switches, context assembly
(TC-HYB-02, TC-RR-01, TC-RR-02, TC-CTX-01)."""

import math

import pytest

from techdesk.ingest.models import DocMeta
from techdesk.retrieval.pipeline import (
    RetrievalConfig,
    Retriever,
    assemble_context,
    rerank_hits,
    rrf_fuse,
    rrf_scores,
)
from techdesk.retrieval.reranker import FakeReranker, _sigmoid
from techdesk.retrieval.store import SearchHit

META = DocMeta(title="T", product="kestrel-k1", versions=["all"], doc_type="datasheet")


def hit(
    cid: str, score: float = 0.5, text: str | None = None, context: str | None = None
) -> SearchHit:
    body = text if text is not None else f"text of {cid}"
    return SearchHit(
        chunk_id=cid,
        score=score,
        text=body,
        context=context if context is not None else body,
        source=f"{cid}.md",
        section="Power › Input",
        section_ids=[f"{cid}.md#power/input"],
        meta=META,
    )


# --------------------------------------------------------------------- RRF (TC-HYB-02)


def test_rrf_matches_hand_calculation() -> None:
    dense = ["a", "b", "c"]
    sparse = ["c", "a", "d"]
    # k=60: a = 1/61 + 1/62, c = 1/63 + 1/61, b = 1/62, d = 1/63
    fused = dict(rrf_scores([dense, sparse], k=60))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["c"] == pytest.approx(1 / 61 + 1 / 63)
    assert fused["b"] == pytest.approx(1 / 62)
    assert fused["d"] == pytest.approx(1 / 63)
    assert [i for i, _ in rrf_scores([dense, sparse], k=60)] == ["a", "c", "b", "d"]


def test_rrf_small_k_rewards_top_ranks_more() -> None:
    # y is 2nd in both lists, x and z are 1st in one each. With k=1: y = 1/3 + 1/3 = 2/3,
    # x = 1/2. Agreement between lists wins over one list's top rank.
    lists = [["x", "y"], ["z", "y"]]
    k1 = dict(rrf_scores(lists, k=1))
    assert k1["y"] == pytest.approx(2 / 3)
    assert k1["x"] == pytest.approx(1 / 2)
    assert next(i for i, _ in rrf_scores(lists, k=1)) == "y"


def test_rrf_ties_keep_first_seen_order() -> None:
    assert [i for i, _ in rrf_scores([["a"], ["b"]])] == ["a", "b"]
    assert rrf_scores([]) == []


def test_rrf_fuse_dedupes_hits_and_sets_scores() -> None:
    fused = rrf_fuse([[hit("a", 0.9), hit("b", 0.8)], [hit("b", 12.0), hit("c", 3.0)]], limit=2)
    assert [h.chunk_id for h in fused] == ["b", "a"]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)


# --------------------------------------------------------------------- rerank (TC-RR-01)


class StubReranker:
    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls = 0

    def score(self, query: str, texts):
        self.calls += 1
        return [self.scores[t] for t in texts]


def test_rerank_orders_by_score_and_keeps_k() -> None:
    hits = [hit("a"), hit("b"), hit("c"), hit("d")]
    stub = StubReranker({"text of a": 0.1, "text of b": 0.9, "text of c": 0.5, "text of d": 0.7})
    out = rerank_hits(stub, "q", hits, keep=2)
    assert [h.chunk_id for h in out] == ["b", "d"]
    assert [h.score for h in out] == [0.9, 0.7]


def test_rerank_edge_cases() -> None:
    assert rerank_hits(StubReranker({}), "q", [], keep=3) == []

    class Broken:
        def score(self, query, texts):
            return [1.0]

    with pytest.raises(ValueError, match="1 scores for 2"):
        rerank_hits(Broken(), "q", [hit("a"), hit("b")], keep=1)


def test_fake_reranker_and_sigmoid() -> None:
    scores = FakeReranker().score("input voltage", ["the input voltage is 5 V", "nothing", ""])
    assert scores == [1.0, 0.0, 0.0]
    assert FakeReranker().score("!!!", ["x"]) == [0.0]
    assert _sigmoid(0) == 0.5
    assert _sigmoid(-1000) == pytest.approx(0.0)
    assert _sigmoid(1000) == pytest.approx(1.0)
    assert _sigmoid(2) == pytest.approx(1 / (1 + math.exp(-2)))


# --------------------------------------------------------------------- switches (TC-RR-02)


class FakeStore:
    """Records which searches ran; returns fixed lists."""

    def __init__(self, *, sparse: bool = True) -> None:
        self.sparse = sparse
        self.calls: list[tuple[str, int]] = []

    def search(self, vector, top_k, filters=None):
        self.calls.append(("dense", top_k))
        return [hit("a", 0.9), hit("b", 0.6), hit("c", 0.2)][:top_k]

    def search_sparse(self, vector, top_k, filters=None):
        self.calls.append(("sparse", top_k))
        return [hit("c", 7.0), hit("d", 3.0)][:top_k]


class CountingEmbedder:
    dim = 3

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]

    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]


class CountingSparse:
    def __init__(self) -> None:
        self.calls = 0

    def embed_query(self, text: str):
        from techdesk.retrieval.sparse import SparseVector

        self.calls += 1
        return SparseVector([1], [1.0])

    def embed_documents(self, texts):
        return []


def make(config: RetrievalConfig, *, reranker=None, sparse=None, store=None):
    store = store or FakeStore()
    return store, Retriever(
        store,
        CountingEmbedder(),
        config,
        sparse_embedder=sparse,
        reranker=reranker,
    )


def test_dense_only_skips_sparse_and_rerank() -> None:
    sparse, stub = CountingSparse(), StubReranker({})
    store, r = make(RetrievalConfig(mode="dense", top_k=2), reranker=stub, sparse=sparse)
    assert [h.chunk_id for h in r.retrieve("q")] == ["a", "b"]
    assert store.calls == [("dense", 2)]  # no candidate over-fetch without later stages
    assert sparse.calls == 0
    assert stub.calls == 0


def test_hybrid_fuses_both_lists() -> None:
    store, r = make(RetrievalConfig(mode="hybrid", top_k=3, candidates=10), sparse=CountingSparse())
    out = r.retrieve("q")
    assert store.calls == [("dense", 10), ("sparse", 10)]
    # c: 1/63 (dense #3) + 1/61 (sparse #1) beats a: 1/61 (dense #1 only)
    assert [h.chunk_id for h in out] == ["c", "a", "b"]


def test_sparse_only_mode() -> None:
    store, r = make(RetrievalConfig(mode="sparse", top_k=1), sparse=CountingSparse())
    assert [h.chunk_id for h in r.retrieve("q")] == ["c"]
    assert store.calls == [("sparse", 1)]


def test_rerank_fetches_candidates_then_keeps_top_k() -> None:
    stub = StubReranker({"text of a": 0.2, "text of b": 0.8, "text of c": 0.5})
    store, r = make(
        RetrievalConfig(mode="dense", rerank=True, top_k=2, candidates=20), reranker=stub
    )
    out = r.retrieve("q")
    assert store.calls == [("dense", 20)]
    assert [h.chunk_id for h in out] == ["b", "c"]
    assert stub.calls == 1


def test_min_score_applies_only_to_calibrated_scores() -> None:
    _, dense = make(RetrievalConfig(mode="dense", top_k=3, min_score=0.5))
    assert [h.chunk_id for h in dense.retrieve("q")] == ["a", "b"]  # c (0.2) dropped
    _, hybrid = make(
        RetrievalConfig(mode="hybrid", top_k=3, min_score=0.5), sparse=CountingSparse()
    )
    assert len(hybrid.retrieve("q")) == 3  # RRF scores (~0.03) are not cut by a cosine floor
    assert RetrievalConfig(mode="hybrid", rerank=True).calibrated


def test_top_k_argument_overrides_config() -> None:
    store, r = make(RetrievalConfig(mode="dense", top_k=5))
    r.retrieve("q", top_k=1)
    assert store.calls == [("dense", 1)]


def test_misconfiguration_is_rejected() -> None:
    with pytest.raises(ValueError, match="sparse embedder"):
        make(RetrievalConfig(mode="hybrid"))
    with pytest.raises(ValueError, match="sparse embedder"):
        make(RetrievalConfig(mode="sparse"), sparse=CountingSparse(), store=FakeStore(sparse=False))
    with pytest.raises(ValueError, match="needs a reranker"):
        make(RetrievalConfig(rerank=True))


def test_config_names() -> None:
    assert RetrievalConfig().name == "dense"
    assert RetrievalConfig(mode="hybrid", rerank=True).name == "hybrid+rerank"
    assert not RetrievalConfig(mode="sparse").calibrated


# --------------------------------------------------------------------- context (TC-CTX-01)


def test_context_dedupes_numbers_and_cites() -> None:
    parent = "Whole Power section. " * 5
    hits = [
        hit("a", context=parent),
        hit("b", context=parent),  # second child of the same parent: dropped
        hit("c", context="Thermal limits are 85 C."),
    ]
    ctx = assemble_context(hits, max_tokens=500)
    assert [h.chunk_id for h in ctx.hits] == ["a", "c"]
    assert ctx.text.startswith("[1] a.md § Power › Input\n")
    assert "[2] c.md § Power › Input\nThermal limits" in ctx.text
    assert ctx.citations == ["a.md § Power › Input", "c.md § Power › Input"]
    assert ctx.tokens > 0


def test_context_respects_token_budget() -> None:
    big = "word " * 100  # 100 tokens
    hits = [hit("a", context=big), hit("b", context=big + "x"), hit("c", context="short one")]
    ctx = assemble_context(hits, max_tokens=110)
    # b would overflow, so it is skipped; the smaller c still fits.
    assert [h.chunk_id for h in ctx.hits] == ["a", "c"]
    assert ctx.tokens <= 110
    assert assemble_context([hit("a", context="   ")], 100).hits == []
    assert assemble_context([], 100).text == ""
