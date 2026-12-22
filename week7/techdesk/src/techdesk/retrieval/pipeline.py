"""Retrieve → fuse → rerank → score floor → context (FR-5…7, quality-and-safety.md A.1).

Every stage after dense search is switchable through :class:`RetrievalConfig`, so the
Phase 3 experiment can measure each one on and off:

- ``mode="dense"``: one embedding search (R1/R2)
- ``mode="sparse"``: BM25 only (a diagnostic, not a candidate for production)
- ``mode="hybrid"``: dense and BM25 lists, each ``candidates`` deep, fused with RRF (R3)
- ``rerank=True``: a cross-encoder rescores the candidates and keeps ``top_k`` (R4)

**Why RRF is done here and not inside Qdrant:** Qdrant can fuse prefetches itself, but a
plain function is unit-testable against hand-worked numbers (TC-HYB-02), shows exactly
what the ``k`` constant does, and costs only one extra local query.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from techdesk.ingest.chunkers import count_tokens
from techdesk.retrieval.embedder import Embedder
from techdesk.retrieval.reranker import Reranker
from techdesk.retrieval.sparse import SparseEmbedder
from techdesk.retrieval.store import SearchFilters, SearchHit, VectorStore

Mode = Literal["dense", "sparse", "hybrid"]
RRF_K = 60  # the constant from the original RRF paper (Cormack et al., 2009)


@dataclass(frozen=True)
class RetrievalConfig:
    mode: Mode = "dense"
    rerank: bool = False
    top_k: int = 5
    candidates: int = 20  # depth of each list before fusion / reranking
    rrf_k: int = RRF_K
    # Applied only to *calibrated* scores: dense cosine, or reranker probability.
    # RRF and BM25 scores are rank-based / unbounded, so a fixed floor means nothing there.
    min_score: float = 0.0

    @property
    def name(self) -> str:
        return self.mode + ("+rerank" if self.rerank else "")

    @property
    def calibrated(self) -> bool:
        return self.rerank or self.mode == "dense"


def rrf_scores(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: ``score(d) = Σ 1 / (k + rank_i(d))`` over every list.

    Returns ``(id, score)`` best first. Ties keep the order in which ids were first seen,
    so the result is deterministic.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    order = {item: i for i, item in enumerate(scores)}
    return sorted(scores.items(), key=lambda kv: (-kv[1], order[kv[0]]))


def rrf_fuse(
    rankings: Sequence[Sequence[SearchHit]], k: int = RRF_K, limit: int | None = None
) -> list[SearchHit]:
    """Fuse ranked hit lists. Each fused hit's ``score`` becomes its RRF score."""
    by_id: dict[str, SearchHit] = {}
    for ranking in rankings:
        for hit in ranking:
            by_id.setdefault(hit.chunk_id, hit)
    fused = rrf_scores([[h.chunk_id for h in r] for r in rankings], k)
    hits = [by_id[cid].model_copy(update={"score": score}) for cid, score in fused]
    return hits[:limit] if limit is not None else hits


def rerank_hits(
    reranker: Reranker, query: str, hits: Sequence[SearchHit], keep: int
) -> list[SearchHit]:
    """Rescore ``hits`` with the reranker and keep the best ``keep`` (stable on ties)."""
    if not hits:
        return []
    scores = reranker.score(query, [h.text for h in hits])
    if len(scores) != len(hits):
        raise ValueError(f"reranker returned {len(scores)} scores for {len(hits)} texts")
    rescored = [h.model_copy(update={"score": s}) for h, s in zip(hits, scores, strict=True)]
    order = sorted(range(len(rescored)), key=lambda i: -rescored[i].score)
    return [rescored[i] for i in order[:keep]]


class Retriever:
    """The configured retrieval pipeline. Construction does no I/O (NFR-6)."""

    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        config: RetrievalConfig | None = None,
        *,
        sparse_embedder: SparseEmbedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.config = config or RetrievalConfig()
        if self.config.mode != "dense" and (sparse_embedder is None or not store.sparse):
            raise ValueError(f"mode {self.config.mode!r} needs a sparse embedder and a BM25 store")
        if self.config.rerank and reranker is None:
            raise ValueError("rerank=True needs a reranker")
        self.store = store
        self.embedder = embedder
        self.sparse_embedder = sparse_embedder
        self.reranker = reranker

    def retrieve(
        self, query: str, top_k: int | None = None, filters: SearchFilters | None = None
    ) -> list[SearchHit]:
        cfg = self.config
        k = top_k or cfg.top_k
        multi_stage = cfg.rerank or cfg.mode == "hybrid"
        depth = max(k, cfg.candidates) if multi_stage else k

        hits = self._first_stage(query, depth, filters)
        if cfg.rerank and self.reranker is not None:
            hits = rerank_hits(self.reranker, query, hits, k)
        hits = hits[:k]
        if cfg.calibrated and cfg.min_score > 0:
            hits = [h for h in hits if h.score >= cfg.min_score]
        return hits

    def _first_stage(
        self, query: str, depth: int, filters: SearchFilters | None
    ) -> list[SearchHit]:
        mode = self.config.mode
        lists: list[list[SearchHit]] = []
        if mode in ("dense", "hybrid"):
            lists.append(self.store.search(self.embedder.embed_query(query), depth, filters))
        if mode in ("sparse", "hybrid") and self.sparse_embedder is not None:
            sparse_query = self.sparse_embedder.embed_query(query)
            lists.append(self.store.search_sparse(sparse_query, depth, filters))
        if mode == "hybrid":
            return rrf_fuse(lists, self.config.rrf_k, limit=depth)
        return lists[0]


@dataclass(frozen=True)
class Context:
    """What the answer step receives: numbered blocks the LLM can cite as [n]."""

    text: str
    citations: list[str]
    hits: list[SearchHit]
    tokens: int


def assemble_context(hits: Sequence[SearchHit], max_tokens: int) -> Context:
    """Deduplicate, keep section paths as citations, and stay within the token budget.

    Uses each hit's ``context`` (the whole parent section for the ``parent`` strategy, the
    chunk itself otherwise). Identical contexts (several children of one parent) appear
    once. A block that would exceed the budget is skipped, and smaller later ones may
    still fit, so the best-ranked material that fits is kept.
    """
    seen: set[str] = set()
    blocks: list[str] = []
    used: list[SearchHit] = []
    total = 0
    for hit in hits:
        body = hit.context.strip()
        if not body or body in seen:
            continue
        cost = count_tokens(body)
        if total + cost > max_tokens:
            continue
        seen.add(body)
        used.append(hit)
        total += cost
        blocks.append(f"[{len(used)}] {hit.citation}\n{body}")
    return Context("\n\n".join(blocks), [h.citation for h in used], used, total)
