"""Retrieval experiment: every chunker x embedder x retrieval setup (quality-and-safety.md A.4).

    uv run python -m evals.experiment                    # full grid on dev (0 LLM calls)
    uv run python -m evals.experiment --embedders fake   # fast smoke run, no model downloads

Each (embedder, chunker) pair is indexed **once** with dense + BM25 vectors; every
retrieval setup is then evaluated on that same index, so differences come only from the
setup. Runs on the **dev** split: the test split is used once, to confirm the winner.

Choosing (:func:`choose`), two stages, each metric used only where it is fair. Every
candidate needs version leakage 0 and p95 latency under 1 s. "Change only for ≥ 3 points"
applies throughout, so noise (1 query ≈ 2 points on 44) never flips a decision.

1. **Chunker x embedder** (chunk sizes differ): compare dense configs on
   ``budget_score`` = mean(recall, fact recall) within an equal 600-token reading budget.
   Plain @5 metrics reward bigger chunks on a 5.5k-token corpus (Phase 3 finding). The
   incumbent default stays unless another pair beats it by ≥ 3 points.
2. **Retrieval stages** on that pair (identical chunks, so @5 is fair again): ``k_score`` =
   mean(recall@5, nDCG@5). A more complex setup (hybrid, rerank) is kept only if it beats
   the current pick by ≥ 3 points without lowering fact recall@5.

BM25-only is a diagnostic and never chosen.
"""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from evals.retrieval_eval import BUDGET, RESULTS_DIR, build_index, evaluate
from techdesk.config import PROJECT_ROOT, get_settings
from techdesk.ingest.chunkers import CHUNKERS
from techdesk.retrieval import real_reranker, real_sparse_embedder
from techdesk.retrieval.embedder import Embedder, FakeEmbedder, FastEmbedEmbedder
from techdesk.retrieval.pipeline import Mode, RetrievalConfig, Retriever
from techdesk.retrieval.reranker import FakeReranker, Reranker
from techdesk.retrieval.sparse import FakeSparseEmbedder, SparseEmbedder

MIN_GAIN = 0.03  # "≥ 3 points" rule
MAX_P95_MS = 1000.0

EMBEDDERS: dict[str, tuple[str, int]] = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", 384),  # R1 baseline
    "bge-small": ("BAAI/bge-small-en-v1.5", 384),  # R2
}
SETUPS: list[tuple[Mode, bool]] = [
    ("dense", False),  # R1 / R2
    ("sparse", False),  # diagnostic: BM25 alone
    ("hybrid", False),  # R3
    ("dense", True),  # dense + rerank
    ("hybrid", True),  # R4
]
COMPLEXITY = {"dense": 0, "hybrid": 1, "dense+rerank": 1, "hybrid+rerank": 2}
INCUMBENT = ("heading", "minilm")  # the default before this experiment (Phase 2)


@dataclass
class Row:
    embedder: str
    strategy: str
    setup: str
    chunks: int
    recall: float
    precision: float
    mrr: float
    ndcg: float
    hit1: float
    fact_recall: float
    recall_budget: float  # within BUDGET tokens of context
    fact_budget: float
    chunks_budget: float  # avg chunks that fit in the budget
    leakage: float
    p50_ms: float
    p95_ms: float
    threshold_acc: float | None  # only for calibrated scores

    @property
    def name(self) -> str:
        return f"{self.strategy} · {self.embedder} · {self.setup}"

    @property
    def budget_score(self) -> float:
        """For comparing chunkers/embedders: equal reading budget."""
        return round((self.recall_budget + self.fact_budget) / 2, 4)

    @property
    def k_score(self) -> float:
        """For comparing retrieval stages on the same chunks."""
        return round((self.recall + self.ndcg) / 2, 4)


def _row(embedder: str, strategy: str, setup: str, report: dict[str, Any], k: int) -> Row:
    s, lat, t = report["summary"], report["latency"], report["score_threshold"]
    return Row(
        embedder=embedder,
        strategy=strategy,
        setup=setup,
        chunks=report["meta"]["chunks"],
        recall=s[f"recall@{k}"],
        precision=s[f"precision@{k}"],
        mrr=s["mrr"],
        ndcg=s[f"ndcg@{k}"],
        hit1=s["hit@1"],
        fact_recall=s[f"fact_recall@{k}"],
        recall_budget=s[f"recall@{BUDGET}t"],
        fact_budget=s[f"fact_recall@{BUDGET}t"],
        chunks_budget=s[f"chunks@{BUDGET}t"],
        leakage=s["version_leakage"],
        p50_ms=lat["p50_ms"],
        p95_ms=lat["p95_ms"],
        threshold_acc=t["accuracy"] if t["calibrated"] else None,
    )


def run_grid(
    embedders: dict[str, Embedder],
    strategies: Sequence[str],
    setups: Sequence[tuple[Mode, bool]],
    split: Literal["dev", "test"] | None,
    sparse_embedder: SparseEmbedder,
    reranker: Reranker,
    *,
    k: int = 5,
    candidates: int = 20,
    log: Callable[[str], None] = print,
) -> list[Row]:
    rows: list[Row] = []
    for emb_name, embedder in embedders.items():
        for strategy in strategies:
            with build_index(strategy, embedder, sparse_embedder) as (store, ingest):
                for mode, rerank in setups:
                    config = RetrievalConfig(
                        mode=mode, rerank=rerank, top_k=k, candidates=candidates
                    )
                    retriever = Retriever(
                        store,
                        embedder,
                        config,
                        sparse_embedder=sparse_embedder,
                        reranker=reranker if rerank else None,
                    )
                    meta = {"strategy": strategy, "embedder": emb_name, "retrieval": config.name}
                    report = evaluate(retriever, split, k, config=meta, chunks=ingest.total_points)
                    row = _row(emb_name, strategy, config.name, report, k)
                    rows.append(row)
                    log(
                        f"  {row.name:<40} budget {row.budget_score:.3f}  k {row.k_score:.3f}"
                        f"  p95 {row.p95_ms:7.1f} ms"
                    )
    return rows


def eligible(row: Row) -> bool:
    return row.setup in COMPLEXITY and row.leakage == 0 and row.p95_ms < MAX_P95_MS


def choose(
    rows: Sequence[Row], incumbent: tuple[str, str] = INCUMBENT
) -> tuple[Row | None, list[str]]:
    """Apply the two-stage rule. Returns the winner and the reasoning, step by step."""
    ok = [r for r in rows if eligible(r)]
    dense = [r for r in ok if r.setup == "dense"]
    if not dense:
        return None, ["no dense config met leakage = 0 and p95 < 1 s"]

    # Stage 1: chunker x embedder, equal token budget, incumbent protected.
    best = max(dense, key=lambda r: r.budget_score)
    current = next((r for r in dense if (r.strategy, r.embedder) == incumbent), best)
    gain = best.budget_score - current.budget_score
    notes = [f"stage 1 incumbent: {current.name} (budget score {current.budget_score:.3f})"]
    if best is not current and gain >= MIN_GAIN:
        notes.append(f"stage 1 switch to {best.name}: +{gain * 100:.1f} points")
        current = best
    elif best is not current:
        notes.append(f"stage 1 keep incumbent: best other {best.name} only +{gain * 100:.1f}")
    pair = (current.strategy, current.embedder)

    # Stage 2: retrieval stages on the same chunks, @k metrics, ≥ 3 points per step up.
    same = [r for r in ok if (r.strategy, r.embedder) == pair]
    best_at: dict[int, Row] = {}
    for r in same:
        level = COMPLEXITY[r.setup]
        if level not in best_at or r.k_score > best_at[level].k_score:
            best_at[level] = r
    winner = best_at[0]
    notes.append(f"stage 2 start: {winner.name} (k score {winner.k_score:.3f})")
    for level in sorted(best_at)[1:]:
        challenger = best_at[level]
        step = challenger.k_score - winner.k_score
        if step >= MIN_GAIN and challenger.fact_recall >= winner.fact_recall:
            notes.append(f"stage 2 keep {challenger.setup}: +{step * 100:.1f} points")
            winner = challenger
        else:
            reason = (
                f"+{step * 100:.1f} points < {MIN_GAIN * 100:.0f}"
                if step < MIN_GAIN
                else f"fact recall {challenger.fact_recall:.3f} < {winner.fact_recall:.3f}"
            )
            notes.append(f"stage 2 reject {challenger.setup}: {reason}")
    return winner, notes


def load_rows(path: Path) -> list[Row]:
    data = json.loads(path.read_text())
    fields = set(Row.__dataclass_fields__)
    return [Row(**{k: v for k, v in r.items() if k in fields}) for r in data["rows"]]


def to_markdown(rows: Sequence[Row], k: int = 5) -> str:
    b = BUDGET
    lines = [
        f"| Chunker | Embedder | Retrieval | Chunks | Recall@{b}t | Fact recall@{b}t "
        f"| Chunks in {b}t | Recall@{k} | MRR | nDCG@{k} | Hit@1 | Fact recall@{k} | Leakage "
        "| p50 ms | p95 ms | Budget score | k score |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda r: (r.strategy, r.embedder, COMPLEXITY.get(r.setup, -1))):
        lines.append(
            f"| {r.strategy} | {r.embedder} | {r.setup} | {r.chunks} | {r.recall_budget:.3f} "
            f"| {r.fact_budget:.3f} | {r.chunks_budget:.1f} | {r.recall:.3f} | {r.mrr:.3f} "
            f"| {r.ndcg:.3f} | {r.hit1:.3f} | {r.fact_recall:.3f} | {r.leakage:.2f} "
            f"| {r.p50_ms:.1f} | {r.p95_ms:.1f} | {r.budget_score:.3f} | {r.k_score:.3f} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    parser.add_argument("--embedders", default="minilm,bge-small", help="comma list, or 'fake'")
    parser.add_argument("--strategies", default=",".join(sorted(CHUNKERS)))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--reselect", type=Path, help="re-apply choose() to a saved run")
    args = parser.parse_args(argv)

    if args.reselect:
        rows = load_rows(args.reselect)
        winner, notes = choose(rows)
        print(to_markdown(rows, args.k) + "\n\nSelection:\n  " + "\n  ".join(notes))
        print(f"Winner: {winner.name if winner else 'none'}")
        return 0 if winner else 1

    settings = get_settings()
    names = [n.strip() for n in args.embedders.split(",") if n.strip()]
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    unknown = [s for s in strategies if s not in CHUNKERS] + [
        n for n in names if n not in EMBEDDERS and n != "fake"
    ]
    if unknown:
        parser.error(f"unknown: {', '.join(unknown)}")

    embedders: dict[str, Embedder] = {}
    if names == ["fake"]:
        embedders["fake"] = FakeEmbedder()
        sparse: SparseEmbedder = FakeSparseEmbedder()
        reranker: Reranker = FakeReranker()
    else:
        for n in names:
            model, dim = EMBEDDERS[n]
            embedders[n] = FastEmbedEmbedder(model, dim, cache_dir=settings.model_cache_dir)
        sparse, reranker = real_sparse_embedder(settings), real_reranker(settings)

    split = None if args.split == "all" else args.split
    print(
        f"Experiment on split {args.split}: {len(embedders)} embedders x {len(strategies)} "
        f"chunkers x {len(SETUPS)} setups"
    )
    rows = run_grid(
        embedders,
        strategies,
        SETUPS,
        split,
        sparse,
        reranker,
        k=args.k,
        candidates=settings.rerank_candidates,
    )
    winner, notes = choose(rows)
    table = to_markdown(rows, args.k)
    print("\n" + table + "\n")
    print("Selection:\n  " + "\n  ".join(notes))
    print(f"Winner: {winner.name if winner else 'none'}")

    if not args.no_save:
        RESULTS_DIR.mkdir(exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        out = RESULTS_DIR / f"{stamp}-experiment-{args.split}.json"
        out.write_text(
            json.dumps(
                {
                    "split": args.split,
                    "rows": [
                        asdict(r) | {"budget_score": r.budget_score, "k_score": r.k_score}
                        for r in rows
                    ],
                    "winner": winner.name if winner else None,
                    "selection": notes,
                    "markdown": table,
                },
                indent=2,
            )
        )
        shown = out.relative_to(PROJECT_ROOT) if out.is_relative_to(PROJECT_ROOT) else out
        print(f"\nSaved {shown}")
    return 0 if winner else 1


if __name__ == "__main__":
    sys.exit(main())
