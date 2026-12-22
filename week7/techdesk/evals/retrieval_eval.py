"""Retrieval eval: no LLM calls (quality-and-safety.md Part C.1, FR-23).

Builds a fresh local index of ``data/docs`` with one chunking strategy, runs every golden
retrieval query, and scores the ranked results against the section-level labels.

    uv run python -m evals.retrieval_eval                     # dev split, heading strategy
    uv run python -m evals.retrieval_eval --split test --gate # CI: fail if below thresholds
    uv run python -m evals.retrieval_eval --strategy fixed512 # compare a strategy
    uv run python -m evals.retrieval_eval --mode hybrid --rerank  # one Phase 3 setup

The full grid (every chunker x every setup) is ``python -m evals.experiment``.

Two extra checks use ``rag.jsonl``:
- **context fact recall@k**: do the required facts appear in the *text* of the top-k
  results? Section-level metrics only check that the right sections were hit, which tiny
  chunks can game by matching heading titles (see IMPLEMENTATION_LOG Phase 2). This one
  checks the content the LLM will actually read. Calculation cases are skipped (their
  facts are computed answers, not text in the docs).
- **score-threshold analysis** (FR-6): the top-1 score that best separates answerable
  from unanswerable questions.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any, Literal

from evals.datasets import RagCase, RetrievalCase, load_manifest, load_rag, load_retrieval
from evals.metrics import retrieval as m
from evals.metrics.rag import fact_recall
from techdesk.config import PROJECT_ROOT, get_settings
from techdesk.ingest.chunkers import CHUNKERS, DEFAULT_CHUNKER, get_chunker
from techdesk.ingest.pipeline import IngestReport, ingest_folder
from techdesk.retrieval import real_embedder, real_reranker, real_sparse_embedder
from techdesk.retrieval.embedder import Embedder, FakeEmbedder
from techdesk.retrieval.pipeline import Mode, RetrievalConfig, Retriever, assemble_context
from techdesk.retrieval.reranker import FakeReranker, Reranker
from techdesk.retrieval.sparse import FakeSparseEmbedder, SparseEmbedder
from techdesk.retrieval.store import VectorStore

DOCS_DIR = PROJECT_ROOT / "data" / "docs"
RESULTS_DIR = Path(__file__).parent / "results"
THRESHOLDS_FILE = Path(__file__).parent / "thresholds.json"
DEPTH = 10  # how many results are retrieved per query (MRR looks this deep)
# Equal reading budget for comparing chunkers fairly (Phase 3 finding): with a 5.5k-token
# corpus, 5 big chunks are ~28% of all docs, so "@5" metrics reward chunk size. Budgeted
# metrics score only what assemble_context would hand the LLM within BUDGET tokens.
# 600 = just above the largest chunk (505), so every strategy gets at least its top hit.
BUDGET = 600


@dataclass
class CaseResult:
    id: str
    split: str
    tags: list[str]
    query: str
    metrics: dict[str, float]
    top_sections: list[list[str]]
    top_score: float
    latency_ms: float


def evaluate_case(case: RetrievalCase, retriever: Retriever, k: int) -> CaseResult:
    start = time.perf_counter()
    hits = retriever.retrieve(case.query, DEPTH, case.filters)
    latency_ms = (time.perf_counter() - start) * 1000
    ranked = [h.section_ids for h in hits]
    grades = case.grades
    version = case.filters.version if case.filters else None
    metrics = {
        "hit@1": m.hit_at_k(ranked, grades, 1),
        "hit@3": m.hit_at_k(ranked, grades, 3),
        f"recall@{k}": m.recall_at_k(ranked, grades, k),
        f"precision@{k}": m.precision_at_k(ranked, grades, k),
        "mrr": m.reciprocal_rank(ranked, grades),
        f"ndcg@{k}": m.ndcg_at_k(ranked, grades, k),
        f"context_precision@{k}": m.context_precision_at_k(ranked, grades, k),
        "version_leakage": m.version_leakage([h.meta.versions for h in hits[:k]], version),
    }
    budgeted = assemble_context(hits, BUDGET)
    in_budget = [h.section_ids for h in budgeted.hits]
    metrics[f"recall@{BUDGET}t"] = m.recall_at_k(in_budget, grades, len(in_budget))
    metrics[f"chunks@{BUDGET}t"] = float(len(in_budget))
    top = hits[0].score if hits else 0.0
    return CaseResult(
        case.id, case.split, case.tags, case.query, metrics, ranked[:k], top, round(latency_ms, 2)
    )


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (q in 0-100). Simple and exact for small samples."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def latency_summary(results: Sequence[CaseResult]) -> dict[str, float]:
    ms = [r.latency_ms for r in results]
    return {
        "p50_ms": round(percentile(ms, 50), 1),
        "p95_ms": round(percentile(ms, 95), 1),
        "max_ms": round(max(ms, default=0.0), 1),
    }


def summarise(results: Sequence[CaseResult]) -> dict[str, float]:
    if not results:
        return {}
    names = results[0].metrics.keys()
    return {name: round(mean(r.metrics[name] for r in results), 4) for name in names}


def by_tag(results: Sequence[CaseResult]) -> dict[str, dict[str, float]]:
    groups: dict[str, list[CaseResult]] = defaultdict(list)
    for r in results:
        for tag in r.tags:
            groups[tag].append(r)
    return {tag: {"n": len(rs), **summarise(rs)} for tag, rs in sorted(groups.items())}


def context_fact_recall(cases: Sequence[RagCase], retriever: Retriever, k: int) -> dict[str, Any]:
    """Required facts found in the top-k retrieved contexts (answerable, non-calc cases)."""
    per_case: dict[str, float] = {}
    per_case_budget: dict[str, float] = {}
    for case in cases:
        if not case.answerable or "calc" in case.tags or not case.required_facts:
            continue
        hits = retriever.retrieve(case.question, DEPTH, case.filters)
        context = "\n\n".join(h.context for h in hits[:k])
        per_case[case.id] = fact_recall(case.required_facts, context)
        budget_text = assemble_context(hits, BUDGET).text
        per_case_budget[case.id] = fact_recall(case.required_facts, budget_text)
    value = round(mean(per_case.values()), 4) if per_case else 0.0
    budget = round(mean(per_case_budget.values()), 4) if per_case_budget else 0.0
    return {
        "value": value,
        "budget_value": budget,
        "cases": per_case,
        "misses": [c for c, v in per_case.items() if v < 1],
        "budget_misses": [c for c, v in per_case_budget.items() if v < 1],
    }


def threshold_analysis(cases: Sequence[RagCase], retriever: Retriever) -> dict[str, Any]:
    """Top-1 scores for answerable vs unanswerable questions, and the best cut-off.

    Only meaningful for calibrated scores (dense cosine, reranker probability); RRF and
    BM25 scores are reported but flagged.
    """
    pos: list[float] = []
    neg: list[float] = []
    for case in cases:
        hits = retriever.retrieve(case.question, 1, case.filters)
        score = hits[0].score if hits else 0.0
        (pos if case.answerable else neg).append(round(score, 4))
    threshold, accuracy = m.best_threshold(pos, neg)
    return {
        "answerable_top1": sorted(pos),
        "unanswerable_top1": sorted(neg),
        "best_threshold": round(threshold, 4),
        "accuracy": round(accuracy, 4),
        "calibrated": retriever.config.calibrated,
    }


def check_gate(summary: dict[str, float], thresholds: dict[str, dict[str, float]]) -> list[str]:
    """Return one message per failed threshold (empty list = pass)."""
    failures = []
    for name, rule in thresholds.items():
        value = summary.get(name)
        if value is None:
            failures.append(f"{name}: metric missing from results")
            continue
        if "min" in rule and value < rule["min"]:
            failures.append(f"{name} = {value:.3f} < min {rule['min']:.3f}")
        if "max" in rule and value > rule["max"]:
            failures.append(f"{name} = {value:.3f} > max {rule['max']:.3f}")
    return failures


def load_thresholds(path: Path | None = None) -> dict[str, dict[str, float]]:
    data: dict[str, Any] = json.loads((path or THRESHOLDS_FILE).read_text())
    rules: dict[str, dict[str, float]] = data["retrieval"]
    return rules


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607 (git from PATH is intended)
            capture_output=True,
            text=True,
            check=True,
            cwd=PROJECT_ROOT,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


@contextmanager
def build_index(
    strategy: str,
    embedder: Embedder,
    sparse_embedder: SparseEmbedder | None = None,
    docs_dir: Path = DOCS_DIR,
) -> Iterator[tuple[VectorStore, IngestReport]]:
    """A throwaway local index of ``docs_dir``. With a sparse embedder it also keeps BM25
    vectors, so one index serves every retrieval mode."""
    with tempfile.TemporaryDirectory(prefix="techdesk-eval-") as tmp:
        sparse = sparse_embedder is not None
        store = VectorStore.open_local(Path(tmp), f"eval_{strategy}", embedder.dim, sparse=sparse)
        try:
            chunker = get_chunker(strategy)
            report = ingest_folder(docs_dir, chunker, embedder, store, sparse_embedder)
            yield store, report
        finally:
            store.close()


def evaluate(
    retriever: Retriever,
    split: Literal["dev", "test"] | None,
    k: int,
    *,
    config: dict[str, Any],
    chunks: int,
) -> dict[str, Any]:
    """Score one configured retriever on the golden sets. Pure local work, 0 LLM calls."""
    cases = load_retrieval(split=split)
    rag_cases = load_rag(split=split)
    retriever.retrieve("warm-up query", 1)  # load models before anything is timed
    results = [evaluate_case(c, retriever, k) for c in cases]
    facts = context_fact_recall(rag_cases, retriever, k)
    thresholds = threshold_analysis(rag_cases, retriever)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    return {
        "meta": {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": _git_commit(),
            "config": config,
            "config_hash": config_hash,
            "datasets": load_manifest().datasets,
            "split": split or "all",
            "cases": len(results),
            "chunks": chunks,
        },
        "summary": {
            **summarise(results),
            f"fact_recall@{k}": facts["value"],
            f"fact_recall@{BUDGET}t": facts["budget_value"],
        },
        "latency": latency_summary(results),
        "context_fact_recall": facts,
        "by_tag": by_tag(results),
        "score_threshold": thresholds,
        "failures": [asdict(r) for r in results if r.metrics[f"recall@{k}"] < 1.0],
        "cases": [asdict(r) for r in results],
    }


def run(
    strategy: str,
    split: Literal["dev", "test"] | None,
    embedder: Embedder,
    k: int = 5,
    *,
    embedder_name: str,
    docs_dir: Path = DOCS_DIR,
    mode: Mode = "dense",
    rerank: bool = False,
    sparse_embedder: SparseEmbedder | None = None,
    reranker: Reranker | None = None,
    candidates: int = 20,
) -> dict[str, Any]:
    """Index once with ``strategy`` and evaluate one retrieval setup."""
    retrieval = RetrievalConfig(mode=mode, rerank=rerank, top_k=k, candidates=candidates)
    with build_index(strategy, embedder, sparse_embedder, docs_dir) as (store, ingest):
        retriever = Retriever(
            store, embedder, retrieval, sparse_embedder=sparse_embedder, reranker=reranker
        )
        config = {
            "strategy": strategy,
            "chunker": repr(get_chunker(strategy)),
            "embedder": embedder_name,
            "k": k,
            "retrieval": retrieval.name,
            "candidates": candidates,
            "reranker": getattr(reranker, "model_name", type(reranker).__name__)
            if rerank
            else None,
        }
        return evaluate(retriever, split, k, config=config, chunks=ingest.total_points)


def to_markdown(report: dict[str, Any]) -> str:
    meta, summary = report["meta"], report["summary"]
    lines = [
        f"## Retrieval eval: `{meta['config']['strategy']}` + "
        f"`{meta['config'].get('retrieval', 'dense')}` · split `{meta['split']}` "
        f"· {meta['cases']} queries · {meta['chunks']} chunks · commit `{meta['git_commit']}`",
        "",
        "| Metric | Value |",
        "|---|---|",
        *[f"| {name} | {value:.3f} |" for name, value in summary.items()],
        "",
        "| Tag | n | recall@k | mrr | ndcg@k |",
        "|---|---|---|---|---|",
    ]
    k = meta["config"]["k"]
    for tag, s in report["by_tag"].items():
        lines.append(
            f"| {tag} | {s['n']} | {s[f'recall@{k}']:.2f} | {s['mrr']:.2f} | {s[f'ndcg@{k}']:.2f} |"
        )
    f = report["context_fact_recall"]
    if f["misses"]:
        lines += ["", f"Context fact recall misses: {', '.join(f['misses'])}"]
    lat = report["latency"]
    lines += ["", f"Latency per query: p50 {lat['p50_ms']} ms · p95 {lat['p95_ms']} ms"]
    t = report["score_threshold"]
    lines += [
        "",
        f"Score threshold: best cut-off {t['best_threshold']:.3f} "
        f"(accuracy {t['accuracy']:.2f}) · answerable top-1 min "
        f"{min(t['answerable_top1'], default=0):.3f} · unanswerable top-1 max "
        f"{max(t['unanswerable_top1'], default=0):.3f}",
    ]
    if report["failures"]:
        lines += ["", f"Queries with recall@{k} < 1 ({len(report['failures'])}):"]
        for f in report["failures"]:
            lines.append(f"- {f['id']} ({', '.join(f['tags'])}): {f['query']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--strategy", default=DEFAULT_CHUNKER, choices=sorted(CHUNKERS))
    parser.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--embedder", default="real", choices=["real", "fake"])
    parser.add_argument("--mode", default=None, choices=["dense", "sparse", "hybrid"])
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--gate", action="store_true", help="exit 1 if below thresholds.json")
    parser.add_argument("--no-save", action="store_true", help="don't write evals/results/")
    args = parser.parse_args(argv)

    settings = get_settings()
    mode: Mode = args.mode or settings.retrieval_mode  # default = the production setting
    rerank: bool = settings.rerank if args.rerank is None else args.rerank
    sparse_embedder: SparseEmbedder | None = None
    reranker: Reranker | None = None
    if args.embedder == "real":
        embedder: Embedder = real_embedder(settings)
        name = settings.embedding_model
        if mode != "dense":
            sparse_embedder = real_sparse_embedder(settings)
        if rerank:
            reranker = real_reranker(settings)
    else:
        embedder, name = FakeEmbedder(), "fake"
        sparse_embedder = FakeSparseEmbedder() if mode != "dense" else None
        reranker = FakeReranker() if rerank else None
    split = None if args.split == "all" else args.split
    report = run(
        args.strategy,
        split,
        embedder,
        args.k,
        embedder_name=name,
        mode=mode,
        rerank=rerank,
        sparse_embedder=sparse_embedder,
        reranker=reranker,
        candidates=settings.rerank_candidates,
    )
    print(to_markdown(report))

    if not args.no_save:
        RESULTS_DIR.mkdir(exist_ok=True)
        stamp = datetime.fromisoformat(report["meta"]["timestamp"]).strftime("%Y%m%dT%H%M%SZ")
        setup = RetrievalConfig(mode=mode, rerank=rerank).name
        split_name = report["meta"]["split"]
        out = RESULTS_DIR / f"{stamp}-retrieval-{args.strategy}-{setup}-{split_name}.json"
        out.write_text(json.dumps(report, indent=2))
        shown = out.relative_to(PROJECT_ROOT) if out.is_relative_to(PROJECT_ROOT) else out
        print(f"\nSaved {shown}")

    if args.gate:
        failures = check_gate(report["summary"], load_thresholds())
        if failures:
            print("\nGATE FAILED:\n  " + "\n  ".join(failures))
            return 1
        print("\nGATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
