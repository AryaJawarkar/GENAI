"""The retrieval experiment grid and its selection rule (TC-EXP-01)."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from evals import experiment as exp
from evals import retrieval_eval as rev

from techdesk.retrieval.embedder import FakeEmbedder
from techdesk.retrieval.reranker import FakeReranker
from techdesk.retrieval.sparse import FakeSparseEmbedder


def row(setup: str, score: float, **changes: Any) -> exp.Row:
    """``score`` sets both the @5 metrics and the budgeted metrics."""
    base = exp.Row(
        embedder="minilm",
        strategy="heading",
        setup=setup,
        chunks=10,
        recall=score,
        precision=0.2,
        mrr=0.5,
        ndcg=score,
        hit1=0.5,
        fact_recall=1.0,
        recall_budget=score,
        fact_budget=score,
        chunks_budget=3.0,
        leakage=0.0,
        p50_ms=5.0,
        p95_ms=10.0,
        threshold_acc=None,
    )
    return replace(base, **changes)


def test_stage2_keeps_complex_setup_only_for_3_points() -> None:
    small_gain = [row("dense", 0.80), row("hybrid", 0.82), row("hybrid+rerank", 0.829)]
    winner, notes = exp.choose(small_gain)
    assert winner is not None and winner.setup == "dense"
    assert all("reject" in n for n in notes[-2:])

    big_gain = [row("dense", 0.80), row("hybrid", 0.84), row("hybrid+rerank", 0.85)]
    winner, notes = exp.choose(big_gain)
    assert winner is not None and winner.setup == "hybrid"  # rerank adds only +1 over hybrid
    assert any("keep hybrid" in n for n in notes)
    assert "reject hybrid+rerank" in notes[-1]


def test_stage1_protects_incumbent_from_noise() -> None:
    rows = [
        row("dense", 0.975),  # heading · minilm (incumbent)
        row("dense", 0.979, strategy="parent", embedder="bge-small"),
        row("hybrid", 0.99, strategy="parent", embedder="bge-small"),
    ]
    winner, notes = exp.choose(rows)
    assert winner is not None and (winner.strategy, winner.embedder) == ("heading", "minilm")
    assert "keep incumbent" in notes[1]


def test_stage1_switches_for_a_real_gain() -> None:
    # A chunker that only wins on @5 (big chunks) but loses on the budget must not win.
    big_chunks = row("dense", 0.99, strategy="fixed512", recall_budget=0.6, fact_budget=0.7)
    better = row("dense", 0.95, strategy="parent", recall_budget=1.0, fact_budget=1.0)
    winner, notes = exp.choose([row("dense", 0.90), big_chunks, better])
    assert winner is not None and winner.strategy == "parent"
    assert "switch to parent" in notes[1]


def test_choose_needs_fact_recall_leakage_and_latency() -> None:
    worse_facts = [row("dense", 0.80), row("hybrid", 0.90, fact_recall=0.8)]
    winner, notes = exp.choose(worse_facts)
    assert winner is not None and winner.setup == "dense"
    assert "fact recall" in notes[-1]

    slow = [row("dense", 0.80), row("dense+rerank", 0.95, p95_ms=1500.0)]
    assert exp.choose(slow)[0].setup == "dense"  # type: ignore[union-attr]
    leaky_incumbent = [row("dense", 0.99, leakage=0.1), row("dense", 0.70, strategy="parent")]
    assert exp.choose(leaky_incumbent)[0].strategy == "parent"  # type: ignore[union-attr]
    assert exp.choose([row("sparse", 0.99)]) == (
        None,
        ["no dense config met leakage = 0 and p95 < 1 s"],
    )


def test_grid_and_table_on_real_corpus_with_fake_models() -> None:  # TC-EXP-01
    rows = exp.run_grid(
        {"fake": FakeEmbedder()},
        ["heading", "parent"],
        exp.SETUPS,
        "test",
        FakeSparseEmbedder(),
        FakeReranker(),
        log=lambda _: None,
    )
    assert len(rows) == 2 * len(exp.SETUPS)
    assert {r.setup for r in rows} == {"dense", "sparse", "hybrid", "dense+rerank", "hybrid+rerank"}
    assert all(r.leakage == 0.0 for r in rows)  # filters hold in every mode
    assert all(r.p95_ms >= r.p50_ms >= 0 for r in rows)
    assert {r.threshold_acc is None for r in rows if r.setup in ("hybrid", "sparse")} == {True}
    table = exp.to_markdown(rows)
    assert table.count("\n") == len(rows) + 1
    assert "p95 ms" in table and "| parent | fake | hybrid+rerank |" in table
    assert "Budget score" in table and "k score" in table


def test_main_saves_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setattr(exp, "RESULTS_DIR", tmp_path)
    code = exp.main(["--embedders", "fake", "--strategies", "heading", "--split", "test"])
    assert code == 0
    saved = json.loads(next(tmp_path.glob("*-experiment-test.json")).read_text())
    assert len(saved["rows"]) == len(exp.SETUPS)
    assert saved["winner"]
    assert "Winner:" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        exp.main(["--embedders", "nope"])


def test_reselect_from_saved_run(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(exp, "RESULTS_DIR", tmp_path)
    assert exp.main(["--embedders", "fake", "--strategies", "heading", "--split", "test"]) == 0
    saved = next(tmp_path.glob("*-experiment-test.json"))
    rows = exp.load_rows(saved)
    assert len(rows) == len(exp.SETUPS)
    capsys.readouterr()
    assert exp.main(["--reselect", str(saved)]) in (0, 1)
    assert "stage 1" in capsys.readouterr().out


def test_eval_cli_runs_hybrid_rerank_with_fakes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(rev, "RESULTS_DIR", tmp_path)
    args = ["--embedder", "fake", "--split", "test", "--mode", "hybrid", "--rerank"]
    assert rev.main(args) == 0
    saved = next(tmp_path.glob("*-retrieval-heading-hybrid+rerank-test.json"))
    report = json.loads(saved.read_text())
    assert report["meta"]["config"]["retrieval"] == "hybrid+rerank"
    assert report["meta"]["config"]["reranker"] == "FakeReranker"
    assert report["latency"]["p95_ms"] >= 0


def test_percentile() -> None:
    assert rev.percentile([], 95) == 0.0
    assert rev.percentile([5.0], 95) == 5.0
    values = [float(i) for i in range(1, 21)]  # 1..20
    assert rev.percentile(values, 50) == 10.0
    assert rev.percentile(values, 95) == 19.0
    assert rev.percentile(values, 100) == 20.0
