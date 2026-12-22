"""The retrieval eval runner, end to end with the fake embedder (fast, no model)."""

import json
from pathlib import Path
from typing import Any

import pytest
from evals import retrieval_eval as rev

from techdesk.retrieval.embedder import FakeEmbedder


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    return rev.run("heading", "test", FakeEmbedder(), embedder_name="fake")


def test_report_structure(report) -> None:
    meta = report["meta"]
    assert meta["split"] == "test"
    assert meta["cases"] == 20
    assert meta["chunks"] > 0
    assert meta["config"]["strategy"] == "heading"
    assert len(meta["config_hash"]) == 12
    assert meta["datasets"]["retrieval.jsonl"]
    expected = {"hit@1", "hit@3", "recall@5", "precision@5", "mrr", "ndcg@5"}
    assert expected | {"context_precision@5", "version_leakage", "fact_recall@5"} <= set(
        report["summary"]
    )
    rates = {n: v for n, v in report["summary"].items() if not n.startswith("chunks@")}
    assert all(0.0 <= v <= 1.0 for v in rates.values())
    assert {"recall@600t", "fact_recall@600t"} <= set(rates)
    assert 1.0 <= report["summary"]["chunks@600t"] <= rev.DEPTH
    assert report["summary"]["version_leakage"] == 0.0  # filters hold even with a fake model
    assert {"answerable_top1", "unanswerable_top1", "best_threshold"} <= set(
        report["score_threshold"]
    )


def test_by_tag_and_markdown(report) -> None:
    assert "error-code" in report["by_tag"]
    assert report["by_tag"]["error-code"]["n"] >= 1
    md = rev.to_markdown(report)
    assert "| recall@5 |" in md
    assert "Score threshold" in md


def test_check_gate() -> None:
    summary = {"recall@5": 0.8, "version_leakage": 0.1}
    assert rev.check_gate(summary, {"recall@5": {"min": 0.7}}) == []
    assert rev.check_gate(summary, {"recall@5": {"min": 0.9}}) == ["recall@5 = 0.800 < min 0.900"]
    assert rev.check_gate(summary, {"version_leakage": {"max": 0.0}}) == [
        "version_leakage = 0.100 > max 0.000"
    ]
    assert rev.check_gate(summary, {"mrr": {"min": 0.5}}) == ["mrr: metric missing from results"]


def test_thresholds_file_is_valid() -> None:
    rules = rev.load_thresholds()
    assert {"recall@5", "mrr", "ndcg@5", "fact_recall@5", "version_leakage"} <= set(rules)
    assert rules["version_leakage"] == {"max": 0.0}


def test_main_saves_results_and_gates(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(rev, "RESULTS_DIR", tmp_path)
    code = rev.main(["--embedder", "fake", "--split", "test"])
    assert code == 0
    saved = list(tmp_path.glob("*-retrieval-heading-hybrid-test.json"))
    assert len(saved) == 1
    assert json.loads(saved[0].read_text())["meta"]["split"] == "test"
    # The fake embedder is far worse than the real model, so the real gate must fail.
    assert rev.main(["--embedder", "fake", "--split", "test", "--gate", "--no-save"]) == 1


def test_main_gate_passes_with_lenient_thresholds(tmp_path: Path, monkeypatch) -> None:
    lenient = tmp_path / "t.json"
    lenient.write_text(json.dumps({"retrieval": {"version_leakage": {"max": 0.0}}}))
    monkeypatch.setattr(rev, "THRESHOLDS_FILE", lenient)
    assert rev.main(["--embedder", "fake", "--split", "dev", "--gate", "--no-save"]) == 0


def test_git_commit_is_reported() -> None:
    assert isinstance(rev._git_commit(), str)
