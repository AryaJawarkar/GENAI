"""CLI smoke tests (TC-CLI-01)."""

import gc

import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

import techdesk.retrieval as retrieval
from techdesk import __version__, cli
from techdesk.config import Settings
from techdesk.retrieval.embedder import FakeEmbedder
from techdesk.retrieval.reranker import FakeReranker
from techdesk.retrieval.sparse import FakeSparseEmbedder

runner = CliRunner()


def test_help_lists_commands() -> None:
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    assert "info" in result.output


def test_info_shows_config_but_never_the_key(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings.groq_api_key = SecretStr("gsk_super_secret")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    result = runner.invoke(cli.app, ["info"])
    assert result.exit_code == 0
    assert __version__ in result.output
    assert "GROQ_API_KEY:     set" in result.output
    assert "gsk_super_secret" not in result.output


def test_info_reports_missing_key(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    result = runner.invoke(cli.app, ["info"])
    assert result.exit_code == 0
    assert "GROQ_API_KEY:     NOT set" in result.output


@pytest.fixture
def fake_models(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Settings for a temp dir, with every real model swapped for its fake (no downloads)."""
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    for module in (cli, retrieval):
        monkeypatch.setattr(module, "real_embedder", lambda s: FakeEmbedder(s.embedding_dim))
        monkeypatch.setattr(module, "real_sparse_embedder", lambda s: FakeSparseEmbedder())
    monkeypatch.setattr(retrieval, "real_reranker", lambda s: FakeReranker())
    return settings


def test_ingest_and_search_commands(fake_models, fixture_docs) -> None:  # TC-CLI-02
    first = runner.invoke(cli.app, ["ingest", str(fixture_docs)])
    assert first.exit_code == 0, first.output
    assert "3 added" in first.output
    again = runner.invoke(cli.app, ["ingest", str(fixture_docs)])
    assert "3 unchanged" in again.output
    found = runner.invoke(cli.app, ["search", "absolute maximum input", "-k", "2"])
    assert found.exit_code == 0, found.output
    assert "[hybrid]" in found.output  # the configured default
    assert "widget-datasheet.md §" in found.output


def test_search_with_hybrid_and_rerank(fake_models, fixture_docs) -> None:
    assert runner.invoke(cli.app, ["ingest", str(fixture_docs)]).exit_code == 0
    result = runner.invoke(
        cli.app, ["search", "absolute maximum input", "--mode", "hybrid", "--rerank"]
    )
    assert result.exit_code == 0, result.output
    assert "[hybrid+rerank]" in result.output
    assert "widget-datasheet.md §" in result.output


# --rebuild calls drop() -> upstream qdrant-client local delete_collection() leaks its SQLite
# connection (see test_ingest_and_search.py::test_wrong_vector_size_is_rejected).
@pytest.mark.filterwarnings("ignore:unclosed database:ResourceWarning")
def test_ingest_rebuild_replaces_old_schema(fake_models, fixture_docs) -> None:
    from techdesk.retrieval import collection_for
    from techdesk.retrieval.store import VectorStore

    # A Phase 2 collection: dense vectors only, no BM25.
    old = VectorStore.open_local(
        fake_models.qdrant_path, collection_for(fake_models, "heading"), 384
    )
    old.ensure_collection()
    old.close()
    refused = runner.invoke(cli.app, ["ingest", str(fixture_docs)])
    assert refused.exit_code == 1
    assert "--rebuild" in refused.output
    rebuilt = runner.invoke(cli.app, ["ingest", str(fixture_docs), "--rebuild"])
    assert rebuilt.exit_code == 0, rebuilt.output
    assert "3 added" in rebuilt.output
    gc.collect()  # free the leaked connection inside this test's warning filter


def test_search_on_old_schema_fails_cleanly(fake_models) -> None:
    from techdesk.retrieval import collection_for
    from techdesk.retrieval.store import VectorStore

    old = VectorStore.open_local(
        fake_models.qdrant_path, collection_for(fake_models, "heading"), 384
    )
    old.ensure_collection()
    old.close()
    result = runner.invoke(cli.app, ["search", "anything", "--mode", "hybrid"])
    assert result.exit_code == 1
    assert "search failed" in result.output


def test_ingest_all_strategies(fake_models, fixture_docs) -> None:
    result = runner.invoke(cli.app, ["ingest", str(fixture_docs), "--all"])
    assert result.exit_code == 0
    for name in ("fixed256", "fixed512", "heading", "parent"):
        assert f"[{name}]" in result.output


def test_ingest_bad_folder_fails_cleanly(fake_models, tmp_path) -> None:
    result = runner.invoke(cli.app, ["ingest", str(tmp_path / "missing")])
    assert result.exit_code == 1
    assert "ingest failed" in result.output
