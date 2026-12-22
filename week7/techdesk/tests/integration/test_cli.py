"""CLI smoke tests (TC-CLI-01)."""

import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from techdesk import __version__, cli
from techdesk.config import Settings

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


def test_ingest_and_search_commands(settings, fixture_docs, monkeypatch) -> None:  # TC-CLI-02
    from techdesk.retrieval.embedder import FakeEmbedder

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "real_embedder", lambda s: FakeEmbedder(s.embedding_dim))
    first = runner.invoke(cli.app, ["ingest", str(fixture_docs)])
    assert first.exit_code == 0, first.output
    assert "3 added" in first.output
    again = runner.invoke(cli.app, ["ingest", str(fixture_docs)])
    assert "3 unchanged" in again.output
    found = runner.invoke(cli.app, ["search", "absolute maximum input", "-k", "2"])
    assert found.exit_code == 0
    assert "widget-datasheet.md §" in found.output


def test_ingest_all_strategies(settings, fixture_docs, monkeypatch) -> None:
    from techdesk.retrieval.embedder import FakeEmbedder

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "real_embedder", lambda s: FakeEmbedder(s.embedding_dim))
    result = runner.invoke(cli.app, ["ingest", str(fixture_docs), "--all"])
    assert result.exit_code == 0
    for name in ("fixed256", "fixed512", "heading", "parent"):
        assert f"[{name}]" in result.output


def test_ingest_bad_folder_fails_cleanly(settings, tmp_path, monkeypatch) -> None:
    from techdesk.retrieval.embedder import FakeEmbedder

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "real_embedder", lambda s: FakeEmbedder(s.embedding_dim))
    result = runner.invoke(cli.app, ["ingest", str(tmp_path / "missing")])
    assert result.exit_code == 1
    assert "ingest failed" in result.output
