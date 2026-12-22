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
