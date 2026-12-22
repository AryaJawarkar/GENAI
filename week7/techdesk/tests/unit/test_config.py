"""Settings behaviour: defaults, env overrides, secret handling (TC-CFG-01)."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from techdesk.config import ENV_FILES, PROJECT_ROOT, MissingApiKeyError, Settings, get_settings


def test_defaults_are_sane(settings: Settings) -> None:
    assert settings.embedding_dim == 384
    assert settings.top_k > 0
    assert settings.max_steps > 0
    assert settings.groq_api_key is None


def test_env_prefix_overrides_defaults(clean_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TECHDESK_TOP_K", "9")
    monkeypatch.setenv("TECHDESK_LLM_MODEL", "some/other-model")
    s = Settings(_env_file=None)
    assert s.top_k == 9
    assert s.llm_model == "some/other-model"


def test_invalid_values_are_rejected(clean_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TECHDESK_TOP_K", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_groq_key_read_without_prefix_and_hidden(
    clean_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_secret_value")
    s = Settings(_env_file=None)
    assert s.require_groq_key() == "gsk_test_secret_value"
    # The secret must never show up in repr / str / dumps (NFR-7).
    assert "gsk_test_secret_value" not in repr(s)
    assert "gsk_test_secret_value" not in str(s.model_dump())


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_key_gives_clear_error(
    value: str | None, clean_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if value is not None:
        monkeypatch.setenv("GROQ_API_KEY", value)
    s = Settings(_env_file=None)
    with pytest.raises(MissingApiKeyError, match=r"GROQ_API_KEY is not set"):
        s.require_groq_key()


def test_project_env_file_overrides_parent(tmp_path: Path, clean_env: None) -> None:
    parent_env = tmp_path / "parent.env"
    project_env = tmp_path / "project.env"
    parent_env.write_text("TECHDESK_TOP_K=3\nTECHDESK_MAX_STEPS=4\n")
    project_env.write_text("TECHDESK_TOP_K=7\n")
    s = Settings(_env_file=(parent_env, project_env))
    assert s.top_k == 7  # project wins
    assert s.max_steps == 4  # parent still applies


def test_env_file_locations() -> None:
    assert (PROJECT_ROOT / "pyproject.toml").exists()
    assert (PROJECT_ROOT.parent / ".env", PROJECT_ROOT / ".env") == ENV_FILES


def test_get_settings_is_cached() -> None:
    get_settings.cache_clear()
    try:
        first = get_settings()
        assert isinstance(first, Settings)
        assert get_settings() is first
    finally:
        get_settings.cache_clear()
