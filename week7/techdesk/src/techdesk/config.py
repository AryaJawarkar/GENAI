"""Typed application settings.

Values come from (lowest to highest priority): defaults here, the parent folder's
``.env`` (``week7/.env``), this project's ``.env``, then real environment variables.

Nothing happens at import time: call :func:`get_settings` to build the settings
(NFR-6: no side effects on import).
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
"""The repo root (the folder that holds ``pyproject.toml``)."""

ENV_FILES = (PROJECT_ROOT.parent / ".env", PROJECT_ROOT / ".env")
"""Later files win, so a project-level ``.env`` overrides the shared ``week7/.env``."""


class Settings(BaseSettings):
    """All TechDesk configuration in one validated object."""

    model_config = SettingsConfigDict(
        env_prefix="TECHDESK_",
        env_file=ENV_FILES,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- secrets ------------------------------------------------------------
    # Read from GROQ_API_KEY (no prefix) so the same .env as weeks 1-6 works.
    groq_api_key: SecretStr | None = Field(default=None, validation_alias="GROQ_API_KEY")

    # --- models -------------------------------------------------------------
    llm_model: str = "openai/gpt-oss-120b"
    judge_model: str = "llama-3.3-70b-versatile"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = Field(default=384, gt=0)

    # --- paths --------------------------------------------------------------
    docs_dir: Path = PROJECT_ROOT / "data" / "docs"
    qdrant_path: Path = PROJECT_ROOT / "qdrant_data"
    tickets_db: Path = PROJECT_ROOT / "tickets.sqlite"
    checkpoints_db: Path = PROJECT_ROOT / "checkpoints.sqlite"
    traces_dir: Path = PROJECT_ROOT / "traces"
    logs_dir: Path = PROJECT_ROOT / "logs"  # e.g. the MCP server's stderr when the agent runs it
    model_cache_dir: Path = PROJECT_ROOT / ".cache" / "models"  # fastembed downloads (git-ignored)

    # --- retrieval ----------------------------------------------------------
    collection_name: str = "kestrel_docs"
    top_k: int = Field(default=5, gt=0)
    # Safety floor only: below this top score, search_docs reports "no relevant docs".
    # Phase 2 showed scores can't separate answerable from unanswerable questions (an
    # unanswerable one scored 0.78, an answerable one 0.40), so refusal is the LLM's job.
    min_score: float = Field(default=0.30, ge=0.0, le=1.0)
    # Stages switchable for the Phase 3 experiment (FR-7). Defaults = the experiment winner:
    # heading chunks + MiniLM + hybrid (+4.1 points on dev); rerank rejected (+2.0, ~100x slower).
    retrieval_mode: Literal["dense", "sparse", "hybrid"] = "hybrid"  # Phase 3 winner
    rerank: bool = False
    sparse_model: str = "Qdrant/bm25"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = Field(default=20, gt=0)  # retrieve this many, rerank, keep top_k
    max_context_tokens: int = Field(default=1500, gt=0)  # budget for chunks sent to the LLM

    # --- agent limits / budgets (NFR-1) ------------------------------------
    max_steps: int = Field(default=6, gt=0)
    max_tokens_per_reply: int = Field(default=1024, gt=0)
    max_input_chars: int = Field(default=2000, gt=0)
    # Client-side pacing for the free Groq key (the SDK also retries 429s with backoff).
    llm_requests_per_second: float = Field(default=0.5, gt=0)

    def require_groq_key(self) -> str:
        """Return the Groq key or fail with a clear message (TC-CFG-01)."""
        if self.groq_api_key is None or not self.groq_api_key.get_secret_value().strip():
            raise MissingApiKeyError(
                "GROQ_API_KEY is not set. Put it in week7/.env or week7/techdesk/.env "
                "(see .env.example)."
            )
        return self.groq_api_key.get_secret_value()


class MissingApiKeyError(RuntimeError):
    """Raised when an LLM-backed command runs without a Groq key."""


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build settings once per process. Tests construct ``Settings`` directly instead."""
    return Settings()
