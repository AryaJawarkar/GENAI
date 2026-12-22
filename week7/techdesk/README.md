# TechDesk

An agentic engineering-support assistant: RAG over product docs (Qdrant), tools served over MCP,
a LangGraph agent with human-in-the-loop ticketing, guardrails, tracing, pytest and a CI eval harness.

**Status:** Phase 0 (setup) done. Next is Phase 1 (corpus + ingestion).
Docs: [requirements.md](requirements.md) (use cases first) · [plan.md](plan.md) ·
[test-plan.md](test-plan.md) · [quality-and-safety.md](quality-and-safety.md) · [SECURITY.md](SECURITY.md) ·
[IMPLEMENTATION_LOG.md](IMPLEMENTATION_LOG.md) (every step taken, phase by phase)

## Quick start

```bash
uv sync                      # install (locked versions)
cp .env.example .env         # add GROQ_API_KEY (or use the parent folder's .env)
uv run techdesk info         # show config (never prints the key)
```

## Development checks (the same as CI)

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy                  # strict
uv run pytest --cov          # 0 network / LLM calls, enforced by tests/conftest.py
```
