# TechDesk

An agentic engineering-support assistant: RAG over product docs (Qdrant), tools served over MCP,
a LangGraph agent with human-in-the-loop ticketing, guardrails, tracing, pytest and a CI eval harness.

**Status:** Phase 5 (LangGraph agent) built and tested with a fake LLM; live Groq demo pending approval. Next is Phase 6 (guardrails + security).
Docs: [requirements.md](requirements.md) (use cases first) · [plan.md](plan.md) ·
[test-plan.md](test-plan.md) · [quality-and-safety.md](quality-and-safety.md) · [SECURITY.md](SECURITY.md) ·
[IMPLEMENTATION_LOG.md](IMPLEMENTATION_LOG.md) (every step taken, phase by phase)

## Quick start

```bash
uv sync                      # install (locked versions)
cp .env.example .env         # add GROQ_API_KEY (or use the parent folder's .env)
uv run techdesk info         # show config (never prints the key)
uv run techdesk ingest --all # chunk + embed (dense + BM25) with every strategy (local models, 0 LLM calls)
uv run techdesk ingest --all --rebuild   # after a schema change (e.g. indexes built before Phase 3)
uv run techdesk search "How do I enable the NPU?" --version 2.1
uv run techdesk search "E42" --mode dense --rerank   # override the configured pipeline

# The agent (uses Groq: prints the request budget and asks first; --yes skips the prompt)
uv run techdesk ask "What is the max input voltage of the K1?"
uv run techdesk ask --thread demo1 "And the absolute maximum?"   # follow-up in the same thread
uv run techdesk chat                                             # multi-turn; resume with --thread
```

### Agent graph (Phase 5)

```
START → input_guard ─(blocked)→ END
            │
          agent ─(answer)→ output_guard → END
          ▲   │
          │   ├─(create_ticket)→ approval ─┐  interrupt(): a human approves or rejects
          └───┴──────(other tools)───────→ tools
```

- Tools come from the TechDesk MCP server (stdio subprocess, started once per command; its
  log goes to `logs/mcp-server.log`). The child gets only `TECHDESK_*` settings, never the key.
- State is checkpointed to SQLite per thread: conversations resume after a restart, even
  while a ticket is waiting for approval.
- ≤ `max_steps` (6) LLM calls per question; the last call has no tools, so it must answer.
- `approval` only calls `interrupt()`; the ticket is written by `tools` after approval, so a
  resume can't create it twice.
- `output_guard` removes any citation that retrieval didn't return (FR-17).

## MCP server (UC-11)

Four typed tools over stdio: `search_docs` (hybrid retrieval, cited results), `calculator`
(safe AST maths), `create_ticket` (the only write; SQLite, ids `TD-0001`…) and
`get_ticket_status`. Read-only tools carry `readOnlyHint`, and `create_ticket` is marked as a
non-idempotent write, so MCP hosts ask before running it.

```bash
uv run techdesk ingest            # the server searches the heading index
uv run techdesk mcp               # serve over stdio (same as: uv run techdesk-mcp)
```

**Claude Code:**

```bash
claude mcp add techdesk -- uv --directory /ABSOLUTE/PATH/TO/week7/techdesk run techdesk-mcp
```

**Claude Desktop** (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "techdesk": {
      "command": "uv",
      "args": ["--directory", "/ABSOLUTE/PATH/TO/week7/techdesk", "run", "techdesk-mcp"]
    }
  }
}
```

Note: embedded Qdrant locks `qdrant_data/` to one process. While an MCP host is running the
server, `techdesk search` / `ingest` in another terminal will be refused, so stop the host first.

## Development checks (the same as CI)

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy                  # strict
uv run pytest --cov          # 0 network / LLM calls, enforced by tests/conftest.py
uv run pytest -m slow        # real models: MiniLM, BM25, cross-encoder (~170 MB once)
```

## Retrieval eval (no LLM calls)

```bash
uv run python -m evals.retrieval_eval --split dev               # tune on dev
uv run python -m evals.retrieval_eval --split test --gate       # what CI runs
uv run python -m evals.retrieval_eval --strategy fixed256       # compare chunkers
uv run python -m evals.retrieval_eval --mode dense --rerank     # one retrieval setup
uv run python -m evals.experiment                               # full grid on dev (~28 min, CPU)
```

### Phase 3 experiment: chunking × embedding × retrieval (dev split, 44 queries)

40 configs: 4 chunkers × 2 local embedders (all-MiniLM-L6-v2, bge-small-en-v1.5) × 5 setups
(dense, BM25 only, hybrid RRF, dense + cross-encoder rerank, hybrid + rerank). Selected rows
(full table: `python -m evals.experiment --reselect evals/results/<run>.json`):

| Chunker · embedder | Retrieval | Recall@5 | nDCG@5 | MRR | Recall@600t | Fact recall@600t | p95 ms | Budget score | k score |
|---|---|---|---|---|---|---|---|---|---|
| heading · minilm | dense | 0.886 | 0.821 | 0.847 | 0.951 | 1.000 | 6 | 0.975 | 0.854 |
| heading · minilm | sparse | 0.901 | 0.815 | 0.871 | 0.958 | 1.000 | 2 | 0.979 | 0.858 |
| **heading · minilm** | **hybrid** | 0.947 | 0.843 | 0.859 | 1.000 | 1.000 | 8 | 1.000 | 0.895 |
| heading · minilm | dense+rerank | 0.947 | 0.839 | 0.847 | 0.966 | 1.000 | 741 | 0.983 | 0.893 |
| heading · minilm | hybrid+rerank | 0.970 | 0.860 | 0.867 | 0.989 | 1.000 | 728 | 0.994 | 0.915 |
| heading · bge-small | dense | 0.955 | 0.817 | 0.835 | 0.955 | 1.000 | 10 | 0.977 | 0.886 |
| parent · minilm | dense | 0.867 | 0.813 | 0.853 | 0.932 | 1.000 | 7 | 0.966 | 0.840 |
| parent · bge-small | dense | 0.939 | 0.823 | 0.869 | 0.958 | 1.000 | 13 | 0.979 | 0.881 |
| fixed256 · minilm | dense | 0.932 | 0.762 | 0.768 | 0.814 | 0.842 | 6 | 0.828 | 0.847 |
| fixed512 · minilm | dense | 0.898 | 0.774 | 0.820 | 0.629 | 0.737 | 6 | 0.683 | 0.836 |
| fixed512 · minilm | hybrid | 0.981 | 0.884 | 0.924 | 0.761 | 0.895 | 8 | 0.828 | 0.933 |

**How it was chosen** (rule in `evals/experiment.py`, every change needs ≥ 3 points):
1. *Chunker × embedder* on an **equal 600-token reading budget** (budget score). Plain @5
   metrics reward big chunks on a 5.5k-token corpus: fixed512 + hybrid tops the @5 columns
   because 5 of its chunks are 28% of all docs, then drops to 0.828 on the budget. The
   incumbent heading · MiniLM stays (best other pair only +0.4).
2. *Retrieval stages* on the same chunks (k score = mean recall@5, nDCG@5):
   **hybrid +4.1 → kept**; hybrid + rerank +2.0 more at ~100× latency → **rejected**.

**Winner: heading chunks · all-MiniLM-L6-v2 · hybrid (dense + BM25, RRF k=60) · no rerank.**
Biggest gains on dev: keyword MRR 0.70 → 0.90, table recall 0.95 → 1.00, version traps 0.88 → 1.00.

Confirmed **once** on the test split (20 queries), now the CI gate:

| Split | hit@1 | hit@3 | recall@5 | MRR | nDCG@5 | fact recall@5 | version leakage | p95 |
|---|---|---|---|---|---|---|---|---|
| test, Phase 2 dense | 0.650 | 0.800 | 0.725 | 0.758 | 0.722 | 1.000 | 0.000 | 6 ms |
| **test, Phase 3 hybrid** | **0.750** | **0.900** | **0.883** | **0.838** | **0.821** | 0.875 | 0.000 | 8 ms |

Known regression: rag-006 ("How do I fix E42?"): BM25 favours sections that repeat "E42", so
the runbook's *Steps* section (the fix command) drops from rank 5 to out of the top 7.
Fact recall@5 0.875 still passes the gate (≥ 0.85). Tracked for Phase 8.

Phase 2 baseline (heading chunker, all-MiniLM-L6-v2, dense only):

| Split | hit@3 | recall@5 | MRR | nDCG@5 | context precision@5 | fact recall@5 | version leakage |
|---|---|---|---|---|---|---|---|
| dev (44) | 0.909 | 0.886 | 0.847 | 0.821 | 0.811 | 1.000 | 0.000 |
| test (20) | 0.800 | 0.725 | 0.758 | 0.722 | 0.748 | 1.000 | 0.000 |
