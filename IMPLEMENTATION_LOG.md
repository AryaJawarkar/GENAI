# TechDesk: Implementation Log

A running record of every step taken while building TechDesk: what was done, why, the
problems hit and how they were fixed. It is updated during each phase, newest phase at the
bottom. For the plan itself see [plan.md](plan.md).

**Format per phase:** goal → steps (numbered, small ones included) → problems & fixes →
decisions → verification → commit.

---

## Planning (2026-12-22)

**Goal:** decide what to build for the Qualcomm Associate Engineer (Agentic AI) role and
write it down before coding.

1. Reviewed all of `GENAI/` (weeks 1–6, 16 day folders, ~4,600 lines) against the job post.
   - Strong: RAG + Qdrant (wk 3–4), evals (wk 4, 6), guardrails + tracing (wk 6), safe AST calculator + rate limiter (wk 5).
   - Gaps: no pytest, no CI, toy MCP server (11 lines), basic LangGraph, type hints only from wk 4, 16 separate repos.
   - Estimated match: ~55–60%.
2. Chose the capstone: **TechDesk**, an engineering-support agent over the docs of a fictional
   product (*Kestrel K1* board). It's fictional so we own the ground truth for evals.
3. Created `week7/` and ran `uv init --package techdesk` (src layout, Python 3.13).
4. Wrote [requirements.md](requirements.md): 15 use cases first, then job-post coverage, FR/NFR, scope, acceptance criteria.
5. Wrote [plan.md](plan.md): architecture, tech stack + reasons, folder layout, how each part works, phases, budget rules, risks, resume lines.
6. Wrote [test-plan.md](test-plan.md): test levels L1–L5, fixtures, test cases with IDs, CI matrix, entry/exit criteria, traceability.
7. Expanded quality and safety on request. Added [quality-and-safety.md](quality-and-safety.md):
   chunking × retrieval experiment (hybrid + reranker now core, not stretch), 4 golden
   datasets with section-level labels + dev/test split, RAG metrics (precision/recall@k,
   MRR, nDCG, context precision/recall, faithfulness, relevancy, correctness, citations,
   abstention), agent metrics (trajectory, tool args, task success, HITL safety), OWASP LLM
   Top-10 threat model, observability + feedback loop.
8. Updated the other docs to match: requirements FR-7a, 22–24b, 28–33; plan → 10 phases (~17 days); test plan 64 → 99 cases.
9. User created `week7/.env` (`GROQ_API_KEY`, `TAVILY_API_KEY`). It sits outside the repo
   folder, so it can't be committed. Tavily is not used by TechDesk.

**Decisions:** fictional corpus (eval ground truth) · tests/CI make 0 LLM calls · every
Groq-calling command shows its request count and asks first.

---

## Phase 0: Setup (2026-12-22)

**Goal:** a repo a team would recognise: locked deps, strict types, tests, CI from commit one.

### Steps
1. Checked tools: git 2.43 ✅, uv 0.11.32 ✅, Python 3.13 ✅, git identity set ✅, `gh` CLI ❌ (not installed, so the GitHub repo is created by hand).
2. `git init -b main`.
3. Added runtime deps with `uv add`: langgraph, langgraph-checkpoint-sqlite, langchain-core,
   langchain-groq, langchain-mcp-adapters, mcp, qdrant-client, fastembed, pydantic,
   pydantic-settings, typer, pyyaml. Resolved: langgraph 1.3.5, mcp 1.30.0, fastembed 0.10.0, pydantic 2.14.4.
4. Added dev deps with `uv add --dev`: pytest, pytest-cov, pytest-asyncio, ruff, mypy, pip-audit, types-PyYAML.
5. Edited `pyproject.toml`:
   - real description; CLI entry point `techdesk = "techdesk.cli:app"`
   - **ruff**: line 100, py313, rules E/W/F/I/B/UP/SIM/N/RUF/**S (bandit security)**/**ANN (annotations)**; tests may use `assert` and skip annotations
   - **mypy**: `strict = true`, pydantic plugin, checks `src` + `tests`
   - **pytest**: `--strict-markers`, markers `slow` / `eval` / `network`, deselects `slow` and `eval` by default, asyncio auto mode
   - **coverage**: branch coverage, `fail_under = 80`, CLI glue omitted
6. Wrote `.gitignore`: `.env*` (except `.env.example`), venv/caches, `qdrant_data/`, `traces/`, `*.sqlite`, eval results, audit temp file.
7. Wrote `.env.example` (`GROQ_API_KEY` placeholder + optional model overrides).
8. Created the folder skeleton from plan.md §3: `src/techdesk/{ingest,retrieval,tools,agent}`,
   `evals/{data,metrics,results}`, `data/docs`, `tests/{unit,graph,integration,fixtures}`,
   `.github/workflows`. Each future module holds only a docstring naming its phase.
9. Replaced uv's default `main()` "Hello" in `__init__.py` with `__version__ = "0.1.0"`.
10. Wrote [src/techdesk/config.py](src/techdesk/config.py):
    - `Settings` (pydantic-settings), env prefix `TECHDESK_`
    - `.env` lookup order: `week7/.env`, then `techdesk/.env` (the project one wins), then real env vars
    - `groq_api_key` read from plain `GROQ_API_KEY` (same as weeks 1–6) as a `SecretStr`
    - models, paths, retrieval, limits, all validated (e.g. `top_k > 0`)
    - `require_groq_key()` raises a clear `MissingApiKeyError`
    - `get_settings()` is cached, so nothing happens at import (NFR-6)
11. Wrote [src/techdesk/cli.py](src/techdesk/cli.py): Typer app with an `info` command (version, models, paths, key "set"/"NOT set", never the value).
12. Wrote [tests/conftest.py](tests/conftest.py):
    - **autouse network guard**: patches `socket.connect`/`connect_ex`; anything not loopback or a unix socket raises `NetworkBlockedError` unless the test is marked `network`. This is how tests are guaranteed to make 0 Groq requests.
    - `clean_env` (removes `GROQ_API_KEY`/`TECHDESK_*`), `settings` (isolated from real `.env`, all paths in `tmp_path`)
13. Wrote tests (16):
    - `tests/unit/test_config.py`: defaults, env override, invalid value rejected, key hidden in repr/dump, missing/blank key error (TC-CFG-01), project `.env` overrides parent, `get_settings` caching
    - `tests/unit/test_hygiene.py`: every module imports with no files written (TC-CFG-02), network guard blocks the internet, allows loopback
    - `tests/integration/test_cli.py`: `--help`, `info` shows "set" but never the key, `info` with no key (TC-CLI-01)
14. Ran the checks and fixed the problems (below) until all were green.
15. Ran `uv run techdesk info`: reads `week7/.env` correctly (key "set").
16. Ran the dependency audit (`uv export` → `pip-audit -r`): 1 finding (below).
17. Wrote [SECURITY.md](SECURITY.md) with an accepted-risk table.
18. Wrote [.github/workflows/ci.yml](.github/workflows/ci.yml):
    - triggers: push to `main`, PRs, manual; `permissions: contents: read`; cancels superseded runs
    - job `quality`: `uv sync --locked` → ruff check → ruff format check → mypy → pip-audit (ignoring only the documented CVE)
    - job `tests`: pytest with coverage → upload `coverage.xml` artifact
    - no secrets needed (0 LLM calls)
19. Ran the CI steps locally in order (`uv sync --locked`, audit with ignore → exit 0), validated the workflow YAML.
20. Updated plan.md's tech-stack row (sentence-transformers → fastembed) and the README (status, quick start, dev checks).
21. Checked `git status`: `.env` not staged. Committed.

### Problems & fixes
| Problem | Fix |
|---|---|
| Ruff `SIM300` "Yoda condition" in a test assert | `ruff check --fix` |
| `ruff format --check` tried to reformat Python code blocks inside `plan.md` | `extend-exclude = ["*.md"]`: docs are prose, not code |
| mypy: 6 "unused type: ignore" on `Settings(_env_file=None)` | Removed them; the pydantic mypy plugin already understands `_env_file` |
| `get_settings()` line uncovered (97%) | Added a caching test, giving 100% |
| `mypy -q` isn't a valid flag | Ran plain `mypy` |
| pip-audit: **pillow 13.0.0 CVE-2026-137940** (no fixed version) | Traced with `uv tree --invert`: pulled in only by fastembed for image embeddings; the bug needs a crafted TIFF through `ImageMath`; TechDesk never handles images. Documented in SECURITY.md, and CI ignores only this ID. |

### Decisions
- **fastembed instead of sentence-transformers.** Same `all-MiniLM-L6-v2` model via ONNX, no PyTorch (several GB), so installs and CI are fast. It also provides BM25 sparse vectors and cross-encoder rerankers for Phase 3. *Open point:* the NLI model for faithfulness (Phase 8) still needs a no-PyTorch option, to be decided then.
- **Judge model default** `llama-3.3-70b-versatile` (a different family from the generator `gpt-oss-120b`). To be confirmed available on Groq in Phase 8.
- Coverage omits `cli.py` (thin glue); CLI behaviour is covered by integration tests instead.

### Verification
- `ruff check` ✅ · `ruff format --check` ✅ · `mypy` strict, 34 files ✅ · `pytest` 16 passed, 100% coverage ✅ · `pip-audit` 0 unignored ✅
- Groq requests used: **0**

### Commit
- `69d1260` chore: phase 0 project setup (51 files)

### Pending
- [ ] Create an empty GitHub repo (by hand, since `gh` isn't installed), then `git remote add origin <url>` + `git push -u origin main`
- [ ] Confirm the first CI run is green on GitHub
