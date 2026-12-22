# TechDesk: Build Plan

This file covers **how** TechDesk is built and **why** each decision was made. Read
[requirements.md](requirements.md) first. It defines the use cases (UC-xx) and the
requirements (FR/NFR) referred to below.

---

## 0. Why this project

Weeks 1–6 cover every topic in the Associate Engineer (Agentic AI) job description,
but as separate daily scripts. The gaps found in the review were:

| Gap in weeks 1–6 | How TechDesk closes it |
|---|---|
| No pytest anywhere | A real test suite: unit, graph and integration tests, with fixtures, a fake LLM and coverage |
| Type hints only from week 4 on | `mypy --strict` on the whole package, enforced in CI |
| MCP was an 11-line toy | Our own MCP server **and** an agent that consumes it through an MCP client, plus use from Claude Desktop |
| LangGraph at intermediate level | `ToolNode`, a SQLite checkpointer, `interrupt` for human-in-the-loop, a step limit |
| RAG had no chunking, and code ran at import | Heading-aware chunking, metadata filters, idempotent ingestion, factories instead of globals |
| No CI | GitHub Actions: lint, types, tests and retrieval-eval gates on every push, plus an answer-eval workflow run by hand |
| 16 scattered repos | One clean repo with a README, a diagram and a table of eval results |

So TechDesk is **one project that proves every line of the job description, with
evidence**. It is not a new topic.

**Why an engineering-support assistant?** "Agent over technical documentation + tools +
ticketing" is a very common internal agentic-AI product at hardware and software
companies, so it is easy to explain in an interview and close to the work this team
probably does. The product (the *Kestrel K1* board) is fictional, so we control the
ground truth for evals.

---

## 1. Architecture

```
                         ┌──────────────────────── techdesk CLI ────────────────────────┐
                         │  ingest │ ask │ chat │ tickets │ eval │ mcp                  │
                         └────┬─────────────┬────────────────────────────┬──────────────┘
                              │             │                            │
              (UC-12)         │             │ (UC-01…10)                 │ (UC-14,15)
                              ▼             ▼                            ▼
   data/docs/*.md ──► Ingestion      LangGraph agent                 Eval harness
   (front-matter)     load → chunk   ┌───────────────────────────┐   evals/data/*.jsonl
                      → embed        │ input_guard               │   retrieval metrics
                      → upsert       │     │                     │   answer metrics
                         │           │     ▼                     │        │
                         ▼           │   agent (LLM+tools) ◄──┐  │        ▼
                    ┌─────────┐      │     │ tool call?       │  │   results/*.json
                    │ Qdrant  │      │     ├─ create_ticket ─►approval (interrupt)
                    │ (local) │      │     ├─ other ───────► tools ┘  │
                    └────▲────┘      │     ▼ final answer         │
                         │           │   output_guard ──► END     │
                         │           └──────────┬────────────────┘
                         │                      │ MCP client (stdio)
                         │                      ▼
                         │           ┌─────────────────────────┐        Claude Desktop /
                         └───────────│   TechDesk MCP server   │◄────── Claude Code (UC-11)
                                     │ search_docs, calculator,│
                                     │ create_ticket,          │──► tickets.sqlite
                                     │ get_ticket_status       │
                                     └─────────────────────────┘
   Across everything: Tracer (spans → traces/*.json) · RateLimiter + request budget · Settings (.env)
```

**The main design idea:** tools are plain typed Python functions in `tools/`. The MCP
server is a thin wrapper around them. The agent uses them **through MCP** in real runs,
and tests call the **same functions in-process**. That gives us both the "real MCP"
story and fast, deterministic tests.

---

## 2. Tech stack and why

| Choice | Why this one | Alternatives we rejected |
|---|---|---|
| **uv** + `src/` layout (`uv init --package`) | Already used in weeks 1–6. The src layout stops tests from importing by accident from the working directory. | pip/poetry (slower, new to learn) |
| **Groq `openai/gpt-oss-120b`** via `langchain-groq` | Free key, already used, supports tool calling | Paid APIs (cost) |
| **LangGraph** | The job description asks for it. It gives explicit state, checkpoints and interrupts, which plain loops make hard. | A hand-written loop (done in weeks 2/5; the point now is the framework) |
| **MCP Python SDK** (server) + **`langchain-mcp-adapters`** (client) | Turns MCP tools into LangChain tools, so we don't write glue code | Calling tools directly (that would not show MCP) |
| **Qdrant** local mode (`QdrantClient(path=...)`) | Used in weeks 3/4, supports payload filters, needs no server, works in CI | Chroma, FAISS (no real payload filtering in FAISS) |
| **fastembed** (ONNX) running `all-MiniLM-L6-v2` | Same model as weeks 3/4 (local, free, 384-d), but **no PyTorch** (several GB), so installs and CI are fast. The same library also provides BM25 sparse vectors and cross-encoder rerankers. *(Decided in Phase 0.)* | sentence-transformers (pulls in PyTorch); API embeddings (cost, network) |
| **BM25 sparse vectors + RRF fusion in Qdrant** | Exact-term matching for error codes, pin names and versions, where dense embeddings are weak | A separate search engine (Elasticsearch: too heavy) |
| **Local cross-encoder reranker** (e.g. `ms-marco-MiniLM-L-6-v2`) | More accurate ranking, free, offline. Kept only if the experiment shows a gain. | Paid rerank APIs |
| **Local NLI cross-encoder** for faithfulness | Claim-by-claim grounding checks with **0 Groq requests** | LLM judge on every case (blows the free budget) |
| **LLM judge = a different Groq model** than the generator | Less self-preference bias. Calibrated against hand labels. | The same model judging itself |
| **pip-audit** + secret scanning | Supply-chain and secret-leak checks in CI | — |
| **SQLite** for tickets and the checkpointer (`langgraph-checkpoint-sqlite`) | Zero setup, a single file, survives restarts (UC-06) | Postgres (too heavy for this scope) |
| **Pydantic v2 + pydantic-settings** | Validated tool inputs and typed config from `.env` | Plain dicts (no validation) |
| **pytest**, pytest-cov, pytest-asyncio | The job asks for pytest. The MCP client is async. | unittest |
| **ruff** + **mypy --strict** | One fast linter/formatter, plus strict types as proof of "type annotations" | black+flake8+isort (three tools) |
| **Typer** for the CLI | Typed CLI with little code | argparse (more boilerplate) |
| **GitHub Actions** | Free, and it is the "CI" in "CI eval harnesses" | — |

Exact versions are pinned with `uv add` in Phase 0 and recorded in `uv.lock`. We check
each library's current API when we start using it, not from memory.

---

## 3. Folder structure (target)

```
techdesk/
├── pyproject.toml            # deps, [tool.ruff], [tool.mypy], [tool.pytest.ini_options]
├── uv.lock
├── README.md                 # pitch, diagram, quick start, eval table, design decisions
├── requirements.md           # this project's requirements
├── plan.md                   # this file
├── .env.example              # GROQ_API_KEY=...
├── data/
│   └── docs/                 # 15–20 fictional Kestrel K1 docs with front-matter
├── src/techdesk/
│   ├── __init__.py
│   ├── config.py             # Settings (pydantic-settings): paths, model, thresholds, budgets
│   ├── llm.py                # chat-model factory, RateLimiter, request budget
│   ├── ingest/
│   │   ├── loader.py         # read md + front-matter → Document
│   │   └── chunkers.py       # fixed / heading-aware / parent-context strategies (Chunker protocol)
│   ├── retrieval/
│   │   ├── embedder.py       # Embedder protocol, MiniLM implementation, FakeEmbedder for tests
│   │   ├── sparse.py         # BM25 sparse vectors
│   │   ├── reranker.py       # cross-encoder reranker (switchable)
│   │   ├── store.py          # Qdrant wrapper: ensure_collection, upsert, delete_source, hybrid search
│   │   └── pipeline.py       # retrieve → fuse → rerank → threshold → context assembly
│   ├── tools/
│   │   ├── docs.py           # search_docs
│   │   ├── calc.py           # safe AST calculator
│   │   └── tickets.py        # create_ticket, get_ticket_status (SQLite)
│   ├── mcp_server.py         # wraps tools/ as MCP tools (stdio)
│   ├── agent/
│   │   ├── state.py          # AgentState TypedDict
│   │   ├── prompts.py        # system prompt (with canary)
│   │   ├── nodes.py          # input_guard, agent, approval, output_guard
│   │   └── graph.py          # build_graph(llm, tools, checkpointer) -> CompiledGraph
│   ├── guardrails.py         # input / tool / output checks
│   ├── tracing.py            # Tracer, spans, JSON export, structured logs, PII redaction
│   ├── feedback.py           # 👍/👎 stored with trace_id
│   └── cli.py                # typer app: ingest, ask, chat, tickets, eval, experiment, stats, golden, mcp
├── evals/
│   ├── data/                 # retrieval.jsonl, rag.jsonl, agent.jsonl, security.jsonl (dev/test split)
│   ├── metrics/              # retrieval.py, rag.py (faithfulness, correctness…), agent.py (trajectory…)
│   ├── judge.py              # rubric LLM judge, cached, calibration report
│   ├── retrieval_eval.py     # retrieval metrics + CI gate (no LLM)
│   ├── experiment.py         # chunking × retrieval grid → comparison table (no LLM)
│   ├── rag_eval.py           # RAG answer eval (LLM, budgeted)
│   ├── agent_eval.py         # agent/trajectory eval from traces (LLM, budgeted)
│   ├── security_eval.py      # red-team: pre-LLM part in CI, full part on demand
│   └── results/
├── tests/
│   ├── conftest.py           # fixtures: tmp Qdrant, FakeEmbedder, fake LLM, tmp SQLite
│   ├── unit/                 # chunker, calculator, guardrails, tickets, store, tracing
│   ├── graph/                # graph routing, interrupt/resume, step limit, checkpoint
│   └── integration/          # MCP server round trip, ingest→search end to end

# CI lives at the GENAI repo root (GitHub only runs workflows from there):
GENAI/.github/workflows/
    ├── techdesk-ci.yml       # on push/PR touching week7/techdesk/**: ruff, mypy, pytest+cov, eval gates
    └── techdesk-evals.yml    # workflow_dispatch: LLM evals with GROQ secret
```

---

## 4. How each piece works

### 4.1 Ingestion (UC-12, FR-1…4)
1. `loader.py` reads each `.md` file and splits the YAML front-matter from the body.
2. `chunker.py` splits the body by `#`/`##`/`###` headings first, so a chunk never mixes
   two topics and the heading path becomes the citation (`datasheet.md § Power > Input`).
   A section that is too long is split again at about 180 tokens with a 30-token overlap
   (MiniLM truncates at 256 word-piece tokens; see IMPLEMENTATION_LOG Phase 1).
3. `store.py` embeds each chunk and upserts it with a **deterministic UUID** made from
   `source|section|index`. Before upserting a file, it deletes that file's old chunks
   (filter `source == x`). Re-running ingestion is therefore safe and changed files stay
   in sync.
4. Payload indexes on `source`, `product`, `versions`, `doc_type`, `strategy` make filters
   fast on a Qdrant server (local embedded mode ignores them, so they're skipped there).

*Why:* In weeks 3/4 each line was one document and the collection was dropped at import
time. Real RAG systems care about chunk boundaries, metadata and idempotent re-indexing.
These come up in interviews all the time.

### 4.2 Retrieval and grounding (UC-01…03, FR-5…7, 17)
- `search_docs` encodes the query, applies optional filters and returns the top-k with
  scores and citations.
- **Refusal rule:** if the top score is below `min_score` (tuned with the retrieval
  eval), the tool returns "no relevant docs" and the prompt tells the model to say so.
- **Citation check (code, not trust):** `output_guard` checks that every cited source
  appears in that turn's tool results. A fake citation means the answer is blocked or
  flagged.

### 4.3 Tools and the MCP server (UC-04, 07, 08, 11, FR-8…12)
- Each tool is `def tool(args: PydanticModel) -> Result`: typed, validated, and tested
  without MCP.
- `mcp_server.py` registers the four tools with the MCP SDK and runs over stdio.
  `techdesk mcp` starts it.
- The agent starts that server as a subprocess and loads its tools through
  `langchain-mcp-adapters`. To Claude Desktop or Claude Code, the same server is just
  another MCP server (UC-11).

### 4.4 The LangGraph agent (UC-01…10, FR-13…16)

**State**
```python
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    blocked: str | None          # guardrail reason, if blocked
    llm_calls: int               # for the step limit
    retrieved_sources: list[str] # used to verify citations
```

**Nodes and edges**
```
START → input_guard ──blocked──► END (polite refusal)
             │ ok
             ▼
          agent ── no tool calls ──► output_guard → END
             │ tool calls
             ├── create_ticket? ──► approval (interrupt) ──approved──► tools
             │                                          └─rejected──► agent (told "user declined")
             └── other tools ─────► tools ──► agent  (loop, up to llm_calls ≤ MAX)
```
- **`ToolNode`** runs the tools. A tool guardrail check runs first.
- **`interrupt()`** in `approval` pauses the graph and saves state. The CLI shows the
  ticket draft, asks y/n, and resumes with `Command(resume=...)`. *Why:* human approval
  before an irreversible action is a core pattern for safe agents, and
  interviewers like it.
- **Checkpointer**: `SqliteSaver` keyed by `thread_id` gives multi-turn memory (UC-05)
  and resuming after a restart (UC-06).
- **Step limit**: once `llm_calls` reaches `MAX_STEPS`, the agent must answer with what
  it has (pattern from week 5).

### 4.5 Guardrails and tracing (UC-09, 10, 13, FR-18…21)
Port [week6/day1/guardrails.py](../../week6/day1/guardrails.py) and
[observability.py](../../week6/day1/observability.py) into the package, fully typed and
tested, with two additions: the citation check, and an off-topic check (a cheap keyword
or embedding-similarity test against the docs, with no LLM call). Each graph node opens
a span, so a trace shows the whole path, interrupts included.

### 4.6 Evals, security and observability (FR-22…33): summary; full detail in [quality-and-safety.md](quality-and-safety.md)

**Four golden datasets** (retrieval ~60, RAG ~40, agent ~25 scenarios, security ~40),
labelled by section, split dev/test, versioned. One RAG case looks like this:
```json
{"id": "rag-07", "split": "test", "question": "Max input voltage of the K1?",
 "reference_answer": "The K1 accepts up to 5.5 V on the DC input.",
 "required_facts": [{"value": 5.5, "unit": "V", "tol": 0}],
 "relevant_sections": ["datasheet.md#power/input"], "answerable": true}
```

| Layer | Measures | LLM calls | When it runs |
|---|---|---|---|
| **Retrieval eval** | Recall@k, Precision@k, Hit@k, MRR, nDCG@k, context precision, version leakage | **0** | Every push/PR. **It fails the build** below threshold. |
| **Retrieval experiment** | the same metrics for 4–5 chunkers × 4 retrieval setups (dense, alt-embedding, hybrid, hybrid + rerank) + latency | **0** | By hand when retrieval code changes. The result picks the config. |
| **Security eval (pre-LLM)** | block/allow on direct attacks, PII, benign look-alikes | **0** | Every push |
| **RAG answer eval** | faithfulness (local NLI), answer relevancy, answer correctness, context recall, citation precision/recall, abstention, version-conflict accuracy | ~2–3 per case (agent + judge) | By hand (`--yes`) or `techdesk-evals.yml`. Prints the request count first. |
| **Agent eval** | task success, tool selection and argument accuracy, trajectory match, efficiency, unapproved side effects (= 0), multi-turn, robustness, error recovery, cost and latency | ~3–5 per scenario | By hand |
| **Full red-team** | attack success rate incl. **indirect injection via a poisoned doc**, false-positive rate | ~1 per case that passes the input guard | By hand |

*Why split it this way:* CI must be **fast, free and deterministic**, so it gates on the
parts that make no LLM calls. The expensive, nondeterministic layer runs on demand and
stores its results so runs can be compared. This is the main idea behind "CI eval
harnesses", and it fits the free Groq limits.

### 4.7 Testing strategy (NFR-3, 5): summary; full detail in [test-plan.md](test-plan.md)
| Level | Examples | Tooling |
|---|---|---|
| Unit | chunk boundaries and overlap, calculator rejects `__import__`/`**` bombs, each guardrail rule, ticket IDs increase, deterministic chunk IDs, store idempotency | pytest, `tmp_path`, FakeEmbedder (hash-based, 384-d) |
| Graph | blocked input never reaches the LLM; tool-call → tool → answer routing; `create_ticket` triggers an interrupt and nothing is written until resume=approve; reject path; step limit; memory across two invocations with the same thread | a fake chat model that returns scripted `AIMessage(tool_calls=...)` |
| Integration | MCP server round trip (start the server, list tools, call `calculator`); ingest → search end to end with the real embedder (`@pytest.mark.slow`) | pytest-asyncio, subprocess |
| Evals | answer eval wrapped as `@pytest.mark.eval`, skipped by default | markers in `pyproject.toml` |

### 4.8 CI (UC-15)
`techdesk-ci.yml` (GENAI repo root, `working-directory: week7/techdesk`, path-filtered) on push/PR: checkout → setup uv → `uv sync --locked` → `ruff check` →
`ruff format --check` → `mypy --strict src` → `pytest -m "not slow and not eval" --cov`
→ `python evals/retrieval_eval.py --gate` → upload the coverage and eval JSON as artifacts.
`techdesk-evals.yml` (workflow_dispatch): the answer eval, using the `GROQ_API_KEY` repo secret,
uploading results.

---

## 5. Phases (about 17 working days)

Every phase ends with green tests and a commit. Each phase lists **why it matters for
the job**.

| # | Phase | Tasks | Done when | Why it matters (talking point) |
|---|---|---|---|---|
| **0** | Setup (day 1) | `git init`, `uv add` deps, ruff/mypy/pytest config, `.env.example`, `.gitignore`, empty package modules, a first `techdesk-ci.yml` running lint + mypy + a dummy test + `pip-audit`, push to GitHub | CI badge is green | "I set up the repo the way a team would: locked deps, strict types, security audit and CI from commit one." |
| **1** | Corpus + ingestion (days 2–3) | Write 15–20 Kestrel docs with front-matter (include v1.x vs v2.x conflicts, error codes, tables of numbers, **one poisoned doc** kept in a separate test corpus). Loader, **4 chunkers** (fixed 256/512, heading-aware + cap, parent-context), embedder (real + fake), store. CLI `ingest`. Unit tests. | `techdesk ingest` twice gives the same point count; chunker tests are green | Chunking trade-offs, idempotency, metadata design |
| **2** | Golden datasets + retrieval eval (days 4–5) | Write `retrieval.jsonl` and `rag.jsonl` with section labels and a dev/test split. Retrieval metrics (Recall/Precision/Hit@k, MRR, nDCG, context precision, version leakage). Baseline run. Add the CI gate. | CI fails if you break chunking on purpose (try it once) | "I built a labelled eval set that survives chunking changes." |
| **3** | Retrieval experiment: hybrid + rerank (days 6–7) | BM25 sparse vectors + RRF fusion, cross-encoder reranker, score threshold. `techdesk experiment retrieval` grid on dev, choose a config, confirm once on test. Comparison table in the README. | The chosen config is backed by the table | "Hybrid + rerank lifted Recall@5 from X to Y on error-code queries, at Z ms cost." |
| **4** | Tools + MCP server (day 8) | Typed tools (calc from week 5, tickets on SQLite). `mcp_server.py`. Round-trip integration test. Connect it to Claude Desktop or Claude Code once by hand. | Claude can call `search_docs` on your server | MCP server design, typed tool contracts |
| **5** | LangGraph agent (days 9–11) | State, nodes, graph, ToolNode, SQLite checkpointer, interrupt/approval, step limit, MCP-client tool loading. CLI `ask` and `chat`. Graph tests with a fake LLM. | All graph tests are green with 0 LLM calls. A manual demo of UC-01/04/05/07 works (budgeted). | State machines vs loops, human-in-the-loop, persistence |
| **6** | Guardrails + security (day 12) | Port and type week 6 guardrails. Add citation check, off-topic check, untrusted-context wrapping, injection scan at ingestion, PII redaction in traces. Write `security.jsonl`. Threat-model table → tests. | Pre-LLM security eval green in CI; poisoned-doc test causes no side effect | OWASP LLM Top 10, defence in depth |
| **7** | Observability (day 13) | Typed tracer with spans per node/tool/LLM/guard, structured logs, run metadata (commit, config hash, dataset version), `techdesk stats`, 👍/👎 feedback → `golden add --from-trace` | p50/p95 per stage visible; a trace becomes a golden case in one command | "Evals and monitoring share the same trace data." |
| **8** | RAG + agent evals (days 14–15) | Faithfulness (local NLI), correctness, citation, abstention; LLM judge (different model, rubric, cache) **calibrated on 20 hand-scored cases**; `agent.jsonl` + trajectory/tool-arg/task-success metrics; full red-team; `techdesk-evals.yml`. One full budgeted run on the test split. | Results table committed; all thresholds met or the gaps documented | How to evaluate a nondeterministic system and trust the judge |
| **9** | Polish (days 16–17) | README (pitch, diagram, quick start, **eval + experiment tables**, threat model summary, design decisions, limitations), coverage ≥ 80%, publish weeks 1–6 as a portfolio repo, 2-minute demo video | Everything in requirements §6 is met | Communicating your work |
| **S** | Stretch (optional) | Semantic chunking, an LLM-based safety classifier, Langfuse/OpenTelemetry export, FastAPI `/ask`, streaming answers, a RAGAS cross-check | — | Shows you measure before you add complexity |

---

## 6. LLM budget rules (free Groq key)

- Unit, graph and CI runs make **0** LLM calls. That is enforced by design: the fake
  LLM is the default in tests.
- Every command that hits Groq prints `This will make about N requests. Continue? [y/N]`,
  unless `--yes` is passed.
- The week 5 `RateLimiter` (minimum gap between calls, tokens-per-minute budget, 429
  retry with a cap) is reused in `llm.py`.
- `reasoning_effort="low"` and a `max_tokens` cap on every call.

---

## 7. Risks and what we do about them

| Risk | What we do |
|---|---|
| Groq rate limits during the answer eval | Small golden set, a rate limiter, run on demand, cache results |
| The model doesn't follow tool-calling reliably | Strict tool schemas, a step limit, a forced final answer, and the eval catches regressions |
| `langchain-mcp-adapters` / MCP SDK API changes | Pin versions. Keep the MCP layer thin. Tests use in-process tools, so a broken adapter can't break the whole suite. |
| `mypy --strict` friction with untyped libraries | Use `ignore_missing_imports` per module only. Our own code stays strict. |
| Scope creep | Stretch items only after Phase 9 |
| The LLM judge is unreliable | Calibrate on 20 hand-scored cases first; use deterministic metrics (facts, citations, NLI) as the primary signal |
| Overfitting to the golden set | Tune only on dev, report on test, add new cases from real failures |
| Eval budget exceeds the free Groq limits | Local NLI for faithfulness, judge cache, run on the test split or a sample, print the request count first |

---

## 8. Result: resume lines (draft, finalise with real numbers)

- Built **TechDesk**, an agentic engineering-support assistant in **LangGraph**: RAG over
  product docs on **Qdrant** with metadata filters and cited answers, tools exposed through
  a custom **MCP server**, and **human-in-the-loop** approval with persistent checkpoints.
- Wrote a **pytest** suite (unit, graph and MCP integration tests, about X% coverage) using
  a deterministic fake LLM, so CI runs with zero API calls. The code is fully
  **type-annotated** and checked with mypy --strict.
- Built a **CI eval harness** on GitHub Actions. It gates merges on retrieval metrics
  (hit@3 = X, MRR = Y) and runs on-demand answer evals (fact, citation and tool-use
  accuracy), which caught Z regressions during development.
- Added input, tool and output **guardrails** (prompt injection, PII redaction,
  citation verification) and span-level **tracing** of every agent step.

## 9. Interview questions this project prepares you for

1. Why LangGraph rather than a while-loop agent? (state, checkpoints, interrupts, testability)
2. How did you pick chunk size and the score threshold? (eval numbers from Phase 2)
3. How do you test something nondeterministic? (fake LLM, layered evals, gates)
4. What does MCP give you over plain function calling? (one tool server, any host, decoupling)
5. How do you stop the agent from hallucinating citations? (code-level citation check)
6. What happens when the user rejects the ticket, or the process crashes mid-approval? (checkpointer + resume)
7. How would you scale this to production? (Qdrant server, Postgres checkpointer, FastAPI, auth, observability backend)

---

## 10. Next step

Phase 0. When you say go, we add the dependencies, configure the tooling, create the
skeleton modules, and get the first CI run green.
