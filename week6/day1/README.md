# Week 6 Day 1: Evals, Observability and Guardrails

A small **TechMart shop assistant** agent (Groq `gpt-oss-120b`, two tools) with three
production basics added around it.

## Files

| File | What it does |
|---|---|
| `core.py` | Config, Groq client, the 2 tools (`get_product`, `calculator`), `call_llm()` |
| `guardrails.py` | Input / tool / output checks (plain Python, no LLM) |
| `observability.py` | `Tracer`: prints a live tree of spans and saves `traces/<id>.json` |
| `agent.py` | The agent loop, wired up with guardrails and tracing |
| `evals.py` | Test cases + scorer + report |

## The 3 ideas

**Guardrails** are rules that run *around* the LLM.
- Input: blocks prompt injection, personal data (card / phone / email) and very long input *before* any tokens are spent.
- Tool: checks every tool call the LLM asks for (is the tool allowed, are the args sane, no `**` powers).
- Output: hides emails/phones/cards in the answer and blocks it if the secret "canary" from the system prompt leaks.

**Observability** means seeing every step. One question = one **trace**.
Each step = one **span** (guardrail check, LLM call, tool call), with its duration, tokens, input and output.

**Evals** are a test suite for an LLM app. `evals.py` runs fixed questions and checks the answer
(contains the right number, used the right tools, blocked by the right guardrail), then prints a pass rate.

## Run

```bash
cd week6/day1
uv run evals.py --offline        # guardrail evals only, 0 LLM calls
uv run agent.py "What is the total price for 3 mice?"
uv run agent.py                  # chat loop, empty line quits
uv run evals.py                  # full eval suite (~15-20 Groq requests)
uv run evals.py --traces         # same, also prints every trace tree
```

### Free-tier safety (in `core.py`)
- At least 3 s between LLM calls (≤ 20 requests/min; Groq allows 30).
- A rolling 60 s token budget of 6,000 (Groq allows ~8K). Before each call the limiter
  estimates its tokens and pauses if needed; you'll see `[rate-limit] ... pausing Ns`.
- If Groq still answers 429, it waits the `retry-after` time and retries (max 3).
- If the wait is over 70 s, the daily quota is gone: the agent / evals stop cleanly
  instead of firing more requests.

The Groq key is read from `week6/.env`, or from `week5/.env` if that file is missing.
