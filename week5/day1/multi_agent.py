"""
MULTI AGENT (no LangGraph): a manager LLM that delegates to two worker LLMs.

  manager       -> has NO real tools. It can only call:
                     ask_search_agent(task)  -> runs the Search agent (web_search tool)
                     ask_math_agent(task)    -> runs the Math agent   (calculator tool)
  search_agent  -> one LLM with web_search only
  math_agent    -> one LLM with calculator only

Each worker starts with a fresh, empty context (that is the "cleaner context" benefit).
Everything the manager sends and receives is appended to manager_log.md.

Run:  uv run multi_agent.py
"""

import time
from datetime import datetime
from pathlib import Path

from core import (CALCULATOR_TOOL, TASK, WEB_SEARCH_TOOL,
                  UsageTracker, run_agent)

LOG_FILE = Path(__file__).resolve().parent / "manager_log.md"

# ---------------- PROMPTS ----------------

SEARCH_AGENT_PROMPT = """You are the SEARCH AGENT. Call web_search exactly once with the best short query
for the request. Never calculate. The raw results go straight to the manager."""

MATH_AGENT_PROMPT = """You are the MATH AGENT. Call calculator once per requested result, all in this one turn,
using only the numbers given and applying the requested rounding, e.g. round(10 * 3.5, 1).
If a number is missing, reply MISSING INPUT instead. The results go straight to the manager."""

MANAGER_PROMPT = """You are the MANAGER. You cannot search or calculate; you can only delegate:
- ask_search_agent: returns raw web search results (read the facts and source URLs from them).
- ask_math_agent: returns calculator results.
Agents have no memory: every request must be self-contained with all numbers.
You have exactly 3 turns: 1) one search request, 2) one math request with the numbers found, 3) final answer.
Never invent or compute numbers yourself. Answer in 1-2 lines: fact with source URL, then the result."""


def _delegate_schema(name, description):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {"task": {"type": "string", "description": "Self-contained instruction."}},
                "required": ["task"],
            },
        },
    }


# ---------------- MANAGER LOG ----------------

def log(text):
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(text + "\n")


def log_message(sender, receiver, content):
    stamp = datetime.now().strftime("%H:%M:%S")
    log(f"\n### [{stamp}] {sender} -> {receiver}\n\n```\n{content.strip()}\n```")


# ---------------- MULTI-AGENT SYSTEM ----------------

def run_multi_agent(task=TASK, verbose=True):
    tracker = UsageTracker("Multi agent")
    if verbose:
        print("\n" + "=" * 70 + "\nMULTI AGENT (manager -> search agent + math agent)\n" + "=" * 70)

    log(f"\n\n---\n\n## Run {datetime.now():%Y-%m-%d %H:%M:%S}")
    log_message("USER", "MANAGER", task)

    # The manager's "tools" are the worker agents themselves.
    # Each worker makes exactly 1 Groq request: it picks the tool call, and the tool
    # output goes straight back to the manager (return_tool_output=True).
    def delegate(worker, prompt, tool, task):
        log_message("MANAGER", worker.upper(), task)
        if tracker.remaining() <= 1:  # keep the last request for the manager's final answer
            reply = "Error: request budget used up. Answer now with what you already have."
        else:
            reply = run_agent(worker, prompt, task, [tool], tracker, max_steps=1,
                              return_tool_output=True, verbose=verbose)
        log_message(worker.upper(), "MANAGER", reply)
        return reply

    def ask_search_agent(task):
        return delegate("search_agent", SEARCH_AGENT_PROMPT, WEB_SEARCH_TOOL, task)

    def ask_math_agent(task):
        return delegate("math_agent", MATH_AGENT_PROMPT, CALCULATOR_TOOL, task)

    manager_tools = [
        (ask_search_agent, _delegate_schema(
            "ask_search_agent", "Ask the search agent to look something up. Returns raw search results.")),
        (ask_math_agent, _delegate_schema(
            "ask_math_agent", "Ask the math agent to calculate (include all numbers). Returns calculator results.")),
    ]

    answer = run_agent("manager", MANAGER_PROMPT, task, manager_tools, tracker, verbose=verbose)
    tracker.finished = time.time()

    log_message("MANAGER", "USER (final answer)", answer)
    t = tracker.totals()
    log(f"\n**Usage:** {t['llm_calls']} LLM calls, {t['total_tokens']} total tokens "
        f"(prompt {t['prompt_tokens']}, completion {t['completion_tokens']})")

    if verbose:
        print("\n--- FINAL ANSWER (multi agent) ---\n" + answer)
        tracker.report()
        print(f"Manager log: {LOG_FILE}")
    return answer, tracker


if __name__ == "__main__":
    run_multi_agent()
