"""
SINGLE AGENT: one LLM that holds both tools (calculator + web_search).

Run:  uv run single_agent.py
"""

import time

from core import (CALCULATOR_TOOL, TASK, WEB_SEARCH_TOOL,
                  UsageTracker, run_agent)

SINGLE_AGENT_PROMPT = """You answer with two tools: web_search for facts, calculator for all math.
Search ONCE (never re-search to confirm), then calculate. Never do math in your head.
Answer in 1-2 lines: the fact with its source URL, then the result."""


def run_single_agent(task=TASK, verbose=True):
    tracker = UsageTracker("Single agent")
    if verbose:
        print("\n" + "=" * 70 + "\nSINGLE AGENT (one LLM, both tools)\n" + "=" * 70)
    answer = run_agent("single_agent", SINGLE_AGENT_PROMPT, task,
                       [WEB_SEARCH_TOOL, CALCULATOR_TOOL], tracker, verbose=verbose)
    tracker.finished = time.time()
    if verbose:
        print("\n--- FINAL ANSWER (single agent) ---\n" + answer)
        tracker.report()
    return answer, tracker


if __name__ == "__main__":
    run_single_agent()
