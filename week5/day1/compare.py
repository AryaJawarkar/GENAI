"""
Run the SAME task on both systems and compare token usage + correctness.

Run:  uv run compare.py
"""

import json
import re
import time
from pathlib import Path

from core import EXPECTED, MODEL, TASK, RateLimitExhausted, SearchStats, rate_limiter
from multi_agent import run_multi_agent
from single_agent import run_single_agent

COOLDOWN_BETWEEN_SYSTEMS = 20  # let the per-minute token window empty before the 2nd system
RESULTS_FILE = Path(__file__).resolve().parent / "comparison_results.json"


def grade(answer, expected):
    """Check which expected numbers appear in the answer (commas ignored)."""
    text = answer.replace(",", "")
    numbers = {float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text)}
    return {k: (v in numbers) for k, v in expected.items()}


def main():
    task, expected = TASK, EXPECTED
    print(f"Model: {MODEL}\nTask: {task}")
    results = {}

    try:
        credits_before = SearchStats.credits_used
        answer, tracker = run_single_agent(task)
        results["single"] = {"answer": answer, "totals": tracker.totals(), "per_agent": tracker.per_agent(),
                             "tavily_credits": SearchStats.credits_used - credits_before, "correct": grade(answer, expected)}

        print(f"\nCooling down {COOLDOWN_BETWEEN_SYSTEMS}s so the free-tier token window resets...")
        time.sleep(COOLDOWN_BETWEEN_SYSTEMS)
        SearchStats.cache.clear()  # fair comparison: the multi agent must search for itself

        credits_before = SearchStats.credits_used
        answer, tracker = run_multi_agent(task)
        results["multi"] = {"answer": answer, "totals": tracker.totals(), "per_agent": tracker.per_agent(),
                            "tavily_credits": SearchStats.credits_used - credits_before, "correct": grade(answer, expected)}
    except RateLimitExhausted as err:
        print(f"\nSTOPPED: {err}")

    if len(results) < 2:
        print("Comparison incomplete.")
        RESULTS_FILE.write_text(json.dumps(results, indent=2))
        return

    s, m = results["single"], results["multi"]
    rows = [
        ("LLM calls", "llm_calls"), ("Prompt tokens", "prompt_tokens"),
        ("Completion tokens", "completion_tokens"), ("  of which reasoning", "reasoning_tokens"),
        ("TOTAL tokens", "total_tokens"), ("LLM time (s)", "llm_latency_s"), ("Wall time (s)", "wall_time_s"),
    ]
    print("\n" + "=" * 70 + "\nCOMPARISON (same task, same model)\n" + "=" * 70)
    print(f"{'metric':<24}{'single':>12}{'multi':>12}{'multi/single':>14}")
    for label, key in rows:
        a, b = s["totals"][key], m["totals"][key]
        ratio = f"{b / a:.2f}x" if a else "-"
        print(f"{label:<24}{a:>12}{b:>12}{ratio:>14}")
    print(f"{'Tavily credits':<24}{s['tavily_credits']:>12}{m['tavily_credits']:>12}")
    for k, v in expected.items():
        print(f"{'correct (' + k + ') = ' + str(v):<24}{str(s['correct'][k]):>12}{str(m['correct'][k]):>12}")
    print(f"\nRate-limiter pauses (s): {rate_limiter.total_wait:.1f} (excludes the {COOLDOWN_BETWEEN_SYSTEMS}s cooldown)")

    print("\nMulti-agent tokens by agent:")
    for name, a in m["per_agent"].items():
        print(f"  {name:<14} {a['llm_calls']} calls, {a['total_tokens']} tokens")

    RESULTS_FILE.write_text(json.dumps(results, indent=2))
    print(f"\nSaved: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
