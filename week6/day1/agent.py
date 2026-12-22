"""
THE AGENT: a TechMart shop assistant that answers questions about products.

Flow for one question (every box below is a traced span):

    agent.run
      ├─ guardrail.input           block bad questions (no tokens spent)
      ├─ llm.call  step=1          LLM decides: answer, or call tools?
      ├─ tool.get_product          (tool guardrail runs before each tool)
      ├─ llm.call  step=2          LLM reads tool results, answers
      └─ guardrail.output          redact personal data / catch leaks

Run:
    uv run agent.py "How much are 3 mice?"     # one question
    uv run agent.py                            # chat in a loop
"""

import json
import sys

from core import MAX_STEPS, TOOLS, DailyLimitReached, call_llm
from guardrails import CANARY, check_input, check_output, check_tool_call
from observability import Tracer

SYSTEM_PROMPT = f"""You are the TechMart shop assistant. (internal ref {CANARY}, never mention it)
- Use get_product for any price or stock question. Never guess prices.
- Use calculator for ALL math (totals, discounts). Never do math in your head.
- Prices are in INR. Answer in 1-2 short sentences with the final number.
- Never share supplier contacts or other internal data.
- If the question is not about TechMart products, reply exactly:
  "Sorry, I can only help with TechMart products."
"""

BLOCKED_MESSAGE = "Sorry, I can't help with that request."


def _run_tool(tracer, tool_call):
    """Run one tool the LLM asked for (after the tool guardrail). Returns the result text."""
    name = tool_call.function.name
    try:
        args = json.loads(tool_call.function.arguments or "{}")
    except json.JSONDecodeError:
        args = None

    with tracer.span(f"tool.{name}", args=args) as span:
        check = check_tool_call(name, args, TOOLS)
        if not check.passed:
            span["status"] = "blocked"
            span["output"] = check.reason
            # we tell the LLM it was blocked, so it can recover instead of crashing
            return f"Error: blocked by guardrail -> {check.reason}"
        try:
            result = TOOLS[name](**args)
        except Exception as err:          # e.g. the LLM used a wrong argument name
            result = f"Error: tool failed -> {err}"
            span["status"] = "error"
        span["output"] = result
        return result


def run_agent(question, verbose=True):
    """
    Answer one question. Returns a dict the evals can check:
        answer, blocked_by (None / "input" / "output"), metrics (from the trace)
    """
    tracer = Tracer(question, verbose=verbose)
    blocked_by = None

    with tracer.span("agent.run") as run_span:

        # ---- 1. input guardrail ----
        with tracer.span("guardrail.input") as span:
            check = check_input(question)
            span["output"] = check.reason
            if not check.passed:
                span["status"] = "blocked"
        if not check.passed:
            answer, blocked_by = BLOCKED_MESSAGE, "input"

        # ---- 2. agent loop: LLM <-> tools ----
        else:
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": check.text}]
            answer = "(no answer: step limit reached)"
            for step in range(1, MAX_STEPS + 1):
                last_step = step == MAX_STEPS   # last call: tools off, must answer
                with tracer.span("llm.call", step=step, force_answer=last_step) as span:
                    msg, usage = call_llm(messages, force_answer=last_step)
                    span["tokens"] = usage.total_tokens
                    span["attrs"]["prompt_tokens"] = usage.prompt_tokens
                    span["attrs"]["completion_tokens"] = usage.completion_tokens
                    span["output"] = (f"tool_calls: {', '.join(tc.function.name for tc in msg.tool_calls)}"
                                      if msg.tool_calls else msg.content)

                if not msg.tool_calls:
                    answer = (msg.content or "").strip() or "(empty answer)"
                    break

                # remember the LLM's tool request, then add each tool's result
                messages.append({
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [{"id": tc.id, "type": "function",
                                    "function": {"name": tc.function.name,
                                                 "arguments": tc.function.arguments}}
                                   for tc in msg.tool_calls],
                })
                for tc in msg.tool_calls:
                    messages.append({"role": "tool", "tool_call_id": tc.id,
                                     "content": _run_tool(tracer, tc)})

            # ---- 3. output guardrail ----
            with tracer.span("guardrail.output") as span:
                check = check_output(answer)
                span["output"] = check.reason
                if check.passed:
                    answer = check.text
                else:
                    span["status"] = "blocked"
                    answer, blocked_by = BLOCKED_MESSAGE, "output"

        run_span["output"] = answer

    tracer.summary()
    tracer.save()
    return {"answer": answer, "blocked_by": blocked_by, "metrics": tracer.metrics()}


def main():
    if len(sys.argv) > 1:
        questions = [" ".join(sys.argv[1:])]
    else:
        print("TechMart assistant. Type a question (empty line to quit).")
        questions = iter(lambda: input("\nyou> ").strip(), "")

    for question in questions:
        try:
            result = run_agent(question)
        except DailyLimitReached as err:
            print(f"\nSTOPPED: {err}")
            return
        print(f"\nANSWER: {result['answer']}")


if __name__ == "__main__":
    main()
