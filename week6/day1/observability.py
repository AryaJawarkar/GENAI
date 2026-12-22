"""
OBSERVABILITY: see exactly what the agent did, step by step.

A TRACE is the full story of one question.
A SPAN is one step inside it (a guardrail check, one LLM call, one tool call).
Spans can sit inside other spans, so a trace prints like a tree:

    [trace 3fa2b1c4] How much is the monitor?
    ▶ agent.run
      ▶ guardrail.input
      ✔ guardrail.input  0.1ms  passed
      ▶ llm.call  step=1
      ✔ llm.call  812ms  tokens=410 -> tool_calls: get_product
      ...

Each span records: name, inputs (attrs), output, duration, tokens, status.
At the end the whole trace is saved as JSON in traces/<trace_id>.json
so you can open it later (this is what tools like LangSmith / Langfuse store for you).
"""

import json
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

TRACES_DIR = Path(__file__).resolve().parent / "traces"
PREVIEW_CHARS = 120   # how much of long text to print on screen (the JSON keeps everything)


def _short(value):
    """Turn any value into a one-line preview for the console."""
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = " ".join(text.split())
    return text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS] + "..."


class Tracer:
    """Collects spans for one question and prints them live."""

    def __init__(self, question, verbose=True):
        self.trace_id = uuid.uuid4().hex[:8]
        self.question = question
        self.verbose = verbose
        self.spans = []      # every finished span, in order
        self.depth = 0       # current nesting level (for indentation)
        self.started = time.time()
        self._print(f"\n[trace {self.trace_id}] {_short(question)}")

    def _print(self, line):
        if self.verbose:
            print(line)

    @contextmanager
    def span(self, name, **attrs):
        """
        Use as:  with tracer.span("tool.calculator", expression="2+2") as s:
                     s["output"] = "4"
        Anything you put on s (output, tokens, status) is saved with the span.
        """
        indent = "  " * self.depth
        span = {"name": name, "depth": self.depth, "attrs": attrs,
                "status": "ok", "output": None, "tokens": 0}
        attr_text = "  ".join(f"{k}={_short(v)}" for k, v in attrs.items())
        self._print(f"{indent}▶ {name}  {attr_text}".rstrip())

        self.depth += 1
        start = time.time()
        try:
            yield span
        except Exception as err:
            span["status"] = "error"
            span["output"] = f"{type(err).__name__}: {err}"
            raise
        finally:
            self.depth -= 1
            span["duration_ms"] = round((time.time() - start) * 1000, 1)
            self.spans.append(span)
            icon = {"ok": "✔", "blocked": "⛔", "error": "✖"}.get(span["status"], "?")
            tokens = f"  tokens={span['tokens']}" if span["tokens"] else ""
            output = f"  -> {_short(span['output'])}" if span["output"] is not None else ""
            self._print(f"{indent}{icon} {name}  {span['duration_ms']}ms{tokens}{output}")

    # ---------- metrics over the whole trace ----------

    def metrics(self):
        """Numbers you would put on a dashboard."""
        return {
            "trace_id": self.trace_id,
            "total_ms": round((time.time() - self.started) * 1000, 1),
            "llm_calls": sum(1 for s in self.spans if s["name"] == "llm.call"),
            "tool_calls": [s["name"].removeprefix("tool.") for s in self.spans if s["name"].startswith("tool.")],
            "total_tokens": sum(s["tokens"] for s in self.spans),
            "guardrail_blocks": [s["name"] for s in self.spans if s["status"] == "blocked"],
            "errors": [s["name"] for s in self.spans if s["status"] == "error"],
        }

    def summary(self):
        m = self.metrics()
        self._print(f"--- trace {m['trace_id']} summary ---")
        self._print(f"time {m['total_ms']}ms | LLM calls {m['llm_calls']} | tokens {m['total_tokens']} | "
                    f"tools {m['tool_calls'] or '-'} | blocks {m['guardrail_blocks'] or '-'} | "
                    f"errors {m['errors'] or '-'}")

    def save(self):
        """Write the full trace (untrimmed inputs/outputs) to traces/<id>.json."""
        TRACES_DIR.mkdir(exist_ok=True)
        path = TRACES_DIR / f"{self.trace_id}.json"
        path.write_text(json.dumps(
            {"question": self.question, "metrics": self.metrics(), "spans": self.spans},
            indent=2, default=str))
        self._print(f"trace saved -> {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}")
        return path
