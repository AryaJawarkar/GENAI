"""
Shared building blocks for the single-agent vs multi-agent experiment.

Everything reusable lives here:
  - Groq + Tavily clients (keys from week5/.env)
  - the two tools: calculator and web_search
  - a rate limiter so the free Groq key is not hit too hard
  - a token-usage tracker
  - run_agent(): one generic tool-calling loop (max 5 LLM calls)

No LangGraph / LangChain: just the Groq SDK and plain Python.
"""

import ast
import json
import math
import operator
import os
import time
from collections import deque
from pathlib import Path

import groq
from dotenv import load_dotenv
from tavily import TavilyClient

# ---------------- CONFIG ----------------

MODEL = "openai/gpt-oss-120b"
REASONING_EFFORT = "low"     # gpt-oss "thinks" before answering; low keeps reasoning tokens small
MAX_STEPS = 5                # max LLM calls per agent run (stops infinite tool loops)
MAX_REQUESTS_PER_SYSTEM = 5  # hard cap on Groq requests for one whole system run
MAX_TOKENS_PER_REPLY = 1024  # cap on each completion

# Groq free tier for gpt-oss-120b is roughly 30 requests/min and 8K tokens/min.
# We stay well below both.
MIN_SECONDS_BETWEEN_CALLS = 3.0
TOKENS_PER_MINUTE_BUDGET = 6000
MAX_RATE_LIMIT_RETRIES = 3   # retries after a 429, then give up
MAX_RETRY_WAIT_SECONDS = 90  # a longer wait means the daily limit is gone: stop instead

# Tavily: basic search = 1 credit
MAX_SEARCH_RESULTS = 2
SNIPPET_CHARS = 250          # trim each result so prompts stay small

# ---------------- CLIENTS ----------------

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"   # week5/.env
load_dotenv(ENV_PATH)
load_dotenv()  # also accept a local .env if one exists

_groq_key = os.getenv("GROQ_API_KEY")
_tavily_key = os.getenv("TAVILY_API_KEY")
if not _groq_key:
    raise ValueError(f"GROQ_API_KEY not found (looked in {ENV_PATH})")
if not _tavily_key:
    raise ValueError(f"TAVILY_API_KEY not found (looked in {ENV_PATH})")

# max_retries=0: we handle 429s ourselves so every request is counted
client = groq.Groq(api_key=_groq_key, max_retries=0)
tavily_client = TavilyClient(api_key=_tavily_key)


# ---------------- TOOLS ----------------

_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "sqrt": math.sqrt, "abs": abs, "round": round, "log": math.log,
    "log10": math.log10, "exp": math.exp, "sin": math.sin, "cos": math.cos,
    "tan": math.tan, "min": min, "max": max, "pow": pow,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def _safe_eval(node):
    """Evaluate a parsed expression allowing only numbers, + - * / // % ** and a few math functions."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _safe_eval(node.left), _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS and not node.keywords):
        return _FUNCS[node.func.id](*[_safe_eval(a) for a in node.args])
    raise ValueError(f"unsupported syntax: {ast.dump(node)[:60]}")


def calculator(expression: str) -> str:
    expression = expression.replace("^", "**")
    try:
        result = _safe_eval(ast.parse(expression, mode="eval"))
    except Exception as err:
        return f"Error: could not calculate '{expression}' -> {err}"
    if isinstance(result, float):
        result = round(result, 10)
    return str(result)


class SearchStats:
    credits_used = 0
    cache: dict[str, str] = {}


def web_search(query: str) -> str:
    key = query.strip().lower()
    if key in SearchStats.cache:
        return SearchStats.cache[key] + "\n(cached result)"
    try:
        response = tavily_client.search(query=query, search_depth="basic", max_results=MAX_SEARCH_RESULTS)
    except Exception as err:
        return f"Error: web search failed -> {err}"
    SearchStats.credits_used += 1

    results = response.get("results", [])
    if not results:
        return "No results found."
    lines = []
    for i, r in enumerate(results, 1):
        snippet = " ".join(r.get("content", "").split())[:SNIPPET_CHARS]
        lines.append(f"{i}. {r.get('title', '')}\n{snippet}\nSource: {r.get('url', '')}")
    text = "\n\n".join(lines)
    SearchStats.cache[key] = text
    return text


CALCULATOR_SCHEMA = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Evaluate one math expression, e.g. round(828 * 3.28084, 1). Supports + - * / ** and sqrt, round, log, abs.",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "Numbers only, no units."}},
            "required": ["expression"],
        },
    },
}

WEB_SEARCH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web. Returns top results with snippets and URLs.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Short, specific query."}},
            "required": ["query"],
        },
    },
}

# A tool = (python function, JSON schema). Agents pick the tools they need.
CALCULATOR_TOOL = (calculator, CALCULATOR_SCHEMA)
WEB_SEARCH_TOOL = (web_search, WEB_SEARCH_SCHEMA)


# ---------------- RATE LIMITER ----------------

class RateLimiter:
    """Keeps a gap between calls and a rolling 60 s token budget."""

    def __init__(self, min_gap=MIN_SECONDS_BETWEEN_CALLS, tpm_budget=TOKENS_PER_MINUTE_BUDGET):
        self.min_gap = min_gap
        self.tpm_budget = tpm_budget
        self.last_call = 0.0
        self.window = deque()  # (timestamp, tokens)
        self.total_wait = 0.0

    def _tokens_last_minute(self, now):
        while self.window and now - self.window[0][0] > 60:
            self.window.popleft()
        return sum(t for _, t in self.window)

    def wait(self, estimated_tokens):
        while True:
            now = time.time()
            gap_wait = self.min_gap - (now - self.last_call)
            used = self._tokens_last_minute(now)
            token_wait = 0.0
            if self.window and used + estimated_tokens > self.tpm_budget:
                token_wait = 60 - (now - self.window[0][0]) + 0.5
            delay = max(gap_wait, token_wait)
            if delay <= 0:
                break
            if token_wait > 0:
                print(f"    [rate-limit] {used} tokens in the last minute, pausing {delay:.1f}s")
            time.sleep(delay)
            self.total_wait += delay
        self.last_call = time.time()

    def record(self, tokens):
        self.window.append((time.time(), tokens))


rate_limiter = RateLimiter()  # one shared limiter: all agents use the same API key


# ---------------- USAGE TRACKER ----------------

class UsageTracker:
    """Collects token usage per agent for one system run."""

    def __init__(self, system_name, max_requests=MAX_REQUESTS_PER_SYSTEM):
        self.system_name = system_name
        self.max_requests = max_requests
        self.calls = []  # one dict per LLM request
        self.started = time.time()
        self.finished = None

    def add(self, agent, usage, latency):
        details = getattr(usage, "completion_tokens_details", None)
        reasoning = getattr(details, "reasoning_tokens", 0) if details else 0
        self.calls.append({
            "agent": agent,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "reasoning_tokens": reasoning or 0,
            "total_tokens": usage.total_tokens,
            "latency_s": round(latency, 2),
        })

    def remaining(self):
        """Groq requests still allowed for this system run."""
        return self.max_requests - len(self.calls)

    def per_agent(self):
        out = {}
        for c in self.calls:
            a = out.setdefault(c["agent"], {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                                            "reasoning_tokens": 0, "total_tokens": 0})
            a["llm_calls"] += 1
            for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens"):
                a[k] += c[k]
        return out

    def totals(self):
        t = {"llm_calls": len(self.calls)}
        for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens"):
            t[k] = sum(c[k] for c in self.calls)
        t["llm_latency_s"] = round(sum(c["latency_s"] for c in self.calls), 2)
        t["wall_time_s"] = round((self.finished or time.time()) - self.started, 2)
        return t

    def report(self):
        print(f"\n=== TOKEN USAGE: {self.system_name} ===")
        print(f"{'agent':<14}{'calls':>6}{'prompt':>9}{'complet.':>10}{'(reason.)':>11}{'total':>8}")
        for name, a in self.per_agent().items():
            print(f"{name:<14}{a['llm_calls']:>6}{a['prompt_tokens']:>9}{a['completion_tokens']:>10}"
                  f"{a['reasoning_tokens']:>11}{a['total_tokens']:>8}")
        t = self.totals()
        print(f"{'TOTAL':<14}{t['llm_calls']:>6}{t['prompt_tokens']:>9}{t['completion_tokens']:>10}"
              f"{t['reasoning_tokens']:>11}{t['total_tokens']:>8}")
        print(f"LLM time {t['llm_latency_s']}s | wall time {t['wall_time_s']}s")


# ---------------- LLM CALL ----------------

class RateLimitExhausted(RuntimeError):
    pass


class RequestBudgetExhausted(RuntimeError):
    pass


def _estimate_tokens(messages, tools):
    chars = len(json.dumps(messages)) + len(json.dumps(tools or []))
    return chars // 4 + MAX_TOKENS_PER_REPLY // 2


def call_llm(agent_name, messages, tools, tracker, force_answer=False):
    """One chat completion with throttling, 429 handling and usage tracking."""
    if tracker.remaining() <= 0:
        raise RequestBudgetExhausted(f"{tracker.system_name}: all {tracker.max_requests} Groq requests used")
    kwargs = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": MAX_TOKENS_PER_REPLY,
        "temperature": 0.2,
        "reasoning_effort": REASONING_EFFORT,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "none" if force_answer else "auto"

    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        rate_limiter.wait(_estimate_tokens(messages, tools))
        start = time.time()
        try:
            response = client.chat.completions.create(**kwargs)
        except groq.RateLimitError as err:
            retry_after = float(err.response.headers.get("retry-after", 20))
            rate_limiter.record(TOKENS_PER_MINUTE_BUDGET)  # treat the window as full
            if retry_after > MAX_RETRY_WAIT_SECONDS or attempt == MAX_RATE_LIMIT_RETRIES:
                raise RateLimitExhausted(
                    f"Groq rate limit hit (retry-after {retry_after:.0f}s). Stopping so the free quota is not burned.") from err
            print(f"    [429] rate limited, waiting {retry_after:.0f}s (retry {attempt + 1}/{MAX_RATE_LIMIT_RETRIES})")
            time.sleep(retry_after)
            continue
        latency = time.time() - start
        rate_limiter.record(response.usage.total_tokens)
        tracker.add(agent_name, response.usage, latency)
        return response.choices[0].message


# ---------------- GENERIC AGENT LOOP ----------------

def run_agent(name, system_prompt, user_message, tools, tracker, max_steps=MAX_STEPS,
              return_tool_output=False, verbose=True):
    """
    Run one tool-calling agent.

    tools: list of (function, schema) pairs.
    Makes at most `max_steps` LLM calls, and never more than the tracker's request budget allows.
    On the last allowed call tools are disabled, so the agent must answer: it can never loop forever.

    return_tool_output=True: after the first round of tool calls, return the tool results directly
    instead of asking the LLM to rephrase them (saves one Groq request per worker).
    Returns the agent's final text.
    """
    functions = {schema["function"]["name"]: fn for fn, schema in tools}
    schemas = [schema for _, schema in tools]
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    for step in range(1, max_steps + 1):
        if tracker.remaining() <= 0:
            return "(no answer: request budget used up)"
        # force a plain answer on the last allowed request (workers that return tool
        # output directly are never forced: their whole job is the one tool call)
        last_step = not return_tool_output and (step == max_steps or tracker.remaining() == 1)
        if last_step and verbose:
            print(f"  [{name}] step {step}: last allowed request, tools disabled, must answer now")
        msg = call_llm(name, messages, schemas, tracker, force_answer=last_step)

        if not msg.tool_calls:
            return (msg.content or "").strip() or "(empty answer)"

        # keep only what the model needs next turn (drop the reasoning text to save tokens)
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ],
        })

        for tc in msg.tool_calls:
            fn = functions.get(tc.function.name)
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = None
            if fn is None:
                result = f"Error: unknown tool '{tc.function.name}'. Available: {list(functions)}"
            elif not isinstance(args, dict):
                result = f"Error: arguments must be a JSON object, got {tc.function.arguments!r}"
            else:
                if verbose:
                    print(f"  [{name}] step {step}: {tc.function.name}({json.dumps(args)[:150]})")
                try:
                    result = str(fn(**args))
                except Exception as err:  # bad argument names etc.
                    result = f"Error: tool failed -> {err}"
            if verbose:
                print(f"  [{name}]   -> {result[:160].replace(chr(10), ' | ')}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

        if return_tool_output:
            return "\n".join(
                f"{tc.function.name}({tc.function.arguments}) ->\n{m['content']}"
                for tc, m in zip(msg.tool_calls, messages[-len(msg.tool_calls):]))

    return "(no answer: step limit reached)"


# ---------------- SHARED TEST TASK ----------------

# One simple test task: 1 search + 1 calculation (~6-8 Groq requests for both systems together).
TASK = (
    "Find the architectural height of the Burj Khalifa in meters, "
    "then convert it to feet (1 m = 3.28084 ft), rounded to 1 decimal."
)
EXPECTED = {"feet": round(828 * 3.28084, 1)}  # numbers a correct answer must contain
