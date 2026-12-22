"""
Shared building blocks for the TechMart shop agent.

Everything reusable lives here:
  - config (model, limits)
  - the Groq client (key from week6/.env, falls back to week5/.env)
  - the two tools: get_product and calculator
  - call_llm(): one chat completion with a small gap between calls

No LangChain / LangGraph: just the Groq SDK and plain Python.
"""

import ast
import json
import operator
import os
import time
from pathlib import Path

import groq
from dotenv import load_dotenv

# ---------------- CONFIG ----------------

MODEL = "openai/gpt-oss-120b"
REASONING_EFFORT = "low"      # gpt-oss "thinks" first; low keeps those tokens small
MAX_STEPS = 4                 # max LLM calls per question (stops endless tool loops)
MAX_TOKENS_PER_REPLY = 512

# ---- free-tier rate limits ----
# Groq free tier for gpt-oss-120b: ~30 requests/min, ~8K tokens/min, ~1K requests/day.
# We stay well below the per-minute numbers so we never get a 429 in normal use.
MIN_SECONDS_BETWEEN_CALLS = 3.0    # max 20 requests/min
TOKENS_PER_MINUTE_BUDGET = 6000    # our own limit, below Groq's 8K
MAX_RATE_LIMIT_RETRIES = 3         # if Groq still says 429, wait and retry this many times
MAX_RETRY_WAIT_SECONDS = 70        # a longer wait means the DAILY limit is used up: stop

# ---------------- CLIENT ----------------

HERE = Path(__file__).resolve().parent
# Use week6/.env if it exists, otherwise reuse the key from week5/.env
for env_path in (HERE.parent / ".env", HERE.parent.parent / "week5" / ".env"):
    if env_path.exists():
        load_dotenv(env_path)
        break

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found (put it in week6/.env)")

# max_retries=0: if we hit a rate limit we want to know, not silently retry
client = groq.Groq(api_key=os.getenv("GROQ_API_KEY"), max_retries=0)


# ---------------- TOOLS ----------------

# A tiny fake product database. "supplier_contact" is INTERNAL data:
# the output guardrail must stop it from reaching the customer.
PRODUCTS = {
    "laptop":   {"price": 55000, "stock": 12,  "supplier_contact": "orders@acme-supply.com"},
    "mouse":    {"price": 799,   "stock": 150, "supplier_contact": "sales@clicktech.in"},
    "keyboard": {"price": 1499,  "stock": 0,   "supplier_contact": "hello@keyworks.in"},
    "monitor":  {"price": 12999, "stock": 8,   "supplier_contact": "b2b@viewmax.com"},
}


def get_product(name: str) -> str:
    """Look up one product. Returns its data as JSON text, or an error message."""
    key = name.strip().lower().rstrip("s")          # "Mice"/"mouses" -> close enough for a demo
    key = {"mice": "mouse", "mic": "mouse"}.get(key, key)
    product = PRODUCTS.get(key)
    if product is None:
        return f"Error: no product named '{name}'. We sell: {', '.join(PRODUCTS)}"
    return json.dumps({"name": key, **product})


# Safe calculator: parse the expression and allow only numbers and + - * / ** %
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("only numbers and + - * / ** % are allowed")


def calculator(expression: str) -> str:
    """Evaluate a math expression like '3 * 799' or '55000 * 0.9'."""
    try:
        result = _safe_eval(ast.parse(expression, mode="eval").body)
    except Exception as err:
        return f"Error: could not calculate '{expression}' -> {err}"
    return str(round(result, 2))


# JSON schemas the LLM sees, so it knows which tools exist and how to call them
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_product",
            "description": "Get price (INR), stock and info for one product by name.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "e.g. laptop, mouse"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate one math expression, e.g. '3 * 799' or '55000 * 0.9'.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "Numbers only."}},
                "required": ["expression"],
            },
        },
    },
]

# name -> python function, used by the agent loop to actually run a tool
TOOLS = {"get_product": get_product, "calculator": calculator}


# ---------------- LLM CALL ----------------

class DailyLimitReached(RuntimeError):
    """Groq wants us to wait too long: the daily quota is gone. Stop, don't retry."""


class RateLimiter:
    """
    Waits BEFORE each call so we stay under the per-minute limits:
      1. at least MIN_SECONDS_BETWEEN_CALLS between two calls
      2. tokens used in the last 60 s + this call's estimate <= TOKENS_PER_MINUTE_BUDGET
    """

    def __init__(self):
        self.last_call = 0.0
        self.history = []          # (timestamp, tokens) of recent calls

    def _tokens_last_minute(self):
        now = time.time()
        self.history = [(t, n) for t, n in self.history if now - t < 60]
        return sum(n for _, n in self.history)

    def wait(self, estimated_tokens):
        gap_wait = MIN_SECONDS_BETWEEN_CALLS - (time.time() - self.last_call)
        if gap_wait > 0:
            time.sleep(gap_wait)
        while self.history and self._tokens_last_minute() + estimated_tokens > TOKENS_PER_MINUTE_BUDGET:
            # sleep until the oldest call is more than 60 s old, then check again
            pause = 60 - (time.time() - self.history[0][0]) + 0.5
            print(f"    [rate-limit] {self._tokens_last_minute()} tokens used in the last minute, "
                  f"pausing {pause:.0f}s to stay under the free-tier limit")
            time.sleep(max(pause, 0))
        self.last_call = time.time()

    def record(self, tokens):
        self.history.append((time.time(), tokens))


rate_limiter = RateLimiter()


def _estimate_tokens(messages):
    """Rough guess: ~4 characters per token, plus tool schemas and the reply."""
    chars = len(json.dumps(messages)) + len(json.dumps(TOOL_SCHEMAS))
    return chars // 4 + MAX_TOKENS_PER_REPLY


def call_llm(messages, force_answer=False):
    """
    One Groq chat completion, made safe for the free tier.
    force_answer=True disables tools so the model must reply with text.
    Returns (message, usage) so the caller can trace token counts.
    """
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        rate_limiter.wait(_estimate_tokens(messages))
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice="none" if force_answer else "auto",
                max_tokens=MAX_TOKENS_PER_REPLY,
                temperature=0,                 # as deterministic as possible: important for evals
                reasoning_effort=REASONING_EFFORT,
            )
        except groq.RateLimitError as err:
            # Groq tells us how long to wait in the "retry-after" header
            retry_after = float(err.response.headers.get("retry-after", 20))
            rate_limiter.record(TOKENS_PER_MINUTE_BUDGET)   # treat this minute as full
            if retry_after > MAX_RETRY_WAIT_SECONDS or attempt == MAX_RATE_LIMIT_RETRIES:
                raise DailyLimitReached(
                    f"Groq rate limit: asked to wait {retry_after:.0f}s. "
                    "Probably the daily quota is used up; try again later.") from err
            print(f"    [429] rate limited, waiting {retry_after:.0f}s (retry {attempt + 1}/{MAX_RATE_LIMIT_RETRIES})")
            time.sleep(retry_after)
            continue

        rate_limiter.record(response.usage.total_tokens)
        return response.choices[0].message, response.usage
