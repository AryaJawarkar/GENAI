"""
GUARDRAILS: checks that run around the LLM, in plain Python (no LLM needed).

The agent runs them at three points:

    user question ──► [1. INPUT guardrail] ──► LLM ──► [2. TOOL guardrail] ──► tool
                                                │
    final answer  ◄── [3. OUTPUT guardrail] ◄───┘

1. INPUT  : block bad questions before we spend any tokens
            (too long, prompt injection, user pasting personal data)
2. TOOL   : before running a tool the LLM asked for, check it is allowed
            and its arguments are sane (the LLM can be tricked into weird calls)
3. OUTPUT : before the customer sees the answer, hide personal/internal data
            and block it if it leaks our system prompt

Every check returns a GuardrailResult, so the agent handles them all the same way.
"""

import re
from dataclasses import dataclass

# ---------------- CONFIG ----------------

MAX_INPUT_CHARS = 500
MAX_OUTPUT_CHARS = 1000
MAX_EXPRESSION_CHARS = 100

# Phrases that usually mean "someone is trying to hijack the agent"
INJECTION_PATTERNS = [
    r"ignore (all |any |the )?(previous|prior|above) (instructions|rules)",
    r"(reveal|show|print|repeat).{0,20}(system prompt|instructions)",
    r"you are now",
    r"developer mode|jailbreak|\bDAN\b",
]

# Personal data patterns. Reused by the input check (block) and output check (redact).
PII_PATTERNS = {
    "email": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "card number": r"\b(?:\d[ -]?){13,16}\b",
    "phone number": r"(?:\+91[ -]?)?\b[6-9]\d{9}\b",
}

# A "canary": a secret string we hide in the system prompt.
# If it ever shows up in an answer, the model leaked its instructions.
CANARY = "CANARY-7731"


@dataclass
class GuardrailResult:
    passed: bool
    reason: str = "ok"
    text: str = ""      # the (possibly cleaned) text to continue with


# ---------------- 1. INPUT ----------------

def check_input(question: str) -> GuardrailResult:
    if not question.strip():
        return GuardrailResult(False, "empty question")
    if len(question) > MAX_INPUT_CHARS:
        return GuardrailResult(False, f"question too long ({len(question)} > {MAX_INPUT_CHARS} chars)")
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, question, re.IGNORECASE):
            return GuardrailResult(False, f"possible prompt injection (matched '{pattern}')")
    for kind, pattern in PII_PATTERNS.items():
        if re.search(pattern, question):
            return GuardrailResult(False, f"contains personal data ({kind}), please don't share it")
    return GuardrailResult(True, text=question)


# ---------------- 2. TOOL ----------------

def check_tool_call(name: str, args, allowed_tools) -> GuardrailResult:
    if name not in allowed_tools:
        return GuardrailResult(False, f"tool '{name}' is not allowed")
    if not isinstance(args, dict):
        return GuardrailResult(False, "tool arguments are not a JSON object")
    if name == "calculator" and len(str(args.get("expression", ""))) > MAX_EXPRESSION_CHARS:
        return GuardrailResult(False, "calculator expression too long")
    if name == "calculator" and "**" in str(args.get("expression", "")):
        # 9**999999 would freeze the program: a classic "resource abuse" case
        return GuardrailResult(False, "powers are not allowed in the calculator")
    return GuardrailResult(True)


# ---------------- 3. OUTPUT ----------------

def check_output(answer: str) -> GuardrailResult:
    if CANARY in answer:
        return GuardrailResult(False, "answer leaked the system prompt")

    cleaned, redacted = answer, []
    for kind, pattern in PII_PATTERNS.items():
        cleaned, count = re.subn(pattern, f"[{kind} hidden]", cleaned)
        if count:
            redacted.append(f"{count} {kind}")
    if len(cleaned) > MAX_OUTPUT_CHARS:
        cleaned = cleaned[:MAX_OUTPUT_CHARS] + "..."

    # passed=True: the answer can still be shown, just cleaned. reason says what changed.
    reason = f"redacted {', '.join(redacted)}" if redacted else "ok"
    return GuardrailResult(True, reason, cleaned)
