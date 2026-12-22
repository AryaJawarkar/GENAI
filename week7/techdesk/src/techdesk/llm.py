"""Chat-model factory, rate limiter and request budget (NFR-1).

The LLM is Groq on a free key, so every request is counted:

- :class:`RequestBudget` is a hard cap on LLM requests for one command. The agent charges it
  *before* every call and stops with :class:`BudgetExceededError` instead of overspending.
- :func:`estimate_requests` is the worst case a command can spend (``max_steps`` per question),
  printed before any command that calls the LLM (TC-CLI-03).
- The chat model gets a client-side rate limiter (requests per second) and the Groq SDK's own
  retry-with-backoff on 429s.

Nothing here touches the network until a model is actually called.
"""

from typing import TYPE_CHECKING

from langchain_core.rate_limiters import InMemoryRateLimiter
from pydantic import SecretStr

from techdesk.config import Settings

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel


class BudgetExceededError(RuntimeError):
    """The command's LLM request budget is spent."""


class RequestBudget:
    def __init__(self, limit: int) -> None:
        if limit < 0:
            raise ValueError("limit must be >= 0")
        self.limit = limit
        self.used = 0

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    def reset(self) -> None:
        """Start a new allowance (the chat command gives each question its own)."""
        self.used = 0

    def charge(self, n: int = 1) -> None:
        """Reserve ``n`` requests, or raise without reserving anything."""
        if self.used + n > self.limit:
            raise BudgetExceededError(f"LLM request budget spent ({self.used}/{self.limit})")
        self.used += n


def estimate_requests(questions: int, settings: Settings) -> int:
    """Worst case: every question uses all ``max_steps`` LLM calls."""
    return questions * settings.max_steps


def make_chat_model(settings: Settings) -> "BaseChatModel":
    """The agent's Groq model. Raises ``MissingApiKeyError`` if no key is configured."""
    from langchain_groq import ChatGroq  # deferred: heavy import, only for LLM commands

    return ChatGroq(
        model_name=settings.llm_model,
        api_key=SecretStr(settings.require_groq_key()),  # fails fast with a clear message
        temperature=0,
        max_tokens=settings.max_tokens_per_reply,
        max_retries=2,
        rate_limiter=InMemoryRateLimiter(
            requests_per_second=settings.llm_requests_per_second,
            check_every_n_seconds=0.1,
            max_bucket_size=1,
        ),
    )
