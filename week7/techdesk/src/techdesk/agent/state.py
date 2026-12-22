"""AgentState: what the graph checkpoints per ``thread_id`` (FR-13, FR-15).

- ``messages``: the conversation, merged by id (``add_messages``), so a node can append or
  replace a message (the output guard replaces the final answer when it fixes citations).
- ``steps``: LLM calls in the *current* question; reset by ``input_guard`` (FR-16).
- ``retrieved``: every citation ``search_docs`` returned in this thread, kept in order without
  duplicates. The output guard only allows these in answers (FR-17). It is thread-wide so a
  follow-up ("and in low-power mode?") may cite what an earlier turn retrieved.
- ``approvals``: ``tool_call_id → approved?`` for ``create_ticket`` calls, written by the
  approval node and read by the tools node.
- ``approval_note``: the approver's optional reason, passed back to the LLM on a rejection.
- ``blocked`` / ``citation_issues``: outcomes of the guards for this question.
"""

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


def merge_unique(existing: list[str], new: list[str]) -> list[str]:
    """Reducer: append new items not already present, keeping first-seen order."""
    seen = set(existing)
    out = list(existing)
    for item in new:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int
    retrieved: Annotated[list[str], merge_unique]
    approvals: dict[str, bool]
    approval_note: str | None
    blocked: bool
    citation_issues: list[str]
