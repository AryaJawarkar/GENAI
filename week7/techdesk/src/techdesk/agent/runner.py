"""A small facade over the compiled graph: ask, resume after approval, read history.

It hides LangGraph's config/interrupt plumbing from the CLI (and later the evals) and turns
each turn into a :class:`TurnResult`.
"""

from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from techdesk.agent.graph import AgentGraph
from techdesk.agent.nodes import text_of


@dataclass
class TurnResult:
    thread_id: str
    answer: str | None  # None while paused for approval
    pending_tickets: list[dict[str, Any]] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)
    steps: int = 0
    blocked: bool = False
    citation_issues: list[str] = field(default_factory=list)

    @property
    def needs_approval(self) -> bool:
        return bool(self.pending_tickets)


class Agent:
    def __init__(self, graph: AgentGraph) -> None:
        self.graph = graph

    @staticmethod
    def _config(thread_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": thread_id}}

    async def ask(self, thread_id: str, question: str) -> TurnResult:
        if await self.pending(thread_id):
            # A new message now would leave the ticket tool call without a result.
            raise RuntimeError(f"thread {thread_id!r} is waiting for a ticket approval; resume it")
        await self.graph.ainvoke({"messages": [HumanMessage(question)]}, self._config(thread_id))
        return await self._result(thread_id)

    async def resume(self, thread_id: str, approved: bool, reason: str | None = None) -> TurnResult:
        if not await self.pending(thread_id):
            raise RuntimeError(f"thread {thread_id!r} is not waiting for an approval")
        await self.graph.ainvoke(
            Command(resume={"approved": approved, "reason": reason}), self._config(thread_id)
        )
        return await self._result(thread_id)

    async def pending(self, thread_id: str) -> list[dict[str, Any]]:
        snapshot = await self.graph.aget_state(self._config(thread_id))
        tickets: list[dict[str, Any]] = []
        for intr in snapshot.interrupts:
            value = intr.value
            if isinstance(value, dict) and value.get("type") == "ticket_approval":
                tickets.extend(value.get("tickets", []))
        return tickets

    async def history(self, thread_id: str) -> list[AnyMessage]:
        snapshot = await self.graph.aget_state(self._config(thread_id))
        messages: list[AnyMessage] = snapshot.values.get("messages", [])
        return messages

    async def _result(self, thread_id: str) -> TurnResult:
        snapshot = await self.graph.aget_state(self._config(thread_id))
        values = snapshot.values
        pending = await self.pending(thread_id)
        answer = None
        if not pending:
            last = values["messages"][-1] if values.get("messages") else None
            answer = text_of(last) if isinstance(last, AIMessage) else None
        return TurnResult(
            thread_id=thread_id,
            answer=answer,
            pending_tickets=pending,
            retrieved=list(values.get("retrieved", [])),
            steps=int(values.get("steps", 0)),
            blocked=bool(values.get("blocked", False)),
            citation_issues=list(values.get("citation_issues", [])),
        )
