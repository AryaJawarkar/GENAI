"""Graph nodes: input_guard, agent, approval, tools, output_guard (FR-13, FR-16, FR-17).

Design notes:

- **approval is pure.** It contains only ``interrupt()`` and records the decision. When a
  graph resumes, LangGraph re-runs the interrupted node *from its start*, so any side effect
  placed before ``interrupt()`` would run twice. The ticket is written later by ``tools``, and
  only if its ``tool_call_id`` was approved.
- **tools is custom**, not the prebuilt ``ToolNode``, because it needs the approval gate and has
  to capture the citations ``search_docs`` returned (FR-17). Every failure becomes an error
  ``ToolMessage`` the LLM can react to; the graph never crashes on a tool (TC-GR-12).
- **Step limit (FR-16):** ``max_steps`` LLM calls per question. The last allowed call goes to
  the model *without* tools plus an instruction to answer, so the turn always ends with an answer.
- **output_guard (FR-17):** citations in the answer must be ones retrieval returned in this
  thread. Unknown ones are removed and recorded. Phase 6 adds PII and canary checks here.
"""

import json
import re
from collections.abc import Sequence
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.types import interrupt

from techdesk.agent import prompts
from techdesk.agent.state import AgentState
from techdesk.llm import RequestBudget

TICKET_TOOL = "create_ticket"
SEARCH_TOOL = "search_docs"
CITATION_RE = re.compile(r"\[([^\[\]\n]+? § [^\[\]\n]+?)\]")


def text_of(message: AnyMessage) -> str:
    """Plain text of a message whose content may be a string or a list of blocks."""
    content = message.content
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def structured_result(message: ToolMessage) -> dict[str, Any] | None:
    """The tool's structured output: the MCP artifact if present, else JSON text content."""
    artifact = message.artifact
    if isinstance(artifact, dict):
        structured = artifact.get("structured_content")
        if isinstance(structured, dict):
            return structured
    try:
        data = json.loads(text_of(message))
    except (json.JSONDecodeError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def citations_from(message: ToolMessage) -> list[str]:
    data = structured_result(message)
    if not data or not data.get("found"):
        return []
    return [str(r["citation"]) for r in data.get("results", []) if r.get("citation")]


def last_ai(state: AgentState) -> AIMessage | None:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, AIMessage):
            return message
    return None


class AgentNodes:
    def __init__(
        self,
        llm: BaseChatModel,
        tools: Sequence[BaseTool],
        *,
        max_steps: int,
        max_input_chars: int,
        budget: RequestBudget | None = None,
        system_prompt: str = prompts.SYSTEM_PROMPT,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        self.llm_with_tools: Runnable[Any, Any] = llm.bind_tools(list(tools))
        self.max_steps = max_steps
        self.max_input_chars = max_input_chars
        self.budget = budget
        self.system_prompt = system_prompt

    # ---------------------------------------------------------------- input_guard

    def input_guard(self, state: AgentState) -> dict[str, Any]:
        """Per-question reset plus basic input checks. Phase 6 adds injection/PII detection."""
        reset: dict[str, Any] = {"steps": 0, "citation_issues": [], "approvals": {}}
        messages = state.get("messages", [])
        question = text_of(messages[-1]) if messages else ""
        refusal = None
        if not question.strip():
            refusal = prompts.EMPTY_INPUT
        elif len(question) > self.max_input_chars:
            refusal = prompts.INPUT_TOO_LONG.format(n=len(question), limit=self.max_input_chars)
        if refusal:
            return {**reset, "blocked": True, "messages": [AIMessage(content=refusal)]}
        return {**reset, "blocked": False}

    @staticmethod
    def route_after_input(state: AgentState) -> Literal["agent", "__end__"]:
        return "__end__" if state.get("blocked") else "agent"

    # ---------------------------------------------------------------- agent

    async def agent(self, state: AgentState) -> dict[str, Any]:
        steps = state.get("steps", 0)
        final_call = steps + 1 >= self.max_steps  # the last call allowed for this question
        messages: list[AnyMessage] = [SystemMessage(self.system_prompt), *state["messages"]]
        if final_call and steps > 0:
            messages.append(HumanMessage(prompts.FORCE_FINAL))
        if self.budget is not None:
            self.budget.charge()  # raises BudgetExceededError before spending a request
        model = self.llm if final_call else self.llm_with_tools
        response = await model.ainvoke(messages)
        if not isinstance(response, AIMessage):  # pragma: no cover - chat models return AIMessage
            response = AIMessage(content=str(response.content))
        if final_call and response.tool_calls:
            # Defensive: the model was given no tools, so it must not call any.
            response = AIMessage(content=text_of(response) or prompts.STEP_LIMIT_FALLBACK)
        return {"messages": [response], "steps": steps + 1}

    @staticmethod
    def route_after_agent(state: AgentState) -> Literal["approval", "tools", "output_guard"]:
        message = last_ai(state)
        if message is None or not message.tool_calls:
            return "output_guard"
        if any(call["name"] == TICKET_TOOL for call in message.tool_calls):
            return "approval"
        return "tools"

    # ---------------------------------------------------------------- approval

    @staticmethod
    def approval(state: AgentState) -> dict[str, Any]:
        """Pause for a human. Pure: no side effects before or after ``interrupt``."""
        message = last_ai(state)
        calls = [c for c in (message.tool_calls if message else []) if c["name"] == TICKET_TOOL]
        decision = interrupt(
            {
                "type": "ticket_approval",
                "tickets": [{"tool_call_id": c["id"], **c["args"]} for c in calls],
            }
        )
        if isinstance(decision, dict):
            approved = bool(decision.get("approved"))
            note = decision.get("reason")
        else:
            approved, note = bool(decision), None
        return {
            "approvals": {str(c["id"]): approved for c in calls},
            "approval_note": str(note) if note else None,
        }

    # ---------------------------------------------------------------- tools

    async def tools_node(self, state: AgentState) -> dict[str, Any]:
        message = last_ai(state)
        calls = message.tool_calls if message else []
        approvals = state.get("approvals", {})
        results: list[ToolMessage] = []
        retrieved: list[str] = []
        for call in calls:
            call_id = str(call["id"])
            name = call["name"]
            if name == TICKET_TOOL and not approvals.get(call_id, False):
                note = state.get("approval_note")
                reason = f" Reason: {note}." if note else ""
                results.append(
                    ToolMessage(
                        content=prompts.TICKET_DECLINED.format(reason=reason),
                        tool_call_id=call_id,
                        name=name,
                        status="error",
                    )
                )
                continue
            tool = self.tools.get(name)
            if tool is None:
                results.append(
                    ToolMessage(
                        content=f"Unknown tool '{name}'. Available: {', '.join(self.tools)}.",
                        tool_call_id=call_id,
                        name=name,
                        status="error",
                    )
                )
                continue
            try:
                output = await tool.ainvoke({**call, "type": "tool_call"})
            except Exception as exc:  # any tool failure goes back to the LLM (TC-GR-12)
                output = ToolMessage(
                    content=f"Tool '{name}' failed: {exc}",
                    tool_call_id=call_id,
                    name=name,
                    status="error",
                )
            if not isinstance(output, ToolMessage):
                output = ToolMessage(content=str(output), tool_call_id=call_id, name=name)
            results.append(output)
            if name == SEARCH_TOOL and output.status != "error":
                retrieved.extend(citations_from(output))
        return {"messages": results, "retrieved": retrieved}

    # ---------------------------------------------------------------- output_guard

    @staticmethod
    def output_guard(state: AgentState) -> dict[str, Any]:
        message = last_ai(state)
        if message is None:
            return {}
        text = text_of(message)
        allowed = set(state.get("retrieved", []))
        bad = [c for c in CITATION_RE.findall(text) if c.strip() not in allowed]
        if not bad:
            return {"citation_issues": []}
        for citation in set(bad):
            text = text.replace(f"[{citation}]", "")
        text = re.sub(r"[ \t]+([.,;:])", r"\1", text).rstrip()
        text += prompts.REMOVED_CITATIONS.format(n=len(bad))
        fixed = AIMessage(content=text, id=message.id)  # same id: replaces the message
        return {"messages": [fixed], "citation_issues": bad}
