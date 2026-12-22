"""build_graph(): wires nodes, tools, checkpointer and the approval interrupt (FR-13…16).

    START → input_guard ─(blocked)──────────────────────────────→ END
                 │
                 ▼
               agent ─(no tool calls)→ output_guard → END
              ▲   │
              │   ├─(create_ticket)→ approval ──┐   (interrupt: human decides)
              │   │                             ▼
              └───┴────────(other tools)──────→ tools

The graph is model- and transport-agnostic: production passes Groq plus tools loaded from
the MCP server; tests pass a scripted fake model plus the same MCP tools over an in-memory
session (FR-14).
"""

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from techdesk.agent import prompts
from techdesk.agent.nodes import AgentNodes
from techdesk.agent.state import AgentState
from techdesk.llm import RequestBudget

AgentGraph = CompiledStateGraph[AgentState, Any, AgentState, AgentState]


def build_graph(
    llm: BaseChatModel,
    tools: Sequence[BaseTool],
    *,
    max_steps: int,
    max_input_chars: int,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    budget: RequestBudget | None = None,
    system_prompt: str = prompts.SYSTEM_PROMPT,
) -> AgentGraph:
    nodes = AgentNodes(
        llm,
        tools,
        max_steps=max_steps,
        max_input_chars=max_input_chars,
        budget=budget,
        system_prompt=system_prompt,
    )
    g = StateGraph(AgentState)
    g.add_node("input_guard", nodes.input_guard)
    g.add_node("agent", nodes.agent)
    g.add_node("approval", nodes.approval)
    g.add_node("tools", nodes.tools_node)
    g.add_node("output_guard", nodes.output_guard)

    g.add_edge(START, "input_guard")
    g.add_conditional_edges("input_guard", nodes.route_after_input, ["agent", END])
    g.add_conditional_edges("agent", nodes.route_after_agent, ["approval", "tools", "output_guard"])
    g.add_edge("approval", "tools")
    g.add_edge("tools", "agent")
    g.add_edge("output_guard", END)
    return g.compile(checkpointer=checkpointer)
