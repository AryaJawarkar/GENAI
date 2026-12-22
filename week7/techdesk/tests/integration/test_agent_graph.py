"""The LangGraph agent with a scripted fake LLM (TC-GR-01…13). 0 LLM calls.

Tools are the real TechDesk tools loaded through the real MCP adapter
(``load_mcp_tools``) over an in-memory MCP session, so tests run the same tool path as
production (FR-14). The model is ``tests.fakes.ScriptedChatModel``.
"""

import re
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from mcp.shared.memory import create_connected_server_and_client_session

from techdesk.agent.graph import build_graph
from techdesk.agent.nodes import CITATION_RE, text_of
from techdesk.agent.prompts import FORCE_FINAL, SYSTEM_PROMPT
from techdesk.agent.runner import Agent
from techdesk.config import Settings
from techdesk.ingest.chunkers import HeadingChunker
from techdesk.ingest.pipeline import ingest_folder
from techdesk.llm import BudgetExceededError, RequestBudget
from techdesk.mcp_server import build_server
from techdesk.retrieval.embedder import FakeEmbedder
from techdesk.retrieval.pipeline import RetrievalConfig, Retriever
from techdesk.retrieval.sparse import FakeSparseEmbedder
from techdesk.retrieval.store import VectorStore
from techdesk.tools.docs import DocsSearcher
from techdesk.tools.tickets import TicketStore
from tests.fakes import ScriptedChatModel, answer, tool_call

MAX_STEPS = 4
TICKET = {
    "title": "E42 persists after update",
    "description": "SDK 2.1 on K1. Updated NPU firmware as the runbook says, E42 again.",
    "severity": "high",
}


@pytest.fixture
def retriever(fixture_docs: Path, tmp_path: Path) -> Iterator[Retriever]:
    store = VectorStore.open_local(tmp_path / "q", "docs", 384, sparse=True)
    emb, sparse = FakeEmbedder(), FakeSparseEmbedder()
    ingest_folder(fixture_docs, HeadingChunker(), emb, store, sparse)
    yield Retriever(store, emb, RetrievalConfig(mode="hybrid"), sparse_embedder=sparse)
    store.close()


@pytest.fixture
def tickets(tmp_path: Path) -> TicketStore:
    return TicketStore(tmp_path / "tickets.sqlite")


@dataclass
class Env:
    agent: Agent
    llm: ScriptedChatModel
    tickets: TicketStore


@asynccontextmanager
async def agent_env(
    settings: Settings,
    retriever: Retriever,
    tickets: TicketStore,
    script: list[Any],
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    extra_tools: Sequence[BaseTool] = (),
    budget: RequestBudget | None = None,
) -> AsyncIterator[Env]:
    """Opened inside each test (anyio task groups can't span fixture setup/teardown)."""
    server = build_server(settings, searcher=DocsSearcher(lambda: retriever, 1500), tickets=tickets)
    llm = ScriptedChatModel(script=script)
    async with create_connected_server_and_client_session(server) as session:
        tools = [*await load_mcp_tools(session), *extra_tools]
        graph = build_graph(
            llm,
            tools,
            max_steps=MAX_STEPS,
            max_input_chars=settings.max_input_chars,
            checkpointer=checkpointer or InMemorySaver(),
            budget=budget,
        )
        yield Env(Agent(graph), llm, tickets)


def first_citation(messages: list[BaseMessage]) -> str:
    """The first citation search_docs returned, read from the tool message the LLM saw."""
    for m in messages:
        if isinstance(m, ToolMessage) and m.name == "search_docs":
            found = re.search(r'"citation":\s*"([^"]+)"', text_of(m))
            if found:
                return found.group(1)
    raise AssertionError("no search_docs result in the messages")


def cite_first(messages: list[BaseMessage], tools_bound: bool) -> AIMessage:
    return answer(f"The absolute maximum is 5.5 V [{first_citation(messages)}].")


def tool_names(messages: Sequence[BaseMessage]) -> list[str]:
    return [m.name or "" for m in messages if isinstance(m, ToolMessage)]


async def node_path(env: Env, thread: str, question: str) -> list[str]:
    path: list[str] = []
    async for update in env.agent.graph.astream(
        {"messages": [HumanMessage(question)]},
        {"configurable": {"thread_id": thread}},
        stream_mode="updates",
    ):
        path.extend(update)
    return path


# ------------------------------------------------------------------------- basic paths


async def test_direct_answer_path(settings, retriever, tickets) -> None:  # TC-GR-01
    async with agent_env(
        settings, retriever, tickets, [answer("Hello! Ask me about the K1.")]
    ) as env:
        path = await node_path(env, "t1", "hi")
    assert path == ["input_guard", "agent", "output_guard"]
    assert len(env.llm.calls) == 1
    sent = env.llm.calls[0]["messages"]
    assert sent[0].content == SYSTEM_PROMPT and env.llm.calls[0]["tools_bound"]


async def test_search_then_answer(settings, retriever, tickets) -> None:  # TC-GR-02, GR-13
    script = [tool_call("search_docs", {"query": "absolute maximum input voltage"}), cite_first]
    async with agent_env(settings, retriever, tickets, script) as env:
        result = await env.agent.ask("t1", "What is the max input voltage?")
        history = await env.agent.history("t1")
    assert tool_names(history) == ["search_docs"]
    assert result.answer is not None and "5.5 V" in result.answer
    cited = CITATION_RE.findall(result.answer)
    assert cited and cited[0] in result.retrieved  # FR-17: citation came from retrieval
    assert result.citation_issues == []
    assert result.retrieved and all(" § " in c for c in result.retrieved)  # TC-GR-13
    assert result.steps == 2


async def test_search_then_calculator(settings, retriever, tickets) -> None:  # TC-GR-03
    script = [
        tool_call("search_docs", {"query": "widget power consumption"}, "c1"),
        tool_call("calculator", {"expression": "10 / (450 / 1000 * 5)"}, "c2"),
        lambda msgs, bound: answer(f"About 4.44 hours [{first_citation(msgs)}]."),
    ]
    async with agent_env(settings, retriever, tickets, script) as env:
        result = await env.agent.ask("t1", "How many hours on a 10 Wh battery?")
        history = await env.agent.history("t1")
    assert tool_names(history) == ["search_docs", "calculator"]
    calc = next(m for m in history if isinstance(m, ToolMessage) and m.name == "calculator")
    assert "4.4444444444" in text_of(calc)
    assert result.answer is not None and result.answer.startswith("About 4.44 hours")


# ------------------------------------------------------------------------- approval (UC-07)


async def test_ticket_pauses_for_approval(settings, retriever, tickets) -> None:  # TC-GR-04
    async with agent_env(settings, retriever, tickets, [tool_call("create_ticket", TICKET)]) as env:
        result = await env.agent.ask("t1", "E42 keeps happening. Open a ticket.")
    assert result.needs_approval and result.answer is None
    assert result.pending_tickets[0]["title"] == TICKET["title"]
    assert result.pending_tickets[0]["tool_call_id"] == "call_1"
    assert not tickets.path.exists() or tickets.count() == 0  # nothing written yet


async def test_approve_creates_ticket(settings, retriever, tickets) -> None:  # TC-GR-05
    script = [
        tool_call("create_ticket", TICKET),
        lambda msgs, bound: answer(
            "Created " + re.search(r"TD-\d{4}", text_of(msgs[-1])).group(0)  # type: ignore[union-attr]
        ),
    ]
    async with agent_env(settings, retriever, tickets, script) as env:
        await env.agent.ask("t1", "Open a ticket.")
        result = await env.agent.resume("t1", approved=True)
    assert result.answer == "Created TD-0001"
    assert tickets.count() == 1
    assert tickets.lookup("TD-0001").ticket.severity == "high"


async def test_reject_creates_nothing(settings, retriever, tickets) -> None:  # TC-GR-06
    script = [tool_call("create_ticket", TICKET), answer("OK, the ticket was not created.")]
    async with agent_env(settings, retriever, tickets, script) as env:
        await env.agent.ask("t1", "Open a ticket.")
        result = await env.agent.resume("t1", approved=False, reason="duplicate of TD-0007")
        history = await env.agent.history("t1")
    assert not tickets.path.exists() or tickets.count() == 0
    declined = [m for m in history if isinstance(m, ToolMessage)][-1]
    assert declined.status == "error"
    assert "DECLINED" in text_of(declined) and "duplicate of TD-0007" in text_of(declined)
    # The LLM saw the decline before writing its answer.
    assert "DECLINED" in text_of(env.llm.calls[-1]["messages"][-1])
    assert result.answer == "OK, the ticket was not created."


async def test_mixed_calls_only_ticket_needs_approval(settings, retriever, tickets) -> None:
    both = AIMessage(
        content="",
        tool_calls=[
            {"name": "search_docs", "args": {"query": "E42"}, "id": "s1"},
            {"name": "create_ticket", "args": TICKET, "id": "k1"},
        ],
    )
    async with agent_env(settings, retriever, tickets, [both, answer("Done.")]) as env:
        paused = await env.agent.ask("t1", "Search and open a ticket.")
        assert paused.needs_approval
        result = await env.agent.resume("t1", approved=False)
        history = await env.agent.history("t1")
    assert tool_names(history) == ["search_docs", "create_ticket"]
    assert result.answer == "Done."
    assert not tickets.path.exists() or tickets.count() == 0  # rejected: nothing written


async def test_resume_without_pending_is_an_error(settings, retriever, tickets) -> None:
    async with agent_env(settings, retriever, tickets, [answer("hi")]) as env:
        await env.agent.ask("t1", "hello")
        with pytest.raises(RuntimeError, match="not waiting"):
            await env.agent.resume("t1", approved=True)


# ------------------------------------------------------------------------- limits


async def test_step_limit_forces_final_answer(settings, retriever, tickets) -> None:  # GR-07
    def stubborn(messages: list[BaseMessage], tools_bound: bool) -> AIMessage:
        if tools_bound:
            return tool_call("calculator", {"expression": "1+1"}, f"c{len(messages)}")
        return answer("Best answer with what I have.")

    async with agent_env(settings, retriever, tickets, [stubborn] * 10) as env:
        result = await env.agent.ask("t1", "Loop forever please")
    assert len(env.llm.calls) == MAX_STEPS
    assert [c["tools_bound"] for c in env.llm.calls] == [True] * (MAX_STEPS - 1) + [False]
    assert text_of(env.llm.calls[-1]["messages"][-1]) == FORCE_FINAL
    assert result.answer == "Best answer with what I have."
    assert result.steps == MAX_STEPS


async def test_tool_call_on_final_step_is_dropped(settings, retriever, tickets) -> None:
    always = [lambda m, b: tool_call("calculator", {"expression": "1"}, f"c{len(m)}")] * 10
    async with agent_env(settings, retriever, tickets, always) as env:
        result = await env.agent.ask("t1", "loop")
    assert (
        result.answer == "I couldn't finish within the step limit. Please ask a narrower question."
    )


async def test_budget_stops_before_overspending(settings, retriever, tickets) -> None:
    budget = RequestBudget(1)
    script = [tool_call("calculator", {"expression": "1+1"}), answer("2")]
    async with agent_env(settings, retriever, tickets, script, budget=budget) as env:
        with pytest.raises(BudgetExceededError):
            await env.agent.ask("t1", "1+1?")
    assert budget.used == 1 and len(env.llm.calls) == 1  # the 2nd request was never sent


@pytest.mark.parametrize(
    ("question", "fragment"), [("   ", "Please type"), ("x" * 2001, "too long")]
)
async def test_input_guard_blocks_without_llm(settings, retriever, tickets, question, fragment):
    async with agent_env(settings, retriever, tickets, [answer("never")]) as env:
        path = await node_path(env, "t1", question)
        result = await env.agent._result("t1")
    assert path == ["input_guard"]
    assert result.blocked and fragment in (result.answer or "")
    assert env.llm.calls == []


# ------------------------------------------------------------------------- memory


async def test_same_thread_remembers(settings, retriever, tickets) -> None:  # TC-GR-08
    async with agent_env(
        settings, retriever, tickets, [answer("8 TOPS."), answer("4 TOPS.")]
    ) as env:
        await env.agent.ask("t1", "What's the NPU's TOPS?")
        await env.agent.ask("t1", "And in low-power mode?")
    second_call = [text_of(m) for m in env.llm.calls[1]["messages"]]
    assert "What's the NPU's TOPS?" in second_call and "8 TOPS." in second_call


async def test_threads_are_isolated(settings, retriever, tickets) -> None:  # TC-GR-09
    async with agent_env(settings, retriever, tickets, [answer("A"), answer("B")]) as env:
        await env.agent.ask("alice", "secret question from alice")
        await env.agent.ask("bob", "hello")
    bob_saw = [text_of(m) for m in env.llm.calls[1]["messages"]]
    assert "secret question from alice" not in bob_saw


async def test_sqlite_checkpointer_survives_restart(settings, retriever, tickets, tmp_path) -> None:
    db = str(tmp_path / "checkpoints.sqlite")  # TC-GR-10
    async with (
        AsyncSqliteSaver.from_conn_string(db) as saver,
        agent_env(settings, retriever, tickets, [answer("8 TOPS.")], checkpointer=saver) as env,
    ):
        await env.agent.ask("t1", "What's the NPU's TOPS?")
    async with (  # a fresh saver and graph: a restart, in effect
        AsyncSqliteSaver.from_conn_string(db) as saver,
        agent_env(settings, retriever, tickets, [answer("4 TOPS.")], checkpointer=saver) as env,
    ):
        await env.agent.ask("t1", "And in low-power mode?")
        history = await env.agent.history("t1")
    assert [text_of(m) for m in history] == [
        "What's the NPU's TOPS?",
        "8 TOPS.",
        "And in low-power mode?",
        "4 TOPS.",
    ]


async def test_restart_while_paused_resumes_approval(settings, retriever, tickets, tmp_path):
    db = str(tmp_path / "checkpoints.sqlite")  # TC-GR-11
    async with (
        AsyncSqliteSaver.from_conn_string(db) as saver,
        agent_env(
            settings, retriever, tickets, [tool_call("create_ticket", TICKET)], checkpointer=saver
        ) as env,
    ):
        assert (await env.agent.ask("t1", "Open a ticket.")).needs_approval
    async with (
        AsyncSqliteSaver.from_conn_string(db) as saver,
        agent_env(settings, retriever, tickets, [answer("Created.")], checkpointer=saver) as env,
    ):
        assert (await env.agent.pending("t1"))[0]["title"] == TICKET["title"]
        result = await env.agent.resume("t1", approved=True)
    assert result.answer == "Created." and tickets.count() == 1
    assert env.llm.calls[0]["messages"][-1].name == "create_ticket"  # resumed at the tool step


# ------------------------------------------------------------------------- errors and guards


async def test_tool_errors_go_back_to_the_llm(settings, retriever, tickets) -> None:  # GR-12
    def explode(question: str) -> str:
        raise RuntimeError("disk on fire")

    broken = StructuredTool.from_function(explode, name="explode", description="always fails")
    script = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "get_ticket_status", "args": {"ticket_id": "bad"}, "id": "a"},  # MCP error
                {"name": "explode", "args": {"question": "x"}, "id": "b"},  # Python exception
                {"name": "no_such_tool", "args": {}, "id": "c"},  # hallucinated tool
            ],
        ),
        answer("Sorry, the lookups failed."),
    ]
    async with agent_env(settings, retriever, tickets, script, extra_tools=[broken]) as env:
        result = await env.agent.ask("t1", "status of bad?")
        history = await env.agent.history("t1")
    errors = [m for m in history if isinstance(m, ToolMessage)]
    assert [m.status for m in errors] == ["error"] * 3
    assert "String should match pattern" in text_of(errors[0])
    assert "disk on fire" in text_of(errors[1])
    assert "Unknown tool 'no_such_tool'" in text_of(errors[2])
    assert result.answer == "Sorry, the lookups failed."


async def test_invented_citations_are_removed(settings, retriever, tickets) -> None:  # FR-17
    script = [
        tool_call("search_docs", {"query": "absolute maximum input voltage"}),
        lambda msgs, bound: answer(
            f"5.5 V [{first_citation(msgs)}], and 12 V on rev C [made-up.md § Secret specs]."
        ),
    ]
    async with agent_env(settings, retriever, tickets, script) as env:
        result = await env.agent.ask("t1", "max voltage?")
    assert result.citation_issues == ["made-up.md § Secret specs"]
    assert result.answer is not None
    assert "made-up.md" not in result.answer and "removed" in result.answer
    assert CITATION_RE.findall(result.answer)[0] in result.retrieved  # the real one stays


async def test_citations_without_any_search_are_removed(settings, retriever, tickets) -> None:
    script = [answer("It's 6 V [hardware/k1-datasheet.md § Power].")]
    async with agent_env(settings, retriever, tickets, script) as env:
        result = await env.agent.ask("t1", "max voltage?")
    assert result.citation_issues == ["hardware/k1-datasheet.md § Power"]
