"""MCP server over the real protocol (TC-MCP-01…04).

Most tests use the SDK's in-memory transport (full MCP protocol, no subprocess), with
fake models and a temp ticket DB injected. One test starts the real stdio server as a
subprocess, the way Claude Desktop / Claude Code / the agent will.
"""

import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session

from techdesk.config import Settings
from techdesk.ingest.chunkers import HeadingChunker
from techdesk.ingest.pipeline import ingest_folder
from techdesk.mcp_server import TOOL_NAMES, build_server
from techdesk.retrieval.embedder import FakeEmbedder
from techdesk.retrieval.pipeline import RetrievalConfig, Retriever
from techdesk.retrieval.sparse import FakeSparseEmbedder
from techdesk.retrieval.store import StoreError, VectorStore
from techdesk.tools.calc import CalculatorInput, calculate
from techdesk.tools.docs import DocsSearcher, SearchDocsInput
from techdesk.tools.tickets import CreateTicketInput, TicketStore


@pytest.fixture
def fake_retriever(fixture_docs: Path, tmp_path: Path) -> Iterator[Retriever]:
    store = VectorStore.open_local(tmp_path / "q", "docs", 384, sparse=True)
    emb, sparse = FakeEmbedder(), FakeSparseEmbedder()
    ingest_folder(fixture_docs, HeadingChunker(), emb, store, sparse)
    yield Retriever(store, emb, RetrievalConfig(mode="hybrid"), sparse_embedder=sparse)
    store.close()


@pytest.fixture
def tickets(tmp_path: Path) -> TicketStore:
    return TicketStore(tmp_path / "tickets.sqlite")


@pytest.fixture
def server(settings: Settings, fake_retriever: Retriever, tickets: TicketStore) -> FastMCP:
    return build_server(
        settings,
        searcher=DocsSearcher(lambda: fake_retriever, settings.max_context_tokens),
        tickets=tickets,
    )


# The session is opened inside each test, not in a yield fixture: anyio task groups must be
# entered and exited in the same task, and pytest-asyncio runs fixture teardown elsewhere.
connect = create_connected_server_and_client_session


async def test_lists_exactly_the_four_tools(server: FastMCP) -> None:  # TC-MCP-01
    async with connect(server) as session:
        tools = (await session.list_tools()).tools
    assert sorted(t.name for t in tools) == sorted(TOOL_NAMES)
    by_name = {t.name: t for t in tools}
    assert all(t.description for t in tools)
    # Hints for MCP hosts: only create_ticket writes.
    assert by_name["create_ticket"].annotations.readOnlyHint is False  # type: ignore[union-attr]
    assert by_name["create_ticket"].annotations.idempotentHint is False  # type: ignore[union-attr]
    for name in ("search_docs", "calculator", "get_ticket_status"):
        assert by_name[name].annotations.readOnlyHint is True  # type: ignore[union-attr]


async def test_calculator_matches_in_process(server: FastMCP) -> None:  # TC-MCP-02
    async with connect(server) as session:
        for expr in ("10 / (450 / 1000 * 5)", "1 / 0", "9**9**9"):
            result = await session.call_tool("calculator", {"expression": expr})
            assert not result.isError
            assert result.structuredContent == calculate(expr).model_dump()


async def test_invalid_arguments_error_and_server_survives(server: FastMCP) -> None:
    async with connect(server) as session:
        bad_calls: list[tuple[str, dict[str, Any]]] = [  # TC-MCP-03
            ("calculator", {}),
            ("calculator", {"expression": 42}),
            ("get_ticket_status", {"ticket_id": "nope"}),
            ("create_ticket", {"title": "x", "description": "too short", "severity": "urgent"}),
            ("search_docs", {"query": "q", "top_k": 99}),
            ("search_docs", {"query": "q", "version": "latest"}),
            ("no_such_tool", {}),
        ]
        for name, args in bad_calls:
            result = await session.call_tool(name, args)
            assert result.isError, (name, args)
        ok = await session.call_tool("calculator", {"expression": "1+1"})
        assert not ok.isError and ok.structuredContent["result"] == 2.0  # type: ignore[index]


def _props(schema: dict[str, Any]) -> dict[str, Any]:
    """Property constraints that matter to a caller, ignoring titles and defaults."""
    keep = {"type", "minLength", "maxLength", "minimum", "maximum", "pattern", "enum", "maxItems"}

    def clean(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: clean(v) for k, v in node.items() if k in keep | {"anyOf", "items"}}
        if isinstance(node, list):
            return [clean(n) for n in node if clean(n) != {"type": "null"}]
        return node

    return {name: clean(p) for name, p in schema["properties"].items()}


@pytest.mark.parametrize(
    ("tool", "model"),
    [
        ("calculator", CalculatorInput),
        ("search_docs", SearchDocsInput),
        ("create_ticket", CreateTicketInput),
    ],
)
async def test_input_schemas_match_models(server: FastMCP, tool, model) -> None:  # TC-MCP-04
    async with connect(server) as session:
        listed = {t.name: t for t in (await session.list_tools()).tools}[tool]
    server_schema = listed.inputSchema
    model_schema = model.model_json_schema()
    assert set(server_schema["properties"]) == set(model_schema["properties"])
    assert set(server_schema.get("required", [])) == set(model_schema.get("required", []))
    assert _props(server_schema) == _props(model_schema)


async def test_search_docs_over_mcp(server: FastMCP) -> None:
    async with connect(server) as session:
        result = await session.call_tool(
            "search_docs", {"query": "absolute maximum input voltage", "top_k": 2}
        )
        assert not result.isError
        data = result.structuredContent
        assert data is not None and data["found"] is True
        assert data["results"][0]["source"] == "widget-datasheet.md"
        assert " § " in data["results"][0]["citation"]
        # The text content mirrors the structured content for clients that only read text.
        assert json.loads(result.content[0].text)["found"] is True  # type: ignore[union-attr]


async def test_ticket_round_trip_over_mcp(server: FastMCP, tickets: TicketStore) -> None:
    async with connect(server) as session:
        created = await session.call_tool(
            "create_ticket",
            {
                "title": "E42 persists after update",
                "description": "SDK 2.1, K1 rev B. Firmware updated, E42 again on boot.",
                "severity": "high",
                "cited_sources": ["support/runbook-e42-npu-firmware.md § Steps"],
            },
        )
        assert not created.isError
        ticket_id = created.structuredContent["ticket_id"]  # type: ignore[index]
        assert ticket_id == "TD-0001"
        assert tickets.count() == 1
        status = await session.call_tool("get_ticket_status", {"ticket_id": ticket_id})
        assert status.structuredContent["found"] is True  # type: ignore[index]
        assert status.structuredContent["ticket"]["severity"] == "high"  # type: ignore[index]
        missing = await session.call_tool("get_ticket_status", {"ticket_id": "TD-0042"})
    assert not missing.isError
    assert missing.structuredContent["found"] is False  # type: ignore[index]


async def test_missing_index_is_a_clean_tool_error(settings: Settings, tickets) -> None:
    def broken() -> Retriever:
        raise StoreError("collection 'kestrel_docs__heading' does not exist; run techdesk ingest")

    server = build_server(settings, searcher=DocsSearcher(broken, 1500), tickets=tickets)
    async with connect(server) as s:
        result = await s.call_tool("search_docs", {"query": "anything"})
    assert result.isError
    assert "run techdesk ingest" in result.content[0].text  # type: ignore[union-attr]


async def test_build_server_is_side_effect_free(settings: Settings) -> None:
    build_server(settings)  # default searcher + ticket store, nothing touched yet (NFR-6)
    assert not settings.tickets_db.exists()
    assert not settings.qdrant_path.exists()


async def test_real_stdio_server(tmp_path: Path) -> None:
    """Spawn `python -m techdesk.mcp_server` and talk to it over stdin/stdout."""
    env = {
        **os.environ,
        "TECHDESK_TICKETS_DB": str(tmp_path / "t.sqlite"),
        "TECHDESK_QDRANT_PATH": str(tmp_path / "q"),
    }
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "techdesk.mcp_server"], env=env
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as s:
        await s.initialize()
        names = sorted(t.name for t in (await s.list_tools()).tools)
        calc = await s.call_tool("calculator", {"expression": "2.25 * 4 + 1"})
        ticket = await s.call_tool(
            "create_ticket",
            {
                "title": "Stdio test ticket",
                "description": "Created over a real stdio pipe.",
                "severity": "low",
            },
        )
        no_index = await s.call_tool("search_docs", {"query": "voltage"})
    assert names == sorted(TOOL_NAMES)
    assert calc.structuredContent["result"] == 10.0  # type: ignore[index]
    assert ticket.structuredContent["ticket_id"] == "TD-0001"  # type: ignore[index]
    assert (tmp_path / "t.sqlite").exists()  # the env-configured path was used
    assert no_index.isError  # empty qdrant path: clean error, server didn't crash


async def test_whitespace_only_input_fails_our_model(server: FastMCP) -> None:
    """FastMCP's own check passes "     " (length 5); our model strips it first."""
    async with connect(server) as session:
        ticket = await session.call_tool(
            "create_ticket",
            {"title": "     ", "description": "Long enough description.", "severity": "low"},
        )
        search = await session.call_tool("search_docs", {"query": "   "})
    assert ticket.isError and "invalid arguments: title" in ticket.content[0].text  # type: ignore[union-attr]
    assert search.isError and "invalid arguments: query" in search.content[0].text  # type: ignore[union-attr]


def test_production_retriever_factory(settings: Settings, fixture_docs: Path) -> None:
    from techdesk.mcp_server import _production_retriever
    from techdesk.retrieval import open_store

    with pytest.raises(StoreError, match="run techdesk ingest"):
        _production_retriever(settings)  # nothing ingested yet; the store is closed again

    store = open_store(settings, "heading")
    ingest_folder(fixture_docs, HeadingChunker(), FakeEmbedder(), store, FakeSparseEmbedder())
    store.close()
    retriever = _production_retriever(settings)  # real models stay unloaded (lazy)
    try:
        assert retriever.config.name == "hybrid"
        assert retriever.store.count() > 0
    finally:
        retriever.store.close()
