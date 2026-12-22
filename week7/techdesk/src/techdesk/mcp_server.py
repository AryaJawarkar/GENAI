"""MCP server exposing the TechDesk tools over stdio (FR-8…12, UC-11).

    uv run techdesk mcp                 # or: uv run techdesk-mcp
    uv run python -m techdesk.mcp_server

A thin wrapper: every tool validates into the same Pydantic model the plain Python
function uses (``techdesk.tools``), and the parameters reuse the same annotated field
types, so the JSON schema an MCP client sees matches those models (TC-MCP-04).

Rules for a stdio server: **stdout is the protocol**, so nothing here may print to it.
Logs go to stderr. Building the server does no I/O (NFR-6). Models load on the first
``search_docs`` call, and the SQLite file is created on the first ticket call.

Tool annotations tell MCP hosts (Claude Desktop, Claude Code) how careful to be:
three tools are read-only, and ``create_ticket`` is a non-idempotent write, so hosts
ask the user before running it. Inside the TechDesk agent, a LangGraph ``interrupt``
gives the same human approval (Phase 5).
"""

import logging
import sys

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import ValidationError

from techdesk.config import Settings, get_settings
from techdesk.ingest.chunkers import DEFAULT_CHUNKER
from techdesk.retrieval import build_retriever, open_store
from techdesk.retrieval.pipeline import Retriever
from techdesk.retrieval.store import StoreError
from techdesk.tools.calc import CalcResult, Expression, calculate
from techdesk.tools.docs import (
    DocsSearcher,
    DocTypeFilter,
    ProductFilter,
    Query,
    SearchDocsInput,
    SearchDocsResult,
    TopK,
    Version,
)
from techdesk.tools.tickets import (
    CitedSources,
    CreateTicketInput,
    Description,
    SeverityField,
    Ticket,
    TicketId,
    TicketLookup,
    TicketStore,
    Title,
)

TOOL_NAMES = ("search_docs", "calculator", "create_ticket", "get_ticket_status")

INSTRUCTIONS = """TechDesk answers engineering questions about the Kestrel K1 edge-AI board
and the Kestrel SDK (1.4 legacy, 2.0, 2.1). Use search_docs before answering and cite the
returned citations exactly. Use calculator for any arithmetic. Pass the SDK version to
search_docs when the user states it: 1.x and 2.x APIs differ. create_ticket opens a real
support ticket: only call it when the user asks for one."""

log = logging.getLogger("techdesk.mcp")


def _production_retriever(settings: Settings) -> Retriever:
    store = open_store(settings, DEFAULT_CHUNKER)
    try:
        store.verify()
    except StoreError:
        store.close()
        raise
    return build_retriever(settings, store)


def _invalid(exc: ValidationError) -> ToolError:
    problems = "; ".join(
        f"{'.'.join(str(p) for p in e['loc']) or 'input'}: {e['msg']}" for e in exc.errors()
    )
    return ToolError(f"invalid arguments: {problems}")


def build_server(
    settings: Settings | None = None,
    *,
    searcher: DocsSearcher | None = None,
    tickets: TicketStore | None = None,
) -> FastMCP:
    """Create the server. Tests inject a searcher (fake models) and a temp ticket store."""
    cfg = settings or get_settings()
    docs = searcher or DocsSearcher(lambda: _production_retriever(cfg), cfg.max_context_tokens)
    store = tickets or TicketStore(cfg.tickets_db)
    # WARNING: per-request INFO lines would flood the terminal of whoever runs the agent.
    mcp = FastMCP("techdesk", instructions=INSTRUCTIONS, log_level="WARNING")

    @mcp.tool(
        annotations=ToolAnnotations(title="Search docs", readOnlyHint=True, openWorldHint=False)
    )
    def search_docs(
        query: Query,
        top_k: TopK = 5,
        product: ProductFilter = None,
        version: Version = None,
        doc_type: DocTypeFilter = None,
    ) -> SearchDocsResult:
        """Search the Kestrel K1 / SDK documentation (hybrid dense + BM25 search).

        Returns the most relevant sections with a citation each. found=false means the
        docs do not cover the question: say so instead of guessing."""
        try:
            request = SearchDocsInput(
                query=query, top_k=top_k, product=product, version=version, doc_type=doc_type
            )
            return docs.search(request)
        except ValidationError as exc:
            raise _invalid(exc) from None
        except StoreError as exc:
            raise ToolError(f"the docs index is not ready: {exc}") from None

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Calculator", readOnlyHint=True, idempotentHint=True, openWorldHint=False
        )
    )
    def calculator(expression: Expression) -> CalcResult:
        """Evaluate an arithmetic expression safely (no code execution). Use it for every
        calculation instead of doing arithmetic yourself. On a bad expression, 'error'
        explains why and 'result' is null."""
        return calculate(expression)

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Create support ticket",
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=False,
            openWorldHint=False,
        )
    )
    def create_ticket(
        title: Title,
        description: Description,
        severity: SeverityField,
        cited_sources: CitedSources = [],  # noqa: B006 (pydantic copies the default per call)
    ) -> Ticket:
        """Open a support ticket (side effect: writes to the ticket database).

        Only when the user asks for a ticket, after the docs did not solve the problem.
        Include the versions, steps already tried, and the citations of docs checked."""
        try:
            request = CreateTicketInput(
                title=title,
                description=description,
                severity=severity,
                cited_sources=cited_sources,
            )
        except ValidationError as exc:
            raise _invalid(exc) from None
        ticket = store.create(request)
        log.info("created %s (%s)", ticket.ticket_id, ticket.severity)
        return ticket

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Ticket status", readOnlyHint=True, idempotentHint=True, openWorldHint=False
        )
    )
    def get_ticket_status(ticket_id: TicketId) -> TicketLookup:
        """Look up a support ticket by id (e.g. 'TD-0003'). found=false if it doesn't exist."""
        return store.lookup(ticket_id)

    return mcp


def main() -> None:
    logging.basicConfig(
        stream=sys.stderr,  # never stdout: that's the MCP channel
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    build_server().run("stdio")


if __name__ == "__main__":
    main()
