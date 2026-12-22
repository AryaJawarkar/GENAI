"""Typed tool functions (FR-12). The MCP server and tests both call these directly.

Each tool is a plain Python function or method with a Pydantic input model; the MCP
server (``techdesk.mcp_server``) is a thin wrapper that reuses the same annotated field
types, so the schema an MCP client sees matches these models exactly (TC-MCP-04).
"""

from techdesk.tools.calc import CalcResult, CalculatorInput, calculate
from techdesk.tools.docs import DocsSearcher, SearchDocsInput, SearchDocsResult
from techdesk.tools.tickets import CreateTicketInput, Ticket, TicketLookup, TicketStore

__all__ = [
    "CalcResult",
    "CalculatorInput",
    "CreateTicketInput",
    "DocsSearcher",
    "SearchDocsInput",
    "SearchDocsResult",
    "Ticket",
    "TicketLookup",
    "TicketStore",
    "calculate",
]
