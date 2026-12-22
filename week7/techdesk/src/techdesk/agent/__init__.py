"""The LangGraph agent.

:func:`open_agent` is the production wiring (FR-14, FR-15):

- tools come from the TechDesk **MCP server**, started once as a stdio subprocess and kept
  for the whole command, so the embedding models load once (not once per tool call); its
  stderr goes to ``logs/mcp-server.log``;
- conversation state goes to the **SQLite checkpointer** (``checkpoints_db``), so a thread can
  be resumed after a restart, even while paused for approval;
- the LLM is Groq, rate-limited and capped by a :class:`~techdesk.llm.RequestBudget`.

The MCP child process gets a minimal environment plus ``TECHDESK_*`` settings only. It never
receives the Groq key, which it doesn't need (least privilege).
"""

import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from techdesk.agent.graph import build_graph
from techdesk.agent.runner import Agent, TurnResult
from techdesk.config import Settings
from techdesk.llm import RequestBudget, make_chat_model

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

__all__ = ["Agent", "TurnResult", "build_graph", "mcp_server_env", "open_agent"]


def mcp_server_env() -> dict[str, str]:
    from mcp.client.stdio import get_default_environment

    env = get_default_environment()
    env.update({k: v for k, v in os.environ.items() if k.startswith("TECHDESK_")})
    return env


@asynccontextmanager
async def open_agent(
    settings: Settings,
    budget: RequestBudget,
    llm: "BaseChatModel | None" = None,
) -> AsyncIterator[Agent]:
    from langchain_mcp_adapters.tools import load_mcp_tools
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    model = llm or make_chat_model(settings)  # fails fast if GROQ_API_KEY is missing
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "techdesk.mcp_server"], env=mcp_server_env()
    )
    settings.checkpoints_db.parent.mkdir(parents=True, exist_ok=True)
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    # The server's stderr (model loading, warnings) goes to a log file, not the user's terminal.
    with (settings.logs_dir / "mcp-server.log").open("a", encoding="utf-8") as errlog:
        async with (
            stdio_client(server, errlog=errlog) as (read, write),
            ClientSession(read, write) as session,
            AsyncSqliteSaver.from_conn_string(str(settings.checkpoints_db)) as saver,
        ):
            await session.initialize()
            tools = await load_mcp_tools(session)
            graph = build_graph(
                model,
                tools,
                max_steps=settings.max_steps,
                max_input_chars=settings.max_input_chars,
                checkpointer=saver,
                budget=budget,
            )
            yield Agent(graph)
