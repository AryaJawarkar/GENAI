"""The ``techdesk`` command-line interface.

Commands so far: info, ingest, search, mcp, ask, chat. Later phases add eval, stats and
golden.
"""

import asyncio
import uuid
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import typer

from techdesk import __version__
from techdesk.agent import open_agent
from techdesk.agent.runner import TurnResult
from techdesk.config import MissingApiKeyError, Settings, get_settings
from techdesk.ingest.chunkers import CHUNKERS, DEFAULT_CHUNKER, get_chunker
from techdesk.ingest.loader import DocumentError
from techdesk.ingest.pipeline import ingest_folder
from techdesk.llm import RequestBudget, estimate_requests
from techdesk.retrieval import build_retriever, open_store, real_embedder, real_sparse_embedder
from techdesk.retrieval.store import SearchFilters, StoreError

if TYPE_CHECKING:
    from techdesk.agent.runner import Agent

app = typer.Typer(help="TechDesk: engineering-support agent.", no_args_is_help=True)

ChunkerOpt = Annotated[
    str, typer.Option("--chunker", "-c", help=f"One of: {', '.join(sorted(CHUNKERS))}")
]


@app.callback()
def main() -> None:
    """TechDesk: engineering-support agent."""


@app.command()
def info() -> None:
    """Show the version and active configuration (never the secret values)."""
    settings = get_settings()
    key_status = "set" if settings.groq_api_key is not None else "NOT set"
    typer.echo(f"techdesk {__version__}")
    typer.echo(f"LLM model:        {settings.llm_model}")
    typer.echo(f"Judge model:      {settings.judge_model}")
    typer.echo(f"Embedding model:  {settings.embedding_model} ({settings.embedding_dim}-d)")
    rerank = f"rerank with {settings.reranker_model}" if settings.rerank else "no rerank"
    typer.echo(f"Retrieval:        {settings.retrieval_mode}, {rerank}, top_k={settings.top_k}")
    typer.echo(f"Docs dir:         {settings.docs_dir}")
    typer.echo(f"Qdrant path:      {settings.qdrant_path}")
    typer.echo(f"GROQ_API_KEY:     {key_status}")


@app.command()
def ingest(
    docs_dir: Annotated[Path | None, typer.Argument(help="Defaults to data/docs")] = None,
    chunker: ChunkerOpt = DEFAULT_CHUNKER,
    all_chunkers: Annotated[
        bool, typer.Option("--all", help="Ingest with every chunking strategy")
    ] = False,
    rebuild: Annotated[
        bool, typer.Option("--rebuild", help="Drop the collection first (after a schema change)")
    ] = False,
) -> None:
    """Chunk, embed (dense + BM25) and store the docs. Safe to re-run."""
    settings = get_settings()
    folder = docs_dir or settings.docs_dir
    names = sorted(CHUNKERS) if all_chunkers else [chunker]
    embedder = real_embedder(settings)  # local models, 0 LLM calls
    sparse = real_sparse_embedder(settings)
    for name in names:
        store = open_store(settings, name)
        try:
            if rebuild:
                store.drop()
            report = ingest_folder(folder, get_chunker(name), embedder, store, sparse)
        except (DocumentError, StoreError, ValueError) as exc:
            typer.echo(f"ingest failed: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        finally:
            store.close()
        typer.echo(report.summary())


@app.command()
def search(
    query: str,
    chunker: ChunkerOpt = DEFAULT_CHUNKER,
    top_k: Annotated[int, typer.Option("--top-k", "-k", min=1)] = 5,
    version: Annotated[str | None, typer.Option(help="SDK version filter, e.g. 2.1")] = None,
    mode: Annotated[
        Literal["dense", "sparse", "hybrid"] | None,
        typer.Option(help="Override the configured retrieval mode"),
    ] = None,
    rerank: Annotated[
        bool | None, typer.Option("--rerank/--no-rerank", help="Override the reranker setting")
    ] = None,
) -> None:
    """Debug retrieval: show the top chunks for a query (no LLM)."""
    overrides: dict[str, object] = {}
    if mode is not None:
        overrides["retrieval_mode"] = mode
    if rerank is not None:
        overrides["rerank"] = rerank
    settings = get_settings().model_copy(update=overrides)
    store = open_store(settings, chunker)
    try:
        store.verify()
        retriever = build_retriever(settings, store)
        hits = retriever.retrieve(query, top_k, SearchFilters(version=version))
    except StoreError as exc:
        typer.echo(f"search failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    finally:
        store.close()
    typer.echo(f"[{retriever.config.name}]")
    for rank, hit in enumerate(hits, 1):
        preview = hit.text.replace("\n", " ")[:160]
        typer.echo(f"{rank}. {hit.score:.3f}  {hit.citation}\n   {preview}")


@app.command()
def mcp() -> None:
    """Run the TechDesk MCP server over stdio (for Claude Desktop / Claude Code / the agent)."""
    from techdesk.mcp_server import main as serve  # deferred: MCP SDK import only when needed

    serve()


# ---------------------------------------------------------------- agent commands (Phase 5)

ThreadOpt = Annotated[
    str | None, typer.Option("--thread", "-t", help="Conversation id (resume an earlier one)")
]
YesOpt = Annotated[
    bool, typer.Option("--yes", "-y", help="Skip the Groq request-budget confirmation")
]


def _confirm_budget(settings: Settings, per: str, yes: bool) -> None:
    """NFR-1 / TC-CLI-03: say what it can cost before any LLM call."""
    n = estimate_requests(1, settings)
    typer.echo(f"Uses the Groq API ({settings.llm_model}): up to {n} LLM requests {per}.")
    if not yes and not typer.confirm("Continue?", default=False):
        typer.echo("Cancelled. No requests were made.")
        raise typer.Exit(code=1)


def _show_tickets(tickets: list[dict[str, Any]]) -> None:
    for t in tickets:
        typer.echo("\n--- Ticket draft (needs your approval) ---")
        typer.echo(f"Title:       {t.get('title', '')}")
        typer.echo(f"Severity:    {t.get('severity', '')}")
        typer.echo(f"Description: {t.get('description', '')}")
        for source in t.get("cited_sources") or []:
            typer.echo(f"Cited:       {source}")


async def _settle_approvals(agent: "Agent", thread_id: str, result: "TurnResult") -> "TurnResult":
    while result.needs_approval:
        _show_tickets(result.pending_tickets)
        approved = typer.confirm("Create this ticket?", default=False)
        reason = None
        if not approved:
            reason = typer.prompt("Reason (optional)", default="", show_default=False) or None
        result = await agent.resume(thread_id, approved, reason)
    return result


async def _turn(agent: "Agent", thread_id: str, question: str) -> "TurnResult":
    pending = await agent.pending(thread_id)
    if pending:  # e.g. the process stopped while waiting for approval (UC-06)
        typer.echo(f"Thread {thread_id} is still waiting for a ticket approval.")
        dummy = TurnResult(thread_id=thread_id, answer=None, pending_tickets=pending)
        await _settle_approvals(agent, thread_id, dummy)
    result = await agent.ask(thread_id, question)
    return await _settle_approvals(agent, thread_id, result)


def _print_result(result: "TurnResult", budget: RequestBudget) -> None:
    typer.echo(f"\n{result.answer or ''}")
    if result.citation_issues:
        typer.echo(f"(output guard removed {len(result.citation_issues)} unverified citation(s))")
    typer.echo(f"[{budget.used} LLM request(s) · thread {result.thread_id}]")


def _run_agent(coro_factory: Callable[[], Coroutine[Any, Any, None]]) -> None:
    from techdesk.llm import BudgetExceededError

    try:
        asyncio.run(coro_factory())
    except MissingApiKeyError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    except BudgetExceededError as exc:
        typer.echo(f"Stopped: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def ask(question: str, thread: ThreadOpt = None, yes: YesOpt = False) -> None:
    """Ask one question (UC-01…08). Tools run through the TechDesk MCP server."""
    settings = get_settings()
    _confirm_budget(settings, "for this question", yes)
    thread_id = thread or uuid.uuid4().hex[:8]
    budget = RequestBudget(estimate_requests(1, settings))

    async def run() -> None:
        async with open_agent(settings, budget) as agent:
            _print_result(await _turn(agent, thread_id, question), budget)
        typer.echo(f'Continue this conversation with: techdesk ask --thread {thread_id} "..."')

    _run_agent(run)


@app.command()
def chat(thread: ThreadOpt = None, yes: YesOpt = False) -> None:
    """Multi-turn chat (UC-05, UC-06). Type 'exit' to quit; resume later with --thread."""
    settings = get_settings()
    _confirm_budget(settings, "per question", yes)
    thread_id = thread or uuid.uuid4().hex[:8]
    budget = RequestBudget(estimate_requests(1, settings))

    async def run() -> None:
        async with open_agent(settings, budget) as agent:
            typer.echo(f"TechDesk chat · thread {thread_id} · 'exit' to quit")
            while True:
                try:
                    question = typer.prompt("\nyou", prompt_suffix="> ")
                except (EOFError, KeyboardInterrupt, typer.Abort):
                    break
                if question.strip().lower() in {"exit", "quit"}:
                    break
                budget.reset()
                _print_result(await _turn(agent, thread_id, question), budget)
        typer.echo(f"Bye. Resume with: techdesk chat --thread {thread_id}")

    _run_agent(run)
