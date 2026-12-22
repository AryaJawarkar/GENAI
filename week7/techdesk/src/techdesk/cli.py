"""The ``techdesk`` command-line interface.

Commands so far: info, ingest, search. Later phases add ask, chat, tickets, eval,
experiment, stats, golden and mcp.
"""

from pathlib import Path
from typing import Annotated

import typer

from techdesk import __version__
from techdesk.config import get_settings
from techdesk.ingest.chunkers import CHUNKERS, DEFAULT_CHUNKER, get_chunker
from techdesk.ingest.loader import DocumentError
from techdesk.ingest.pipeline import ingest_folder
from techdesk.retrieval import open_store, real_embedder
from techdesk.retrieval.store import SearchFilters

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
) -> None:
    """Chunk, embed and store the docs. Safe to re-run (unchanged files are skipped)."""
    settings = get_settings()
    folder = docs_dir or settings.docs_dir
    names = sorted(CHUNKERS) if all_chunkers else [chunker]
    embedder = real_embedder(settings)  # local model, 0 LLM calls
    for name in names:
        store = open_store(settings, name)
        try:
            report = ingest_folder(folder, get_chunker(name), embedder, store)
        except (DocumentError, ValueError) as exc:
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
) -> None:
    """Debug retrieval: show the top chunks for a query (no LLM)."""
    settings = get_settings()
    store = open_store(settings, chunker)
    try:
        vector = real_embedder(settings).embed_query(query)
        hits = store.search(vector, top_k, SearchFilters(version=version))
    finally:
        store.close()
    for rank, hit in enumerate(hits, 1):
        preview = hit.text.replace("\n", " ")[:160]
        typer.echo(f"{rank}. {hit.score:.3f}  {hit.citation}\n   {preview}")
