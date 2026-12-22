"""The ``techdesk`` command-line interface.

Phase 0 only has ``info``. Later phases add ingest, ask, chat, tickets, eval,
experiment, stats, golden and mcp.
"""

import typer

from techdesk import __version__
from techdesk.config import get_settings

app = typer.Typer(help="TechDesk: engineering-support agent.", no_args_is_help=True)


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
