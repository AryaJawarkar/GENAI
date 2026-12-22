"""create_ticket / get_ticket_status tools backed by SQLite (FR-10, FR-11, UC-07, UC-08).

``create_ticket`` is the **only** tool with a side effect. In the agent it runs only
after a human approves (Phase 5, ``interrupt``). Over MCP it is marked
``destructiveHint=False, readOnlyHint=False``, so MCP hosts such as Claude Desktop ask
the user before calling it.

Storage: one SQLite file. Each call opens and closes its own connection, so there is
no shared connection between threads, and IDs come from an ``AUTOINCREMENT`` key, so a
number is never reused. All SQL is parameterised.
"""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Severity = Literal["low", "medium", "high", "critical"]
TicketState = Literal["open", "in_progress", "resolved", "closed"]
TICKET_ID_PATTERN = r"^TD-\d{4,}$"

Title = Annotated[
    str, Field(min_length=5, max_length=120, description="Short summary of the problem.")
]
Description = Annotated[
    str,
    Field(
        min_length=10,
        max_length=4000,
        description="What happened, the board/SDK versions, and the steps already tried.",
    ),
]
SeverityField = Annotated[
    Severity,
    Field(description="low | medium | high | critical (critical = hardware damage risk)."),
]
CitedSources = Annotated[
    list[Annotated[str, Field(min_length=1, max_length=200)]],
    Field(max_length=10, description="Citations of the docs already checked, from search_docs."),
]
TicketId = Annotated[
    str, Field(pattern=TICKET_ID_PATTERN, description="A ticket id like 'TD-0003'.")
]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id     TEXT UNIQUE,
    title         TEXT NOT NULL,
    description   TEXT NOT NULL,
    severity      TEXT NOT NULL CHECK (severity IN ('low', 'medium', 'high', 'critical')),
    status        TEXT NOT NULL DEFAULT 'open',
    cited_sources TEXT NOT NULL DEFAULT '[]',
    created_at    TEXT NOT NULL
)
"""


class CreateTicketInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: Title
    description: Description
    severity: SeverityField
    cited_sources: CitedSources = []


class Ticket(BaseModel):
    ticket_id: str
    title: str
    description: str
    severity: Severity
    status: TicketState
    cited_sources: list[str]
    created_at: str


class TicketLookup(BaseModel):
    ticket_id: str
    found: bool
    ticket: Ticket | None = None
    message: str


class TicketStore:
    def __init__(self, path: Path) -> None:
        self.path = path  # nothing is opened or created until first use (NFR-6)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute(_SCHEMA)
            with conn:  # one transaction: commit on success, roll back on error
                yield conn
        finally:
            conn.close()

    def create(self, request: CreateTicketInput) -> Ticket:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO tickets (title, description, severity, cited_sources, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    request.title,
                    request.description,
                    request.severity,
                    json.dumps(request.cited_sources),
                    now,
                ),
            )
            ticket_id = f"TD-{cur.lastrowid:04d}"
            conn.execute(
                "UPDATE tickets SET ticket_id = ? WHERE id = ?", (ticket_id, cur.lastrowid)
            )
        return Ticket(
            ticket_id=ticket_id,
            title=request.title,
            description=request.description,
            severity=request.severity,
            status="open",
            cited_sources=request.cited_sources,
            created_at=now,
        )

    def get(self, ticket_id: str) -> Ticket | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
        if row is None:
            return None
        return Ticket(
            ticket_id=row["ticket_id"],
            title=row["title"],
            description=row["description"],
            severity=row["severity"],
            status=row["status"],
            cited_sources=json.loads(row["cited_sources"]),
            created_at=row["created_at"],
        )

    def lookup(self, ticket_id: str) -> TicketLookup:
        ticket = self.get(ticket_id)
        if ticket is None:
            return TicketLookup(
                ticket_id=ticket_id, found=False, message=f"No ticket with id {ticket_id}."
            )
        return TicketLookup(
            ticket_id=ticket_id,
            found=True,
            ticket=ticket,
            message=f"{ticket_id} is {ticket.status}.",
        )

    def count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0])
