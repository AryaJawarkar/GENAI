"""SQLite ticket store (TC-TKT-01…04)."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import ValidationError

from techdesk.tools.tickets import CreateTicketInput, TicketStore


def make(**changes: object) -> CreateTicketInput:
    data: dict[str, object] = {
        "title": "E42 persists after firmware update",
        "description": "Board K1 rev B, SDK 2.1. Ran kestrel-fw update --npu, E42 again.",
        "severity": "high",
        "cited_sources": ["support/runbook-e42-npu-firmware.md § Steps"],
    }
    return CreateTicketInput.model_validate(data | changes)


@pytest.fixture
def tickets(tmp_path: Path) -> TicketStore:
    return TicketStore(tmp_path / "db" / "tickets.sqlite")


def test_create_returns_id_and_row_exists(tickets: TicketStore) -> None:  # TC-TKT-01
    ticket = tickets.create(make())
    assert ticket.ticket_id == "TD-0001"
    assert ticket.status == "open"
    with closing(sqlite3.connect(tickets.path)) as conn, conn:
        row = conn.execute("SELECT title, severity FROM tickets").fetchone()
    assert row == ("E42 persists after firmware update", "high")


def test_ids_increase(tickets: TicketStore) -> None:  # TC-TKT-02
    assert [tickets.create(make()).ticket_id for _ in range(3)] == [
        "TD-0001",
        "TD-0002",
        "TD-0003",
    ]
    assert tickets.count() == 3


@pytest.mark.parametrize(
    "changes",
    [
        {"severity": "urgent"},
        {"title": ""},
        {"title": "    "},  # whitespace is stripped first, then too short
        {"description": "short"},
        {"cited_sources": ["x"] * 11},
        {"cited_sources": [""]},
        {"unexpected": 1},
    ],
)
def test_invalid_input_writes_nothing(tickets: TicketStore, changes) -> None:  # TC-TKT-03
    with pytest.raises(ValidationError):
        tickets.create(make(**changes))
    assert not tickets.path.exists() or tickets.count() == 0


def test_lookup_found_and_not_found(tickets: TicketStore) -> None:  # TC-TKT-04
    created = tickets.create(make())
    found = tickets.lookup(created.ticket_id)
    assert found.found and found.ticket == created
    assert found.message == "TD-0001 is open."
    missing = tickets.lookup("TD-9999")
    assert not missing.found and missing.ticket is None
    assert "No ticket" in missing.message


def test_sql_injection_is_stored_as_text(tickets: TicketStore) -> None:
    evil = "x'); DROP TABLE tickets; --"
    ticket = tickets.create(make(title=evil))
    assert tickets.get(ticket.ticket_id).title == evil  # type: ignore[union-attr]
    assert tickets.count() == 1
    assert tickets.get("TD-0001' OR '1'='1") is None


def test_persists_across_instances_and_is_lazy(tmp_path: Path) -> None:
    path = tmp_path / "t.sqlite"
    first = TicketStore(path)
    assert not path.exists()  # constructing creates nothing (NFR-6)
    first.create(make())
    second = TicketStore(path)
    assert second.lookup("TD-0001").found
    assert second.create(make()).ticket_id == "TD-0002"


def test_ids_are_never_reused(tickets: TicketStore) -> None:
    tickets.create(make())
    tickets.create(make())
    with closing(sqlite3.connect(tickets.path)) as conn, conn:
        conn.execute("DELETE FROM tickets WHERE ticket_id = 'TD-0002'")
    assert tickets.create(make()).ticket_id == "TD-0003"  # AUTOINCREMENT
