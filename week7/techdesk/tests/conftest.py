"""Shared pytest fixtures.

Key rule (NFR-1): tests never reach the internet, so they can never spend Groq
requests. The autouse ``_block_network`` fixture fails any test that opens a
non-loopback connection, unless the test is marked ``@pytest.mark.network``.
"""

import shutil
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from techdesk.config import Settings
from techdesk.retrieval.embedder import FakeEmbedder
from techdesk.retrieval.store import VectorStore

_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


class NetworkBlockedError(RuntimeError):
    """Raised when a test tries to reach the network."""


def _is_local(address: Any) -> bool:
    if isinstance(address, (str, bytes)):  # AF_UNIX socket path
        return True
    if isinstance(address, tuple) and address:
        return str(address[0]) in _LOOPBACK
    return False


@pytest.fixture(autouse=True)
def _block_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("network"):
        return
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def guarded_connect(self: socket.socket, address: Any) -> None:
        if not _is_local(address):
            raise NetworkBlockedError(f"network access blocked in tests: {address!r}")
        real_connect(self, address)

    def guarded_connect_ex(self: socket.socket, address: Any) -> int:
        if not _is_local(address):
            raise NetworkBlockedError(f"network access blocked in tests: {address!r}")
        return real_connect_ex(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Remove any real keys / TECHDESK_* overrides from the environment."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    for name in list(__import__("os").environ):
        if name.startswith("TECHDESK_"):
            monkeypatch.delenv(name, raising=False)
    yield


FIXTURE_DOCS = Path(__file__).parent / "fixtures" / "docs"
REAL_DOCS = Path(__file__).parents[1] / "data" / "docs"


@pytest.fixture
def fixture_docs(tmp_path: Path) -> Path:
    """A writable copy of the small fixture corpus (tests may edit or delete files)."""
    target = tmp_path / "docs"
    shutil.copytree(FIXTURE_DOCS, target)
    return target


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder(dim=384)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[VectorStore]:
    """Embedded on-disk Qdrant in tmp_path with the collection created."""
    vs = VectorStore.open_local(tmp_path / "qdrant", "test_docs", 384)
    vs.ensure_collection()
    yield vs
    vs.close()


@pytest.fixture
def settings(tmp_path: Path, clean_env: None) -> Settings:
    """Settings isolated from real .env files, with every path inside ``tmp_path``."""
    return Settings(
        _env_file=None,  # pydantic-settings init-only option: skip real .env files
        docs_dir=tmp_path / "docs",
        qdrant_path=tmp_path / "qdrant",
        tickets_db=tmp_path / "tickets.sqlite",
        checkpoints_db=tmp_path / "checkpoints.sqlite",
        traces_dir=tmp_path / "traces",
        logs_dir=tmp_path / "logs",
        model_cache_dir=tmp_path / "models",
    )
