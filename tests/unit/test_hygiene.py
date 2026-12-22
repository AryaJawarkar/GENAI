"""Project-wide hygiene checks (TC-CFG-02 and the test-suite guarantees)."""

import importlib
import pkgutil
import socket
from pathlib import Path

import pytest

import techdesk
from tests.conftest import NetworkBlockedError


def _all_modules() -> list[str]:
    return [m.name for m in pkgutil.walk_packages(techdesk.__path__, prefix="techdesk.")]


def test_every_module_imports_without_side_effects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NFR-6: importing any module writes no files (and the network guard forbids connections)."""
    monkeypatch.chdir(tmp_path)
    modules = _all_modules()
    assert "techdesk.config" in modules
    assert "techdesk.cli" in modules
    for name in modules:
        importlib.import_module(name)
    assert list(tmp_path.iterdir()) == []


def test_network_guard_blocks_internet() -> None:
    """The autouse guard is what keeps the test suite at 0 LLM requests (NFR-1)."""
    with (
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s,
        pytest.raises(NetworkBlockedError),
    ):
        s.connect(("93.184.216.34", 443))


def test_network_guard_allows_loopback() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
            client.connect(("127.0.0.1", port))
