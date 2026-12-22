"""Real-model smoke test (TC-RET-07). Marked slow: needs the cached MiniLM model.

Run with:  uv run pytest -m slow
"""

import pytest

from techdesk.config import PROJECT_ROOT
from techdesk.ingest.chunkers import HeadingChunker
from techdesk.ingest.pipeline import ingest_folder
from techdesk.retrieval.embedder import FastEmbedEmbedder
from techdesk.retrieval.store import SearchFilters, VectorStore
from tests.conftest import REAL_DOCS

pytestmark = [pytest.mark.slow, pytest.mark.network]  # first run downloads ~90 MB


@pytest.fixture(scope="module")
def real_store(tmp_path_factory: pytest.TempPathFactory):
    embedder = FastEmbedEmbedder(
        "sentence-transformers/all-MiniLM-L6-v2", 384, cache_dir=PROJECT_ROOT / ".cache" / "models"
    )
    store = VectorStore.open_local(tmp_path_factory.mktemp("q"), "real", 384)
    ingest_folder(REAL_DOCS, HeadingChunker(), embedder, store)
    yield embedder, store
    store.close()


@pytest.mark.parametrize(
    ("question", "filters", "expected_section"),
    [
        ("What is the max input voltage of the K1?", None, "k1-datasheet.md#power/input-voltage"),
        (
            "How do I enable the NPU?",
            SearchFilters(version="2.1"),
            "sdk-v2-getting-started.md#enabling-the-npu",
        ),
        (
            "How do I enable the NPU?",
            SearchFilters(version="1.4"),
            "sdk-v1-getting-started.md#enabling-the-npu",
        ),
        (
            "E42 still happens after updating the firmware",
            None,
            "runbook-e42-npu-firmware.md#if-e42-persists-after-the-update",
        ),
        (
            "can I connect a 5V sensor to GPIO",
            None,
            "faq.md#can-i-connect-5-v-sensors-to-the-gpio-pins",
        ),
    ],
)
def test_expected_section_in_top3(real_store, question, filters, expected_section) -> None:
    embedder, store = real_store
    hits = store.search(embedder.embed_query(question), 3, filters)
    found = [sid for h in hits for sid in h.section_ids]
    assert any(sid.endswith(expected_section) for sid in found), found
