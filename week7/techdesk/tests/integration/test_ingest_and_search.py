"""Ingest → Qdrant → search, with the fake embedder (TC-ING-07…10, TC-RET-01…03, 05, 06)."""

import gc
from pathlib import Path

import pytest

from techdesk.ingest.chunkers import CHUNKERS, HeadingChunker
from techdesk.ingest.loader import DocumentError
from techdesk.ingest.pipeline import ingest_folder
from techdesk.retrieval.embedder import FakeEmbedder
from techdesk.retrieval.store import INDEXED_FIELDS, SearchFilters, StoreError, VectorStore


def _ingest(docs: Path, embedder: FakeEmbedder, store: VectorStore) -> str:
    return ingest_folder(docs, HeadingChunker(), embedder, store).summary()


def test_first_ingest_adds_everything(fixture_docs, fake_embedder, store) -> None:
    report = ingest_folder(fixture_docs, HeadingChunker(), fake_embedder, store)
    assert report.files == 3
    assert len(report.added) == 3
    assert report.chunks_written == report.total_points == store.count() > 0
    assert "3 added" in report.summary()


def test_reingest_is_idempotent(fixture_docs, fake_embedder, store) -> None:  # TC-ING-07
    first = ingest_folder(fixture_docs, HeadingChunker(), fake_embedder, store)
    second = ingest_folder(fixture_docs, HeadingChunker(), fake_embedder, store)
    assert second.total_points == first.total_points
    assert len(second.unchanged) == 3
    assert second.chunks_written == 0  # nothing re-embedded


def test_changed_file_replaces_its_chunks(fixture_docs, fake_embedder, store) -> None:  # ING-08
    ingest_folder(fixture_docs, HeadingChunker(), fake_embedder, store)
    path = fixture_docs / "widget-sdk-v2.md"
    path.write_text(path.read_text().replace("The old enable call was removed.", "Zebra fact."))
    report = ingest_folder(fixture_docs, HeadingChunker(), fake_embedder, store)
    assert report.updated == ["widget-sdk-v2.md"]
    texts = [h.text for h in store.search(fake_embedder.embed_query("zebra"), 50)]
    assert any("Zebra fact." in t for t in texts)
    assert not any("old enable call was removed" in t for t in texts)


def test_deleted_file_is_removed(fixture_docs, fake_embedder, store) -> None:  # TC-ING-09
    ingest_folder(fixture_docs, HeadingChunker(), fake_embedder, store)
    (fixture_docs / "widget-sdk-v1.md").unlink()
    report = ingest_folder(fixture_docs, HeadingChunker(), fake_embedder, store)
    assert report.removed == ["widget-sdk-v1.md"]
    assert "widget-sdk-v1.md" not in store.source_hashes()


def test_invalid_file_means_nothing_is_written(fixture_docs, fake_embedder, store) -> None:
    (fixture_docs / "broken.md").write_text("no front-matter here")
    with pytest.raises(DocumentError, match=r"broken\.md"):
        ingest_folder(fixture_docs, HeadingChunker(), fake_embedder, store)
    assert store.count() == 0  # TC-ING-02


def test_state_survives_reopening_the_store(fixture_docs, fake_embedder, tmp_path) -> None:
    path = tmp_path / "persist"
    first = VectorStore.open_local(path, "c", 384)
    ingest_folder(fixture_docs, HeadingChunker(), fake_embedder, first)
    count = first.count()
    first.close()
    second = VectorStore.open_local(path, "c", 384)
    report = ingest_folder(fixture_docs, HeadingChunker(), fake_embedder, second)
    assert len(report.unchanged) == 3
    assert second.count() == count
    second.close()


def test_payload_indexes_created_for_server_mode(monkeypatch) -> None:  # TC-ING-10
    from qdrant_client import QdrantClient

    client = QdrantClient(location=":memory:")
    calls: list[str] = []

    def record(collection_name, field_name, **kwargs):  # record the request only
        calls.append(field_name)

    monkeypatch.setattr(client, "create_payload_index", record)
    VectorStore(client, "c", 384, payload_indexes=True).ensure_collection()
    client.close()
    assert calls == list(INDEXED_FIELDS)


def test_local_mode_skips_payload_indexes(store) -> None:
    assert store.payload_indexes is False  # local Qdrant ignores them; filters still work


# Upstream qdrant-client bug: local-mode delete_collection() drops the collection object
# without closing its SQLite connection, so GC later emits a ResourceWarning. Our code
# closes everything it owns; silence only this warning, only in this test.
@pytest.mark.filterwarnings("ignore:unclosed database:ResourceWarning")
def test_wrong_vector_size_is_rejected(tmp_path) -> None:
    a = VectorStore.open_local(tmp_path / "q", "c", 384)
    a.ensure_collection()
    a.close()
    b = VectorStore.open_local(tmp_path / "q", "c", 128)
    with pytest.raises(StoreError, match="different vector schema"):
        b.ensure_collection()
    b.drop()
    b.ensure_collection()  # after dropping, the new schema is accepted
    b.close()
    gc.collect()  # free the leaked connection here, inside this test's warning filter


def test_upsert_rejects_mismatched_lengths(store) -> None:
    with pytest.raises(ValueError, match="2 chunks but 1 vectors"):
        store.upsert([object(), object()], [[0.0]], "h")


# ------------------------------------------------------------- search


def test_exact_text_ranks_first(fixture_docs, fake_embedder, store) -> None:  # TC-RET-01
    ingest_folder(fixture_docs, HeadingChunker(), fake_embedder, store)
    target = next(
        h
        for h in store.search(fake_embedder.embed_query("x"), 50)
        if "absolute maximum is 5.5 V" in h.text
    )
    hits = store.search(fake_embedder.embed_query(target.text), 3)
    assert hits[0].chunk_id == target.chunk_id
    assert hits[0].score == pytest.approx(1.0, abs=1e-4)


def test_hits_carry_citations(fixture_docs, fake_embedder, store) -> None:  # TC-RET-05
    ingest_folder(fixture_docs, HeadingChunker(), fake_embedder, store)
    for hit in store.search(fake_embedder.embed_query("power input"), 5):
        assert hit.source and hit.section and hit.section_ids
        assert hit.citation == f"{hit.source} § {hit.section}"


def test_top_k_is_respected(fixture_docs, fake_embedder, store) -> None:  # TC-RET-06
    ingest_folder(fixture_docs, HeadingChunker(), fake_embedder, store)
    assert len(store.search(fake_embedder.embed_query("widget"), 2)) == 2


def test_version_filter_excludes_other_versions(fixture_docs, fake_embedder, store) -> None:
    ingest_folder(fixture_docs, HeadingChunker(), fake_embedder, store)  # TC-RET-02
    query = fake_embedder.embed_query("how do I enable the accelerator")
    hits = store.search(query, 10, SearchFilters(version="2.0"))
    sources = {h.source for h in hits}
    assert "widget-sdk-v2.md" in sources
    assert "widget-sdk-v1.md" not in sources
    assert "widget-datasheet.md" in sources  # versions: [all] always matches


def test_doc_type_and_product_filters(fixture_docs, fake_embedder, store) -> None:
    ingest_folder(fixture_docs, HeadingChunker(), fake_embedder, store)
    query = fake_embedder.embed_query("widget")
    assert {h.meta.doc_type for h in store.search(query, 20, SearchFilters(doc_type="guide"))} == {
        "guide"
    }
    k1_only = SearchFilters(product="kestrel-k1")
    assert {h.meta.product for h in store.search(query, 20, k1_only)} == {"kestrel-k1"}


def test_filter_matching_nothing_returns_empty(fixture_docs, fake_embedder, store) -> None:
    ingest_folder(fixture_docs, HeadingChunker(), fake_embedder, store)  # TC-RET-03
    hits = store.search(
        fake_embedder.embed_query("x"), 5, SearchFilters(version="9.9", doc_type="faq")
    )
    assert hits == []


def test_empty_filters_mean_no_filter() -> None:
    assert SearchFilters().to_qdrant() is None


@pytest.mark.parametrize("name", sorted(CHUNKERS))
def test_every_strategy_ingests_real_corpus(name, fake_embedder, tmp_path) -> None:
    from techdesk.ingest.chunkers import get_chunker
    from tests.conftest import REAL_DOCS

    vs = VectorStore.open_local(tmp_path / "q", f"real_{name}", 384)
    report = ingest_folder(REAL_DOCS, get_chunker(name), fake_embedder, vs)
    assert report.files >= 15
    assert vs.count() == report.chunks_written
    vs.close()
