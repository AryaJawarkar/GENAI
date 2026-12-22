"""Ingest a docs folder into the vector store, idempotently (UC-12, FR-1…4).

For each file, compared with what the store already has:
- unchanged (same sha256): skipped, so nothing is re-embedded
- new or changed: old chunks deleted, new chunks embedded and upserted
- deleted from the folder: its chunks are removed

Every file is validated first, so one bad file means nothing is written.
"""

from dataclasses import dataclass, field
from pathlib import Path

from techdesk.ingest.chunkers import Chunker
from techdesk.ingest.loader import load_folder
from techdesk.retrieval.embedder import Embedder
from techdesk.retrieval.store import VectorStore


@dataclass
class IngestReport:
    strategy: str
    files: int = 0
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    chunks_written: int = 0
    total_points: int = 0

    def summary(self) -> str:
        return (
            f"[{self.strategy}] {self.files} files: {len(self.added)} added, "
            f"{len(self.updated)} updated, {len(self.unchanged)} unchanged, "
            f"{len(self.removed)} removed · {self.chunks_written} chunks written · "
            f"{self.total_points} points in store"
        )


def ingest_folder(
    docs_dir: Path, chunker: Chunker, embedder: Embedder, store: VectorStore
) -> IngestReport:
    docs = load_folder(docs_dir)  # raises before any write if a file is invalid
    store.ensure_collection()
    stored = store.source_hashes()
    report = IngestReport(strategy=chunker.name, files=len(docs))

    for doc in docs:
        previous = stored.get(doc.source)
        if previous == doc.content_hash:
            report.unchanged.append(doc.source)
            continue
        chunks = chunker.chunk(doc)
        vectors = embedder.embed_documents([c.text for c in chunks])
        store.delete_source(doc.source)
        store.upsert(chunks, vectors, doc.content_hash)
        report.chunks_written += len(chunks)
        (report.added if previous is None else report.updated).append(doc.source)

    current = {d.source for d in docs}
    for source in sorted(set(stored) - current):
        store.delete_source(source)
        report.removed.append(source)

    report.total_points = store.count()
    return report
