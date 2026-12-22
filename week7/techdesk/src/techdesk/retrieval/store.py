"""Qdrant wrapper: collection setup, idempotent upsert, delete by source, filtered search.

Points use a *named* dense vector (``"dense"``) so Phase 3 can add a sparse BM25
vector next to it without changing callers.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from techdesk.ingest.models import ALL_VERSIONS, Chunk, DocMeta, DocType, Product

DENSE = "dense"
INDEXED_FIELDS = ("source", "product", "versions", "doc_type", "strategy")
_BATCH = 128


class SearchFilters(BaseModel):
    """Optional metadata filters (UC-02). ``version`` also matches docs marked ``all``."""

    model_config = ConfigDict(frozen=True)

    product: Product | None = None
    version: str | None = None
    doc_type: DocType | None = None

    def to_qdrant(self) -> qm.Filter | None:
        must: list[qm.Condition] = []
        if self.product:
            must.append(qm.FieldCondition(key="product", match=qm.MatchValue(value=self.product)))
        if self.version:
            any_of = [self.version, ALL_VERSIONS]
            must.append(qm.FieldCondition(key="versions", match=qm.MatchAny(any=any_of)))
        if self.doc_type:
            must.append(qm.FieldCondition(key="doc_type", match=qm.MatchValue(value=self.doc_type)))
        return qm.Filter(must=must) if must else None


class SearchHit(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    score: float
    text: str
    context: str
    source: str
    section: str
    section_ids: list[str]
    meta: DocMeta

    @property
    def citation(self) -> str:
        return f"{self.source} § {self.section}"


class StoreError(RuntimeError):
    """The collection exists but does not match the expected schema."""


def _payload(chunk: Chunk, content_hash: str) -> dict[str, Any]:
    return {
        "text": chunk.text,
        "context": chunk.context,
        "source": chunk.source,
        "section": chunk.section,
        "section_ids": chunk.section_ids,
        "index": chunk.index,
        "strategy": chunk.strategy,
        "content_hash": content_hash,
        "title": chunk.meta.title,
        "product": chunk.meta.product,
        "versions": chunk.meta.versions,
        "doc_type": chunk.meta.doc_type,
    }


def _hit(point: qm.ScoredPoint) -> SearchHit:
    p = point.payload or {}
    meta = DocMeta(
        title=p["title"], product=p["product"], versions=p["versions"], doc_type=p["doc_type"]
    )
    return SearchHit(
        chunk_id=str(point.id),
        score=point.score,
        text=p["text"],
        context=p["context"],
        source=p["source"],
        section=p["section"],
        section_ids=p["section_ids"],
        meta=meta,
    )


class VectorStore:
    def __init__(
        self, client: QdrantClient, collection: str, dim: int, *, payload_indexes: bool = True
    ) -> None:
        self.client = client
        self.collection = collection
        self.dim = dim
        # Payload indexes only exist on a Qdrant *server*. Embedded local mode ignores them
        # (filters still work, just unindexed), so local stores skip the requests.
        self.payload_indexes = payload_indexes

    @classmethod
    def open_local(cls, path: Path, collection: str, dim: int) -> Self:
        """Embedded Qdrant on disk: no server needed (NFR-2)."""
        path.mkdir(parents=True, exist_ok=True)
        return cls(QdrantClient(path=str(path)), collection, dim, payload_indexes=False)

    @classmethod
    def in_memory(cls, collection: str, dim: int) -> Self:
        return cls(QdrantClient(location=":memory:"), collection, dim, payload_indexes=False)

    # ------------------------------------------------------------ schema

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            info = self.client.get_collection(self.collection)
            vectors = info.config.params.vectors
            dense = vectors.get(DENSE) if isinstance(vectors, dict) else None
            if dense is None or dense.size != self.dim:
                raise StoreError(
                    f"collection {self.collection!r} has a different vector schema; "
                    "drop it and re-ingest"
                )
        else:
            self.client.create_collection(
                self.collection,
                vectors_config={DENSE: qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE)},
            )
        if not self.payload_indexes:
            return
        for field in INDEXED_FIELDS:  # FR-4 (idempotent)
            self.client.create_payload_index(
                self.collection, field, field_schema=qm.PayloadSchemaType.KEYWORD
            )

    def drop(self) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)

    # ------------------------------------------------------------ writes

    def upsert(
        self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]], content_hash: str
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        points = [
            qm.PointStruct(id=c.id, vector={DENSE: list(v)}, payload=_payload(c, content_hash))
            for c, v in zip(chunks, vectors, strict=True)
        ]
        for start in range(0, len(points), _BATCH):
            self.client.upsert(self.collection, points=points[start : start + _BATCH])

    def delete_source(self, source: str) -> None:
        condition = qm.FieldCondition(key="source", match=qm.MatchValue(value=source))
        self.client.delete(
            self.collection,
            points_selector=qm.FilterSelector(filter=qm.Filter(must=[condition])),
        )

    # ------------------------------------------------------------ reads

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def source_hashes(self) -> dict[str, str]:
        """``{source: content_hash}`` for every document currently stored."""
        hashes: dict[str, str] = {}
        offset: Any = None
        while True:
            records, offset = self.client.scroll(
                self.collection,
                limit=256,
                offset=offset,
                with_payload=["source", "content_hash"],
                with_vectors=False,
            )
            for record in records:
                payload = record.payload or {}
                hashes[str(payload["source"])] = str(payload["content_hash"])
            if offset is None:
                return hashes

    def search(
        self, query_vector: Sequence[float], top_k: int, filters: SearchFilters | None = None
    ) -> list[SearchHit]:
        response = self.client.query_points(
            self.collection,
            query=list(query_vector),
            using=DENSE,
            query_filter=filters.to_qdrant() if filters else None,
            limit=top_k,
            with_payload=True,
        )
        return [_hit(p) for p in response.points]

    def close(self) -> None:
        self.client.close()
