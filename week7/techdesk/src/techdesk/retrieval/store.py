"""Qdrant wrapper: collection setup, idempotent upsert, delete by source, filtered search.

Points use a *named* dense vector (``"dense"``) and, when ``sparse=True``, a named BM25
sparse vector (``"bm25"``, with Qdrant's IDF modifier) next to it. Fusing the two ranked
lists is done by :mod:`techdesk.retrieval.pipeline`, not here.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from techdesk.ingest.models import ALL_VERSIONS, Chunk, DocMeta, DocType, Product
from techdesk.retrieval.sparse import SparseVector

DENSE = "dense"
SPARSE = "bm25"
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
        self,
        client: QdrantClient,
        collection: str,
        dim: int,
        *,
        payload_indexes: bool = True,
        sparse: bool = False,
    ) -> None:
        self.client = client
        self.collection = collection
        self.dim = dim
        self.sparse = sparse  # also store BM25 vectors (needed for sparse / hybrid search)
        # Payload indexes only exist on a Qdrant *server*. Embedded local mode ignores them
        # (filters still work, just unindexed), so local stores skip the requests.
        self.payload_indexes = payload_indexes

    @classmethod
    def open_local(cls, path: Path, collection: str, dim: int, *, sparse: bool = False) -> Self:
        """Embedded Qdrant on disk: no server needed (NFR-2)."""
        path.mkdir(parents=True, exist_ok=True)
        client = QdrantClient(path=str(path))
        return cls(client, collection, dim, payload_indexes=False, sparse=sparse)

    @classmethod
    def in_memory(cls, collection: str, dim: int, *, sparse: bool = False) -> Self:
        client = QdrantClient(location=":memory:")
        return cls(client, collection, dim, payload_indexes=False, sparse=sparse)

    # ------------------------------------------------------------ schema

    def verify(self) -> None:
        """Raise :class:`StoreError` unless the collection exists with the expected vectors.
        Call before searching, so a stale index fails with advice, not a Qdrant error."""
        if not self.client.collection_exists(self.collection):
            raise StoreError(f"collection {self.collection!r} does not exist; run techdesk ingest")
        info = self.client.get_collection(self.collection)
        vectors = info.config.params.vectors
        dense = vectors.get(DENSE) if isinstance(vectors, dict) else None
        has_sparse = SPARSE in (info.config.params.sparse_vectors or {})
        if dense is None or dense.size != self.dim or (self.sparse and not has_sparse):
            raise StoreError(
                f"collection {self.collection!r} has a different vector schema; "
                "drop it and re-ingest (techdesk ingest --rebuild)"
            )

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            self.verify()
        else:
            sparse_config = (
                {SPARSE: qm.SparseVectorParams(modifier=qm.Modifier.IDF)} if self.sparse else None
            )
            self.client.create_collection(
                self.collection,
                vectors_config={DENSE: qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE)},
                sparse_vectors_config=sparse_config,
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
        self,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        content_hash: str,
        sparse_vectors: Sequence[SparseVector] | None = None,
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        if self.sparse and (sparse_vectors is None or len(sparse_vectors) != len(chunks)):
            raise ValueError("this store keeps BM25 vectors: pass one sparse vector per chunk")
        points = []
        for i, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True)):
            named: dict[str, Any] = {DENSE: list(vector)}
            if self.sparse and sparse_vectors is not None:
                sv = sparse_vectors[i]
                named[SPARSE] = qm.SparseVector(indices=sv.indices, values=sv.values)
            points.append(
                qm.PointStruct(id=chunk.id, vector=named, payload=_payload(chunk, content_hash))
            )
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
        return self._query(list(query_vector), DENSE, top_k, filters)

    def search_sparse(
        self, query_vector: SparseVector, top_k: int, filters: SearchFilters | None = None
    ) -> list[SearchHit]:
        """BM25 search. Scores are unbounded BM25 values, only comparable within one query."""
        if not self.sparse:
            raise StoreError("this store was opened without BM25 vectors (sparse=False)")
        if not query_vector.indices:  # no known terms: Qdrant would match nothing anyway
            return []
        query = qm.SparseVector(indices=query_vector.indices, values=query_vector.values)
        return self._query(query, SPARSE, top_k, filters)

    def _query(
        self,
        query: list[float] | qm.SparseVector,
        using: str,
        top_k: int,
        filters: SearchFilters | None,
    ) -> list[SearchHit]:
        response = self.client.query_points(
            self.collection,
            query=query,
            using=using,
            query_filter=filters.to_qdrant() if filters else None,
            limit=top_k,
            with_payload=True,
        )
        return [_hit(p) for p in response.points]

    def close(self) -> None:
        self.client.close()
