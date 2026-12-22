"""search_docs tool (FR-5, FR-6, FR-8, UC-01…03).

A typed wrapper around the Phase 3 retrieval pipeline. It returns structured results,
each with a citation the answer must reuse (FR-17), and keeps the total text within
``max_context_tokens``.

"No relevant documentation" (FR-6) is reported when nothing is retrieved, or when the
pipeline's calibrated score floor removes everything. Phase 2 showed scores cannot
reliably separate answerable from unanswerable questions, so the answer step's
grounding check does the real refusing.
"""

from collections.abc import Callable
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from techdesk.ingest.models import DocType, Product
from techdesk.retrieval.pipeline import Retriever, assemble_context
from techdesk.retrieval.store import SearchFilters

NO_RESULTS = "No relevant documentation found."

Query = Annotated[
    str,
    Field(
        min_length=1,
        max_length=500,
        description="A standalone search query (resolve follow-ups like 'and in low-power "
        "mode?' into a full question first).",
    ),
]
TopK = Annotated[int, Field(ge=1, le=10, description="How many chunks to return (1-10).")]
Version = Annotated[
    str | None,
    Field(
        pattern=r"^\d+\.\d+$",
        description="Kestrel SDK version, e.g. '2.1' or '1.4'. Only docs for that version (or "
        "for all versions) are returned. Leave empty if the user didn't say.",
    ),
]
ProductFilter = Annotated[
    Product | None, Field(description="Restrict to 'kestrel-k1' (board) or 'kestrel-sdk'.")
]
DocTypeFilter = Annotated[DocType | None, Field(description="Restrict to one document type.")]


class SearchDocsInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: Query
    top_k: TopK = 5
    product: ProductFilter = None
    version: Version = None
    doc_type: DocTypeFilter = None

    def filters(self) -> SearchFilters:
        return SearchFilters(product=self.product, version=self.version, doc_type=self.doc_type)


class DocResult(BaseModel):
    citation: str = Field(description="Cite exactly this string, e.g. 'faq.md § Power'.")
    source: str
    section: str
    score: float
    text: str


class SearchDocsResult(BaseModel):
    query: str
    found: bool
    results: list[DocResult]
    message: str


class DocsSearcher:
    """Holds the retriever. It is built on first use, so starting the MCP server and
    listing tools never loads a model (NFR-6)."""

    def __init__(self, retriever_factory: Callable[[], Retriever], max_context_tokens: int) -> None:
        self._factory = retriever_factory
        self._retriever: Retriever | None = None
        self.max_context_tokens = max_context_tokens

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = self._factory()
        return self._retriever

    def search(self, request: SearchDocsInput) -> SearchDocsResult:
        hits = self.retriever.retrieve(request.query, request.top_k, request.filters())
        context = assemble_context(hits, self.max_context_tokens)
        results = [
            DocResult(
                citation=h.citation,
                source=h.source,
                section=h.section,
                score=round(h.score, 4),
                text=h.context,
            )
            for h in context.hits
        ]
        if not results:
            return SearchDocsResult(
                query=request.query, found=False, results=[], message=NO_RESULTS
            )
        return SearchDocsResult(
            query=request.query,
            found=True,
            results=results,
            message=f"{len(results)} result(s). Answer only from these and cite them.",
        )
