"""Data models shared by ingestion and retrieval."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DocType = Literal["datasheet", "guide", "runbook", "release_notes", "faq"]
Product = Literal["kestrel-k1", "kestrel-sdk"]

ALL_VERSIONS = "all"
"""A document whose ``versions`` contains this applies to every version."""


class DocMeta(BaseModel):
    """Front-matter of a document. Unknown keys are rejected so typos are caught."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    title: str = Field(min_length=1)
    product: Product
    versions: list[str] = Field(min_length=1)
    doc_type: DocType


class Document(BaseModel):
    """One markdown file: its relative path, metadata and body (front-matter removed)."""

    model_config = ConfigDict(frozen=True)

    # posix path relative to the docs folder, e.g. "k1-datasheet.md"
    source: str = Field(min_length=1)
    meta: DocMeta
    body: str
    content_hash: str  # sha256 of the raw file, used to skip unchanged files on re-ingest


class Chunk(BaseModel):
    """A piece of a document that gets embedded and stored."""

    model_config = ConfigDict(frozen=True)

    id: str  # deterministic uuid5 (FR-3)
    strategy: str  # chunker name, e.g. "heading"
    source: str
    section: str  # human-readable heading path of the first section, e.g. "Power › Input"
    section_ids: list[str] = Field(min_length=1)  # every section this chunk touches
    index: int = Field(ge=0)  # position of the chunk within the document
    text: str = Field(min_length=1)  # what gets embedded
    context: str = Field(min_length=1)  # what the LLM sees (same as text, or the parent section)
    meta: DocMeta
