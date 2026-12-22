"""Chunking strategies (FR-2, FR-7a).

All strategies share one parsing step:

    markdown body → sections (by heading) → blocks (paragraph / table / code / heading)
                  → units (sentences, table pieces, whole code blocks)

Rules every strategy keeps (TC-CHK-02):
- a table is never split mid-row; when a table is too big it is split *between* rows
  and every piece repeats the header row;
- a fenced code block is never split, even if it is bigger than the size cap.

Strategies:
- ``fixed256`` / ``fixed512``: ignore headings, pack units up to N tokens (baseline).
- ``heading``: never cross a heading; prefix each chunk with "doc title › section path".
- ``parent``: index small child chunks, but give the LLM the whole parent section.

Token counts are a cheap approximation (words + punctuation). The embedding model
(all-MiniLM-L6-v2) truncates input at 256 word-piece tokens, which is why the default
``heading`` cap is 180: real word-piece counts run higher than this approximation.
"""

import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from techdesk.ingest.models import Chunk, Document

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'(\[])")
_CHUNK_NAMESPACE = uuid.UUID("6f1c7a52-3d7e-4f0e-9a51-2b8d2c6a9e11")

BlockKind = Literal["text", "table", "code", "heading"]
PATH_SEP = " › "


def count_tokens(text: str) -> int:
    """Approximate token count: words and punctuation marks."""
    return len(_TOKEN_RE.findall(text))


def slugify(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return slug or "section"


# ----------------------------------------------------------------- parsing


@dataclass(frozen=True)
class Block:
    kind: BlockKind
    text: str


@dataclass(frozen=True)
class Section:
    path: tuple[str, ...]  # heading titles below the document title (H1)
    section_id: str  # "<source>#<slug>/<slug>", or "<source>#intro" before the first H2
    heading: str | None  # the original heading line
    blocks: tuple[Block, ...]

    @property
    def display_path(self) -> str:
        return PATH_SEP.join(self.path) if self.path else "Introduction"


def split_blocks(lines: Sequence[str]) -> list[Block]:
    """Group raw lines into paragraphs, tables and fenced code blocks."""
    blocks: list[Block] = []
    para: list[str] = []
    i = 0

    def flush_para() -> None:
        if para:
            blocks.append(Block("text", "\n".join(para).strip()))
            para.clear()

    while i < len(lines):
        line = lines[i]
        fence = _FENCE_RE.match(line)
        if fence:
            flush_para()
            marker = fence.group(1)
            code = [line]
            i += 1
            while i < len(lines):
                code.append(lines[i])
                if lines[i].strip().startswith(marker):
                    break
                i += 1
            blocks.append(Block("code", "\n".join(code)))
            i += 1
            continue
        if line.lstrip().startswith("|"):
            flush_para()
            table = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                table.append(lines[i].rstrip())
                i += 1
            blocks.append(Block("table", "\n".join(table)))
            continue
        if not line.strip():
            flush_para()
        else:
            para.append(line.rstrip())
        i += 1
    flush_para()
    return [b for b in blocks if b.text.strip()]


def parse_sections(doc: Document) -> list[Section]:
    """Split a document body into sections by heading (headings inside code are ignored)."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    heading: str | None = None
    body: list[str] = []
    in_code = False

    def close() -> None:
        titles = tuple(t for level, t in stack if level > 1)
        sid = "/".join(slugify(t) for t in titles) if titles else "intro"
        sections.append(Section(titles, f"{doc.source}#{sid}", heading, tuple(split_blocks(body))))

    for line in doc.body.splitlines():
        if _FENCE_RE.match(line):
            in_code = not in_code
        match = None if in_code else _HEADING_RE.match(line)
        if match:
            if body or heading is not None:
                close()
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, match.group(2).strip()))
            heading, body = line.strip(), []
        else:
            body.append(line)
    close()
    return [s for s in sections if s.blocks or s.heading is not None]


# ----------------------------------------------------------------- units


@dataclass(frozen=True)
class Unit:
    """The smallest piece the packer moves around."""

    kind: BlockKind
    text: str
    tokens: int
    block_id: int  # units from the same block are joined with a space, others with a blank line
    section: Section


def _split_text(text: str, max_tokens: int) -> list[str]:
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    pieces: list[str] = []
    for sentence in sentences:
        if count_tokens(sentence) <= max_tokens:
            pieces.append(sentence)
            continue
        words = sentence.split()  # very long sentence: hard-wrap by words
        current: list[str] = []
        for word in words:
            if current and count_tokens(" ".join([*current, word])) > max_tokens:
                pieces.append(" ".join(current))
                current = []
            current.append(word)
        if current:
            pieces.append(" ".join(current))
    return pieces


def _split_table(text: str, max_tokens: int) -> list[str]:
    rows = text.splitlines()
    header: list[str] = []
    if len(rows) >= 2 and _TABLE_SEP_RE.match(rows[1]):
        header, rows = rows[:2], rows[2:]
    pieces: list[str] = []
    current: list[str] = []
    for row in rows:
        candidate = "\n".join([*header, *current, row])
        if current and count_tokens(candidate) > max_tokens:
            pieces.append("\n".join([*header, *current]))
            current = []
        current.append(row)
    if current or not pieces:
        pieces.append("\n".join([*header, *current]))
    return pieces


def section_units(
    section: Section, max_tokens: int, start_block_id: int, *, include_heading: bool
) -> list[Unit]:
    units: list[Unit] = []
    block_id = start_block_id
    blocks: list[Block] = list(section.blocks)
    if include_heading and section.heading:
        blocks.insert(0, Block("heading", section.heading))
    # Block ids are contiguous, so ids used here never exceed start_block_id + len(units) - 1.
    for block in blocks:
        if block.kind == "text":  # sentences of one paragraph share a block id
            for part in _split_text(block.text, max_tokens):
                units.append(Unit("text", part, count_tokens(part), block_id, section))
            block_id += 1
            continue
        # table pieces (each repeats the header) and code/heading blocks: one id per piece
        parts = _split_table(block.text, max_tokens) if block.kind == "table" else [block.text]
        for part in parts:
            units.append(Unit(block.kind, part, count_tokens(part), block_id, section))
            block_id += 1
    return units


def pack(units: Sequence[Unit], max_tokens: int, overlap_tokens: int) -> list[list[Unit]]:
    """Greedy packing up to ``max_tokens``; carry trailing sentences as overlap."""
    groups: list[list[Unit]] = []
    current: list[Unit] = []
    size = 0
    for unit in units:
        if current and size + unit.tokens > max_tokens:
            groups.append(current)
            carry: list[Unit] = []
            carried = 0
            for prev in reversed(current):
                if prev.kind != "text" or carried + prev.tokens > overlap_tokens:
                    break
                carry.insert(0, prev)
                carried += prev.tokens
            current, size = carry, carried
            if size + unit.tokens > max_tokens:
                current, size = [], 0
        current.append(unit)
        size += unit.tokens
    if current:
        groups.append(current)
    return groups


def render(units: Sequence[Unit]) -> str:
    out = ""
    previous: Unit | None = None
    for unit in units:
        if previous is None:
            out = unit.text
        elif previous.block_id == unit.block_id:
            out += " " + unit.text
        else:
            out += "\n\n" + unit.text
        previous = unit
    return out.strip()


def _section_text(section: Section) -> str:
    return "\n\n".join(b.text for b in section.blocks)


def _make_chunk(
    doc: Document,
    strategy: str,
    index: int,
    units: Sequence[Unit],
    text: str,
    context: str | None = None,
) -> Chunk:
    section_ids = list(dict.fromkeys(u.section.section_id for u in units))
    first = next((u.section for u in units if u.kind != "heading"), units[0].section)
    key = f"{strategy}|{doc.source}|{section_ids[0]}|{index}"
    return Chunk(
        id=str(uuid.uuid5(_CHUNK_NAMESPACE, key)),
        strategy=strategy,
        source=doc.source,
        section=first.display_path,
        section_ids=section_ids,
        index=index,
        text=text,
        context=context if context is not None else text,
        meta=doc.meta,
    )


# ----------------------------------------------------------------- strategies


class Chunker(Protocol):
    @property
    def name(self) -> str: ...

    def chunk(self, doc: Document) -> list[Chunk]: ...


@dataclass(frozen=True)
class FixedSizeChunker:
    """Baseline: pack units across the whole document, ignoring section boundaries."""

    name: str
    max_tokens: int
    overlap_tokens: int

    def chunk(self, doc: Document) -> list[Chunk]:
        units: list[Unit] = []
        for section in parse_sections(doc):
            units += section_units(section, self.max_tokens, len(units), include_heading=True)
        groups = pack(units, self.max_tokens, self.overlap_tokens)
        return [_make_chunk(doc, self.name, i, g, render(g)) for i, g in enumerate(groups)]


@dataclass(frozen=True)
class HeadingChunker:
    """Split by heading first, then by size. Each chunk starts with its heading path."""

    name: str = "heading"
    max_tokens: int = 180
    overlap_tokens: int = 30

    def chunk(self, doc: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section in parse_sections(doc):
            prefix = f"{doc.meta.title}{PATH_SEP}{section.display_path}"
            budget = max(self.max_tokens - count_tokens(prefix), 16)
            units = section_units(section, budget, 0, include_heading=False)
            for group in pack(units, budget, self.overlap_tokens):
                text = f"{prefix}\n\n{render(group)}"
                chunks.append(_make_chunk(doc, self.name, len(chunks), group, text))
        return chunks


@dataclass(frozen=True)
class ParentContextChunker:
    """Embed small child chunks; return the whole parent section as context."""

    name: str = "parent"
    child_max_tokens: int = 96
    overlap_tokens: int = 16

    def chunk(self, doc: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section in parse_sections(doc):
            prefix = f"{doc.meta.title}{PATH_SEP}{section.display_path}"
            budget = max(self.child_max_tokens - count_tokens(prefix), 16)
            units = section_units(section, budget, 0, include_heading=False)
            parent = f"{prefix}\n\n{_section_text(section)}"
            for group in pack(units, budget, self.overlap_tokens):
                text = f"{prefix}\n\n{render(group)}"
                chunks.append(_make_chunk(doc, self.name, len(chunks), group, text, parent))
        return chunks


CHUNKERS: dict[str, Chunker] = {
    "fixed256": FixedSizeChunker("fixed256", max_tokens=256, overlap_tokens=32),
    "fixed512": FixedSizeChunker("fixed512", max_tokens=512, overlap_tokens=64),
    "heading": HeadingChunker(),
    "parent": ParentContextChunker(),
}
DEFAULT_CHUNKER = "heading"


def get_chunker(name: str) -> Chunker:
    try:
        return CHUNKERS[name]
    except KeyError:
        raise ValueError(f"unknown chunker {name!r}; choose from {sorted(CHUNKERS)}") from None
