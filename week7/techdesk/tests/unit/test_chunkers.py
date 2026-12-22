"""Chunking strategies (TC-ING-03…06, TC-CHK-01…04)."""

import itertools
from pathlib import Path

import pytest

from techdesk.ingest.chunkers import (
    CHUNKERS,
    FixedSizeChunker,
    HeadingChunker,
    ParentContextChunker,
    count_tokens,
    get_chunker,
    parse_sections,
    slugify,
)
from techdesk.ingest.loader import load_document, parse_document
from techdesk.ingest.models import Document
from tests.conftest import FIXTURE_DOCS

STRATEGIES = sorted(CHUNKERS)


@pytest.fixture
def datasheet() -> Document:
    return load_document(FIXTURE_DOCS / "widget-datasheet.md", FIXTURE_DOCS)


def _doc(body: str, source: str = "t.md") -> Document:
    head = "---\ntitle: T\nproduct: kestrel-k1\nversions: [all]\ndoc_type: guide\n---\n"
    return parse_document(head + body, source)


# ------------------------------------------------------------- helpers


def test_count_tokens_counts_words_and_punctuation() -> None:
    assert count_tokens("Hello, world!") == 4
    assert count_tokens("") == 0


def test_slugify() -> None:
    assert slugify("Power › Input Voltage") == "power-input-voltage"
    assert slugify("!!!") == "section"


def test_get_chunker() -> None:
    assert get_chunker("heading").name == "heading"
    with pytest.raises(ValueError, match="unknown chunker"):
        get_chunker("nope")


# ------------------------------------------------------------- parsing


def test_sections_follow_headings_and_ignore_code_comments(datasheet: Document) -> None:
    sections = parse_sections(datasheet)
    ids = [s.section_id for s in sections]
    assert ids == [
        "widget-datasheet.md#intro",
        "widget-datasheet.md#power",
        "widget-datasheet.md#power/input",
        "widget-datasheet.md#power/consumption",
        "widget-datasheet.md#empty-section",
        "widget-datasheet.md#software",
    ]
    # the "# this line is a shell comment" inside the code fence is not a heading
    software = sections[-1]
    assert any(b.kind == "code" and "shell comment" in b.text for b in software.blocks)
    assert sections[3].display_path == "Power › Consumption"
    assert sections[0].display_path == "Introduction"


# ------------------------------------------------------------- shared rules


@pytest.mark.parametrize("name", STRATEGIES)
def test_no_empty_chunks_and_valid_ids(name: str, datasheet: Document) -> None:
    chunks = CHUNKERS[name].chunk(datasheet)
    assert chunks
    assert all(c.text.strip() and c.context.strip() for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(c.strategy == name for c in chunks)


@pytest.mark.parametrize("name", STRATEGIES)
def test_chunk_ids_are_deterministic(name: str, datasheet: Document) -> None:  # TC-ING-06
    first = [c.id for c in CHUNKERS[name].chunk(datasheet)]
    second = [c.id for c in CHUNKERS[name].chunk(datasheet)]
    assert first == second


def test_ids_differ_between_strategies(datasheet: Document) -> None:
    a = {c.id for c in CHUNKERS["heading"].chunk(datasheet)}
    b = {c.id for c in CHUNKERS["parent"].chunk(datasheet)}
    assert not a & b


@pytest.mark.parametrize("name", STRATEGIES)
def test_every_chunk_maps_to_known_sections(name: str, datasheet: Document) -> None:  # CHK-04
    known = {s.section_id for s in parse_sections(datasheet)}
    for chunk in CHUNKERS[name].chunk(datasheet):
        assert chunk.section_ids
        assert set(chunk.section_ids) <= known


TABLE_ROWS = "\n".join(f"| row {i} | value {i} with several words |" for i in range(60))
BIG_TABLE = f"| Name | Value |\n|---|---|\n{TABLE_ROWS}\n"
BIG_CODE = "```python\n" + "\n".join(f"x_{i} = {i}  # line" for i in range(120)) + "\n```\n"


@pytest.mark.parametrize("name", STRATEGIES)
def test_tables_split_between_rows_with_header(name: str) -> None:  # TC-CHK-02
    doc = _doc(f"# T\n\n## Table\n\n{BIG_TABLE}")
    chunks = CHUNKERS[name].chunk(doc)
    pieces = [c.text for c in chunks if "| row" in c.text]
    assert len(pieces) > 1  # the table really was split
    seen = []
    for text in pieces:
        assert "| Name | Value |" in text  # header repeated in every piece
        for line in text.splitlines():
            if line.startswith("| row"):
                assert line.endswith("|")  # never cut mid-row
                seen.append(line)
    assert {f"| row {i} | value {i} with several words |" for i in range(60)} <= set(seen)


@pytest.mark.parametrize("name", STRATEGIES)
def test_code_blocks_are_never_split(name: str) -> None:  # TC-CHK-02
    doc = _doc(f"# T\n\n## Code\n\nIntro sentence.\n\n{BIG_CODE}\nAfter.")
    chunks = CHUNKERS[name].chunk(doc)
    holders = [c for c in chunks if "x_0 = 0" in c.text]
    assert len(holders) == 1
    assert "x_119 = 119" in holders[0].text  # the whole block is in one chunk


# ------------------------------------------------------------- heading strategy


def test_heading_chunks_never_cross_a_heading(datasheet: Document) -> None:  # TC-ING-03
    chunks = HeadingChunker().chunk(datasheet)
    assert all(len(c.section_ids) == 1 for c in chunks)
    by_section = {c.section_ids[0] for c in chunks}
    assert "widget-datasheet.md#power/input" in by_section
    assert "widget-datasheet.md#power/consumption" in by_section


def test_heading_chunks_have_title_and_path_prefix(datasheet: Document) -> None:
    chunks = HeadingChunker().chunk(datasheet)
    consumption = next(c for c in chunks if c.section == "Power › Consumption")
    assert consumption.text.startswith("Widget Datasheet › Power › Consumption\n\n")
    assert "| Fast | 300 mA | 1.5 W |" in consumption.text


def test_empty_section_produces_no_chunk(datasheet: Document) -> None:  # TC-ING-05
    chunks = HeadingChunker().chunk(datasheet)
    assert all("empty-section" not in sid for c in chunks for sid in c.section_ids)


def test_long_section_is_split_with_overlap() -> None:  # TC-ING-04
    sentences = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(80))
    doc = _doc(f"# T\n\n## Long\n\n{sentences}")
    chunker = HeadingChunker(max_tokens=60, overlap_tokens=12)
    chunks = chunker.chunk(doc)
    assert len(chunks) > 3
    for chunk in chunks:
        assert count_tokens(chunk.text) <= 60 + 2  # +2: rounding in the prefix budget
    for a, b in itertools.pairwise(chunks):
        last_sentence = a.text.rsplit(". ", 1)[-1].strip()
        assert last_sentence in b.text  # neighbouring chunks share their boundary sentence


def test_very_long_sentence_is_hard_wrapped() -> None:
    doc = _doc("# T\n\n## Run-on\n\n" + " ".join(["word"] * 500))
    chunks = HeadingChunker(max_tokens=50, overlap_tokens=0).chunk(doc)
    assert len(chunks) >= 10
    assert all(count_tokens(c.text) <= 52 for c in chunks)


# ------------------------------------------------------------- fixed strategy


def test_fixed_chunker_ignores_section_boundaries() -> None:
    body = "# T\n\n" + "\n\n".join(f"## S{i}\n\nShort text {i}." for i in range(10))
    chunks = FixedSizeChunker("fixed", max_tokens=200, overlap_tokens=0).chunk(_doc(body))
    assert len(chunks) == 1
    # one chunk touches every section: the title-only intro plus S0…S9
    assert len(chunks[0].section_ids) == 11
    assert "## S3" in chunks[0].text  # headings are kept as text


def test_fixed_chunker_respects_size() -> None:
    body = "# T\n\n## S\n\n" + " ".join(f"Fact {i} is true." for i in range(300))
    chunks = FixedSizeChunker("fixed", max_tokens=100, overlap_tokens=10).chunk(_doc(body))
    assert len(chunks) > 5
    assert all(count_tokens(c.text) <= 100 for c in chunks)


# ------------------------------------------------------------- parent strategy


def test_parent_chunks_return_whole_section_as_context() -> None:  # TC-CHK-03
    sentences = " ".join(f"Detail {i} about the power rail." for i in range(40))
    doc = _doc(f"# T\n\n## Power\n\n{sentences}\n\n## Other\n\nSomething else.")
    chunks = ParentContextChunker(child_max_tokens=40, overlap_tokens=0).chunk(doc)
    power = [c for c in chunks if c.section == "Power"]
    assert len(power) > 1  # several small children
    for child in power:
        assert child.context.startswith("T › Power")
        assert "Detail 0 about" in child.context and "Detail 39 about" in child.context
        assert len(child.text) < len(child.context)
        assert "Something else" not in child.context  # only its own section


def test_real_corpus_chunks_with_every_strategy() -> None:
    """Guard for doc edits: the shipped corpus must chunk cleanly with every strategy."""
    from techdesk.ingest.loader import load_folder
    from tests.conftest import REAL_DOCS

    docs = load_folder(REAL_DOCS)
    assert len(docs) >= 15
    for name in STRATEGIES:
        ids: set[str] = set()
        for doc in docs:
            for chunk in CHUNKERS[name].chunk(doc):
                assert chunk.id not in ids
                ids.add(chunk.id)
    heading = [c for d in docs for c in HeadingChunker().chunk(d)]
    over = [c for c in heading if count_tokens(c.text) > 200 and "```" not in c.text]
    assert not over, [(c.source, c.section, count_tokens(c.text)) for c in over]


def test_fixture_dir_exists() -> None:
    assert Path(FIXTURE_DOCS).is_dir()
