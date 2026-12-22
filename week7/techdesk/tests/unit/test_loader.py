"""Loader: front-matter parsing and validation (TC-ING-01, TC-ING-02)."""

from pathlib import Path

import pytest

from techdesk.ingest.loader import DocumentError, load_folder, parse_document

VALID = """---
title: Test Doc
product: kestrel-sdk
versions: ["2.0", "2.1"]
doc_type: guide
---

# Test Doc

Body text.
"""


def test_valid_document_parses() -> None:
    doc = parse_document(VALID, "test.md")
    assert doc.source == "test.md"
    assert doc.meta.title == "Test Doc"
    assert doc.meta.product == "kestrel-sdk"
    assert doc.meta.versions == ["2.0", "2.1"]
    assert doc.meta.doc_type == "guide"
    assert doc.body.startswith("# Test Doc")
    assert "---" not in doc.body
    assert len(doc.content_hash) == 64


def test_scalar_and_numeric_versions_are_normalised() -> None:
    raw = VALID.replace('versions: ["2.0", "2.1"]', "versions: 2.1")
    assert parse_document(raw, "t.md").meta.versions == ["2.1"]


def test_hash_changes_when_content_changes() -> None:
    a = parse_document(VALID, "t.md").content_hash
    b = parse_document(VALID.replace("Body text.", "Other text."), "t.md").content_hash
    assert a != b


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("# No front-matter\n", "missing front-matter"),
        ("---\ntitle: x\n", "not closed"),
        ("---\n: [bad yaml\n---\nbody\n", "invalid YAML"),
        ("---\n- a list\n---\nbody\n", "must be a mapping"),
        (VALID.replace("doc_type: guide", "doc_type: novel"), "invalid front-matter"),
        (VALID.replace("product: kestrel-sdk\n", ""), "invalid front-matter"),
        (VALID.replace("doc_type: guide", "doc_type: guide\nauthor: me"), "invalid front-matter"),
        (VALID.replace('versions: ["2.0", "2.1"]', "versions: []"), "invalid front-matter"),
        (VALID.split("# Test Doc")[0], "body is empty"),
    ],
)
def test_invalid_documents_name_the_file(raw: str, message: str) -> None:
    with pytest.raises(DocumentError, match=message) as info:
        parse_document(raw, "broken.md")
    assert "broken.md" in str(info.value)


def test_load_folder_reads_recursively_and_sorted(tmp_path: Path) -> None:
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "two.md").write_text(VALID)
    (tmp_path / "one.md").write_text(VALID)
    (tmp_path / "notes.txt").write_text("ignored")
    docs = load_folder(tmp_path)
    assert [d.source for d in docs] == ["b/two.md", "one.md"]


def test_load_folder_reports_all_bad_files_and_returns_nothing(tmp_path: Path) -> None:
    (tmp_path / "good.md").write_text(VALID)
    (tmp_path / "bad1.md").write_text("no front-matter")
    (tmp_path / "bad2.md").write_text(VALID.replace("doc_type: guide", "doc_type: x"))
    with pytest.raises(DocumentError) as info:
        load_folder(tmp_path)
    assert "bad1.md" in str(info.value)
    assert "bad2.md" in str(info.value)


def test_load_folder_missing_or_empty(tmp_path: Path) -> None:
    with pytest.raises(DocumentError, match="does not exist"):
        load_folder(tmp_path / "nope")
    with pytest.raises(DocumentError, match=r"no \.md documents"):
        load_folder(tmp_path)
