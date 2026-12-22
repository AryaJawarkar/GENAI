"""Golden dataset integrity (TC-DS-01).

These tests catch *label* mistakes: a section that doesn't exist, a fact that isn't in the
section it is supposed to come from, a version filter for a version no doc has, etc.
"""

import json
from functools import cache
from pathlib import Path

import pytest
from evals.datasets import DATA_DIR, load_manifest, load_rag, load_retrieval
from evals.metrics.rag import fact_in_text

from techdesk.ingest.chunkers import parse_sections
from techdesk.ingest.loader import load_folder
from tests.conftest import REAL_DOCS


@cache
def corpus() -> tuple[dict[str, str], set[str]]:
    """{section_id: section text} and the set of versions used by any doc."""
    sections: dict[str, str] = {}
    versions: set[str] = set()
    for doc in load_folder(REAL_DOCS):
        versions.update(doc.meta.versions)
        for s in parse_sections(doc):
            if s.blocks:
                sections[s.section_id] = "\n".join(b.text for b in s.blocks)
    return sections, versions


def test_manifest_lists_every_dataset() -> None:
    manifest = load_manifest()
    assert set(manifest.datasets) == {"retrieval.jsonl", "rag.jsonl"}
    for version in manifest.datasets.values():
        assert version.count(".") == 2


@pytest.mark.parametrize("loader", [load_retrieval, load_rag])
def test_ids_unique_and_split_balanced(loader) -> None:
    cases = loader()
    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids))
    test_share = sum(c.split == "test" for c in cases) / len(cases)
    assert 0.25 <= test_share <= 0.40  # ~70/30 dev/test


def test_retrieval_labels_point_at_real_sections() -> None:
    sections, _ = corpus()
    for case in load_retrieval():
        for rel in case.relevant:
            assert rel.section in sections, f"{case.id}: unknown section {rel.section}"
        assert any(r.grade == 2 for r in case.relevant), f"{case.id}: no grade-2 label"


def test_filters_use_known_versions() -> None:
    _, versions = corpus()
    filters = [(c.id, c.filters) for c in load_retrieval()] + [
        (c.id, c.filters) for c in load_rag()
    ]
    for case_id, f in filters:
        if f and f.version:
            assert f.version in versions, case_id


def test_version_traps_are_filtered() -> None:
    for case in load_retrieval():
        if "version-trap" in case.tags:
            assert case.filters is not None and case.filters.version, case.id


def test_both_splits_cover_key_tags() -> None:
    for tag in ("error-code", "version-trap", "keyword", "table", "typo"):
        splits = {c.split for c in load_retrieval() if tag in c.tags}
        assert splits == {"dev", "test"}, tag
    rag_splits = {c.split for c in load_rag() if not c.answerable}
    assert rag_splits == {"dev", "test"}


def test_rag_answerable_cases_are_complete() -> None:
    sections, _ = corpus()
    for case in load_rag():
        if case.answerable:
            assert case.required_facts and case.relevant_sections, case.id
            assert all(s in sections for s in case.relevant_sections), case.id
        else:
            assert not case.required_facts and not case.relevant_sections, case.id


def test_rag_facts_appear_in_their_labelled_sections() -> None:
    """Label sanity: every non-calculated fact must literally be in its sections."""
    sections, _ = corpus()
    for case in load_rag():
        if not case.answerable or "calc" in case.tags:
            continue
        text = "\n".join(sections[s] for s in case.relevant_sections)
        for fact in case.required_facts:
            assert fact_in_text(fact, text), f"{case.id}: {fact.value!r} not in its sections"


def test_jsonl_files_are_one_object_per_line() -> None:
    for name in ("retrieval.jsonl", "rag.jsonl"):
        for line in (Path(DATA_DIR) / name).read_text().splitlines():
            assert isinstance(json.loads(line), dict)


def test_bad_jsonl_line_is_reported(tmp_path: Path) -> None:
    (tmp_path / "retrieval.jsonl").write_text('{"id": "ret-001"\n')
    with pytest.raises(ValueError, match=r"retrieval\.jsonl:1: invalid JSON"):
        load_retrieval(tmp_path)
