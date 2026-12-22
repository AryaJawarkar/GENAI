"""Golden dataset schemas and loaders (quality-and-safety.md Part B).

Datasets are JSONL files in ``evals/data/``; their versions live in ``manifest.json``.
Labels point at **sections** (``<source>#<slug path>``), never at chunk ids, so they stay
valid when the chunking strategy changes.
"""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from techdesk.retrieval.store import SearchFilters

DATA_DIR = Path(__file__).parent / "data"
Split = Literal["dev", "test"]


class _Case(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Relevance(_Case):
    section: str = Field(pattern=r"^[\w./-]+\.md#[\w/-]+$")
    grade: Literal[1, 2]  # 2 = answers the query, 1 = partially relevant / supporting


class RetrievalCase(_Case):
    id: str = Field(pattern=r"^ret-\d{3}$")
    split: Split
    query: str = Field(min_length=3)
    filters: SearchFilters | None = None
    relevant: list[Relevance] = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)

    @property
    def grades(self) -> dict[str, int]:
        return {r.section: r.grade for r in self.relevant}


class Fact(_Case):
    """A fact the answer must contain: a string (substring match) or a number (+ tolerance)."""

    value: str | float
    unit: str | None = None
    tol: float = Field(default=0.0, ge=0)


class RagCase(_Case):
    id: str = Field(pattern=r"^rag-\d{3}$")
    split: Split
    question: str = Field(min_length=3)
    filters: SearchFilters | None = None
    answerable: bool
    reference_answer: str
    required_facts: list[Fact] = Field(default_factory=list)
    relevant_sections: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class Manifest(_Case):
    datasets: dict[str, str]  # file name -> dataset version
    changelog: list[str] = Field(default_factory=list)  # why each version changed


def load_manifest(data_dir: Path = DATA_DIR) -> Manifest:
    return Manifest.model_validate_json((data_dir / "manifest.json").read_text())


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}:{number}: invalid JSON: {exc}") from exc
    return rows


def load_retrieval(data_dir: Path = DATA_DIR, split: Split | None = None) -> list[RetrievalCase]:
    cases = [RetrievalCase.model_validate(r) for r in _read_jsonl(data_dir / "retrieval.jsonl")]
    return [c for c in cases if split is None or c.split == split]


def load_rag(data_dir: Path = DATA_DIR, split: Split | None = None) -> list[RagCase]:
    cases = [RagCase.model_validate(r) for r in _read_jsonl(data_dir / "rag.jsonl")]
    return [c for c in cases if split is None or c.split == split]
