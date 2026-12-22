"""Read markdown files with YAML front-matter into :class:`Document` objects (FR-1)."""

import hashlib
from pathlib import Path

import yaml
from pydantic import ValidationError

from techdesk.ingest.models import DocMeta, Document

_FENCE = "---"


class DocumentError(ValueError):
    """A document is malformed. The message always names the file."""


def parse_document(raw: str, source: str) -> Document:
    """Split front-matter from body and validate it."""
    lines = raw.lstrip("\ufeff").splitlines()
    if not lines or lines[0].strip() != _FENCE:
        raise DocumentError(f"{source}: missing front-matter (file must start with '---')")
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == _FENCE)
    except StopIteration:
        raise DocumentError(f"{source}: front-matter is not closed with '---'") from None

    try:
        data = yaml.safe_load("\n".join(lines[1:end]))
    except yaml.YAMLError as exc:
        raise DocumentError(f"{source}: invalid YAML in front-matter: {exc}") from exc
    if not isinstance(data, dict):
        raise DocumentError(f"{source}: front-matter must be a mapping")
    if isinstance(data.get("versions"), (str, int, float)):
        data["versions"] = [data["versions"]]
    if isinstance(data.get("versions"), list):
        data["versions"] = [str(v) for v in data["versions"]]

    try:
        meta = DocMeta.model_validate(data)
    except ValidationError as exc:
        raise DocumentError(f"{source}: invalid front-matter: {exc}") from exc

    body = "\n".join(lines[end + 1 :]).strip()
    if not body:
        raise DocumentError(f"{source}: document body is empty")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return Document(source=source, meta=meta, body=body, content_hash=digest)


def load_document(path: Path, root: Path) -> Document:
    """Load one file. ``source`` is its path relative to ``root``."""
    source = path.relative_to(root).as_posix()
    return parse_document(path.read_text(encoding="utf-8"), source)


def load_folder(root: Path) -> list[Document]:
    """Load every ``*.md`` under ``root`` (sorted, recursive).

    All files are validated before anything is returned, so one bad file means
    nothing gets ingested (TC-ING-02). Errors for every bad file are reported together.
    """
    if not root.is_dir():
        raise DocumentError(f"{root}: docs folder does not exist")
    docs: list[Document] = []
    errors: list[str] = []
    for path in sorted(root.rglob("*.md")):
        try:
            docs.append(load_document(path, root))
        except DocumentError as exc:
            errors.append(str(exc))
    if errors:
        raise DocumentError("invalid documents:\n  " + "\n  ".join(errors))
    if not docs:
        raise DocumentError(f"{root}: no .md documents found")
    return docs
