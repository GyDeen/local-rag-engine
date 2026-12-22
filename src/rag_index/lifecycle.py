"""Document fingerprints, update planning and manifest construction."""

import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from rag_common.exceptions import IndexingError
from rag_index.chunking import find_markdown_files
from rag_storage.manifest import SCHEMA_VERSION, Document, Manifest


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def fingerprints(
    root: Path, provenance: Path | None, metadata, fields
) -> dict[str, str]:
    """Hash actual per-document inputs, including source mapping and page spans."""
    sources = json.loads(provenance.read_bytes())["documents"] if provenance else None
    rules = {key: rule.model_dump() for key, rule in (fields or {}).items()}
    result = {}
    for path in find_markdown_files(root):
        name = path.relative_to(root).as_posix()
        result[name] = digest(
            [
                hashlib.sha256(path.read_bytes()).hexdigest(),
                sources[name] if sources is not None else None,
                (metadata or {}).get(name),
                rules,
            ]
        )
    return result


def plan_update(
    previous: dict[str, Document], inputs: dict[str, str], prune: bool
) -> tuple[list[str], dict[str, int]]:
    missing = previous.keys() - inputs.keys()
    if missing and not prune:
        raise IndexingError(
            f"{len(missing)} missing documents. Restore the files or use --sync --prune to remove them."
        )
    changed = [
        name
        for name, key in inputs.items()
        if name not in previous or previous[name].fingerprint != key
    ]
    remove = {
        name: previous[name].chunks
        for name in sorted(missing.union(changed))
        if name in previous
    }
    return changed, remove


def build_manifest(collection_id, settings, inputs, previous, changed, remove, chunks):
    counts = Counter(c.provenance.document_id for c in chunks)
    documents = {
        name: (
            Document(fingerprint=key, chunks=counts[name])
            if name in counts
            else previous[name]
        )
        for name, key in inputs.items()
    }
    state = Manifest(
        schema_version=SCHEMA_VERSION,
        collection_id=collection_id,
        settings=settings,
        documents=documents,
        status="BUILDING",
        remove=remove,
        changed=changed,
        plan_digest=digest([digest(asdict(c)) for c in chunks]),
    )
    if not state.total:
        raise ValueError("No documentation chunks found")
    return state
