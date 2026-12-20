"""Durable, sequential checkpoints for offline collection builds and updates."""

import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from rag_common.exceptions import IndexingError
from rag_index.chunking import find_markdown_files
from rag_storage.backends import DatabaseBackend
from rag_storage.manifest import SCHEMA_VERSION, BuildSettings, Document, Manifest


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


def run_build(
    factory: DatabaseBackend,
    config: BuildSettings,
    settings: dict,
    scan,
    make_chunks,
    write,
    *,
    resume: bool,
    sync: bool,
    prune: bool,
) -> int:
    """Run under the writer lock. An interrupted operation stays BUILDING."""

    inputs = scan()
    previous = {}
    state = None
    if resume or sync:
        db = factory.open_writer(**settings)
        state = Manifest.load(db.manifest_path, db.collection_id, ready=sync)
        if resume and state.status != "BUILDING":
            raise IndexingError("Index already READY. Use --sync to apply changes.")
        if state.settings != config:
            raise IndexingError(
                "Index build settings changed. Restore the original configuration or rebuild."
            )
        previous = state.documents
    if resume:
        if inputs != {name: d.fingerprint for name, d in previous.items()}:
            raise IndexingError(
                "Cannot resume with changed inputs. Restore the source snapshot or rebuild."
            )
        changed, remove = state.changed, state.remove
    else:
        changed, remove = plan_update(previous, inputs, prune)
        if sync:
            db.verify_ids(state.ids())
            if not changed and not remove:
                return state.total
    chunks = make_chunks(include_documents=set(changed)) if changed else []
    if not chunks and not previous:
        raise ValueError("No documentation chunks found")
    if set(changed) != {c.provenance.document_id for c in chunks}:
        raise IndexingError(
            "A changed document produced no chunks. Check the source before replacing it."
        )
    if not (resume or sync):
        db = factory.create(**settings)
    plan = build_manifest(
        db.collection_id, config, inputs, previous, changed, remove, chunks
    )
    size = config.batch_size
    if resume:
        if (
            plan.plan_digest != state.plan_digest
            or plan.documents != state.documents
            or state.completed_chunks > len(chunks)
            or (state.completed_chunks != len(chunks) and state.completed_chunks % size)
            or (state.remove and state.completed_chunks)
        ):
            raise IndexingError("Cannot resume a different chunk plan")
        plan.completed_chunks = state.completed_chunks
    else:
        plan.save(db.manifest_path)

    # Until the first embedding batch commits, replaying deletes is safe.
    if plan.remove:
        obsolete = [f"{name}#{i}" for name, n in plan.remove.items() for i in range(n)]
        for start in range(0, len(obsolete), size):
            db.delete_chunks(obsolete[start : start + size])
        plan.remove = {}
        plan.save(db.manifest_path)

    def commit(end):
        plan.completed_chunks = end
        plan.save(db.manifest_path)

    write(
        chunks,
        database=db,
        batch_size=size,
        start_at=plan.completed_chunks,
        checkpoint=commit,
    )
    db.verify_ids(plan.ids())
    if scan() != inputs:
        raise IndexingError(
            "Source documents changed during indexing. Restore inputs and resume or rebuild."
        )
    plan.changed = []
    plan.plan_digest = ""
    plan.completed_chunks = 0
    plan.status = "READY"
    plan.save(db.manifest_path)
    return plan.total
