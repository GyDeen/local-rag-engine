"""Render stored source labels for cross-encoder scoring only."""

import re

from rag_engine.engine.vector_store.database_metadata_model import Chunk
from rag_engine.settings import RerankMetadata

_PAGE = re.compile(r"page[ -]*\d+(?: of \d+)?", re.IGNORECASE)


def _label(value: str) -> str:
    return " ".join(value.replace("_", " ").split())


def scoring_passage(chunk: Chunk, mode: RerankMetadata) -> str:
    """Prefix only requested labels missing from the passage, in source order."""
    if mode == "none":
        return chunk.text

    stored_title = chunk.metadata.get("document_title")
    title = _label(stored_title) if isinstance(stored_title, str) else ""
    labels = [title] if mode in ("manual", "both") else []
    if mode in ("section", "both"):
        labels.extend(_label(part) for part in chunk.section.split(" > "))

    if not any(labels):
        return chunk.text

    seen = {
        _label(re.sub(r"\s+#+$", "", line.strip().lstrip("#"))).casefold()
        for line in chunk.text.splitlines()
        if line.strip()
    }
    if mode == "section":
        # The first heading in the breadcrumb may be the document title.
        seen.add(title.casefold())
    prefix = []
    for label in labels:
        key = label.casefold()
        if not label or key in seen or _PAGE.fullmatch(label):
            continue
        seen.add(key)
        prefix.append(label)
    return " > ".join(prefix) + "\n" + chunk.text if prefix else chunk.text
