from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from rag_engine.engine.vector_store.database_metadata_model import Chunk


@dataclass(slots=True)
class RerankCandidate:
    """A chunk and its current ranking score. Only partial views carry an excerpt."""

    chunk: Chunk
    score: float | None = None
    excerpt: str | None = None

    @property
    def text(self) -> str:
        return self.chunk.text if self.excerpt is None else self.excerpt

    @property
    def truncated(self) -> bool:
        return self.excerpt is not None


def to_stored(candidate: RerankCandidate) -> dict[str, Any]:
    """Keep indexed provenance when rendering a shorter passage."""
    chunk = candidate.chunk
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "source_path": chunk.source_path,
        "section": chunk.section,
        "start_offset": chunk.start_offset,
        "end_offset": chunk.end_offset,
        "metadata": chunk.metadata,
        "token_count": chunk.token_count,
        "text": candidate.text,
        "truncated": candidate.truncated,
        "chunk_ids": [chunk.chunk_id],
    }


def build_rerank_candidates(
    chunks: Iterable[Chunk | RerankCandidate],
) -> list[RerankCandidate]:
    return [
        value if isinstance(value, RerankCandidate) else RerankCandidate(value)
        for value in chunks
    ]
