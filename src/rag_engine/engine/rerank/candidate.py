from collections.abc import Iterable
from dataclasses import dataclass

from rag_engine.engine.vector_store.database_metadata_model import Chunk


@dataclass(slots=True)
class RerankCandidate:
    """A chunk and its current ranking score."""

    chunk: Chunk
    score: float | None = None


def build_rerank_candidates(
    chunks: Iterable[Chunk | RerankCandidate],
) -> list[RerankCandidate]:
    return [
        value if isinstance(value, RerankCandidate) else RerankCandidate(value)
        for value in chunks
    ]
