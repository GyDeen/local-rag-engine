from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

from rag_engine.engine.vector_store.database_metadata_model import Chunk


@dataclass(slots=True)
class RerankCandidate:
    """A retrieved chunk whose document text is ready for reranking.

    ``score`` can carry the normalized Stage 1 retrieval score. The
    cross-encoder replaces it with its final score.

    ``chunk_ids`` names every indexed chunk the text was stitched from, in
    offset order, and stays empty while the candidate is exactly ``chunk``. A
    stitched candidate therefore reports all of its sources instead of claiming
    to be only the chunk it is anchored to.
    """

    chunk: Chunk
    text: str
    score: float | None = None
    truncated: bool = False
    chunk_ids: tuple[str, ...] = ()

    def all_chunk_ids(self) -> tuple[str, ...]:
        """Every indexed chunk behind this candidate's text."""

        return self.chunk_ids or (self.chunk.chunk_id,)


def to_stored(candidate: RerankCandidate) -> dict[str, Any]:
    """Return the stored chunk record plus the text the candidate already holds.

    The ID, offsets,
    and token count describe the indexed anchor chunk. ``chunk_ids`` names all
    source chunks when evidence spans a stitched section.
    """

    return {
        **asdict(candidate.chunk),
        "text": candidate.text,
        "table_context": "",  # The rendered text already contains the table header.
        "truncated": candidate.truncated,
        "chunk_ids": list(candidate.all_chunk_ids()),
    }


def build_rerank_candidates(
    chunks: Iterable[Chunk | RerankCandidate],
) -> list[RerankCandidate]:
    """Wrap retrieved chunks with their stored text and evidence metadata."""
    return [
        (
            chunk
            if isinstance(chunk, RerankCandidate)
            else RerankCandidate(chunk=chunk, text=chunk.table_context + chunk.text)
        )
        for chunk in chunks
    ]
