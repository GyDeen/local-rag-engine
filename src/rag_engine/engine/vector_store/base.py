from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Protocol

from .database_metadata_model import Chunk, SearchFilters


class DatabaseAdapter[Query, Filters, Results](Protocol):
    """Search an index using its query, filters, and result types."""

    @abstractmethod
    def search(
        self,
        query: Query,
        filters: Filters,
        limit: int = 5,
    ) -> Results:
        """Return ranked matches from the index."""
        ...


ChunkSearch = DatabaseAdapter[Sequence[float], SearchFilters, list[Chunk]]


def search_index(
    database: ChunkSearch,
    query: str,
    query_embedding: Sequence[float],
    filters: SearchFilters,
    limit: int,
    *,
    hybrid_search: bool = True,
) -> list[tuple[Chunk, float | None]]:
    """Return ordered chunks and their Stage 1 scores, scaled to [0, 1]."""
    backend_search = getattr(type(database), "hybrid_search", None)
    if hybrid_search and callable(backend_search):
        return backend_search(database, query, query_embedding, filters, limit)

    scored_search = getattr(type(database), "search_with_scores", None)
    if callable(scored_search):
        return scored_search(database, query_embedding, filters, limit)

    chunks = database.search(query=query_embedding, filters=filters, limit=limit)
    return [(chunk, None) for chunk in chunks]


class ChunkStore(ChunkSearch, ABC):
    """Database adapter that owns the full chunk records."""

    @abstractmethod
    def upsert_chunks(
        self,
        chunks: Sequence[Chunk],
    ) -> None:
        """Insert chunks or replace existing chunks with matching IDs."""

    @abstractmethod
    def delete_chunks(
        self,
        chunk_ids: Sequence[str],
    ) -> None:
        """Delete chunks from the database based on their chunk_ids"""

    @abstractmethod
    def get_chunk_by_id(
        self,
        chunk_id: str,
    ) -> Chunk | None:
        """Get a chunk from the database based on its chunk_id"""
