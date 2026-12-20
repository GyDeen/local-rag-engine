import json
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, nullcontext
from pathlib import Path
from threading import Lock
from typing import Any

import chromadb
from chromadb.api import ClientAPI
from chromadb.errors import ChromaError, NotFoundError

from rag_common.exceptions import DatabaseError, IndexingError, SourceDocumentError
from rag_common.logging_config import log_operation
from rag_common.settings import DEFAULT_COLLECTION_NAME, DEFAULT_DATABASE_PATH
from rag_storage.base import ChunkStore
from rag_storage.lexical import LexicalIndex, create_lexical_index, update_lexical_index
from rag_storage.manifest import Manifest
from rag_storage.models import Chunk, SearchFilters, require_chunk_text

DEFAULT_CHROMA_DATABASE_PATH = DEFAULT_DATABASE_PATH
DEFAULT_CHROMA_COLLECTION_NAME = DEFAULT_COLLECTION_NAME
RRF_RANK_CONSTANT = 60
_RECORD_FIELDS = (
    "document_id",
    "source_path",
    "section",
    "start_offset",
    "end_offset",
    "text",
    "token_count",
)


class ChromaDatabaseAdapter(ChunkStore):
    """Translate the project's vector database interface into Chroma calls."""

    def __init__(
        self,
        client: ClientAPI,
        collection_name: str = DEFAULT_CHROMA_COLLECTION_NAME,
        database_path: str | Path | None = None,
    ) -> None:

        self._collection = client.get_collection(
            name=collection_name,
            embedding_function=None,
        )
        self._lexical_path = (
            Path(database_path) / f"lexical-{self._collection.id}.sqlite3"
            if database_path is not None
            else None
        )
        self._lexical_index: LexicalIndex | None = None
        self._hybrid_lock = Lock()
        self.collection_id = str(self._collection.id)
        self.manifest_path = (
            Path(database_path) / f"index-{self.collection_id}.json"
            if database_path is not None
            else None
        )
        self._published = None

    def _manifest_stamp(self):
        stat = self.manifest_path.stat()
        return stat.st_ino, stat.st_mtime_ns

    def check_snapshot(self):
        if self._published is not None and self._manifest_stamp() != self._published:
            raise IndexingError(
                "Index changed. Reopen the collection after indexing finishes."
            )

    def verify_ids(self, expected: set[str]):
        """Check exact membership in both stores, including FTS row mapping."""
        actual = set(self._collection.get(include=[])["ids"])
        if actual != expected:
            raise IndexingError("Chroma chunk IDs differ from the index plan")
        with closing(
            sqlite3.connect(
                self._lexical_path.resolve().as_uri() + "?mode=ro", uri=True
            )
        ) as db:
            if db.execute("PRAGMA user_version").fetchone()[0] != 1:
                raise IndexingError("BM25 index is dirty")
            rows = db.execute(
                "SELECT ids.chunk_id, passages.chunk_id FROM ids LEFT JOIN passages ON ids.rowid=passages.rowid"
            )
            valid = {key for key, other in rows if key == other}
            if valid != expected or any(
                db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                != len(expected)
                for table in ("ids", "passages")
            ):
                raise IndexingError("BM25 chunk IDs differ from the index plan")

    @log_operation(
        "Vector database upsert",
        error_type=DatabaseError,
        handled_errors=(ChromaError, sqlite3.Error, OSError, RuntimeError),
    )
    def upsert_chunks(self, chunks: Sequence[Chunk]) -> None:
        """Insert new chunks or replace existing chunks with the same IDs."""

        if not chunks:
            return

        with (
            self._hybrid_lock,
            self._lexical_update([(c.chunk_id, c.text) for c in chunks]),
        ):
            self._invalidate_lexical_index()
            self._collection.upsert(
                ids=[chunk.chunk_id for chunk in chunks],
                embeddings=[chunk.embedding for chunk in chunks],
                documents=[self._encode_record(chunk) for chunk in chunks],
                metadatas=[chunk.metadata or None for chunk in chunks],
            )

    @log_operation(
        "Vector database delete",
        error_type=DatabaseError,
        handled_errors=(ChromaError, sqlite3.Error, OSError, RuntimeError),
    )
    def delete_chunks(self, chunk_ids: Sequence[str]) -> None:
        """Delete all chunks whose IDs are supplied."""

        if chunk_ids:
            with (
                self._hybrid_lock,
                self._lexical_update([(chunk_id, None) for chunk_id in chunk_ids]),
            ):
                self._invalidate_lexical_index()
                self._collection.delete(ids=list(chunk_ids))

    def _lexical_update(self, changes: Sequence[tuple[str, str | None]]):
        if self._lexical_path is None:
            return nullcontext()
        return update_lexical_index(self._lexical_path, changes, self._stored_passages)

    def _invalidate_lexical_index(self) -> None:
        if self._lexical_index is not None:
            self._lexical_index.close()
            self._lexical_index = None

    @log_operation(
        "Vector database lookup",
        error_type=DatabaseError,
        handled_errors=(ChromaError, OSError, RuntimeError),
    )
    def get_chunk_by_id(self, chunk_id: str) -> Chunk | None:
        """Return one chunk by its exact ID, or None when it does not exist."""

        self.check_snapshot()
        result = self._collection.get(
            ids=[chunk_id],
            include=["documents", "metadatas", "embeddings"],
        )

        self.check_snapshot()
        if result["embeddings"] is None:
            raise DatabaseError("Chroma did not return the requested embedding")

        if not result["ids"]:
            return None

        metadatas = result["metadatas"] or []
        metadata = metadatas[0] if metadatas else {}

        return self._to_chunk(
            chunk_id=result["ids"][0],
            embedding=result["embeddings"][0],
            metadata=metadata or {},
            document=(result["documents"] or [None])[0],
        )

    def search(
        self,
        query: Sequence[float],
        filters: SearchFilters,
        limit: int = 5,
    ) -> list[Chunk]:
        """Return the nearest chunks after applying optional metadata filters."""
        return [chunk for chunk, _ in self.search_with_scores(query, filters, limit)]

    @log_operation(
        "Vector database search",
        error_type=DatabaseError,
        handled_errors=(ChromaError, OSError, RuntimeError),
    )
    def search_with_scores(
        self,
        query: Sequence[float],
        filters: SearchFilters,
        limit: int = 5,
    ) -> list[tuple[Chunk, float]]:
        """Return the nearest chunks with cosine similarity scaled to [0, 1]."""
        self.check_snapshot()
        arguments: dict[str, Any] = {
            "query_embeddings": [list(query)],
            "n_results": limit,
            "include": ["documents", "metadatas", "embeddings", "distances"],
        }

        where = self._extract_filters(filters)
        if where is not None:
            arguments["where"] = where

        result = self._collection.query(**arguments)
        self.check_snapshot()
        ids = result["ids"][0]
        documents = (result["documents"] or [[None] * len(ids)])[0]
        metadatas = (result["metadatas"] or [[]])[0]
        self.check_snapshot()
        if result["embeddings"] is None:
            raise DatabaseError("Chroma did not return the requested embedding")
        embeddings = result["embeddings"][0]
        if result["distances"] is None:
            raise DatabaseError("Chroma did not return the requested distances")
        distances = result["distances"][0]

        return [
            (
                self._to_chunk(
                    chunk_id=chunk_id,
                    metadata=metadata or {},
                    embedding=embedding,
                    document=document,
                ),
                max(0.0, min(1.0, 1.0 - distance / 2)),
            )
            for chunk_id, document, metadata, embedding, distance in zip(
                ids,
                documents,
                metadatas,
                embeddings,
                distances,
                strict=True,
            )
        ]

    @log_operation(
        "Hybrid database search",
        error_type=DatabaseError,
        handled_errors=(ChromaError, sqlite3.Error, OSError, RuntimeError),
    )
    def hybrid_search(
        self,
        query: str,
        query_embedding: Sequence[float],
        filters: SearchFilters,
        limit: int,
    ) -> list[tuple[Chunk, float]]:
        """Fuse BM25 and dense ranks and return scores scaled to [0, 1]."""
        if limit < 1:
            raise ValueError("limit must be at least 1")

        with self._hybrid_lock:
            dense = self.search(query_embedding, filters, limit)
            where = self._extract_filters(filters)
            allowed_ids = (
                set(self._collection.get(where=where, include=[])["ids"])
                if where is not None
                else None
            )
            path = self._lexical_path
            if path is not None and not path.is_file():
                raise DatabaseError("Missing BM25 index. Rebuild the collection.")
            if self._lexical_index is None or self._lexical_index.path != path:
                self._invalidate_lexical_index()
                self._lexical_index = (
                    LexicalIndex(path=path)
                    if path is not None
                    else LexicalIndex(self._stored_passages())
                )

            lexical = self._lexical_index.search(
                query, filters=allowed_ids, limit=limit
            )
            if lexical is None:
                # Recover reads after an interrupted write using Chroma's current text.
                with closing(
                    LexicalIndex(passages=self._stored_passages())
                ) as fallback:
                    lexical = (
                        fallback.search(query, filters=allowed_ids, limit=limit) or []
                    )

            by_id = {chunk.chunk_id: chunk for chunk in dense}
            scores: dict[str, float] = {}
            for hits in (by_id, lexical):
                for rank, chunk_id in enumerate(hits, start=1):
                    scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (
                        RRF_RANK_CONSTANT + rank
                    )
            fused_ids = sorted(scores, key=scores.__getitem__, reverse=True)[:limit]
            missing_ids = [chunk_id for chunk_id in fused_ids if chunk_id not in by_id]
            if missing_ids:
                by_id.update(self._load_lexical_hits(missing_ids))
            self.check_snapshot()
            # Both rankings putting a chunk first gives the maximum RRF score.
            max_score = 2 / (RRF_RANK_CONSTANT + 1)
            return [
                (by_id[chunk_id], scores[chunk_id] / max_score)
                for chunk_id in fused_ids
                if chunk_id in by_id
            ]

    def _stored_passages(self) -> Iterator[tuple[str, str]]:
        batch_size = 1000
        for offset in range(0, self._collection.count(), batch_size):
            batch = self._collection.get(
                limit=batch_size, offset=offset, include=["documents"]
            )
            for chunk_id, document in zip(
                batch["ids"], batch["documents"] or [], strict=True
            ):
                text = self._decode_record(document, chunk_id)["text"]
                if text:
                    yield chunk_id, text

    def _load_lexical_hits(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        result = self._collection.get(
            ids=chunk_ids, include=["documents", "metadatas", "embeddings"]
        )
        if result["embeddings"] is None:
            raise DatabaseError("Chroma did not return the requested embeddings")
        return {
            chunk_id: self._to_chunk(chunk_id, embedding, metadata or {}, document)
            for chunk_id, document, metadata, embedding in zip(
                result["ids"],
                result["documents"] or [],
                result["metadatas"] or [],
                result["embeddings"],
                strict=True,
            )
        }

    @staticmethod
    def _encode_record(chunk: Chunk) -> str:
        """Persist chunk properties separately from filterable metadata."""

        return json.dumps({key: getattr(chunk, key) for key in _RECORD_FIELDS})

    @staticmethod
    def _decode_record(document: str | None, chunk_id: str) -> dict[str, Any]:
        """Expose one text field to vector retrieval and lexical indexing."""
        if document is None:
            raise SourceDocumentError(
                "Stored chunk properties are missing. Rebuild the index "
                "into a fresh collection."
            )
        try:
            record = json.loads(document)
        except json.JSONDecodeError as error:
            raise SourceDocumentError(
                f"Invalid JSON for chunk {chunk_id!r}. Rebuild the index."
            ) from error
        if not isinstance(record, dict) or record.keys() != set(_RECORD_FIELDS):
            raise SourceDocumentError(
                f"Invalid record for chunk {chunk_id!r}. Rebuild the index."
            )
        require_chunk_text(record["text"], chunk_id)
        return record

    @staticmethod
    def _extract_filters(filters: SearchFilters) -> dict[str, Any] | None:
        """Translate project search filters into a Chroma where expression."""

        clauses = [
            {"$or": [{field: {"$eq": value}}, {field: {"$contains": value}}]}
            for field, value in filters.active_fields()
        ]

        if not clauses:
            return None

        if len(clauses) == 1:
            return clauses[0]

        return {"$and": clauses}

    @staticmethod
    def _to_chunk(
        chunk_id: str,
        embedding: Sequence[float],
        metadata: Mapping[str, Any],
        document: str | None = None,
    ) -> Chunk:
        """Reconstruct a complete chunk from its separately stored fields."""

        chunk_info = ChromaDatabaseAdapter._decode_record(document, chunk_id)
        return Chunk(
            chunk_id=chunk_id,
            embedding=[float(value) for value in embedding],
            metadata=dict(metadata),
            **chunk_info,
        )


def create_chroma_database(
    database_path: str | Path = DEFAULT_CHROMA_DATABASE_PATH,
    collection_name: str = DEFAULT_CHROMA_COLLECTION_NAME,
) -> ChunkStore:
    """Create a new collection; reject existing collections without changing them."""

    client = chromadb.PersistentClient(path=str(Path(database_path)))
    client.create_collection(
        name=collection_name,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )
    database = ChromaDatabaseAdapter(
        client=client,
        collection_name=collection_name,
        database_path=database_path,
    )
    create_lexical_index(database._lexical_path)
    return database


def _open_for_indexing(
    database_path: str | Path = DEFAULT_CHROMA_DATABASE_PATH,
    collection_name: str = DEFAULT_CHROMA_COLLECTION_NAME,
) -> ChunkStore:
    """Open an indexed collection without creating a database or collection."""

    path = Path(database_path)
    if not (path / "chroma.sqlite3").is_file():
        raise FileNotFoundError(
            f"No Chroma database at {path}. Run the database creation command first."
        )
    client = chromadb.PersistentClient(path=str(path))
    try:
        database = ChromaDatabaseAdapter(client, collection_name, database_path=path)
    except NotFoundError as error:
        raise ValueError(
            f"Collection {collection_name!r} does not exist. "
            "Run the database creation command first."
        ) from error
    return database


def open_chroma_database(
    database_path: str | Path = DEFAULT_CHROMA_DATABASE_PATH,
    collection_name: str = DEFAULT_CHROMA_COLLECTION_NAME,
    *,
    embedding_model: str | None = None,
) -> ChunkStore:
    database = _open_for_indexing(database_path, collection_name)
    if database._collection.count() == 0 and not database.manifest_path.exists():
        raise ValueError(f"Collection {collection_name!r} contains no indexed chunks")
    if database.manifest_path.exists():
        database._published = database._manifest_stamp()
    state = Manifest.load(database.manifest_path, database.collection_id)
    if (
        embedding_model is not None
        and state.settings.embedding_model != embedding_model
    ):
        raise IndexingError(
            f"Index requires embedding model {state.settings.embedding_model!r}, got {embedding_model!r}"
        )
    if not state.total or database._collection.count() != state.total:
        raise IndexingError(
            "Incomplete index. Stored chunk count differs from manifest."
        )
    database.check_snapshot()
    return database
