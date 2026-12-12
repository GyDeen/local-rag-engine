"""SQLite FTS5 indexing and BM25 search over chunk text."""

import re
import sqlite3
from collections.abc import Callable, Iterable, Iterator, Sequence, Set
from contextlib import closing, contextmanager
from itertools import islice
from pathlib import Path

from filelock import FileLock

from .base import DatabaseAdapter

_QUERY_TERM = re.compile(r"[^\W_]+(?:[-._][^\W_]+)*")
_CREATE_FTS = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(chunk_id UNINDEXED, body)"
)


@contextmanager
def update_lexical_index(
    path: Path,
    changes: Sequence[tuple[str, str | None]],
    stored_passages: Callable[[], Iterable[tuple[str, str]]],
    collection_size: Callable[[], int],
) -> Iterator[None]:
    """Serialize paired writes and leave a durable dirty marker on interruption."""
    with FileLock(str(path) + ".lock"), closing(sqlite3.connect(path)) as db:
        db.execute(_CREATE_FTS)
        # Use indexed rowid lookups when replacing or deleting individual chunks.
        db.execute("CREATE TABLE IF NOT EXISTS ids (chunk_id TEXT PRIMARY KEY)")
        # 0 = new file, 1 = complete, 2 = a paired write is in progress.
        state = db.execute("PRAGMA user_version").fetchone()[0]
        rebuild = state == 2 or (state == 0 and collection_size() > 0)
        db.execute("PRAGMA user_version = 2")
        db.commit()
        yield  # Write to the authoritative Chroma collection.
        with db:
            if rebuild:
                db.execute("DELETE FROM passages")
                db.execute("DELETE FROM ids")
                entries = stored_passages()
            else:
                entries = changes
            for chunk_id, body in entries:
                if body:
                    db.execute("INSERT OR IGNORE INTO ids VALUES (?)", (chunk_id,))
                    db.execute(
                        "INSERT OR REPLACE INTO passages(rowid, chunk_id, body) "
                        "SELECT rowid, chunk_id, ? FROM ids WHERE chunk_id = ?",
                        (body, chunk_id),
                    )
                else:
                    db.execute(
                        "DELETE FROM passages WHERE rowid = "
                        "(SELECT rowid FROM ids WHERE chunk_id = ?)",
                        (chunk_id,),
                    )
                    db.execute("DELETE FROM ids WHERE chunk_id = ?", (chunk_id,))
            db.execute("PRAGMA user_version = 1")


class LexicalIndex(DatabaseAdapter[str, Set[str] | None, list[str] | None]):
    def __init__(
        self, passages: Iterable[tuple[str, str]] = (), *, path: Path | None = None
    ) -> None:
        self.path = path
        if path is not None:
            self._connection = sqlite3.connect(
                path.resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False
            )
            return
        self._connection = sqlite3.connect(":memory:", check_same_thread=False)
        try:
            self._connection.execute(_CREATE_FTS)
            self._connection.executemany("INSERT INTO passages VALUES (?, ?)", passages)
            self._connection.commit()
        except Exception:
            self.close()
            raise

    def search(
        self, query: str, filters: Set[str] | None, limit: int = 5
    ) -> list[str] | None:
        """Return None if a persistent index is awaiting recovery."""
        terms = dict.fromkeys(_QUERY_TERM.findall(query.casefold()))
        if not terms:
            return []
        match = " OR ".join(f'"{term}"' for term in terms)
        with self._connection:
            self._connection.execute("BEGIN")
            if (
                self.path is not None
                and self._connection.execute("PRAGMA user_version").fetchone()[0] != 1
            ):
                return None
            with closing(
                self._connection.execute(
                    "SELECT chunk_id FROM passages WHERE passages MATCH ? "
                    "ORDER BY bm25(passages), chunk_id",
                    (match,),
                )
            ) as rows:
                ids = (
                    chunk_id
                    for (chunk_id,) in rows
                    if filters is None or chunk_id in filters
                )
                return list(islice(ids, limit))

    def close(self) -> None:
        self._connection.close()
