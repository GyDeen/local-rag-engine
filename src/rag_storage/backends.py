from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from rag_common.logging_config import log_operation
from rag_common.settings import DEFAULT_DATABASE_BACKEND
from rag_storage.base import ChunkSearch, ChunkStore


@dataclass(frozen=True)
class DatabaseBackend:
    """Separate factories for creating a new index and opening an existing one."""

    create: Callable[..., ChunkStore]
    open: Callable[..., ChunkSearch]
    open_writer: Callable[..., ChunkStore] | None = None


def _create_chroma(**settings: Any) -> ChunkStore:
    from rag_storage.chroma import create_chroma_database

    return create_chroma_database(**settings)


def _open_chroma(**settings: Any) -> ChunkSearch:
    from rag_storage.chroma import open_chroma_database

    return open_chroma_database(**settings)


def _open_chroma_writer(**settings: Any) -> ChunkStore:
    from rag_storage.chroma import _open_for_indexing

    return _open_for_indexing(**settings)


_BACKENDS = {
    "chroma": DatabaseBackend(_create_chroma, _open_chroma, _open_chroma_writer)
}


def _normalize_backend_name(backend: str) -> str:
    normalized = backend.strip().casefold()
    if not normalized:
        raise ValueError("Database backend name must not be empty")
    return normalized


def register_database_backend(
    backend: str,
    builder: Callable[..., ChunkStore],
    opener: Callable[..., ChunkSearch],
    *,
    replace: bool = False,
) -> None:
    """Register independent create and open factories for a backend."""

    normalized = _normalize_backend_name(backend)
    if normalized in _BACKENDS and not replace:
        raise ValueError(f"Database backend is already registered: {normalized}")
    _BACKENDS[normalized] = DatabaseBackend(builder, opener)


def available_database_backends() -> tuple[str, ...]:
    """Return the registered backend names."""

    return tuple(sorted(_BACKENDS))


def get_database_backend(backend: str) -> DatabaseBackend:
    """Resolve a backend without connecting to it."""

    try:
        return _BACKENDS[_normalize_backend_name(backend)]
    except KeyError as error:
        available = ", ".join(available_database_backends())
        raise ValueError(
            f"Unknown database backend {backend!r}. Available backends: {available}"
        ) from error


@log_operation("Database open")
def open_database(
    backend: str = DEFAULT_DATABASE_BACKEND,
    *,
    expected_embedding_model: str | None = None,
    **settings: Any,
) -> ChunkSearch:
    """Open an existing index; backend openers must never create or populate it."""

    factory = get_database_backend(backend)
    if factory.open_writer is not None and expected_embedding_model is not None:
        settings["embedding_model"] = expected_embedding_model
    return factory.open(**settings)
