from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

from rag_common.exceptions import IndexingError
from rag_common.logging_config import log_operation

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

    from rag_index.chunking import TokenCounter

from rag_storage.base import ChunkStore
from rag_storage.models import Chunk

logger = logging.getLogger(__name__)


@log_operation("Index embedding and storage", error_type=IndexingError)
def embed_and_store_chunks(
    chunks: list[Chunk],
    embedder: "SentenceTransformer",
    database: ChunkStore,
    batch_size: int = 128,
    *,
    token_counter: TokenCounter,
    max_chunk_tokens: int,
    start_at: int = 0,
    checkpoint: Callable[[int], None] | None = None,
) -> None:
    """Embed and store source chunks in bounded batches during database creation."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    for start in range(start_at, len(chunks), batch_size):
        logger.debug(
            "Index batch started offset=%s total_chunks=%s", start, len(chunks)
        )
        _embed_and_store_batch(
            chunks[start : start + batch_size],
            embedder,
            database,
            token_counter,
            max_chunk_tokens,
        )
        if checkpoint is not None:
            checkpoint(min(start + batch_size, len(chunks)))
        logger.info(
            "Index progress stored_chunks=%s total_chunks=%s",
            min(start + batch_size, len(chunks)),
            len(chunks),
        )


def _embed_and_store_batch(
    chunks: list[Chunk],
    embedder: "SentenceTransformer",
    database: ChunkStore,
    token_counter: TokenCounter,
    max_chunk_tokens: int,
) -> None:
    passages = [chunk.text for chunk in chunks]
    for chunk, text in zip(chunks, passages, strict=True):
        token_count = token_counter(text)
        if token_count > max_chunk_tokens:
            raise ValueError(
                f"Chunk {chunk.chunk_id} has {token_count} model input tokens; "
                f"the configured maximum is {max_chunk_tokens}"
            )

    embeddings = embedder.encode(passages, normalize_embeddings=True)

    indexed_chunks = [
        replace(chunk, embedding=[float(value) for value in embedding])
        for chunk, embedding in zip(chunks, embeddings, strict=True)
    ]

    database.upsert_chunks(indexed_chunks)
