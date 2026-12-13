from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING

from rag_engine.exceptions import IndexingError
from rag_engine.logging_config import log_operation

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

    from .data_chunking import TokenCounter

from .base import ChunkStore
from .database_metadata_model import Chunk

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
) -> None:
    """Embed and store source chunks in bounded batches during database creation."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    for start in range(0, len(chunks), batch_size):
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
    texts = [chunk.text for chunk in chunks]

    passages = [
        chunk.table_context + text for chunk, text in zip(chunks, texts, strict=True)
    ]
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
