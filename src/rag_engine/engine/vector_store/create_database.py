from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rag_engine.logging_config import log_operation
from rag_engine.settings import DEFAULT_DATABASE_BACKEND, DEFAULT_DOCS_ROOT

from .backends import get_database_backend
from .data_chunking import (
    DEFAULT_MAX_CHUNK_TOKENS,
    TokenCounter,
    chunk_documents,
)
from .database_metadata_model import MetadataValue
from .metadata_extraction import MetadataFieldRule
from .process_chunks import embed_and_store_chunks

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


Tokenizer = Callable[..., Mapping[str, Any]]


def _count_tokens(tokenizer: Tokenizer, *texts: str) -> int:
    input_ids = tokenizer(*texts, add_special_tokens=True, truncation=False)[
        "input_ids"
    ]
    # Tolerate a one-item batch in addition to a flat list.
    if input_ids and isinstance(input_ids[0], list):
        input_ids = input_ids[0]
    return len(input_ids)


def _embedder_token_counter(embedder: "SentenceTransformer") -> TokenCounter:
    """Return an exact, non-truncating counter for the embedder's input path."""
    tokenizer = getattr(embedder, "tokenizer", None)
    if tokenizer is None or not callable(tokenizer):
        raise ValueError(
            "Token-budgeted indexing requires an embedder with a callable tokenizer"
        )
    default_prompt_name = getattr(embedder, "default_prompt_name", None)
    prompt = ""
    if default_prompt_name is not None:
        prompts = getattr(embedder, "prompts", None)
        if not isinstance(prompts, Mapping) or default_prompt_name not in prompts:
            raise ValueError(
                "Embedder default_prompt_name is not present in its prompts mapping"
            )
        prompt = prompts[default_prompt_name]

    return lambda text: _count_tokens(tokenizer, f"{prompt}{text}")


def _cross_encoder_budget(model_name: str) -> tuple[int, TokenCounter]:
    """Load tokenizer and window configuration without loading model weights."""
    from transformers import AutoConfig, AutoTokenizer
    from transformers.tokenization_utils_base import LARGE_INTEGER

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    config = AutoConfig.from_pretrained(model_name)
    limits = [
        limit
        for limit in (
            tokenizer.model_max_length,
            getattr(config, "max_position_embeddings", None),
        )
        if type(limit) is int and 0 < limit < LARGE_INTEGER
    ]
    if not limits:
        raise ValueError(f"Cross-encoder {model_name!r} must define an input window")
    # An empty query keeps the pair's special tokens in the passage budget.
    return min(limits), lambda text: _count_tokens(tokenizer, "", text)


@log_operation("Index construction")
def create_database(
    embedder: "SentenceTransformer",
    docs_root: str | Path = DEFAULT_DOCS_ROOT,
    *,
    metadata_by_document: Mapping[str, Mapping[str, MetadataValue]] | None = None,
    backend: str = DEFAULT_DATABASE_BACKEND,
    manifest_path: str | Path | None = None,
    metadata_fields: Mapping[str, MetadataFieldRule] | None = None,
    max_chunk_tokens: int | None = None,
    overlap_tokens: int = 0,
    cross_encoder_model: str | None = None,
    **settings: Any,
) -> int:
    """Create a fresh index, chunk and embed documents, and return the chunk count.

    The embedder and optional cross-encoder define the chunk budget. Store the
    larger passage token count when both are configured.
    """

    docs_path = Path(docs_root).resolve()
    if not docs_path.is_dir():
        raise FileNotFoundError(f"Documentation directory does not exist: {docs_path}")
    legacy_options = {"chunk_size", "overlap", "minimum_chunk_size"} & settings.keys()
    if legacy_options:
        names = ", ".join(sorted(legacy_options))
        raise ValueError(
            f"Character-based indexing options ({names}) were removed; use "
            "max_chunk_tokens and overlap_tokens"
        )
    effective_max = getattr(embedder, "max_seq_length", None)
    if type(effective_max) is not int or effective_max < 1:
        raise ValueError("Embedder must expose a positive integer max_seq_length")
    embedder_counter = _embedder_token_counter(embedder)
    token_counter = embedder_counter
    if cross_encoder_model is not None:
        cross_encoder_limit, count_passage = _cross_encoder_budget(cross_encoder_model)
        effective_max = min(effective_max, cross_encoder_limit)

        def count_for_both_models(text: str) -> int:
            return max(embedder_counter(text), count_passage(text))

        token_counter = count_for_both_models

    if max_chunk_tokens is None:
        max_chunk_tokens = min(DEFAULT_MAX_CHUNK_TOKENS, effective_max)
    if type(max_chunk_tokens) is not int or not 1 <= max_chunk_tokens <= effective_max:
        raise ValueError(
            f"max_chunk_tokens must be between 1 and the model input limit ({effective_max})"
        )

    chunks = chunk_documents(
        docs_root=docs_path,
        metadata_by_document=metadata_by_document,
        metadata_fields=metadata_fields,
        max_chunk_tokens=max_chunk_tokens,
        token_counter=token_counter,
        overlap_tokens=overlap_tokens,
    )
    if not chunks:
        raise ValueError(f"No documentation chunks found in {docs_path}")

    manifest_locations = (
        docs_path.parent / "debug" / "manifest.json",
        docs_path.parent / "manifest.json",
    )
    provenance = (
        Path(manifest_path)
        if manifest_path is not None
        else next((path for path in manifest_locations if path.is_file()), None)
    )
    if provenance is not None:
        from rag_engine.ingestion.convert import attach_provenance

        attach_provenance(chunks, provenance)

    database = get_database_backend(backend).create(**settings)
    embed_and_store_chunks(
        chunks,
        embedder,
        database,
        docs_root=docs_path,
        token_counter=embedder_counter,
        max_chunk_tokens=max_chunk_tokens,
    )
    return len(chunks)
