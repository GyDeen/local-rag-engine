from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from filelock import FileLock

from rag_common.exceptions import IndexingError
from rag_common.logging_config import log_operation
from rag_common.settings import (
    DEFAULT_DATABASE_BACKEND,
    DEFAULT_DATABASE_PATH,
    DEFAULT_DOCS_ROOT,
    DEFAULT_MAX_CHUNK_TOKENS,
    DEFAULT_OVERLAP_TOKENS,
)
from rag_index.chunking import (
    TokenCounter,
    chunk_documents,
)
from rag_index.embedding import embed_and_store_chunks
from rag_index.lifecycle import fingerprints, run_build
from rag_index.metadata_extraction import MetadataFieldRule
from rag_storage.backends import get_database_backend
from rag_storage.manifest import BuildSettings
from rag_storage.models import AttributeValue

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
    metadata_by_document: Mapping[str, Mapping[str, AttributeValue]] | None = None,
    backend: str = DEFAULT_DATABASE_BACKEND,
    manifest_path: str | Path | None = None,
    metadata_fields: Mapping[str, MetadataFieldRule] | None = None,
    max_chunk_tokens: int | None = None,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    cross_encoder_model: str | None = None,
    embedding_model: str | None = None,
    resume: bool = False,
    sync: bool = False,
    prune: bool = False,
    **settings: Any,
) -> int:
    """Build, resume or sync an offline index. Return total stored chunks.

    The embedder and optional cross-encoder define the chunk budget. Store the
    larger passage token count when both are configured.
    """

    docs_path = Path(docs_root).resolve()
    if not docs_path.is_dir():
        raise FileNotFoundError(f"Documentation directory does not exist: {docs_path}")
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

    manifest_locations = (
        docs_path.parent / "debug" / "manifest.json",
        docs_path.parent / "manifest.json",
    )
    provenance = (
        Path(manifest_path)
        if manifest_path is not None
        else next((path for path in manifest_locations if path.is_file()), None)
    )
    make_chunks = partial(
        chunk_documents,
        docs_root=docs_path,
        manifest_path=provenance,
        metadata_by_document=metadata_by_document,
        metadata_fields=metadata_fields,
        max_chunk_tokens=max_chunk_tokens,
        token_counter=token_counter,
        overlap_tokens=overlap_tokens,
    )
    factory = get_database_backend(backend)
    write = partial(
        embed_and_store_chunks,
        embedder=embedder,
        token_counter=embedder_counter,
        max_chunk_tokens=max_chunk_tokens,
    )
    if factory.open_writer is None:
        if resume or sync or prune:
            raise IndexingError("This backend does not support incremental indexing")
        chunks = make_chunks()
        if not chunks:
            raise ValueError(f"No documentation chunks found in {docs_path}")
        write(chunks, database=factory.create(**settings))
        return len(chunks)

    if (resume and sync) or (prune and not sync):
        raise ValueError("Choose --resume or --sync. Only --sync accepts --prune.")
    model = embedding_model or getattr(embedder.tokenizer, "name_or_path", None)
    prompt_name = getattr(embedder, "default_prompt_name", None)
    config = BuildSettings(
        embedding_model=(
            model if isinstance(model, str) and model else type(embedder).__qualname__
        ),
        embedding_prompt=(
            embedder.prompts[prompt_name] if prompt_name is not None else ""
        ),
        cross_encoder_model=cross_encoder_model,
        max_chunk_tokens=max_chunk_tokens,
        overlap_tokens=overlap_tokens,
    )
    scan = partial(
        fingerprints, docs_path, provenance, metadata_by_document, metadata_fields
    )
    if config.overlap_tokens >= config.max_chunk_tokens:
        raise ValueError("overlap_tokens must be smaller than max_chunk_tokens")
    if not any(docs_path.rglob("*.md")):
        raise ValueError(f"No documentation chunks found in {docs_path}")
    path = Path(settings.get("database_path", DEFAULT_DATABASE_PATH))
    if (resume or sync) and not path.is_dir():
        raise FileNotFoundError(f"No index at {path}")
    path.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path / ".index-writer.lock"), timeout=0):
        return run_build(
            factory,
            config,
            settings,
            scan,
            make_chunks,
            write,
            resume=resume,
            sync=sync,
            prune=prune,
        )
