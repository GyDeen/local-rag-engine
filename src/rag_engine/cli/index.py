"""Command-line entry point for one-time documentation indexing."""

import argparse
import json
from pathlib import Path

from pydantic import TypeAdapter

from rag_engine.cli.errors import run_cli
from rag_engine.cli.model_arguments import add_model_arguments
from rag_engine.engine.vector_store.create_database import create_database
from rag_engine.engine.vector_store.data_chunking import DEFAULT_MAX_CHUNK_TOKENS
from rag_engine.engine.vector_store.database_metadata_model import MetadataKey
from rag_engine.engine.vector_store.metadata_extraction import MetadataFieldRule
from rag_engine.logging_config import configure_logging
from rag_engine.settings import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DATABASE_BACKEND,
    DEFAULT_DATABASE_PATH,
    DEFAULT_DOCS_ROOT,
)


def _parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a new documentation index once. Existing collections are rejected.",
        allow_abbrev=False,
    )
    parser.add_argument("--docs-root", type=Path, default=DEFAULT_DOCS_ROOT)
    parser.add_argument("--database-backend", default=DEFAULT_DATABASE_BACKEND)
    parser.add_argument("--database-path", type=Path, default=DEFAULT_DATABASE_PATH)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    add_model_arguments(parser)
    parser.add_argument(
        "--manifest", type=Path, help="Original-source provenance manifest"
    )
    parser.add_argument(
        "--max-chunk-tokens",
        type=int,
        help=(
            "Maximum input tokens per chunk across configured tokenizers. Defaults to "
            f"{DEFAULT_MAX_CHUNK_TOKENS} or the model's limit, whichever is lower."
        ),
    )
    parser.add_argument(
        "--overlap-tokens",
        type=int,
        default=0,
        help="Maximum input tokens repeated when splitting oversized blocks.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        help="JSON mapping of document paths relative to docs-root to filter metadata.",
    )
    parser.add_argument(
        "--metadata-fields",
        type=Path,
        help="JSON rules for extracting document metadata from labelled lines.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Load indexing dependencies and build one new collection."""

    configure_logging()
    arguments = _parse_arguments(argv)
    metadata = None
    if arguments.metadata is not None:
        metadata = json.loads(arguments.metadata.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or any(
            not isinstance(value, dict) for value in metadata.values()
        ):
            raise ValueError(
                "Document metadata must map document paths to JSON objects"
            )

    metadata_fields = None
    if arguments.metadata_fields is not None:
        metadata_fields = TypeAdapter(
            dict[MetadataKey, MetadataFieldRule]
        ).validate_json(arguments.metadata_fields.read_bytes())

    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(arguments.embedding_model)
    tokenizer_names = list(arguments.chunk_tokenizer)
    if arguments.reranker == "cross_encoder":
        tokenizer_names.insert(0, arguments.cross_encoder_model)
    additional_tokenizers = []
    if tokenizer_names:
        from transformers import AutoTokenizer

        additional_tokenizers = [
            embedder.tokenizer
            if name == arguments.embedding_model
            else AutoTokenizer.from_pretrained(name)
            for name in dict.fromkeys(tokenizer_names)
        ]

    count = create_database(
        embedder=embedder,
        docs_root=arguments.docs_root,
        max_chunk_tokens=arguments.max_chunk_tokens,
        overlap_tokens=arguments.overlap_tokens,
        additional_tokenizers=additional_tokenizers,
        manifest_path=arguments.manifest,
        metadata_by_document=metadata,
        metadata_fields=metadata_fields,
        backend=arguments.database_backend,
        database_path=arguments.database_path,
        collection_name=arguments.collection,
    )
    print(json.dumps({"collection": arguments.collection, "indexed_chunks": count}))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
