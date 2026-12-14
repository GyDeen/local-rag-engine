"""Command-line entry point for one-time documentation indexing."""

import argparse
import json
from pathlib import Path

from pydantic import TypeAdapter

from rag_engine.cli.errors import run_cli
from rag_engine.cli.model_arguments import (
    add_config_argument,
    add_model_arguments,
    resolve_arguments,
)
from rag_engine.engine.vector_store.create_database import create_database
from rag_engine.engine.vector_store.database_metadata_model import MetadataKey
from rag_engine.engine.vector_store.metadata_extraction import MetadataFieldRule
from rag_engine.logging_config import configure_logging
from rag_engine.settings import DEFAULT_MAX_CHUNK_TOKENS


def _parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a new documentation index once. Existing collections are rejected.",
        allow_abbrev=False,
    )
    add_config_argument(parser)
    parser.add_argument("--docs-root", type=Path)
    parser.add_argument("--database-backend")
    parser.add_argument("--database-path", type=Path)
    parser.add_argument("--collection")
    add_model_arguments(parser)
    parser.add_argument(
        "--manifest", type=Path, help="Original-source provenance manifest"
    )
    parser.add_argument(
        "--max-chunk-tokens",
        type=int,
        help=(
            "Maximum input tokens per chunk. Defaults to "
            f"{DEFAULT_MAX_CHUNK_TOKENS} or the smallest configured model window."
        ),
    )
    parser.add_argument(
        "--overlap-tokens",
        type=int,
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
    return resolve_arguments(parser, parser.parse_args(argv), indexing=True)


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

    retrieval = arguments.settings.retrieval
    index = arguments.settings.index
    count = create_database(
        embedder=SentenceTransformer(retrieval.embedding_model),
        docs_root=index.docs_root,
        max_chunk_tokens=index.max_chunk_tokens,
        overlap_tokens=index.overlap_tokens,
        cross_encoder_model=(
            retrieval.cross_encoder_model
            if retrieval.reranker == "cross_encoder"
            else None
        ),
        manifest_path=index.manifest,
        metadata_by_document=metadata,
        metadata_fields=metadata_fields,
        backend=retrieval.database_backend,
        database_path=retrieval.database_path,
        collection_name=retrieval.collection,
    )
    print(json.dumps({"collection": retrieval.collection, "indexed_chunks": count}))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
