"""Command-line entry point for offline indexing and recovery."""

import argparse
import json
from pathlib import Path

from pydantic import TypeAdapter

from rag_common.errors import run_cli
from rag_common.logging_config import configure_logging
from rag_common.model_arguments import (
    add_config_argument,
    add_model_arguments,
    resolve_arguments,
)
from rag_common.settings import DEFAULT_MAX_CHUNK_TOKENS
from rag_index.builder import IndexBuilder
from rag_index.metadata_extraction import MetadataFieldRule
from rag_storage.models import MetadataKey


def _parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a fresh index, resume interrupted work or sync documents offline.",
        allow_abbrev=False,
    )
    add_config_argument(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume",
        action="store_true",
        help="Continue a stopped build or sync with identical inputs.",
    )
    mode.add_argument(
        "--sync",
        action="store_true",
        help="Add and replace changed documents in an existing offline index.",
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help="With --sync, delete documents absent from the source tree.",
    )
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
    args = parser.parse_args(argv)
    if args.prune and not args.sync:
        parser.error("--prune requires --sync")
    return resolve_arguments(parser, args, indexing=True)


def main(argv: list[str] | None = None) -> int:
    """Run the selected offline index operation."""

    configure_logging()
    arguments = _parse_arguments(argv)
    index = arguments.settings.index
    metadata = None
    if index.metadata is not None:
        metadata = json.loads(index.metadata.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or any(
            not isinstance(value, dict) for value in metadata.values()
        ):
            raise ValueError(
                "Document metadata must map document paths to JSON objects"
            )

    metadata_fields = None
    if index.metadata_fields is not None:
        metadata_fields = TypeAdapter(
            dict[MetadataKey, MetadataFieldRule]
        ).validate_json(index.metadata_fields.read_bytes())

    from sentence_transformers import SentenceTransformer

    retrieval = arguments.settings.retrieval
    builder = IndexBuilder(
        embedder=SentenceTransformer(retrieval.embedding_model),
        docs_root=index.docs_root,
        embedding_model=retrieval.embedding_model,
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
    if arguments.resume:
        count = builder.resume()
    elif arguments.sync:
        count = builder.sync(prune=arguments.prune)
    else:
        count = builder.create()
    print(json.dumps({"collection": retrieval.collection, "indexed_chunks": count}))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
