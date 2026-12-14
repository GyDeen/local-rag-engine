import argparse
import json
from pathlib import Path

from rag_engine.cli.errors import run_cli
from rag_engine.cli.model_arguments import (
    add_config_argument,
    add_model_arguments,
    add_retrieval_arguments,
    resolve_arguments,
)
from rag_engine.engine.vector_store.backends import (
    available_database_backends,
)
from rag_engine.engine.vector_store.database_metadata_model import Chunk
from rag_engine.logging_config import configure_logging
from rag_engine.settings import (
    DEFAULT_FILE_LIMIT,
)


def _parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Retrieve one question or evaluate a dataset with --config.",
    )
    parser.add_argument(
        "question", nargs="?", help="Question to submit to document retrieval."
    )
    add_config_argument(parser)
    parser.add_argument(
        "--output", type=Path, help="Single-question or benchmark report destination"
    )
    batch = parser.add_argument_group("Benchmark overrides")
    batch.add_argument("--cases", type=Path)
    batch.add_argument("--k", type=int)
    batch.add_argument("--seed", type=int)
    batch.add_argument(
        "--case-limit",
        "--limit",
        dest="limit",
        type=int,
        help="Maximum benchmark questions",
    )
    batch.add_argument("--metrics", nargs="+")
    batch.add_argument("--retrieval-workers", type=int)
    batch.add_argument("--concurrent-requests", type=int)
    index = parser.add_argument_group("Stored index")
    backends = available_database_backends()
    if len(backends) > 1:
        index.add_argument("--database-backend", choices=backends, default=None)
    else:
        parser.set_defaults(database_backend=None)
    index.add_argument(
        "--database-path",
        type=Path,
        help="Directory containing the database.",
    )
    index.add_argument(
        "--collection",
        help="Named index within that database.",
    )
    add_model_arguments(parser)
    add_retrieval_arguments(parser)
    llm = parser.add_argument_group("LLM reranking only")
    llm.add_argument("--model")
    llm.add_argument("--host")
    llm.add_argument(
        "--llm-file-limit",
        type=int,
        help=f"Maximum sources the LLM judge may select (default {DEFAULT_FILE_LIMIT}).",
    )
    args = parser.parse_args(argv)
    if args.question is None:
        if any(
            x is not None
            for x in (args.model, args.host, args.llm_file_limit, args.max_rounds)
        ):
            parser.error("LLM reranking flags require a single question")
        return resolve_arguments(parser, args)
    if any(
        value is not None
        for value in (
            args.cases,
            args.k,
            args.seed,
            args.limit,
            args.metrics,
            args.retrieval_workers,
            args.concurrent_requests,
        )
    ):
        parser.error("Benchmark flags cannot accompany a single question")
    llm_options = any(
        x is not None
        for x in (args.model, args.host, args.llm_file_limit, args.max_rounds)
    )
    resolve_arguments(parser, args)
    if llm_options and args.settings.retrieval.reranker != "llm":
        parser.error("LLM reranking flags require --reranker llm")
    return args


def _chunk_to_evaluation_result(chunk: Chunk) -> dict[str, object]:
    """Serialize one retrieved chunk without its vector or indexed text."""

    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "source_path": chunk.source_path,
        "section": chunk.section,
        "start_offset": chunk.start_offset,
        "end_offset": chunk.end_offset,
        "token_count": chunk.token_count,
        "metadata": chunk.metadata,
    }


def main(argv: list[str] | None = None) -> int:
    """Assemble dependencies and run one retrieval request."""

    configure_logging()
    arguments = _parse_arguments(argv)
    if arguments.question is None:
        from rag_engine.cli.batch import retrieve_batch

        return retrieve_batch(arguments)
    service = arguments.settings.build_service()
    retrieval = service.retrieve_question(arguments.question)
    output = {
        "question": arguments.question,
        "results": [
            _chunk_to_evaluation_result(candidate.chunk)
            for candidate in retrieval.evidence
        ],
    }
    arguments.output = arguments.output or Path("output/retrieval_results.json")
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        f"{json.dumps(output, indent=2)}\n",
        encoding="utf-8",
    )
    print(f"Retrieval results written to {arguments.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
