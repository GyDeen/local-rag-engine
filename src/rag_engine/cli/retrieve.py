import argparse
import json
from pathlib import Path

from rag_engine.cli.errors import run_cli
from rag_engine.cli.model_arguments import (
    add_model_arguments,
    add_retrieval_arguments,
)
from rag_engine.engine.llm.llm_callers import OLLAMA_HOST, OLLAMA_MODEL
from rag_engine.engine.rerank.factory import create_rerank_strategy
from rag_engine.engine.rerank.llm_reranker.callers import make_ollama_reranker
from rag_engine.engine.rerank.llm_reranker.pipeline import MAX_SEARCH_ROUNDS
from rag_engine.engine.retrieve.pipeline import retrieve_evidence
from rag_engine.engine.vector_store.backends import (
    available_database_backends,
    open_database,
)
from rag_engine.engine.vector_store.database_metadata_model import Chunk
from rag_engine.logging_config import configure_logging
from rag_engine.settings import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DATABASE_BACKEND,
    DEFAULT_DATABASE_PATH,
    DEFAULT_FILE_LIMIT,
)


def _parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retrieve and rerank documentation chunks for a question.",
    )
    parser.add_argument("question", help="Question to submit to document retrieval.")
    index = parser.add_argument_group("Stored index")
    backends = available_database_backends()
    if len(backends) > 1:
        index.add_argument(
            "--database-backend", choices=backends, default=DEFAULT_DATABASE_BACKEND
        )
    else:
        parser.set_defaults(
            database_backend=backends[0] if backends else DEFAULT_DATABASE_BACKEND
        )
    index.add_argument(
        "--database-path",
        type=Path,
        default=DEFAULT_DATABASE_PATH,
        help="Directory containing the database (default %(default)s).",
    )
    index.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION_NAME,
        help="Named index within that database (default %(default)s).",
    )
    add_model_arguments(parser)
    add_retrieval_arguments(parser)
    llm = parser.add_argument_group("LLM reranking only")
    llm.add_argument("--model", default=OLLAMA_MODEL)
    llm.add_argument("--host", default=OLLAMA_HOST)
    llm.add_argument(
        "--max-rounds",
        type=int,
        default=MAX_SEARCH_ROUNDS,
        help="Maximum supplementary search rounds.",
    )
    llm.add_argument(
        "--llm-file-limit",
        type=int,
        help=f"Maximum sources the LLM judge may select (default {DEFAULT_FILE_LIMIT}).",
    )
    parser.add_argument(
        "--chunk-limit",
        type=int,
        default=50,
        help="Number of highest-matching chunks to consider (default: 50).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/retrieval_results.json"),
        help="JSON output path used for retrieval evaluation.",
    )
    parser.add_argument(
        "--evidence-rank-limit",
        type=int,
        default=None,
        help="Expand from the first N ranked chunks (default 3).",
    )
    parser.add_argument(
        "--expansion-radius",
        type=int,
        help="Neighbours per side of each anchor (default 1, 0 for anchors only).",
    )
    args = parser.parse_args(argv)
    if args.llm_file_limit is not None and args.reranker != "llm":
        parser.error("--llm-file-limit requires --reranker llm")
    if args.reranker == "llm" and args.llm_file_limit is None:
        args.llm_file_limit = DEFAULT_FILE_LIMIT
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
    database = open_database(
        backend=arguments.database_backend,
        database_path=arguments.database_path,
        collection_name=arguments.collection,
    )
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(arguments.embedding_model)

    llm_options = {}
    if arguments.reranker == "llm":
        llm_options = {
            "llm_caller": make_ollama_reranker(
                model=arguments.model, host=arguments.host
            ),
            "file_limit": arguments.llm_file_limit,
        }

    rerank_strategy = create_rerank_strategy(
        arguments.reranker,
        cross_encoder_model=arguments.cross_encoder_model,
        dense_weight=arguments.dense_weight,
        **llm_options,
    )
    retrieval = retrieve_evidence(
        query_text=arguments.question,
        embedder=embedder,
        database=database,
        reranker=arguments.reranker,
        chunk_limit=arguments.chunk_limit,
        evidence_rank_limit=arguments.evidence_rank_limit,
        expansion_radius=arguments.expansion_radius,
        file_limit=arguments.llm_file_limit,
        rerank_strategy=rerank_strategy,
        hybrid_search=arguments.hybrid_search,
        max_rounds=arguments.max_rounds,
    )
    output = {
        "question": arguments.question,
        "results": [
            _chunk_to_evaluation_result(candidate.chunk)
            for candidate in retrieval.evidence
        ],
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        f"{json.dumps(output, indent=2)}\n",
        encoding="utf-8",
    )
    print(f"Retrieval results written to {arguments.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
