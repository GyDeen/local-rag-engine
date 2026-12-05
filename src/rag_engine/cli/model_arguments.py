"""Model selection shared by indexing and retrieval commands."""

import argparse
import os

from rag_engine.settings import (
    DEFAULT_CROSS_ENCODER_MODEL,
    DEFAULT_DENSE_WEIGHT,
    DEFAULT_EMBEDDING_MODEL,
    RERANKERS,
    validate_dense_weight,
)


def add_model_arguments(
    parser: argparse.ArgumentParser,
    *,
    rerankers: tuple[str, ...] = RERANKERS,
    default_reranker: str = "cross_encoder",
) -> None:
    def parse_reranker(value: str) -> str:
        # argparse checks choices for explicit arguments but skips string defaults.
        if value not in rerankers:
            raise argparse.ArgumentTypeError(
                f"invalid reranker {value!r}. Choose from {', '.join(rerankers)}"
            )
        return value

    parser.add_argument(
        "--embedding-model",
        default=os.getenv("RAG_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL,
        help="Sentence Transformers embedding model. Overrides RAG_EMBEDDING_MODEL.",
    )
    parser.add_argument(
        "--reranker",
        type=parse_reranker,
        choices=rerankers,
        default=os.getenv("RAG_RERANKER") or default_reranker,
        help=(
            "Reranking strategy. "
            + ("'llm' uses agentic evidence search. " if "llm" in rerankers else "")
            + f"Defaults to RAG_RERANKER or {default_reranker}."
        ),
    )
    parser.add_argument(
        "--cross-encoder-model",
        default=os.getenv("RAG_CROSS_ENCODER_MODEL") or DEFAULT_CROSS_ENCODER_MODEL,
        help="Model for cross_encoder. Overrides RAG_CROSS_ENCODER_MODEL.",
    )


def add_retrieval_arguments(parser: argparse.ArgumentParser) -> None:
    def parse_dense_weight(value: str) -> float:
        try:
            weight = float(value)
            validate_dense_weight(weight)
        except ValueError as error:
            raise argparse.ArgumentTypeError(str(error)) from error
        return weight

    parser.add_argument(
        "--dense-weight",
        type=parse_dense_weight,
        default=os.getenv("RAG_DENSE_WEIGHT") or DEFAULT_DENSE_WEIGHT,
        help="Cosine weight in cross-encoder reranking (0–1; defaults to 0.15).",
    )
    parser.add_argument(
        "--hybrid-search",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Combine BM25 and dense retrieval. Use --no-hybrid-search for dense only.",
    )
