"""Model selection shared by indexing and retrieval commands."""

import argparse
import os

from rag_engine.settings import (
    DEFAULT_CROSS_ENCODER_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    RERANKERS,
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
