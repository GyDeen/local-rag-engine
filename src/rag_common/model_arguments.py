"""Resolve explicit CLI options over the selected JSON profile."""

import argparse
import os
from collections.abc import Iterable
from pathlib import Path

from rag_common.config import (
    BenchmarkSettings,
    GenerationSettings,
    IndexSettings,
    RetrievalSettings,
    load_config,
)
from rag_common.settings import RERANK_METADATA_MODES, RERANKERS


def add_config_argument(parser: argparse.ArgumentParser) -> None:
    path = os.getenv("RAG_CONFIG", "").strip()
    parser.add_argument(
        "--config",
        type=Path,
        required=not path,
        default=path or None,
        help="JSON profile (required unless RAG_CONFIG is set).",
    )


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--embedding-model")
    parser.add_argument("--reranker", choices=RERANKERS)
    parser.add_argument("--cross-encoder-model")


def add_retrieval_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--rerank-limit", type=int, help="Maximum hits scored by the cross-encoder."
    )
    parser.add_argument(
        "--dense-weight", type=float, help="Stage 1 score weight in hybrid reranking."
    )
    parser.add_argument(
        "--rerank-metadata",
        choices=RERANK_METADATA_MODES,
        help="Cross-encoder scoring prefix. Manual uses the stored document title.",
    )
    parser.add_argument(
        "--hybrid-search",
        action=argparse.BooleanOptionalAction,
        help="Combine BM25 and dense retrieval. Use --no-hybrid-search for dense only.",
    )
    parser.add_argument("--chunk-limit", type=int, help="Stage 1 candidate depth.")
    parser.add_argument(
        "--evidence-rank-limit", type=int, help="Number of ranked anchors to expand."
    )
    parser.add_argument(
        "--expansion-radius",
        type=int,
        help="Neighbours per anchor side. Zero selects anchors only.",
    )


def explicit(args: argparse.Namespace, names: Iterable[str]) -> dict:
    """An absent flag is None. False, zero and empty strings are explicit."""
    return {
        name: str(value) if isinstance(value, Path) else value
        for name in names
        if (value := getattr(args, name, None)) is not None
    }


def resolve_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace, *, indexing: bool = False
) -> argparse.Namespace:
    overrides = {
        "retrieval": explicit(args, RetrievalSettings.model_fields),
        "generation": explicit(args, GenerationSettings.model_fields),
    }
    if indexing:
        overrides["index"] = explicit(args, IndexSettings.model_fields)
    else:
        overrides["benchmark"] = explicit(args, BenchmarkSettings.model_fields)
        if "limit" in overrides["benchmark"]:
            # An explicit sample replaces a case selected by the profile.
            overrides["benchmark"]["case_id"] = None
        if overrides["benchmark"].get("generate") is False:
            # Answer similarity is undefined for a retrieval-only run.
            overrides["benchmark"]["cosine"] = False
        overrides["evaluation"] = explicit(args, ("cases",))
    try:
        args.settings = load_config(args.config, overrides)
    except (OSError, ValueError) as error:
        parser.error(f"{args.config}: {error}")
    if indexing and args.settings.index is None:
        parser.error("An index section is required for indexing")
    return args
