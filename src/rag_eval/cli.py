"""Command-line interface for benchmark and evaluation profiles."""

import argparse
import json
from pathlib import Path

from rag_common.config import BenchmarkSettings
from rag_common.logging_config import configure_logging
from rag_common.model_arguments import (
    add_config_argument,
    add_model_arguments,
    add_retrieval_arguments,
    explicit,
    resolve_arguments,
)
from rag_storage.backends import available_database_backends


def _parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Run a retrieval or generation benchmark, or judge a batch of answers.",
        epilog="For free-form questions, use POST /api/v1/retrieve or /api/v1/ask.",
    )
    add_config_argument(parser)
    parser.add_argument("--cases", type=Path, help="Override the profile's JSONL file.")
    parser.add_argument("--database-backend", choices=available_database_backends())
    parser.add_argument("--database-path", type=Path)
    parser.add_argument("--collection")
    add_model_arguments(parser)
    add_retrieval_arguments(parser)
    parser.add_argument(
        "--file-limit", type=int, help="Maximum evidence sources per question."
    )
    parser.add_argument("--model", help="Ollama model used for answering.")
    parser.add_argument("--host", help="Ollama server address.")
    parser.add_argument("--context-length", type=int)

    benchmark = parser.add_argument_group("Benchmark profile")
    benchmark.add_argument(
        "--generate",
        action=argparse.BooleanOptionalAction,
        help="Override benchmark.generate for this run. The default comes from the profile.",
    )
    benchmark.add_argument("--output", type=Path, help="New benchmark report path.")
    selection = benchmark.add_mutually_exclusive_group()
    selection.add_argument(
        "--case-id", help="Select one exact case ID before sampling."
    )
    selection.add_argument(
        "--case-limit",
        "--limit",
        dest="limit",
        type=int,
        help="Maximum number of cases.",
    )
    benchmark.add_argument("--k", type=int)
    benchmark.add_argument("--seed", type=int)
    benchmark.add_argument("--metrics", nargs="+")
    benchmark.add_argument("--retrieval-workers", type=int)
    benchmark.add_argument("--concurrent-requests", type=int)

    evaluation = parser.add_argument_group("Evaluation profile")
    evaluation.add_argument("--case-ids", nargs="+", help="Judge only these case IDs.")
    evaluation.add_argument(
        "--input-results", type=Path, nargs="+", help="Judge saved answers."
    )
    evaluation.add_argument("--output-dir", type=Path)

    args = resolve_arguments(parser, parser.parse_args(argv))
    if args.settings.benchmark is not None:
        if args.input_results or args.case_ids or args.output_dir:
            parser.error(
                "--input-results, --case-ids and --output-dir require an evaluation "
                "profile. Use --case-id and --output for benchmarks."
            )
    elif args.settings.evaluation is not None:
        if explicit(args, BenchmarkSettings.model_fields.keys() - {"cases"}):
            parser.error(
                "Benchmark options require a benchmark profile. "
                "Use --case-ids and --output-dir for evaluation."
            )
    else:
        parser.error("Select a profile with a benchmark or evaluation section.")
    return args


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = _parse_arguments(argv)
    from . import batch

    benchmark = args.settings.benchmark
    if benchmark is not None:
        report = batch.run_benchmark_profile(args.settings)
        if benchmark.case_id is not None:
            print(json.dumps(report["results"][0], indent=2, ensure_ascii=False))
        else:
            print(json.dumps(report["summary"], indent=2))
        return 0

    return batch.run_evaluation(
        args.settings,
        case_ids=args.case_ids,
        input_results=args.input_results,
        output_dir=args.output_dir or Path("output"),
    )
