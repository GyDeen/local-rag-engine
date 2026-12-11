"""Evaluate the ordinary document-Q&A application using held-out labels."""

import argparse
import asyncio
import json
import random
import statistics
from collections.abc import Callable
from functools import partial
from math import ceil
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

from rag_engine.cli.errors import run_cli
from rag_engine.cli.model_arguments import add_model_arguments
from rag_engine.engine.llm.llm_callers import OLLAMA_HOST
from rag_engine.exceptions import GenerationError
from rag_engine.logging_config import configure_logging
from rag_engine.runtime import RagRuntime, RagService, RetrievalOptions
from rag_engine.serving.answers import answer_evidence_fits, answer_question
from rag_engine.serving.concurrency.retrieval import (
    ConcurrencyRetrievalConfig,
    RetrievalPool,
)
from rag_engine.settings import (
    DEFAULT_EVIDENCE_CHAR_BUDGET,
    DEFAULT_EVIDENCE_MIN_CHUNK_CHARS,
    DEFAULT_FILE_LIMIT,
    DEFAULT_OLLAMA_MODEL,
)
from rag_eval import DEFAULT_EVALUATION_K
from rag_eval.cases import load_question_cases
from rag_eval.result_evaluation import (
    evaluate_result,
    summarize_question_results,
)

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def _cases(path: Path, limit: int | None, seed: int) -> list[dict]:
    cases = load_question_cases(path)
    if limit is None or limit >= len(cases):
        return cases
    rng = random.Random(seed)
    if any(case.get("answerable") is None for case in cases):
        return rng.sample(cases, limit)
    answerable = [case for case in cases if case["answerable"]]
    other = [case for case in cases if not case["answerable"]]
    if not answerable or not other or limit == 1:
        return rng.sample(cases, limit)
    count = round(limit * len(answerable) / len(cases))
    count = min(len(answerable), limit - 1, max(1, limit - len(other), count))
    sample = rng.sample(answerable, count) + rng.sample(other, limit - count)
    return sorted(sample, key=lambda case: case["id"])


def _run_case(
    case: dict,
    retrieve: Callable[[str], dict],
    generate: Callable[[str, list[dict]], dict] | None = None,
    evaluation_embedder: "SentenceTransformer | None" = None,
    *,
    k: int = DEFAULT_EVALUATION_K,
) -> dict:
    response = retrieve(case["question"])
    error = None
    if generate is not None:
        try:
            response.update(generate(case["question"], response["evidence"]))
        except (ValueError, GenerationError) as failure:
            error = str(failure)
    return _score_case(case, response, error, evaluation_embedder, k=k)


def _score_case(
    case: dict,
    response: dict,
    error: str | None,
    evaluation_embedder: "SentenceTransformer | None",
    *,
    k: int,
) -> dict:
    result = {
        "id": case["id"],
        "expected_answerable": case.get("answerable"),
        "reference_answer": case.get("answer"),
        "references": case.get("references", []),
        "required_steps": case.get("required_steps", []),
        "category": case.get("category"),
        "application": response,
        "generation_error": error,
    }
    result.update(
        evaluate_result(
            case, result, evaluation_embedder, k=k, result_format="benchmark_row"
        )
    )
    return result


async def _run_retrieval_cases(
    cases: list[dict],
    retrieve: Callable[[str], dict],
    *,
    workers: int,
    concurrent_requests: int,
    k: int,
) -> tuple[list[dict], dict]:
    pool = RetrievalPool(
        ConcurrencyRetrievalConfig(workers, max(0, concurrent_requests - workers))
    )
    callers = asyncio.Semaphore(concurrent_requests)

    async def retrieve_case(case: dict) -> tuple[dict, float]:
        async with callers:
            started = perf_counter()
            response = await pool.run_call(partial(retrieve, case["question"]))
            return response, perf_counter() - started

    async def retrieve_batch(batch: list[dict]) -> list[tuple[dict, float]]:
        async with asyncio.TaskGroup() as group:
            jobs = [group.create_task(retrieve_case(case)) for case in batch]
        return [job.result() for job in jobs]

    try:
        warmup = cases[:concurrent_requests]
        await retrieve_batch(warmup)
        started = perf_counter()
        retrieved = await retrieve_batch(cases)
        elapsed = perf_counter() - started
    finally:
        await pool.close()

    results = []
    for case, (response, latency) in zip(cases, retrieved, strict=True):
        result = _score_case(case, response, None, None, k=k)
        result["retrieval_seconds"] = latency
        results.append(result)
    latencies = sorted(latency for _, latency in retrieved)
    return results, {
        "wall_seconds": elapsed,
        "queries_per_second": len(cases) / elapsed,
        "p50_ms": statistics.median(latencies) * 1000,
        "p95_ms": latencies[ceil(0.95 * len(latencies)) - 1] * 1000,
        "warmup_requests": len(warmup),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path, help="Processed benchmark corpus")
    parser.add_argument(
        "--cases", type=Path, help="Benchmark questions and labels in JSONL"
    )
    parser.add_argument("--docs-root", type=Path, help="Normalized application corpus")
    parser.add_argument("--database-path", type=Path)
    parser.add_argument("--collection", default="benchmark")
    add_model_arguments(
        parser, rerankers=("none", "cross_encoder"), default_reranker="none"
    )
    parser.add_argument("--chunk-limit", type=int, default=50)
    parser.add_argument("--file-limit", type=int, default=DEFAULT_FILE_LIMIT)
    parser.add_argument("--evidence-rank-limit", type=int)
    parser.add_argument(
        "--evidence-min-chunk-chars",
        type=int,
        default=DEFAULT_EVIDENCE_MIN_CHUNK_CHARS,
        help="Minimum evidence length in characters. Use 0 to score short passages.",
    )
    parser.add_argument("--char-budget", type=int, default=DEFAULT_EVIDENCE_CHAR_BUDGET)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retrieval-workers", type=int, default=1)
    parser.add_argument("--concurrent-requests", type=int, default=1)
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_EVALUATION_K,
        help="Scoring cutoff for ranked evidence and answer citations (default: %(default)s)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--generation-context-length",
        type=int,
        help="Pack local evidence for this generation window, including in retrieval-only runs.",
    )
    parser.add_argument("--model", help="Omit to measure retrieval only")
    parser.add_argument(
        "--cosine",
        action="store_true",
        help="Score generated answers against reference text, citations, and answerability",
    )
    parser.add_argument("--host", default=OLLAMA_HOST)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    configure_logging()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.k < 1:
        parser.error("--k must be positive")
    if args.retrieval_workers < 1 or args.concurrent_requests < 1:
        parser.error("--retrieval-workers and --concurrent-requests must be positive")
    if args.model and (args.retrieval_workers != 1 or args.concurrent_requests != 1):
        parser.error("Concurrent benchmark runs require retrieval-only mode")
    if args.cosine and not args.model:
        parser.error("--cosine requires --model")
    if args.output and args.output.exists():
        parser.error("Output exists; choose a new filename")
    root = args.dataset_root.resolve()
    docs_root = args.docs_root or next(
        (
            path
            for path in (root / "ingested" / "docs", root / "documents", root / "docs")
            if path.is_dir()
        ),
        root / "documents",
    )
    cases = _cases(args.cases or root / "cases.jsonl", args.limit, args.seed)
    if not cases:
        parser.error("No evaluation cases found")
    service = RagService(
        RagRuntime.load(
            database_path=args.database_path or root / "index",
            collection=args.collection,
            embedding_model=args.embedding_model,
            reranker=args.reranker,
            cross_encoder_model=args.cross_encoder_model,
            file_limit=args.file_limit,
        ),
        RetrievalOptions(
            docs_root=docs_root,
            chunk_limit=args.chunk_limit,
            evidence_char_budget=args.char_budget,
            evidence_min_chunk_chars=args.evidence_min_chunk_chars,
            evidence_rank_limit=args.evidence_rank_limit,
        ),
    )
    if (
        args.generation_context_length is not None
        and args.generation_context_length < 1
    ):
        parser.error("--generation-context-length must be positive")
    window = args.generation_context_length or 8192

    def retrieve_for_generation(question):
        return service.ask(
            question,
            evidence_fits=answer_evidence_fits(
                question, args.model or DEFAULT_OLLAMA_MODEL, window
            ),
        )

    retrieve = (
        retrieve_for_generation
        if args.model or args.generation_context_length
        else service.ask
    )
    generate = (
        partial(
            answer_question, model=args.model, host=args.host, context_length=window
        )
        if args.model
        else None
    )
    evaluation_embedder = service.runtime.embedder if args.cosine else None
    if generate is None:
        results, timing = asyncio.run(
            _run_retrieval_cases(
                cases,
                retrieve,
                workers=args.retrieval_workers,
                concurrent_requests=args.concurrent_requests,
                k=args.k,
            )
        )
    else:
        results = [
            _run_case(case, retrieve, generate, evaluation_embedder, k=args.k)
            for case in cases
        ]
        timing = None
    summary = summarize_question_results(results)
    if timing is not None:
        summary["retrieval_timing"] = timing
    report = {
        "dataset": root.name,
        "application_path": "RagService.ask",
        "summary": summary,
        "settings": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "results": results,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2, ensure_ascii=False)
            output.write("\n")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
