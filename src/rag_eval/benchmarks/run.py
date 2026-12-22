"""Evaluate the ordinary document-Q&A application using held-out labels."""

import asyncio
import json
import random
import statistics
from collections.abc import Callable
from functools import partial
from math import ceil
from time import perf_counter
from typing import TYPE_CHECKING

from rag_common.config import BenchmarkSettings, Settings
from rag_common.exceptions import GenerationError
from rag_engine.serving.concurrency.retrieval import (
    ConcurrencyRetrievalConfig,
    RetrievalPool,
)
from rag_engine.serving.warmup import warmup_retrieval
from rag_eval import DEFAULT_EVALUATION_K
from rag_eval.cases import load_question_cases
from rag_eval.result_evaluation import (
    evaluate_result,
    page_metrics,
    source_metrics,
    summarize_question_results,
)

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def _sample_cases(cases: list[dict], limit: int | None, seed: int) -> list[dict]:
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

    async def retrieve_case(question: str) -> tuple[dict, float]:
        async with callers:
            started = perf_counter()
            response = await pool.run_call(partial(retrieve, question))
            return response, perf_counter() - started

    try:
        warmup_count = await warmup_retrieval(retrieve_case)
        started = perf_counter()
        async with asyncio.TaskGroup() as group:
            jobs = [
                group.create_task(retrieve_case(case["question"])) for case in cases
            ]
        retrieved = [job.result() for job in jobs]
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
        "warmup_requests": warmup_count,
    }


def load_cases(args: BenchmarkSettings) -> list[dict]:
    """Validate file inputs before models are loaded."""
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    cases = load_question_cases(args.cases)
    if not cases:
        raise ValueError("No evaluation cases found")
    if args.case_id is not None:
        for case in cases:
            if case["id"] == args.case_id:
                return [case]
        raise ValueError(f"Unknown benchmark case ID {args.case_id!r} in {args.cases}")
    return _sample_cases(cases, args.limit, args.seed)


def _benchmark_settings(profile: Settings) -> dict:
    """Record settings used by this run. Index construction is a separate operation."""
    benchmark = profile.benchmark
    retrieval = profile.retrieval
    inactive = set()
    if retrieval.reranker == "none":
        inactive.update(
            {"cross_encoder_model", "rerank_metadata", "rerank_limit", "dense_weight"}
        )
    elif not retrieval.hybrid_search:
        inactive.add("dense_weight")

    settings = {
        "retrieval": retrieval.model_dump(mode="json", exclude=inactive),
        "benchmark": benchmark.model_dump(mode="json"),
    }
    if benchmark.generate:
        settings["generation"] = profile.generation.model_dump(mode="json")
    elif benchmark.pack_prompt:
        settings["generation"] = profile.generation.model_dump(
            mode="json", include={"model", "context_length"}
        )
    return settings


def run_benchmark(
    profile: Settings,
    cases: list[dict],
    retrieve: Callable[[str], dict],
    *,
    generate: Callable[[str, list[dict]], dict] | None = None,
    evaluation_embedder: "SentenceTransformer | None" = None,
) -> dict:
    """Supply only the question to retrieval and score the returned rankings."""
    args = profile.benchmark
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
    page_names = tuple(
        name for name in args.metrics if name.startswith(("Page@", "Recall@", "MRR@"))
    )
    source_names = tuple(name for name in args.metrics if name not in page_names)
    if page_names:
        summary["page_metrics"] = page_metrics(results, page_names)
    if source_names:
        summary["source_metrics"] = source_metrics(results, source_names)
    if timing is not None:
        summary["retrieval_timing"] = timing
    report = {
        "dataset": args.dataset,
        "application_path": "RagService.retrieve_question",
        "summary": summary,
        "settings": _benchmark_settings(profile),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, ensure_ascii=False)
        output.write("\n")
    return report
