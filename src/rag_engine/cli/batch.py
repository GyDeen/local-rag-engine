"""CLI boundary for offline scoring. Single requests never import evaluators."""

import argparse
import json
import re
from functools import partial
from pathlib import Path
from typing import Any

from rag_engine.runtime.config import Settings
from rag_engine.runtime.service import question_result
from rag_engine.serving.answers import answer_evidence_fits, answer_question
from rag_eval import judge_results
from rag_eval.benchmarks.run import load_cases, run_benchmark
from rag_eval.cases import load_question_cases, reference_answers


def _benchmark(config: Settings) -> int:
    if config.retrieval.reranker == "llm":
        raise ValueError("Benchmarks support none or cross_encoder reranking")
    cases = load_cases(config.benchmark)
    service = config.build_service()
    args = config.benchmark
    window = config.generation.context_length

    def retrieve(question):
        fits = None
        if args.generate or args.pack_prompt:
            fits = answer_evidence_fits(question, config.generation.model, window)
        retrieval = service.retrieve_question(question, evidence_fits=fits)
        response = question_result(question, retrieval)
        # Keep ranking labels out of generation and preserve repeated pages.
        response["ranked_chunks"] = [
            {
                "chunk_id": item.chunk.chunk_id,
                "source": item.chunk.metadata.get(
                    "source_document", item.chunk.document_id
                ),
                "pages": item.chunk.metadata.get("source_pages", []),
                "section": item.chunk.section,
            }
            for item in retrieval.ranked
        ]
        return response

    generate = (
        partial(
            answer_question,
            model=config.generation.model,
            host=config.generation.host,
            context_length=window,
        )
        if args.generate
        else None
    )
    evaluation_embedder = service.runtime.embedder if args.cosine else None
    report = run_benchmark(
        config,
        cases,
        retrieve,
        generate=generate,
        evaluation_embedder=evaluation_embedder,
    )
    print(json.dumps(report["summary"], indent=2))
    return 0


def retrieve_batch(arguments: argparse.Namespace) -> int:
    config = arguments.settings
    if config.benchmark is None:
        raise ValueError("Expected a benchmark profile")
    if config.benchmark.generate:
        raise ValueError("Use the answer CLI for generation benchmarks")
    return _benchmark(config)


def _generate_and_judge(
    arguments: argparse.Namespace,
    config: Settings,
    reference_document: dict[str, Any],
    judge_caller: Any,
) -> int:
    """Retrieve and generate for each question, judging those with references."""
    generation = config.generation
    cases = load_question_cases(config.evaluation.cases)
    if not cases:
        raise ValueError("No evaluation questions found")
    if arguments.case_ids:
        wanted = set(arguments.case_ids)
        unknown = wanted - {case["id"] for case in cases}
        if unknown:
            raise ValueError(
                f"Unknown evaluation case IDs: {', '.join(sorted(unknown))}"
            )
        cases = [case for case in cases if case["id"] in wanted]
    references = reference_answers(reference_document)

    service = config.build_service()
    evaluation_embedder = service.runtime.embedder
    if (
        "cosine" in config.evaluation.judges
        and config.evaluation.model != config.retrieval.embedding_model
        and any(case["id"] in references for case in cases)
    ):
        from sentence_transformers import SentenceTransformer

        evaluation_embedder = SentenceTransformer(config.evaluation.model)

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    model_slug = generation.model.replace(":", "-").replace("/", "-")

    for position, case in enumerate(cases, start=1):
        identifier, question = case["id"], case["question"]
        response = service.ask(
            question,
            evidence_fits=answer_evidence_fits(
                question, generation.model, generation.context_length
            ),
        )
        generated = answer_question(
            question,
            response["evidence"],
            model=generation.model,
            host=generation.host,
            context_length=generation.context_length,
        )
        result = {
            "id": identifier,
            "configuration": config.model_dump(
                mode="json", include={"retrieval", "generation"}
            ),
            **response,
            **generated,
        }
        if identifier in references:
            result["evaluation_configuration"] = config.evaluation.model_dump(
                mode="json"
            )
            result["evaluation"] = judge_results.judge(
                references[identifier],
                result,
                config.evaluation,
                evaluation_embedder,
                judge_caller,
            )

        case_slug = re.sub(r"[^a-zA-Z0-9_.-]", "-", identifier)
        output_path = arguments.output_dir / (
            f"{position:04d}-{case_slug}-{model_slug}-{config.retrieval.reranker}-all.json"
        )
        output_path.write_text(
            f"{json.dumps(result, indent=2, ensure_ascii=False)}\n",
            encoding="utf-8",
        )
        print(f"Wrote result for {identifier}: {output_path}")

    return 0


def answer_batch(arguments: argparse.Namespace) -> int:
    config = arguments.settings
    if config.benchmark is not None:
        if not config.benchmark.generate:
            raise ValueError("Use the retrieve CLI for retrieval-only benchmarks")
        if arguments.input_results or arguments.case_ids or arguments.output_dir:
            raise ValueError(
                "Use --cases with a benchmark profile. Saved results, case IDs and output directories require a judging profile."
            )
        return _benchmark(config)
    if config.evaluation is None:
        raise ValueError("Batch answers require benchmark or evaluation settings")
    arguments.output_dir = arguments.output_dir or Path("output")
    judge_caller = None
    if "llm" in config.evaluation.judges:
        judge_caller = judge_results.build_judge_caller(config.evaluation.llm)

    with config.evaluation.reference_answers.open(encoding="utf-8") as handle:
        reference_document = json.load(handle)
    if arguments.input_results:
        return judge_results.judge_saved_results(
            input_results=arguments.input_results,
            output_dir=arguments.output_dir,
            settings=config.evaluation,
            reference_document=reference_document,
            judge_caller=judge_caller,
            case_ids=arguments.case_ids,
        )
    return _generate_and_judge(arguments, config, reference_document, judge_caller)
