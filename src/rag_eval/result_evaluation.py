"""Score and summarize document-question results."""

import statistics
from math import log2

from rag_eval.cosine.result_evaluation import (
    evaluate_output_files,
    evaluate_result,
    reference_coverage,
)


def page_metrics(results: list[dict], metrics: tuple[str, ...]) -> dict:
    """Score distinct source/page pairs once per case, excluding cases without page labels."""
    scores = {name: [] for name in metrics}
    for row in results:
        gold = {
            (ref["source"], ref["page"])
            for ref in row["references"]
            if ref.get("page") is not None
        }
        if not gold:
            continue
        ordered = dict.fromkeys(
            (chunk["source"], page)
            for chunk in row["application"]["ranked_chunks"]
            for page in chunk["pages"]
        )
        ranks = [rank for rank, pair in enumerate(ordered, 1) if pair in gold]
        for name, values in scores.items():
            metric, cutoff = name.split("@")
            k = int(cutoff)
            if metric == "MRR":
                score = 1 / ranks[0] if ranks and ranks[0] <= k else 0
            elif metric == "Page":
                score = int(bool(ranks) and ranks[0] == 1)
            else:
                score = sum(rank <= k for rank in ranks) / len(gold)
            values.append(score)
    return _means(scores)


def _means(scores: dict[str, list[float]]) -> dict:
    return {
        name: {
            "mean": statistics.mean(values) if values else None,
            "cases": len(values),
        }
        for name, values in scores.items()
    }


def source_metrics(results: list[dict], metrics: tuple[str, ...]) -> dict:
    """Score distinct documents in rank order, excluding questions without gold sources."""

    def dcg(grades: list[int]) -> float:
        return sum(
            (2**grade - 1) / log2(rank + 1) for rank, grade in enumerate(grades, 1)
        )

    scores = {name: [] for name in metrics}
    for row in results:
        gold = {
            ref["source"]: ref.get("grade", 1)
            for ref in row["references"]
            if ref.get("grade", 1) > 0
        }
        if not gold:
            continue
        sources = dict.fromkeys(
            chunk["source"] for chunk in row["application"]["ranked_chunks"]
        )
        grades = [gold.get(source, 0) for source in sources]
        for name, values in scores.items():
            metric, depth = name.split("@")
            cutoff = int(depth)
            top = grades[:cutoff]
            if metric == "Hit":
                value = int(any(top))
            elif metric == "SourceRecall":
                value = sum(grade > 0 for grade in top) / len(gold)
            elif metric == "SourceMRR":
                value = next(
                    (1 / rank for rank, grade in enumerate(top, 1) if grade), 0
                )
            elif metric == "nDCG":
                value = dcg(top) / dcg(sorted(gold.values(), reverse=True)[:cutoff])
            else:
                raise ValueError(f"Unknown source metric {name}")
            values.append(value)
    return _means(scores)


def summarize_question_results(results: list[dict]) -> dict:
    """Aggregate populated scores and count cases by answerability."""
    summary = {"cases": len(results)}
    for metric in (
        "gold_source_recall",
        "gold_page_recall",
        "gold_section_recall",
        "expanded_gold_page_recall",
        "distinct_page_recall",
    ):
        values = [row[metric] for row in results if row.get(metric) is not None]
        summary[f"mean_{metric}"] = statistics.mean(values) if values else None
        summary[f"{metric}_cases"] = len(values)
    answerable = [row for row in results if row["expected_answerable"] is True]
    other = [row for row in results if row["expected_answerable"] is False]
    summary.update(
        answerable_cases=len(answerable),
        unanswerable_cases=len(other),
        unlabelled_cases=len(results) - len(answerable) - len(other),
        mean_evidence_characters=statistics.mean(
            sum(len(item["text"]) for item in row["application"]["evidence"])
            for row in results
        ),
        generation_errors=sum(row["generation_error"] is not None for row in results),
    )
    generated = any(
        row["application"].get("status") or row["generation_error"] for row in results
    )
    for name, rows, status in (
        ("answered_on_answerable", answerable, "answered"),
        ("abstained_on_unanswerable", other, "insufficient_evidence"),
    ):
        summary[name] = (
            sum(row["application"].get("status") == status for row in rows)
            if generated
            else None
        )
    if any("evaluation" in row for row in results):
        similarities = [
            evaluation["answer_cosine_similarity"]
            for row in results
            if (evaluation := row.get("evaluation", {}).get("cosine")) is not None
            and evaluation["answer_cosine_similarity"] is not None
        ]
        summary["mean_answer_cosine_similarity"] = (
            statistics.mean(similarities) if similarities else None
        )
        summary["answer_cosine_similarity_cases"] = len(similarities)
    return summary


__all__ = [
    "evaluate_output_files",
    "evaluate_result",
    "reference_coverage",
    "page_metrics",
    "source_metrics",
    "summarize_question_results",
]
