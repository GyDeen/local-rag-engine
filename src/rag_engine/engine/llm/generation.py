"""Grounded answer generation from already-retrieved documentation evidence."""

from collections.abc import Callable
from typing import Any

from rag_engine.engine.llm.answer_validation import (
    extract_json_object,
    validate_llm_answer,
)
from rag_engine.engine.llm.evidence import UNKNOWN, build_doc_refs, normalise_chunks
from rag_engine.engine.llm.prompts import SYSTEM_PROMPT, build_user_prompt
from rag_engine.engine.retrieve.evidence import to_stored
from rag_engine.engine.retrieve.pipeline import RetrievalResult
from rag_engine.exceptions import GenerationError
from rag_engine.logging_config import log_operation


def build_unknown_answer(reason: str = "") -> dict[str, Any]:
    """Return a refusal answer in the reference-answer structure."""

    notes = reason.strip() or "Supplied chunks were insufficient; refusing to guess."
    return {
        "summary": UNKNOWN,
        "likely_causes": [UNKNOWN],
        "resolution_steps": [UNKNOWN],
        "doc_refs": [],
        "doc_coverage": "partial",
        "notes": notes,
    }


def build_ollama_final_answer(
    ollama_caller: Callable[[str, str], str],
) -> Callable[..., dict[str, Any]]:
    """Return a ``final_answer_fn`` that generates the answer with Ollama."""

    def final_answer_fn(
        question: str,
        chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        evidence = normalise_chunks(chunks)
        if not evidence:
            return build_unknown_answer("No document chunks were provided.")

        raw_response = ollama_caller(
            SYSTEM_PROMPT,
            build_user_prompt(question, evidence),
        )
        return validate_llm_answer(extract_json_object(raw_response))

    return final_answer_fn


@log_operation("Answer generation", error_type=GenerationError)
def generate_answer(
    *,
    question: str,
    retrieval: RetrievalResult,
    final_answer_fn: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    """Write one grounded answer from an already-selected evidence set.

    Source references are derived from the selected evidence.
    """

    selected = retrieval.evidence
    chunks = [to_stored(candidate) for candidate in selected]

    if chunks:
        generated = final_answer_fn(question, chunks)
        answer = {
            "summary": generated.get("summary", UNKNOWN),
            "likely_causes": generated.get("likely_causes", [UNKNOWN]),
            "resolution_steps": generated.get("resolution_steps", [UNKNOWN]),
        }
        evidence = normalise_chunks(chunks)
        doc_refs = build_doc_refs(
            [chunk["llm_chunk_id"] for chunk in evidence], evidence
        )
    else:
        answer = {
            "summary": UNKNOWN,
            "likely_causes": [UNKNOWN],
            "resolution_steps": [UNKNOWN],
        }
        doc_refs = []

    answer["doc_refs"] = doc_refs
    # Retrieval alone cannot establish complete coverage of an answer.
    answer["doc_coverage"] = "partial"
    answer["notes"] = (
        "Generated only from the provided chunks."
        if chunks
        else "No supported evidence selected."
    )
    return {
        "answer": answer,
        "retrieval": retrieval.as_dict(),
    }
