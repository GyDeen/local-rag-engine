import os
import re
from pathlib import Path

from sentence_transformers import CrossEncoder

from rag_engine.engine.rerank.base import RerankStrategy
from rag_engine.engine.rerank.candidate import RerankCandidate
from rag_engine.exceptions import RerankingError
from rag_engine.logging_config import log_operation
from rag_engine.settings import DEFAULT_CROSS_ENCODER_MODEL

METADATA_MODES = ("none", "section", "manual", "both")


def _clean_label(value: str) -> str:
    return " ".join(value.replace("_", " ").split())


def scoring_passage(candidate: RerankCandidate, mode: str) -> str:
    """Render source metadata for scoring while keeping citation text verbatim."""
    if mode not in METADATA_MODES:
        raise ValueError(f"Unknown cross-encoder metadata mode {mode!r}")
    if mode == "none":
        return candidate.text
    chunk = candidate.chunk
    title = chunk.metadata.get("document_title")
    if not isinstance(title, str) or not title.strip():
        source = chunk.metadata.get("source_document")
        title = Path(source).stem if isinstance(source, str) else ""
    title = _clean_label(title)
    labels = []
    if mode in ("manual", "both") and title:
        labels.append(title)
    if mode in ("section", "both"):
        labels.extend(
            label
            for part in chunk.section.split(" > ")
            if (label := _clean_label(part)) and label.casefold() != title.casefold()
        )
    seen = {
        _clean_label(line.lstrip("# ")).casefold()
        for line in candidate.text.splitlines()
        if line.strip()
    }
    prefix = []
    for label in labels:
        key = label.casefold()
        if key in seen or re.fullmatch(r"page[ -]*\d+(?: of \d+)?", key):
            continue
        seen.add(key)
        prefix.append(label)
    return " > ".join(prefix) + "\n" + candidate.text if prefix else candidate.text


class CrossEncoderReranker(RerankStrategy):
    """Rank candidates by their cross-encoder relevance to the query."""

    def __init__(
        self,
        model_name: str = DEFAULT_CROSS_ENCODER_MODEL,
        *,
        metadata_mode: str | None = None,
    ):
        self.metadata_mode = (
            os.getenv("RAG_RERANK_METADATA", "none")
            if metadata_mode is None
            else metadata_mode
        )
        if self.metadata_mode not in METADATA_MODES:
            raise ValueError(f"RAG_RERANK_METADATA must be one of {METADATA_MODES}")
        self.model = CrossEncoder(model_name)

    @log_operation("Cross-encoder reranking", error_type=RerankingError)
    def rerank(
        self,
        query: str,
        candidates: list[RerankCandidate],
    ) -> list[RerankCandidate]:
        """Score every candidate against ``query`` and return the best first."""

        if not candidates:
            return []

        pairs = [
            (query, scoring_passage(candidate, self.metadata_mode))
            for candidate in candidates
        ]
        processing_kwargs = {
            "text": {"truncation": False},
            "chat_template": {"truncation": False},
        }
        prompt = self.model.prompts.get(self.model.default_prompt_name)

        def input_length(batch: list[tuple[str, str]]) -> int:
            tokens = self.model.preprocess(
                batch, prompt=prompt, processing_kwargs=processing_kwargs
            )
            if "cu_seq_lens_q" in tokens:
                return tokens["cu_seq_lens_q"].diff().max().item()
            return tokens["input_ids"].shape[-1]

        limit = self.model.max_seq_length
        if type(limit) is not int or limit < 1:
            raise RerankingError("The cross-encoder must define an input window")
        longest_input = input_length(pairs)
        if longest_input > limit and self.metadata_mode != "none":
            # Drop optional metadata only for pairs that need the space.
            for i, (pair, candidate) in enumerate(zip(pairs, candidates, strict=True)):
                if pair[1] != candidate.text and input_length([pair]) > limit:
                    pairs[i] = (query, candidate.text)
            longest_input = input_length(pairs)
        if longest_input > limit:
            raise RerankingError(
                f"A query and chunk use {longest_input} tokens. The cross-encoder "
                f"window is {limit} tokens. Shorten the query or rebuild with smaller chunks."
            )
        scores = self.model.predict(pairs, processing_kwargs=processing_kwargs)

        for candidate, score in zip(candidates, scores, strict=True):
            candidate.score = float(score)

        return sorted(
            candidates,
            key=lambda candidate: (
                candidate.score if candidate.score is not None else float("-inf")
            ),
            reverse=True,
        )
