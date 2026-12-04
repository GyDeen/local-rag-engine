from sentence_transformers import CrossEncoder

from rag_engine.engine.rerank.base import RerankStrategy
from rag_engine.engine.rerank.candidate import RerankCandidate
from rag_engine.exceptions import RerankingError
from rag_engine.logging_config import log_operation
from rag_engine.settings import DEFAULT_CROSS_ENCODER_MODEL


class CrossEncoderReranker(RerankStrategy):
    """Rank candidates by their cross-encoder relevance to the query."""

    def __init__(self, model_name: str = DEFAULT_CROSS_ENCODER_MODEL):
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

        pairs = [(query, candidate.text) for candidate in candidates]
        processing_kwargs = {
            "text": {"truncation": False},
            "chat_template": {"truncation": False},
        }
        prompt = self.model.prompts.get(self.model.default_prompt_name)
        tokens = self.model.preprocess(
            pairs, prompt=prompt, processing_kwargs=processing_kwargs
        )
        if "cu_seq_lens_q" in tokens:
            longest_input = tokens["cu_seq_lens_q"].diff().max().item()
        else:
            longest_input = tokens["input_ids"].shape[-1]
        limit = self.model.max_seq_length
        if type(limit) is not int or limit < 1:
            raise RerankingError("The cross-encoder must define an input window")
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
