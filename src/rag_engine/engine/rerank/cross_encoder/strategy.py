from collections.abc import Sequence

from sentence_transformers import CrossEncoder
from torch.nn import Sigmoid

from rag_common.exceptions import RerankingError
from rag_common.logging_config import log_operation
from rag_common.settings import (
    DEFAULT_CROSS_ENCODER_MODEL,
    DEFAULT_DENSE_WEIGHT,
    DEFAULT_RERANK_METADATA,
    RERANK_METADATA_MODES,
    RerankMetadata,
    validate_dense_weight,
)
from rag_engine.engine.rerank.base import RerankStrategy
from rag_engine.engine.rerank.candidate import RerankCandidate
from rag_engine.engine.rerank.metadata import scoring_passage


class CrossEncoderReranker(RerankStrategy):
    """Rank candidates by their cross-encoder relevance to the query."""

    def __init__(
        self,
        model_name: str = DEFAULT_CROSS_ENCODER_MODEL,
        *,
        dense_weight: float = DEFAULT_DENSE_WEIGHT,
        metadata_mode: RerankMetadata = DEFAULT_RERANK_METADATA,
    ):
        validate_dense_weight(dense_weight)
        self.dense_weight = dense_weight
        self.metadata_mode = metadata_mode
        if self.metadata_mode not in RERANK_METADATA_MODES:
            raise ValueError(f"rerank_metadata must be one of {RERANK_METADATA_MODES}")
        self.model = CrossEncoder(model_name)

    def _predict_with_retrieval_scores(
        self,
        pairs: list[tuple[str, str]],
        retrieval_scores: Sequence[float],
        processing_kwargs: dict[str, dict[str, bool]],
    ) -> list[float]:
        """Blend Stage 1 and sigmoid model scores on the same numeric range."""
        model_scores = self.model.predict(
            pairs, activation_fn=Sigmoid(), processing_kwargs=processing_kwargs
        )
        scores = []
        for model_score, retrieval_score in zip(
            model_scores, retrieval_scores, strict=True
        ):
            scores.append(
                (1 - self.dense_weight) * float(model_score)
                + self.dense_weight * retrieval_score
            )
        return scores

    @log_operation("Cross-encoder reranking", error_type=RerankingError)
    def rerank(
        self,
        query: str,
        candidates: list[RerankCandidate],
        *,
        hybrid_search: bool = True,
    ) -> list[RerankCandidate]:
        """Rank candidates, blending Stage 1 scores for hybrid retrieval."""

        if not candidates:
            return []

        pairs = [
            (query, scoring_passage(candidate.chunk, self.metadata_mode))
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
                if pair[1] != candidate.chunk.text and input_length([pair]) > limit:
                    pairs[i] = (query, candidate.chunk.text)
            longest_input = input_length(pairs)
        if longest_input > limit:
            raise RerankingError(
                f"A query and chunk use {longest_input} tokens. The cross-encoder "
                f"window is {limit} tokens. Shorten the query or rebuild with smaller chunks."
            )
        retrieval_scores = []
        if hybrid_search and self.dense_weight:
            retrieval_scores = [
                score
                for candidate in candidates
                if (score := candidate.score) is not None
            ]
        if len(retrieval_scores) == len(candidates):
            scores = self._predict_with_retrieval_scores(
                pairs, retrieval_scores, processing_kwargs
            )
        else:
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
