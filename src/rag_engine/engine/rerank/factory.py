from __future__ import annotations

from rag_common.settings import (
    DEFAULT_CROSS_ENCODER_MODEL,
    DEFAULT_DENSE_WEIGHT,
    DEFAULT_RERANK_METADATA,
    RERANKERS,
    RerankMetadata,
)
from rag_engine.engine.rerank.base import RerankStrategy


def create_rerank_strategy(
    reranker: str,
    *,
    cross_encoder_model: str = DEFAULT_CROSS_ENCODER_MODEL,
    dense_weight: float = DEFAULT_DENSE_WEIGHT,
    rerank_metadata: RerankMetadata = DEFAULT_RERANK_METADATA,
) -> RerankStrategy | None:
    """Create a supported strategy; disabled reranking returns no strategy."""
    if reranker not in RERANKERS:
        raise ValueError(f"Unknown reranker {reranker!r}")
    if reranker == "none":
        return None
    from rag_engine.engine.rerank.cross_encoder import CrossEncoderReranker

    return CrossEncoderReranker(
        cross_encoder_model, dense_weight=dense_weight, metadata_mode=rerank_metadata
    )
