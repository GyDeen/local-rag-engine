from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

from rag_engine.engine.parse_input.input_processing import (
    PreparedQuery,
    prepare_retrieval,
)
from rag_engine.engine.rerank.base import RerankStrategy
from rag_engine.engine.rerank.candidate import RerankCandidate
from rag_engine.engine.rerank.factory import create_rerank_strategy
from rag_engine.engine.retrieve.evidence import Evidence
from rag_engine.engine.retrieve.locality import EvidenceFits, expand_local
from rag_engine.engine.vector_store.base import ChunkSearch, search_index
from rag_engine.engine.vector_store.database_metadata_model import SearchFilters
from rag_engine.exceptions import RetrievalError
from rag_engine.logging_config import log_operation
from rag_engine.settings import (
    DEFAULT_CHUNK_LIMIT,
    DEFAULT_CROSS_ENCODER_MODEL,
    DEFAULT_EVIDENCE_ANCHORS,
    DEFAULT_HYBRID_SEARCH,
    DEFAULT_RERANK_LIMIT,
    DEFAULT_RERANKER,
    RERANKERS,
    validate_evidence_rank_limit,
    validate_rerank_limit,
)


@dataclass(slots=True)
class RetrievalResult:
    """The evidence selected for one request, plus how it was selected.

    The result is after reranking and neighbour expansion.
    """

    evidence: list[Evidence]
    strategy: str
    ranked: list[RerankCandidate] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Serialize the selected evidence and retrieval strategy."""
        return {
            "strategy": self.strategy,
            "selected_chunk_ids": [
                candidate.chunk.chunk_id for candidate in self.evidence
            ],
            "selected_files": list(
                dict.fromkeys("/".join(c.chunk.source_path) for c in self.evidence)
            ),
        }


@log_operation("Candidate retrieval", error_type=RetrievalError)
def retrieve_candidate_chunks(
    query_text: str | PreparedQuery,
    embedder: "SentenceTransformer",
    database: ChunkSearch,
    chunk_limit: int = DEFAULT_CHUNK_LIMIT,
    *,
    hybrid_search: bool = DEFAULT_HYBRID_SEARCH,
) -> list[RerankCandidate]:
    """Return candidates in retrieval order with their Stage 1 scores."""
    if chunk_limit < 1:
        raise ValueError("Chunk limit must be at least 1")
    prepared = (
        query_text
        if isinstance(query_text, PreparedQuery)
        else prepare_retrieval(query_text)
    )
    query = prepared.query_text
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Prepared query must contain non-empty query_text")
    return search_candidate_chunks(
        query,
        embedder,
        database,
        chunk_limit,
        prepared.metadata_filter,
        hybrid_search=hybrid_search,
    )


def search_candidate_chunks(
    query: str,
    embedder: "SentenceTransformer",
    database: ChunkSearch,
    chunk_limit: int,
    filters: SearchFilters | None = None,
    *,
    hybrid_search: bool = DEFAULT_HYBRID_SEARCH,
) -> list[RerankCandidate]:
    """Search ordinary document text with an explicit query and optional filters."""
    if not query.strip() or chunk_limit < 1:
        raise ValueError("A nonempty query and positive chunk limit are required")
    vector = embedder.encode(query, normalize_embeddings=True).tolist()
    hits = search_index(
        database,
        query,
        vector,
        filters or SearchFilters(),
        chunk_limit,
        hybrid_search=hybrid_search,
    )
    return [RerankCandidate(chunk, score) for chunk, score in hits]


@log_operation("Retrieval", error_type=RetrievalError)
def retrieve_evidence(
    *,
    query_text: str,
    embedder: "SentenceTransformer",
    database: ChunkSearch,
    reranker: str = DEFAULT_RERANKER,
    chunk_limit: int = DEFAULT_CHUNK_LIMIT,
    rerank_limit: int = DEFAULT_RERANK_LIMIT,
    file_limit: int | None = None,
    cross_encoder_model: str = DEFAULT_CROSS_ENCODER_MODEL,
    hybrid_search: bool = DEFAULT_HYBRID_SEARCH,
    rerank_strategy: RerankStrategy | None = None,
    evidence_char_budget: int | None = None,
    expansion_radius: int | None = None,
    evidence_rank_limit: int | None = None,
    filters: SearchFilters | None = None,
    evidence_fits: EvidenceFits | None = None,
) -> RetrievalResult:
    """Optionally rerank the Stage 1 shortlist, then expand the top anchors.

    Prompt and character budgets may shorten the final passage. The source
    limit applies to evidence selection after ranking.
    """
    if reranker not in RERANKERS:
        raise ValueError(f"Unknown reranker {reranker!r}")
    validate_evidence_rank_limit(evidence_rank_limit)
    validate_rerank_limit(rerank_limit)
    if evidence_char_budget is not None and evidence_char_budget < 1:
        raise ValueError("evidence_char_budget must be positive")
    if file_limit is not None and file_limit < 1:
        raise ValueError("File limit must be at least 1")
    if chunk_limit < (file_limit or 1):
        raise ValueError(
            "Chunk limit must be at least the file limit"
            if file_limit
            else "Chunk limit must be at least 1"
        )

    prepared = prepare_retrieval(query_text, filters=filters)
    if rerank_strategy is None and reranker != "none":
        rerank_strategy = create_rerank_strategy(
            reranker, cross_encoder_model=cross_encoder_model
        )

    candidates = retrieve_candidate_chunks(
        query_text=prepared,
        embedder=embedder,
        database=database,
        chunk_limit=chunk_limit,
        hybrid_search=hybrid_search,
    )
    if reranker == "none":
        ranked = candidates
    else:
        pool = candidates[:rerank_limit]
        from rag_engine.engine.rerank.cross_encoder.strategy import (
            CrossEncoderReranker,
        )

        if isinstance(rerank_strategy, CrossEncoderReranker):
            used_hybrid_search = hybrid_search and callable(
                getattr(type(database), "hybrid_search", None)
            )
            ranked = rerank_strategy.rerank(
                prepared.query_text, pool, hybrid_search=used_hybrid_search
            )
        else:
            ranked = rerank_strategy.rerank(prepared.query_text, pool)

    anchor_count = evidence_rank_limit or DEFAULT_EVIDENCE_ANCHORS
    anchors = [item.chunk for item in ranked[:anchor_count]]

    if evidence_char_budget is not None:
        prompt_fits = evidence_fits

        def fits(items: list[Evidence]) -> bool:
            if sum(len(item.text) for item in items) > evidence_char_budget:
                return False
            return prompt_fits is None or prompt_fits(items)

        evidence_fits = fits

    evidence = expand_local(
        anchors,
        getattr(database, "get_chunk_by_id", None),
        evidence_fits,
        prepared.metadata_filter or SearchFilters(),
        file_limit=file_limit,
        radius=expansion_radius,
    )
    return RetrievalResult(
        evidence=evidence,
        ranked=ranked,
        strategy=reranker,
    )
