from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

    from rag_engine.engine.rerank.llm_reranker.strategy import (
        EvidenceAssessment,
        LLMCaller,
    )

from rag_engine.engine.parse_input.input_processing import (
    PreparedQuery,
    prepare_retrieval,
)
from rag_engine.engine.rerank.base import RerankStrategy
from rag_engine.engine.rerank.candidate import RerankCandidate, build_rerank_candidates
from rag_engine.engine.rerank.factory import create_rerank_strategy
from rag_engine.engine.rerank.llm_reranker.pipeline import (
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_POOL_CHAR_BUDGET,
    DEFAULT_POOL_CHUNK_CHARS,
    DEFAULT_SUPPLEMENT_LIMIT,
    MAX_SEARCH_ROUNDS,
    explore_evidence,
)
from rag_engine.engine.rerank.selection import stitch_evidence
from rag_engine.engine.retrieve.locality import EvidenceFits, expand_local
from rag_engine.engine.vector_store.base import ChunkSearch, search_index
from rag_engine.engine.vector_store.database_metadata_model import SearchFilters
from rag_engine.exceptions import RetrievalError
from rag_engine.logging_config import log_operation
from rag_engine.settings import (
    DEFAULT_CROSS_ENCODER_MODEL,
    DEFAULT_EVIDENCE_CHAR_BUDGET,
    DEFAULT_EVIDENCE_MIN_CHUNK_CHARS,
    DEFAULT_FILE_LIMIT,
    validate_evidence_rank_limit,
)


@dataclass(slots=True)
class RetrievalResult:
    """The evidence selected for one request, plus how it was selected.

    The result is after reranking and evidence stitching.
    """

    evidence: list[RerankCandidate]
    strategy: str
    stop_reason: str
    assessment: EvidenceAssessment | None = None
    trace: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Build cleaner retrieval result and convert into a form that can be stored as json file"""

        assessment = self.assessment
        return {
            "strategy": self.strategy,
            "stop_reason": self.stop_reason,
            "sufficient": None if assessment is None else assessment.sufficient,
            "selected_chunk_ids": [
                chunk_id
                for candidate in self.evidence
                for chunk_id in candidate.all_chunk_ids()
            ],
            "selected_files": list(
                dict.fromkeys("/".join(c.chunk.source_path) for c in self.evidence)
            ),
            "missing": [] if assessment is None else list(assessment.missing),
            "operator_questions": (
                [] if assessment is None else list(assessment.operator_questions)
            ),
            "search_queries": (
                [] if assessment is None else list(assessment.search_queries)
            ),
            "searches": self.trace.get("searches", []),
            "judgments": self.trace.get("judgments", []),
            "decision": self.trace.get("decision"),
        }


@log_operation("Candidate retrieval", error_type=RetrievalError)
def retrieve_candidate_chunks(
    query_text: str | PreparedQuery,
    embedder: "SentenceTransformer",
    database: ChunkSearch,
    chunk_limit: int = 50,
    *,
    hybrid_search: bool = True,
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
    hybrid_search: bool = True,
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
    candidates = build_rerank_candidates((chunk for chunk, _ in hits))
    for candidate, (_, score) in zip(candidates, hits, strict=True):
        candidate.score = score
    return candidates


@log_operation("Retrieval", error_type=RetrievalError)
def retrieve_evidence(
    *,
    query_text: str,
    embedder: "SentenceTransformer",
    database: ChunkSearch,
    reranker: str = "cross_encoder",
    chunk_limit: int = 50,
    llm_chunk_limit: int | None = None,
    file_limit: int = DEFAULT_FILE_LIMIT,
    cross_encoder_model: str = DEFAULT_CROSS_ENCODER_MODEL,
    hybrid_search: bool = True,
    rerank_strategy: RerankStrategy | None = None,
    llm_caller: LLMCaller | None = None,
    max_rounds: int = MAX_SEARCH_ROUNDS,
    input_context: Mapping[str, Any] | None = None,
    evidence_char_budget: int = DEFAULT_EVIDENCE_CHAR_BUDGET,
    evidence_min_chunk_chars: int = DEFAULT_EVIDENCE_MIN_CHUNK_CHARS,
    evidence_rank_limit: int | None = None,
    llm_pool_char_budget: int = DEFAULT_POOL_CHAR_BUDGET,
    llm_pool_chunk_chars: int = DEFAULT_POOL_CHUNK_CHARS,
    llm_supplement_limit: int = DEFAULT_SUPPLEMENT_LIMIT,
    llm_max_candidates: int = DEFAULT_MAX_CANDIDATES,
    filters: SearchFilters | None = None,
    evidence_fits: EvidenceFits | None = None,
) -> RetrievalResult:
    """Retrieve and select evidence for a free-form question.

    ``reranker`` selects how the retrieved candidates are ordered:

    ``"cross_encoder"``
        Rerank with a local cross-encoder. This is the default. Supply an existing
        ``rerank_strategy`` to reuse its model or customize its dense weight.
    ``"llm"``
        Let the LLM rank the candidates and supplement them when it reports
        missing evidence. Assessment and exploration stay in the LLM implementation.
    ``"none"``
        Keep the Stage 1 ranking without a second-stage model.

    With evidence_fits, expand the first ranked chunk from its index neighbors
    until the generation prompt budget is exhausted. Otherwise, the chosen
    sections are completed from the candidate pool and
    stitched into contiguous text, up to ``evidence_char_budget`` characters over
    at most ``file_limit`` files. When ``evidence_rank_limit`` is set, only the
    first N ordered chunks may contribute, including during section completion.
    With no reranker this cutoff uses the Stage 1 order.

    The four ``llm_*`` budgets bound what the LLM judge is shown: the character
    budget for its whole candidate pool, the per-chunk ceiling inside that pool,
    how many chunks a supplementary query returns, and how far those searches may
    widen. They apply only to that strategy.

    ``llm_chunk_limit`` optionally gives the LLM reranker its own initial
    candidate count. The two strategies want different values: the cross-encoder
    scores a longer shortlist for almost nothing and benefits from the room,
    while the LLM judge must read every candidate it is asked to rank, and its
    pool is capped by characters before the count matters. When it is None the
    LLM reranker uses ``chunk_limit`` like every other strategy.

    The factory selects a strategy for the requested mode. If callers inject a
    strategy, it must implement the interface for that mode.
    """
    validate_evidence_rank_limit(evidence_rank_limit)
    if file_limit < 1:
        raise ValueError("File limit must be at least 1")
    if chunk_limit < file_limit:
        raise ValueError("Chunk limit must be at least the file limit")
    if llm_chunk_limit is not None and llm_chunk_limit < file_limit:
        raise ValueError("LLM chunk limit must be at least the file limit")

    prepared = prepare_retrieval(query_text, filters=filters)
    if rerank_strategy is None and reranker != "none":
        rerank_strategy = create_rerank_strategy(
            reranker,
            cross_encoder_model=cross_encoder_model,
            llm_caller=llm_caller,
            file_limit=file_limit,
        )

    candidate_limit = (
        llm_chunk_limit
        if reranker == "llm" and llm_chunk_limit is not None
        else chunk_limit
    )
    candidates = retrieve_candidate_chunks(
        query_text=prepared,
        embedder=embedder,
        database=database,
        chunk_limit=candidate_limit,
        hybrid_search=hybrid_search,
    )
    stop_reason = "strategy_selected"
    assessment = None
    trace: dict[str, Any] = {}
    if reranker == "llm":
        exploration = explore_evidence(
            query=prepared.query_text,
            initial_chunks=candidates,
            embedder=embedder,
            database=database,
            rerank_strategy=rerank_strategy,
            file_limit=file_limit,
            max_rounds=max_rounds,
            supplement_limit=llm_supplement_limit,
            max_candidates=llm_max_candidates,
            pool_char_budget=llm_pool_char_budget,
            pool_chunk_chars=llm_pool_chunk_chars,
            input_context=dict(input_context) if input_context else None,
            filters=prepared.metadata_filter,
            hybrid_search=hybrid_search,
        )
        ranked = exploration.ranked
        pool = exploration.evidence_pool
        assessment = exploration.assessment
        stop_reason = exploration.stop_reason
        trace = exploration.trace
    else:
        pool = candidates
        if reranker == "none":
            ranked = pool
        else:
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

    if evidence_fits is not None:
        evidence = []
        if ranked:
            anchor = next(
                (c for c in pool if c.chunk.chunk_id == ranked[0].chunk.chunk_id),
                ranked[0],
            )
            evidence = expand_local(
                anchor,
                getattr(database, "get_chunk_by_id", None),
                evidence_fits,
                prepared.metadata_filter or SearchFilters(),
            )
    else:
        evidence = stitch_evidence(
            ranked,
            pool,
            file_limit=file_limit,
            char_budget=evidence_char_budget,
            min_chunk_chars=evidence_min_chunk_chars,
            evidence_rank_limit=evidence_rank_limit,
        )
    return RetrievalResult(
        evidence=evidence,
        strategy=reranker,
        stop_reason=stop_reason,
        assessment=assessment,
        trace=trace,
    )
