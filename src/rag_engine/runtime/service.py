from dataclasses import asdict, dataclass, field
from typing import Any

from rag_engine.engine.rerank.llm_reranker.pipeline import (
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_POOL_CHAR_BUDGET,
    DEFAULT_POOL_CHUNK_CHARS,
    DEFAULT_SUPPLEMENT_LIMIT,
    MAX_SEARCH_ROUNDS,
)
from rag_engine.engine.retrieve.evidence import Evidence
from rag_engine.engine.retrieve.locality import EvidenceFits
from rag_engine.engine.retrieve.pipeline import RetrievalResult, retrieve_evidence
from rag_engine.engine.vector_store.database_metadata_model import SearchFilters
from rag_engine.settings import (
    validate_evidence_rank_limit,
    validate_expansion_radius,
)

from .resources import RagRuntime


def format_passages(passages: list[Evidence]) -> list[dict[str, Any]]:
    """Prepare ranked passages with stable citation IDs for the current question."""
    evidence = []
    for index, passage in enumerate(passages, 1):
        metadata = passage.chunk.metadata
        evidence.append(
            {
                "id": f"E{index}",
                "source": metadata.get("source_document", passage.chunk.document_id),
                "location": metadata.get(
                    "source_location", "/".join(passage.chunk.source_path)
                ),
                "pages": metadata.get("source_pages", []),
                "section": passage.chunk.section,
                "text": passage.text,
                "chunk_ids": [passage.chunk.chunk_id],
            }
        )
    return evidence


def question_result(question: str, retrieval: RetrievalResult) -> dict[str, Any]:
    return {
        "question": question,
        "retrieval": retrieval.as_dict(),
        "evidence": format_passages(retrieval.evidence),
        "answer": None,
        "status": None,
    }


@dataclass(frozen=True, slots=True)
class RetrievalOptions:
    """Fixed retrieval behavior for requests sharing one service."""

    chunk_limit: int = 50
    llm_chunk_limit: int | None = None
    max_rounds: int = MAX_SEARCH_ROUNDS

    evidence_char_budget: int | None = None
    expansion_radius: int | None = None
    llm_pool_char_budget: int = DEFAULT_POOL_CHAR_BUDGET
    llm_pool_chunk_chars: int = DEFAULT_POOL_CHUNK_CHARS
    llm_supplement_limit: int = DEFAULT_SUPPLEMENT_LIMIT
    llm_max_candidates: int = DEFAULT_MAX_CANDIDATES
    evidence_rank_limit: int | None = None
    hybrid_search: bool = True

    def __post_init__(self) -> None:
        validate_evidence_rank_limit(self.evidence_rank_limit)
        validate_expansion_radius(self.expansion_radius)
        if self.evidence_char_budget is not None and self.evidence_char_budget < 1:
            raise ValueError("evidence_char_budget must be at least 1")
        for name in (
            "llm_pool_char_budget",
            "llm_pool_chunk_chars",
            "llm_supplement_limit",
            "llm_max_candidates",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.chunk_limit < 1:
            raise ValueError("chunk_limit must be at least 1")
        if self.llm_chunk_limit is not None and self.llm_chunk_limit < 1:
            raise ValueError("llm_chunk_limit must be at least 1")
        if self.llm_max_candidates < self.llm_supplement_limit:
            raise ValueError("llm_max_candidates must be at least llm_supplement_limit")
        if self.max_rounds < 0:
            raise ValueError("max_rounds cannot be negative")


@dataclass(frozen=True, slots=True)
class RagService:
    """Reuse retrieval resources while keeping evidence local to each request."""

    runtime: RagRuntime
    options: RetrievalOptions = field(default_factory=RetrievalOptions)

    def __post_init__(self) -> None:
        if self.options.chunk_limit < self.runtime.file_limit:
            raise ValueError("chunk_limit must be at least the configured file_limit")
        if (
            self.options.llm_chunk_limit is not None
            and self.options.llm_chunk_limit < self.runtime.file_limit
        ):
            raise ValueError(
                "llm_chunk_limit must be at least the configured file_limit"
            )

    def retrieve_question(
        self,
        question: str,
        *,
        filters: SearchFilters | None = None,
        evidence_fits: EvidenceFits | None = None,
    ) -> RetrievalResult:
        """Search indexed documentation for the caller's question."""
        return retrieve_evidence(
            query_text=question,
            filters=filters,
            evidence_fits=evidence_fits,
            embedder=self.runtime.embedder,
            database=self.runtime.database,
            reranker=self.runtime.reranker,
            rerank_strategy=self.runtime.rerank_strategy,
            file_limit=self.runtime.file_limit,
            **asdict(self.options),
        )

    def ask(
        self,
        question: str,
        *,
        filters: SearchFilters | None = None,
        evidence_fits: EvidenceFits | None = None,
    ) -> dict:
        """The document retrieval path shared by HTTP requests and evaluation."""
        return question_result(
            question,
            self.retrieve_question(
                question, filters=filters, evidence_fits=evidence_fits
            ),
        )
