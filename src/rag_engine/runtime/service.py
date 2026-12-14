from dataclasses import dataclass, field
from typing import Any

from rag_engine.engine.retrieve.evidence import Evidence
from rag_engine.engine.retrieve.locality import EvidenceFits
from rag_engine.engine.retrieve.pipeline import RetrievalResult, retrieve_evidence
from rag_engine.engine.vector_store.database_metadata_model import SearchFilters

from .profile import RESOURCE_FIELDS, RetrievalSettings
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
class RagService:
    """Reuse retrieval resources while keeping evidence local to each request."""

    runtime: RagRuntime
    options: RetrievalSettings = field(default_factory=RetrievalSettings)

    def __post_init__(self) -> None:
        if self.runtime.file_limit is None:
            return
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
            **self.options.model_dump(exclude=RESOURCE_FIELDS),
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
