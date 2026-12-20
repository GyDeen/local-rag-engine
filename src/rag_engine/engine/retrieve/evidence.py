from dataclasses import dataclass
from typing import Any

from rag_storage.models import Chunk


@dataclass(frozen=True, slots=True)
class Evidence:
    """The original indexed chunk and the text supplied to the caller."""

    chunk: Chunk
    text: str

    @property
    def truncated(self) -> bool:
        return self.text != self.chunk.text


def describe_chunk(chunk: Chunk) -> dict[str, Any]:
    """Public chunk fields shared by ranked results and rendered evidence."""
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.provenance.document_id,
        "source_path": chunk.provenance.source_path,
        "section": chunk.provenance.section,
        "start_offset": chunk.provenance.start_offset,
        "end_offset": chunk.provenance.end_offset,
        "metadata": chunk.filter_fields(),
        "token_count": chunk.token_count,
    }


def to_stored(evidence: Evidence) -> dict[str, Any]:
    """Keep indexed provenance when rendering a shorter passage."""
    return {
        **describe_chunk(evidence.chunk),
        "text": evidence.text,
        "truncated": evidence.truncated,
        "chunk_ids": [evidence.chunk.chunk_id],
    }
