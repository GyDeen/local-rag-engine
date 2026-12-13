from dataclasses import dataclass
from typing import Any

from rag_engine.engine.vector_store.database_metadata_model import Chunk, MetadataValue


@dataclass(frozen=True, slots=True)
class Evidence:
    """The original indexed chunk and the text supplied to the caller."""

    chunk: Chunk
    text: str

    @property
    def metadata(self) -> dict[str, MetadataValue]:
        """Withhold ambiguous page numbers on clipped legacy multi-page records."""
        metadata = self.chunk.metadata
        pages = metadata.get("source_pages")
        if self.truncated and isinstance(pages, list) and len(pages) > 1:
            return {**metadata, "source_pages": []}
        return metadata

    @property
    def truncated(self) -> bool:
        return self.text != self.chunk.text


def to_stored(evidence: Evidence) -> dict[str, Any]:
    """Keep indexed provenance when rendering a shorter passage."""
    chunk = evidence.chunk
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "source_path": chunk.source_path,
        "section": chunk.section,
        "start_offset": chunk.start_offset,
        "end_offset": chunk.end_offset,
        "metadata": evidence.metadata,
        "token_count": chunk.token_count,
        "text": evidence.text,
        "truncated": evidence.truncated,
        "chunk_ids": [chunk.chunk_id],
    }
