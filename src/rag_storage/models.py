from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Annotated, TypeAlias

from pydantic import Field, FiniteFloat, StrictBool, StrictStr, StringConstraints

from rag_common.exceptions import SourceDocumentError

"""Allowed metadata value types for database metadata."""
MetadataValue: TypeAlias = (
    str | int | float | bool | list[str] | list[int] | list[float] | list[bool]
)

MetadataKey = Annotated[str, StringConstraints(pattern=r"^[^$\s](?:[^\r\n]*\S)?$")]
FilterValue: TypeAlias = (
    StrictStr
    | StrictBool
    | Annotated[int, Field(strict=True, ge=-(2**63), lt=2**63)]
    | Annotated[FiniteFloat, Field(strict=True)]
)


def require_chunk_text(value: object, chunk_id: str) -> str:
    """Read the text field from a stored record."""
    if not isinstance(value, str):
        raise SourceDocumentError(
            f"Chunk {chunk_id!r} has no stored text. Rebuild the index from its source documents."
        )
    return value


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    embedding: list[float]

    document_id: str
    source_path: list[str]
    section: str  # Potential multiple level section hierarchy
    start_offset: int
    end_offset: int
    metadata: dict[str, MetadataValue]
    # Indexed text may include a generated prefix outside the source offsets.
    text: str
    token_count: int

    def __post_init__(self) -> None:
        if type(self.token_count) is not int or self.token_count < 1:
            raise SourceDocumentError(
                f"Chunk {self.chunk_id!r} requires a positive token_count"
            )
        pages = self.metadata.get("source_pages")
        if pages is not None and (not isinstance(pages, list) or len(pages) != 1):
            raise SourceDocumentError(
                f"Chunk {self.chunk_id!r} must reference a single page"
            )


@dataclass(slots=True, frozen=True)
class SearchFilters:
    """Explicit metadata constraints for a document search."""

    criteria: Mapping[MetadataKey, FilterValue] = field(default_factory=dict)

    def active_fields(self) -> Iterator[tuple[str, FilterValue]]:
        return iter(self.criteria.items())
