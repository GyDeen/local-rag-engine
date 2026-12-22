from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Annotated, TypeAlias

from pydantic import (
    ConfigDict,
    Field,
    FiniteFloat,
    NonNegativeInt,
    StrictBool,
    StrictStr,
    StringConstraints,
)
from pydantic.dataclasses import dataclass as validated_dataclass

from rag_common.exceptions import SourceDocumentError

AttributeValue: TypeAlias = (
    str | int | float | bool | list[str] | list[int] | list[float] | list[bool]
)
MetadataKey = Annotated[str, StringConstraints(pattern=r"^[^$\s](?:[^\r\n]*\S)?$")]
FilterValue: TypeAlias = (
    StrictStr
    | StrictBool
    | Annotated[int, Field(strict=True, ge=-(2**63), lt=2**63)]
    | Annotated[FiniteFloat, Field(strict=True)]
)

# These public filter names refer to source information, including in CLI output.
SOURCE_FILTERS = (
    "document_title",
    "source_document",
    "source_location",
    "source_pages",
)


def require_chunk_text(value: object, chunk_id: str) -> str:
    """Read the text field from a stored record."""
    if not isinstance(value, str):
        raise SourceDocumentError(
            f"Chunk {chunk_id!r} has no stored text. Rebuild the index from its source documents."
        )
    return value


@validated_dataclass(slots=True, config=ConfigDict(strict=True, extra="forbid"))
class Provenance:
    """Location in the indexed Markdown and, when known, the original document."""

    document_id: str
    source_path: Annotated[list[str], Field(min_length=1)]
    section: str
    start_offset: NonNegativeInt
    end_offset: NonNegativeInt
    document_title: str | None = None
    source_document: str | None = None
    source_location: str | None = None
    source_pages: list[int] | None = None

    def __post_init__(self) -> None:
        if self.source_pages is not None and len(self.source_pages) != 1:
            raise ValueError("Chunk must reference a single page")
        if self.end_offset < self.start_offset:
            raise ValueError("Invalid source offsets")


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    embedding: list[float]
    # Indexed text may include a generated prefix outside the source offsets.
    text: str
    token_count: int
    provenance: Provenance
    attributes: dict[str, AttributeValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.token_count) is not int or self.token_count < 1:
            raise SourceDocumentError(
                f"Chunk {self.chunk_id!r} requires a positive token_count. Rebuild the index."
            )
        if self.attributes.keys() & SOURCE_FILTERS:
            raise SourceDocumentError(
                "Source fields cannot be used as chunk attributes"
            )

    def filter_value(self, key: str) -> AttributeValue | None:
        if key in SOURCE_FILTERS:
            return getattr(self.provenance, key)
        return self.attributes.get(key)

    def filter_fields(self) -> dict[str, AttributeValue]:
        """Public filter and evidence names, independent of storage column names."""
        return {
            **self.attributes,
            **{
                key: value
                for key in SOURCE_FILTERS
                if (value := getattr(self.provenance, key)) is not None
            },
        }


@dataclass(slots=True, frozen=True)
class SearchFilters:
    """Explicit metadata constraints for a document search."""

    criteria: Mapping[MetadataKey, FilterValue] = field(default_factory=dict)

    def active_fields(self) -> Iterator[tuple[str, FilterValue]]:
        return iter(self.criteria.items())
