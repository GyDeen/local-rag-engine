from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from pathlib import Path

from rag_engine.engine.vector_store.database_metadata_model import Chunk, MetadataValue
from rag_engine.engine.vector_store.metadata_extraction import (
    MetadataFieldRule,
    extract_document_metadata,
)
from rag_engine.logging_config import log_operation

DEFAULT_MAX_CHUNK_TOKENS = 512

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
# CommonMark fences: up to three leading spaces, three or more backticks or tildes.
FENCE_PATTERN = re.compile(r"^ {0,3}(`{3,}|~{3,})")
FenceMarker = tuple[str, int]
ChunkPiece = tuple[str, int, int]
TokenCounter = Callable[[str], int]

TABLE_ROW_PATTERN = re.compile(r"^\|.*\|$")
CALLOUT_START_PATTERN = re.compile(
    r"^ {0,3}>\s*\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*$",
    re.IGNORECASE,
)
BLOCKQUOTE_LINE_PATTERN = re.compile(r"^ {0,3}>")


def find_markdown_files(docs_root: str | Path) -> list[Path]:
    """Find all Markdown files inside the documentation folder."""

    docs_path = Path(docs_root)
    return sorted(docs_path.rglob("*.md"))


def get_heading_level(line: str) -> int | None:
    """Return the heading depth when a line is a Markdown heading."""

    match = HEADING_PATTERN.match(line.strip())
    return len(match.group(1)) if match else None


def get_heading_text(line: str) -> str | None:
    """Return the heading text when a line is a Markdown heading."""

    match = HEADING_PATTERN.match(line.strip())
    return match.group(2).strip() if match else None


def _validate_token_settings(
    max_chunk_tokens: int,
    token_counter: TokenCounter,
    overlap_tokens: int,
) -> None:
    if type(max_chunk_tokens) is not int or max_chunk_tokens < 1:
        raise ValueError("max_chunk_tokens must be a positive integer")
    if not callable(token_counter):
        raise ValueError("token_counter must be callable")
    if type(overlap_tokens) is not int or overlap_tokens < 0:
        raise ValueError("overlap_tokens must be a nonnegative integer")
    if overlap_tokens >= max_chunk_tokens:
        raise ValueError("overlap_tokens must be smaller than max_chunk_tokens")


def _parse_fence_marker(line: str) -> FenceMarker | None:
    """Return (marker character, minimum closer length) when the line opens a fence."""

    match = FENCE_PATTERN.match(line.rstrip("\r\n"))
    if match is None:
        return None

    marker = match.group(1)
    return marker[0], len(marker)


def _closes_fence(line: str, opener: FenceMarker) -> bool:
    """Return True when the line is a valid closing fence for the opener."""

    match = re.match(r"^ {0,3}(`{3,}|~{3,})[ \t]*$", line.rstrip("\r\n"))
    if match is None:
        return False

    marker = match.group(1)
    marker_character, minimum_length = opener
    return marker[0] == marker_character and len(marker) >= minimum_length


def _is_table_row(line: str) -> bool:
    return bool(TABLE_ROW_PATTERN.match(line.strip()))


def _is_callout_start(line: str) -> bool:
    return bool(CALLOUT_START_PATTERN.match(line.rstrip("\r\n")))


def _is_blockquote_line(line: str) -> bool:
    return bool(BLOCKQUOTE_LINE_PATTERN.match(line.rstrip("\r\n")))


def find_protected_spans(text: str) -> list[tuple[int, int]]:
    """Find fenced code, tables, and Markdown callouts."""

    lines = text.splitlines(keepends=True)
    line_starts: list[int] = []
    offset = 0

    for line in lines:
        line_starts.append(offset)
        offset += len(line)

    line_starts.append(offset)

    spans: list[tuple[int, int]] = []
    i = 0

    while i < len(lines):
        opener = _parse_fence_marker(lines[i])
        if opener is not None:
            start_line = i
            i += 1
            while i < len(lines) and not _closes_fence(lines[i], opener):
                i += 1
            if i < len(lines):
                i += 1
            spans.append((line_starts[start_line], line_starts[i]))
            continue

        if _is_callout_start(lines[i]):
            start_line = i
            i += 1
            while i < len(lines) and _is_blockquote_line(lines[i]):
                i += 1
            spans.append((line_starts[start_line], line_starts[i]))
            continue

        if _is_table_row(lines[i]):
            start_line = i
            while i < len(lines) and _is_table_row(lines[i]):
                i += 1
            spans.append((line_starts[start_line], line_starts[i]))
            continue

        i += 1

    return spans


def _trim_offsets(text: str, start: int) -> tuple[str, int, int]:
    """Strip whitespace while keeping offsets aligned to the original file."""

    stripped = text.strip()
    if not stripped:
        return "", start, start

    leading_space = len(text) - len(text.lstrip())
    clean_start = start + leading_space
    clean_end = clean_start + len(stripped)
    return stripped, clean_start, clean_end


def _paragraph_spans(text: str) -> list[tuple[int, int]]:
    """Return paragraph spans while retaining original line endings and offsets."""
    spans: list[tuple[int, int]] = []
    start: int | None = None
    offset = 0
    for line in text.splitlines(keepends=True):
        if line.strip():
            if start is None:
                start = offset
        elif start is not None:
            spans.append((start, offset))
            start = None
        offset += len(line)
    if start is not None:
        spans.append((start, len(text)))
    return spans


def _structural_spans(text: str) -> list[tuple[int, int]]:
    """Partition a section into paragraphs and protected Markdown blocks."""
    protected = find_protected_spans(text)
    spans: list[tuple[int, int]] = []
    cursor = 0
    for start, end in protected:
        spans.extend(
            (gap_start + cursor, gap_end + cursor)
            for gap_start, gap_end in _paragraph_spans(text[cursor:start])
        )
        spans.append((start, end))
        cursor = end
    spans.extend(
        (start + cursor, end + cursor) for start, end in _paragraph_spans(text[cursor:])
    )
    return spans


def _preferred_boundary(text: str, start: int, limit: int) -> int:
    """Choose a semantic boundary at or before limit, falling back to a word."""
    floor = start + max(1, (limit - start) // 2)
    window = text[start:limit]
    for pattern in (
        r"\r?\n[ \t]*\r?\n",
        r"[.!?。！？](?:[\"'”’)}\]]*)?[ \t]+",
        r"\r?\n",
        r"\s+",
    ):
        for match in reversed(list(re.finditer(pattern, window))):
            candidate = start + match.end()
            if candidate >= floor:
                return candidate
    return limit


def _fitting_length(minimum: int, maximum: int, fits: Callable[[int], bool]) -> int:
    """Probe from the short end so splitting a long block stays local."""
    if minimum > maximum or not fits(minimum):
        return 0
    best = minimum
    while best < maximum:
        probe = min(2 * best, maximum)
        if not fits(probe):
            maximum = probe - 1
            break
        best = probe

    # Tokenizer merges can make counts non-monotonic. Return a checked length
    # even if the search skipped a longer candidate that could have fit.
    while best < maximum:
        probe = (best + maximum + 1) // 2
        if fits(probe):
            best = probe
        else:
            maximum = probe - 1
    return best


def _split_oversized_span(
    text: str,
    start: int,
    end: int,
    max_tokens: int,
    count_tokens: TokenCounter,
    overlap_tokens: int,
) -> list[ChunkPiece]:
    """Split one indivisible structural block, always respecting the token ceiling."""
    result: list[ChunkPiece] = []
    covered_end = start
    overlap_start: int | None = None
    while covered_end < end:
        if text[covered_end].isspace():
            covered_end += 1
            continue
        position = covered_end if overlap_start is None else overlap_start
        length = _fitting_length(
            covered_end - position + 1,
            end - position,
            lambda size: (
                count_tokens(text[position : position + size].strip()) <= max_tokens
            ),
        )
        if not length:
            if overlap_start is not None:
                # The overlap cannot fit with new content. Drop it and retry.
                overlap_start = None
                continue
            raise ValueError("max_chunk_tokens is too small for one source character")

        limit = position + length
        if limit < end:
            boundary = _preferred_boundary(text, position, limit)
            if (
                covered_end < boundary < limit
                and count_tokens(text[position:boundary].strip()) <= max_tokens
            ):
                limit = boundary

        piece = _trim_offsets(text[position:limit], position)
        result.append(piece)
        _, piece_start, piece_end = piece
        covered_end = limit
        overlap_start = None
        if overlap_tokens and limit < end:
            overlap = _fitting_length(
                1,
                piece_end - piece_start - 1,
                lambda size: (
                    count_tokens(text[piece_end - size : piece_end].strip())
                    <= overlap_tokens
                ),
            )
            if overlap:
                overlap_start = piece_end - overlap
    return result


def _split_section_by_tokens(
    text: str,
    base_offset: int,
    max_tokens: int,
    count_tokens: TokenCounter,
    overlap_tokens: int,
) -> list[ChunkPiece]:
    """Pack Markdown structural blocks and split blocks over budget."""
    local_spans = _structural_spans(text)
    chunks: list[ChunkPiece] = []
    current_start: int | None = None
    current_end = 0

    def flush() -> None:
        nonlocal current_start, current_end
        if current_start is None:
            return
        value, start, end = _trim_offsets(
            text[current_start:current_end], base_offset + current_start
        )
        if value:
            chunks.append((value, start, end))
        current_start = None

    for block_start, block_end in local_spans:
        block = text[block_start:block_end]
        if count_tokens(block.strip()) > max_tokens:
            flush()
            pieces = _split_oversized_span(
                text, block_start, block_end, max_tokens, count_tokens, overlap_tokens
            )
            chunks.extend(
                (value, start + base_offset, end + base_offset)
                for value, start, end in pieces
            )
            continue
        if current_start is None:
            current_start, current_end = block_start, block_end
            continue
        combined = text[current_start:block_end]
        if count_tokens(combined.strip()) <= max_tokens:
            current_end = block_end
        else:
            flush()
            current_start, current_end = block_start, block_end
    flush()
    # Whitespace-only gaps between structural blocks are intentionally absent;
    # no non-whitespace source content may be lost.
    return chunks


def _first_h1_title(text: str) -> str | None:
    """Return the text of the first level-1 heading, when present."""
    active_fence: FenceMarker | None = None
    for line in text.splitlines():
        if active_fence is not None:
            if _closes_fence(line, active_fence):
                active_fence = None
            continue
        opener = _parse_fence_marker(line)
        if opener is not None:
            active_fence = opener
            continue
        if get_heading_level(line) == 1:
            return get_heading_text(line)

    return None


def chunk_markdown_file(
    file_path: str | Path,
    docs_root: str | Path,
    *,
    token_counter: TokenCounter,
    max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
    overlap_tokens: int = 0,
    document_metadata: Mapping[str, MetadataValue] | None = None,
    metadata_fields: Mapping[str, MetadataFieldRule] | None = None,
) -> list[Chunk]:
    """Split one Markdown file into section-local, token-budgeted chunks."""

    _validate_token_settings(max_chunk_tokens, token_counter, overlap_tokens)

    docs_path = Path(docs_root).resolve()
    source_file = Path(file_path).resolve()
    if not source_file.is_relative_to(docs_path):
        raise ValueError("Source file is outside the documentation directory")

    relative_path = source_file.relative_to(docs_path)
    document_id = relative_path.as_posix()
    source_path = list(relative_path.parts)
    raw_bytes = source_file.read_bytes()
    text = raw_bytes.decode("utf-8")

    metadata_defaults: dict[str, MetadataValue] = {}
    if metadata_fields:
        metadata_defaults.update(
            extract_document_metadata(text.splitlines(), metadata_fields, document_id)
        )
    metadata_defaults.update(document_metadata or {})
    supplied_title = metadata_defaults.get("document_title")
    document_title = (
        supplied_title.strip()
        if isinstance(supplied_title, str) and supplied_title.strip()
        else _first_h1_title(text) or source_file.stem.replace("-", " ").title()
    )
    metadata_defaults["document_title"] = document_title
    metadata = {
        key: value
        for key, value in metadata_defaults.items()
        if value not in (None, [], "")
    }
    heading_stack: list[tuple[int, str]] = []
    chunks: list[Chunk] = []
    section_start = 0
    line_offset = 0
    active_fence: FenceMarker | None = None

    def flush_section(end_offset: int) -> None:
        section_path = [title for _level, title in heading_stack] or [document_title]
        section = " > ".join(section_path)
        pieces = _split_section_by_tokens(
            text[section_start:end_offset],
            section_start,
            max_chunk_tokens,
            token_counter,
            overlap_tokens,
        )
        for piece_text, piece_start, piece_end in pieces:
            chunks.append(
                Chunk(
                    chunk_id=f"{document_id}#{len(chunks)}",
                    embedding=[],
                    document_id=document_id,
                    source_path=source_path,
                    section=section,
                    start_offset=piece_start,
                    end_offset=piece_end,
                    text=piece_text,
                    metadata=dict(metadata),
                    token_count=token_counter(piece_text),
                )
            )

    for line in text.splitlines(keepends=True):
        if active_fence is None:
            opener = _parse_fence_marker(line)
            if opener is None:
                level = get_heading_level(line)
            else:
                active_fence = opener
                level = None
        else:
            level = None
            if _closes_fence(line, active_fence):
                active_fence = None

        if level is not None:
            if line_offset > section_start:
                flush_section(line_offset)

            title = get_heading_text(line) or ""
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))

            section_start = line_offset

        line_offset += len(line)

    flush_section(len(text))
    return chunks


@log_operation("Document chunking")
def chunk_documents(
    docs_root: str | Path = "examples/docs",
    *,
    token_counter: TokenCounter,
    max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
    overlap_tokens: int = 0,
    metadata_by_document: Mapping[str, Mapping[str, MetadataValue]] | None = None,
    metadata_fields: Mapping[str, MetadataFieldRule] | None = None,
) -> list[Chunk]:
    """Chunk all Markdown documents in the documentation folder."""

    _validate_token_settings(max_chunk_tokens, token_counter, overlap_tokens)

    all_chunks: list[Chunk] = []
    docs_path = Path(docs_root).resolve()

    for file_path in find_markdown_files(docs_path):
        document_id = file_path.relative_to(docs_path).as_posix()
        document_metadata = (
            metadata_by_document.get(document_id) if metadata_by_document else None
        )
        all_chunks.extend(
            chunk_markdown_file(
                file_path=file_path,
                docs_root=docs_path,
                document_metadata=document_metadata,
                metadata_fields=metadata_fields,
                max_chunk_tokens=max_chunk_tokens,
                token_counter=token_counter,
                overlap_tokens=overlap_tokens,
            )
        )

    return all_chunks
