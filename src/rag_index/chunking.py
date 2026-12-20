from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from pydantic import TypeAdapter

from rag_common.logging_config import log_operation
from rag_common.settings import DEFAULT_MAX_CHUNK_TOKENS, DEFAULT_OVERLAP_TOKENS
from rag_index.metadata_extraction import (
    MetadataFieldRule,
    extract_document_metadata,
)
from rag_storage.models import (
    SOURCE_FILTERS,
    AttributeValue,
    Chunk,
    MetadataKey,
    Provenance,
)

_DOCUMENT_ATTRIBUTES = TypeAdapter(dict[MetadataKey, AttributeValue])

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
# CommonMark fences: up to three leading spaces, three or more backticks or tildes.
FENCE_PATTERN = re.compile(r"^ {0,3}(`{3,}|~{3,})")
FenceMarker = tuple[str, int]


class ChunkPiece(NamedTuple):
    text: str
    start: int
    end: int
    table_context: str = ""


TokenCounter = Callable[[str], int]

ENCLOSED_TABLE_ROW = re.compile(r"^\|.*\|$")
TABLE_DELIMITER = re.compile(r":?-+:?")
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


def _pipe_positions(line: str) -> list[int]:
    """Locate unescaped pipes, including pipes preceded by an even backslash run."""
    return [
        match.end() - 1
        for match in re.finditer(r"(\\*)\|", line)
        if len(match[1]) % 2 == 0
    ]


def _table_cells(line: str) -> list[str]:
    line = line.strip()
    pipes = _pipe_positions(line)
    if not pipes:
        return []
    starts = [0] + [pos + 1 for pos in pipes]
    ends = pipes + [len(line)]
    return [
        line[start:end].strip()
        for start, end in zip(starts, ends)
        if start != len(line) and end != 0
    ]


def _table_header(header: str, delimiter: str) -> list[str]:
    if "-" not in delimiter or "|" not in delimiter:
        return []
    if _parse_fence_marker(header) or _is_blockquote_line(header):
        return []
    cells = _table_cells(delimiter)
    if not cells or not all(TABLE_DELIMITER.fullmatch(cell) for cell in cells):
        return []
    labels = _table_cells(header)
    return labels if len(labels) == len(cells) else []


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

        if i + 1 < len(lines) and _table_header(lines[i], lines[i + 1]):
            start_line = i
            i += 2
            while (
                i < len(lines)
                and _pipe_positions(lines[i])
                and _parse_fence_marker(lines[i]) is None
                and not _is_blockquote_line(lines[i])
                and get_heading_level(lines[i]) is None
                and not (i + 1 < len(lines) and _table_header(lines[i], lines[i + 1]))
            ):
                i += 1
            spans.append((line_starts[start_line], line_starts[i]))
            continue

        if ENCLOSED_TABLE_ROW.fullmatch(lines[i].strip()):
            start_line = i
            i += 1
            while (
                i < len(lines)
                and ENCLOSED_TABLE_ROW.fullmatch(lines[i].strip())
                and not (i + 1 < len(lines) and _table_header(lines[i], lines[i + 1]))
            ):
                i += 1
            spans.append((line_starts[start_line], line_starts[i]))
            continue

        i += 1

    return spans


def _trim_offsets(text: str, start: int) -> ChunkPiece:
    """Strip whitespace while keeping offsets aligned to the original file."""

    stripped = text.strip()
    if not stripped:
        return ChunkPiece("", start, start)

    leading_space = len(text) - len(text.lstrip())
    clean_start = start + leading_space
    clean_end = clean_start + len(stripped)
    return ChunkPiece(stripped, clean_start, clean_end)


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
    context: str = "",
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
        prefix = context
        if prefix and count_tokens(prefix + text[covered_end]) > max_tokens:
            prefix = ""
        length = _fitting_length(
            covered_end - position + 1,
            end - position,
            lambda size: (
                count_tokens(prefix + text[position : position + size].strip())
                <= max_tokens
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
                and count_tokens(prefix + text[position:boundary].strip()) <= max_tokens
            ):
                limit = boundary

        piece = _trim_offsets(text[position:limit], position)
        result.append(piece._replace(table_context=prefix))
        piece_start, piece_end = piece.start, piece.end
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


def _split_table(
    text: str,
    labels: list[str],
    max_tokens: int,
    count: TokenCounter,
    overlap: int,
) -> list[ChunkPiece]:
    """Pack whole rows, reserving space for a compact header in each continuation."""
    lines = text.splitlines(keepends=True)
    header_end = len(lines[0]) + len(lines[1])
    header = "| " + " | ".join(labels) + " |\n"
    delimiter = "| " + " | ".join("---" for _ in labels) + " |\n"
    context = header + delimiter
    chunks: list[ChunkPiece] = []
    start = 0
    end = header_end
    prefix = ""

    def flush() -> None:
        if start < end:
            chunks.append(
                _trim_offsets(text[start:end], start)._replace(table_context=prefix)
            )

    if count(text[:header_end].strip()) > max_tokens:
        chunks.extend(
            _split_oversized_span(text, 0, header_end, max_tokens, count, overlap)
        )
        start = end
        prefix = context

    for line in lines[2:]:
        row_end = end + len(line)
        if count(prefix + text[start:row_end].strip()) <= max_tokens:
            end = row_end
            continue
        flush()
        start = end
        end = row_end
        prefix = context
        if count(context + line.strip()) <= max_tokens:
            continue

        # A wide schema or a single long value can exceed a whole passage.
        # Keep each value associated with its own column while splitting it.
        pipes = _pipe_positions(line)
        first = len(line) - len(line.lstrip())
        last = len(line.rstrip()) - 1
        cuts = [pos for pos in pipes if first < pos < last]
        bounds = [0, *cuts, len(line)]
        for column, (a, b) in enumerate(zip(bounds, bounds[1:])):
            label = labels[column] if column < len(labels) else ""
            cell_context = f"{label}: " if label else ""
            chunks.extend(
                _split_oversized_span(
                    text, start + a, start + b, max_tokens, count, overlap, cell_context
                )
            )
        start = end
    flush()
    return chunks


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
        piece = _trim_offsets(
            text[current_start:current_end], base_offset + current_start
        )
        if piece.text:
            chunks.append(piece)
        current_start = None

    for block_start, block_end in local_spans:
        block = text[block_start:block_end]
        if count_tokens(block.strip()) > max_tokens:
            flush()
            first_lines = block.splitlines()
            labels = _table_header(*first_lines[:2]) if len(first_lines) >= 2 else []
            if labels:
                pieces = _split_table(
                    block, labels, max_tokens, count_tokens, overlap_tokens
                )
            else:
                pieces = _split_oversized_span(
                    block, 0, len(block), max_tokens, count_tokens, overlap_tokens
                )
            offset = base_offset + block_start
            chunks.extend(
                piece._replace(start=piece.start + offset, end=piece.end + offset)
                for piece in pieces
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


def _document_title(
    text: str, file: Path, metadata: Mapping[str, AttributeValue]
) -> str:
    """Prefer a supplied title, then a Markdown H1, then the original file stem."""
    title = metadata.get("document_title")
    if isinstance(title, str) and title.strip():
        return title.strip()
    heading = _first_h1_title(text)
    if heading:
        return heading
    source = metadata.get("source_document")
    if isinstance(source, str) and source.strip():
        stem = Path(source.strip()).stem
    else:
        stem = file.stem
        if stem.lower().endswith(".pdf"):
            stem = stem[:-4]
    stem = stem.replace("-", " ")
    return stem.title() if stem.islower() else stem


def _page_ranges(text: str, spans: Sequence[Mapping[str, int]], document_id: str):
    """Validate manifest offsets so stale boundaries cannot silently drop text."""
    if not spans:
        yield 0, len(text), None
        return
    previous = 0
    for span in spans:
        start, end = span["start"], span["end"]
        if not previous <= start < end <= len(text) or text[previous:start].strip():
            raise ValueError(f"Invalid page spans for {document_id}")
        yield start, end, span["page"]
        previous = end
    if text[previous:].strip():
        raise ValueError(f"Incomplete page spans for {document_id}")


def chunk_markdown_file(
    file_path: str | Path,
    docs_root: str | Path,
    *,
    token_counter: TokenCounter,
    max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    document_metadata: Mapping[str, AttributeValue] | None = None,
    page_spans: Sequence[Mapping[str, int]] = (),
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

    # Sidecar files may supply citation fields. Extracted manual properties
    # are always user attributes and cannot overwrite source information.
    supplied = document_metadata or {}
    document_title = _document_title(text, source_file, supplied)
    attributes = {}
    if metadata_fields:
        reserved = metadata_fields.keys() & SOURCE_FILTERS
        if reserved:
            raise ValueError(
                f"Extraction rules cannot override source fields {sorted(reserved)}"
            )
        attributes.update(
            extract_document_metadata(text.splitlines(), metadata_fields, document_id)
        )
    attributes.update(
        {key: value for key, value in supplied.items() if key not in SOURCE_FILTERS}
    )
    attributes = _DOCUMENT_ATTRIBUTES.validate_python(
        {k: v for k, v in attributes.items() if v not in (None, [], "")}, strict=True
    )
    heading_stack: list[tuple[int, str]] = []
    chunks: list[Chunk] = []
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
        for piece in pieces:
            passage = piece.table_context + piece.text
            chunks.append(
                Chunk(
                    chunk_id=f"{document_id}#{len(chunks)}",
                    embedding=[],
                    provenance=Provenance(
                        document_id=document_id,
                        source_path=source_path,
                        section=section,
                        start_offset=piece.start,
                        end_offset=piece.end,
                        document_title=document_title,
                        source_document=supplied.get("source_document") or None,
                        source_location=supplied.get("source_location") or None,
                        source_pages=(
                            [page]
                            if page is not None
                            else supplied.get("source_pages") or None
                        ),
                    ),
                    text=passage,
                    attributes=dict(attributes),
                    token_count=token_counter(passage),
                )
            )

    # Page breaks reset the token and overlap budgets, not the heading hierarchy.
    for start, end, page in _page_ranges(text, page_spans, document_id):
        section_start = line_offset = start
        for line in text[start:end].splitlines(keepends=True):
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

        flush_section(end)
    return chunks


@log_operation("Document chunking")
def chunk_documents(
    docs_root: str | Path = "examples/docs",
    *,
    token_counter: TokenCounter,
    max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    manifest_path: Path | None = None,
    include_documents: set[str] | None = None,
    metadata_by_document: Mapping[str, Mapping[str, AttributeValue]] | None = None,
    metadata_fields: Mapping[str, MetadataFieldRule] | None = None,
) -> list[Chunk]:
    """Chunk all Markdown documents in the documentation folder."""

    _validate_token_settings(max_chunk_tokens, token_counter, overlap_tokens)

    all_chunks: list[Chunk] = []
    docs_path = Path(docs_root).resolve()

    sources = (
        json.loads(manifest_path.read_text(encoding="utf-8"))["documents"]
        if manifest_path is not None
        else None
    )
    for file_path in find_markdown_files(docs_path):
        document_id = file_path.relative_to(docs_path).as_posix()
        if include_documents is not None and document_id not in include_documents:
            continue
        document_metadata = dict((metadata_by_document or {}).get(document_id, {}))
        page_spans = ()
        if sources is not None:
            source = sources[document_id]
            document_metadata.update(
                source_document=source["source"], source_location=source["location"]
            )
            page_spans = source["page_spans"]
        all_chunks.extend(
            chunk_markdown_file(
                file_path=file_path,
                docs_root=docs_path,
                document_metadata=document_metadata,
                page_spans=page_spans,
                metadata_fields=metadata_fields,
                max_chunk_tokens=max_chunk_tokens,
                token_counter=token_counter,
                overlap_tokens=overlap_tokens,
            )
        )

    return all_chunks
