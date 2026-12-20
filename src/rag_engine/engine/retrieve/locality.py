"""Reserve ranked anchors, then visit their neighbours one radius at a time."""

import re
from collections.abc import Callable, Iterator, Sequence
from functools import cache

from rag_common.settings import DEFAULT_EXPANSION_RADIUS, validate_expansion_radius
from rag_engine.engine.retrieve.evidence import Evidence
from rag_engine.engine.vector_store.database_metadata_model import Chunk, SearchFilters
from rag_engine.settings import DEFAULT_EXPANSION_RADIUS, validate_expansion_radius

EvidenceFits = Callable[[list[Evidence]], bool]
Lookup = Callable[[str], Chunk | None]


def _walk(
    anchor: Chunk, step: int, lookup: Lookup, filters: SearchFilters
) -> Iterator[Chunk]:
    """Follow sequential IDs or page-bounded IDs within the same source."""
    prefix, _, suffix = anchor.chunk_id.rpartition("#")
    match = re.fullmatch(r"(?:p([0-9]+)-)?([0-9]+)", suffix)
    if prefix != anchor.document_id or not match:
        return
    page = int(match[1]) if match[1] else None
    index = int(match[2])
    while True:
        index += step
        if page is None:
            if index < 0:
                return
            key = f"{prefix}#{index}"
        else:
            if index < 0:
                page -= 1
                if page < 0:
                    return
                # Page-local numbering restarts at zero. Locate its last chunk.
                # Probe exponentially, then bisect to avoid loading a whole page.
                index, high = 0, 1
                while lookup(f"{prefix}#p{page}-{high}") is not None:
                    index, high = high, high * 2
                while index + 1 < high:
                    mid = (index + high) // 2
                    if lookup(f"{prefix}#p{page}-{mid}") is None:
                        high = mid
                    else:
                        index = mid
            key = f"{prefix}#p{page}-{index}"
            if step > 0 and lookup(key) is None:
                page += 1
                index = 0
                key = f"{prefix}#p{page}-0"
        item = lookup(key)
        if (
            item is None
            or item.chunk_id != key
            or item.document_id != prefix
            or item.source_path != anchor.source_path
        ):
            return
        for name, value in filters.active_fields():
            field = item.metadata.get(name)
            if not (value in field if isinstance(field, list) else value == field):
                return
        yield item


def _local_chunks(
    anchors: Sequence[Chunk],
    lookup: Lookup | None,
    filters: SearchFilters,
    file_limit: int | None,
    radius: int | None,
    prefer_shorter: bool,
) -> Iterator[tuple[Chunk, bool]]:
    """Yield complete anchors, then neighbours with their direction for prompt packing."""
    sources: list[Chunk] = []
    seen: set[str] = set()
    files: set[tuple[str, ...]] = set()
    for chunk in anchors:
        source = tuple(chunk.source_path) or (chunk.document_id,)
        if chunk.chunk_id in seen or (
            file_limit is not None and source not in files and len(files) >= file_limit
        ):
            continue
        files.add(source)
        seen.add(chunk.chunk_id)
        sources.append(chunk)
        yield chunk, False

    if lookup is None or radius == 0:
        return
    fetch = cache(lookup)
    walks = [
        [(step, _walk(item, step, fetch, filters)) for step in (-1, 1)]
        for item in sources
    ]
    distance = 0
    while any(walks) and (radius is None or distance < radius):
        distance += 1
        for directions in walks:
            ring = []
            for step, walk in directions.copy():
                item = next(walk, None)
                if item is None or item.chunk_id in seen:
                    directions.remove((step, walk))
                else:
                    ring.append((step, item))
            if prefer_shorter:
                ring.sort(key=lambda pair: pair[1].token_count)
            for step, item in ring:
                seen.add(item.chunk_id)
                yield item, step < 0


def _uncovered(chunk: Chunk, selected: list[Evidence]) -> str:
    """Trim source overlap while preserving any indexed prefix on the body."""
    start, end = chunk.start_offset, chunk.end_offset
    for item in selected:
        other = item.chunk
        if (
            other.document_id != chunk.document_id
            or other.source_path != chunk.source_path
        ):
            continue
        if other.start_offset <= start < other.end_offset:
            start = other.end_offset
        if other.start_offset < end <= other.end_offset:
            end = other.start_offset
        if start >= end:
            return ""
    prefix = max(0, len(chunk.text) - (chunk.end_offset - chunk.start_offset))
    return (
        chunk.text[:prefix]
        + chunk.text[
            prefix + start - chunk.start_offset : prefix + end - chunk.start_offset
        ]
    )


def _pack(chunks: Iterator[tuple[Chunk, bool]], fits: EvidenceFits) -> list[Evidence]:
    """Only budgeted requests need overlap trimming or a partial last passage."""
    selected: list[Evidence] = []

    def admit(chunk: Chunk, left: bool = False) -> bool:
        text = _uncovered(chunk, selected)
        if not text:
            return True
        passage = Evidence(chunk, text)
        if fits([*selected, passage]):
            selected.append(passage)
            return True
        # Keep the edge nearest the anchor, counting the rendered prompt each time.
        low, high = 0, len(text)
        while low + 1 < high:
            mid = (low + high) // 2
            excerpt = text[-mid:] if left else text[:mid]
            if fits([*selected, Evidence(chunk, excerpt)]):
                low = mid
            else:
                high = mid
        if low:
            selected.append(Evidence(chunk, text[-low:] if left else text[:low]))
        return False

    for chunk, left in chunks:
        if not admit(chunk, left):
            break
    return selected


def expand_local(
    anchors: Sequence[Chunk],
    lookup: Lookup | None,
    fits: EvidenceFits | None,
    filters: SearchFilters,
    *,
    file_limit: int | None,
    radius: int | None = None,
) -> list[Evidence]:
    """Retrieve whole chunks by distance. A supplied budget can also bound expansion."""
    if radius is None and fits is None:
        radius = DEFAULT_EXPANSION_RADIUS
    validate_expansion_radius(radius)
    chunks = _local_chunks(
        anchors, lookup, filters, file_limit, radius, prefer_shorter=fits is not None
    )
    if fits is None:
        return [Evidence(chunk, chunk.text) for chunk, _ in chunks]
    return _pack(chunks, fits)
