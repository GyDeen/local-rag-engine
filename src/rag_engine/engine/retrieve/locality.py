"""Expand the highest-ranked indexed chunk in document order."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from rag_engine.engine.rerank.candidate import RerankCandidate, build_rerank_candidates
from rag_engine.engine.vector_store.database_metadata_model import Chunk, SearchFilters

EvidenceFits = Callable[[list[RerankCandidate]], bool]


def expand_local(
    anchor: RerankCandidate,
    lookup: Callable[[str], Chunk | None] | None,
    fits: EvidenceFits,
    filters: SearchFilters,
    docs_root: str | Path,
) -> list[RerankCandidate]:
    selected: list[RerankCandidate] = []

    def admit(candidate: RerankCandidate, left: bool) -> bool:
        """Keep the end nearest the anchor when only part of a chunk fits."""

        def proposal(item: RerankCandidate):
            return [item, *selected] if left else [*selected, item]

        if fits(proposal(candidate)):
            selected[:] = proposal(candidate)
            return True
        low, high = 0, len(candidate.text)
        while low + 1 < high:
            mid = (low + high) // 2
            text = candidate.text[-mid:] if left else candidate.text[:mid]
            if fits(proposal(replace(candidate, text=text, truncated=True))):
                low = mid
            else:
                high = mid
        if low:
            text = candidate.text[-low:] if left else candidate.text[:low]
            selected[:] = proposal(replace(candidate, text=text, truncated=True))
        return False

    if not admit(anchor, False) or lookup is None:
        return selected
    chunk = anchor.chunk
    prefix, sep, suffix = chunk.chunk_id.rpartition("#")
    if (
        not sep
        or prefix != chunk.document_id
        or not suffix.isascii()
        or not suffix.isdigit()
    ):
        return selected
    directions = [-1, 1]
    edges = {-1: chunk.start_offset, 1: chunk.end_offset}
    radius = 1
    while directions:
        ring = []
        for step in directions.copy():
            index = int(suffix) + step * radius
            neighbor = lookup(f"{prefix}#{index}") if index >= 0 else None
            if (
                neighbor is None
                or neighbor.chunk_id != f"{prefix}#{index}"
                or neighbor.document_id != prefix
                or neighbor.source_path != chunk.source_path
                or not all(
                    (
                        value in field
                        if isinstance(field := neighbor.metadata.get(key), list)
                        else value == field
                    )
                    for key, value in filters.active_fields()
                )
            ):
                directions.remove(step)
                continue
            (item,) = build_rerank_candidates([neighbor], docs_root=docs_root)
            left = step == -1
            edge = edges[step]
            if left:
                text = item.text[: max(0, edge - neighbor.start_offset)]
                edges[step] = min(edge, neighbor.start_offset)
            else:
                text = item.text[max(0, edge - neighbor.start_offset) :]
                edges[step] = max(edge, neighbor.end_offset)
            if text:
                ring.append((step, replace(item, text=text)))
        # At equal distance try the smaller indexed passage first. The final
        # decision uses the rendered prompt, since the index tokenizer can differ.
        ring.sort(
            key=lambda entry: (
                entry[1].chunk.token_count
                if entry[1].chunk.token_count is not None
                else len(entry[1].text)
            )
        )
        for step, item in ring:
            if not admit(item, step == -1):
                directions.remove(step)
        radius += 1
    return selected
