from dataclasses import replace

from rag_engine.engine.llm.context import answer_reserve, prompt_fits
from rag_engine.engine.rerank.candidate import RerankCandidate
from rag_engine.engine.retrieve.locality import expand_local
from rag_engine.engine.vector_store.database_metadata_model import Chunk, SearchFilters


def chunk(index, text, start):
    return Chunk(
        f"manual#{index}",
        [],
        "manual",
        ["manual"],
        f"section {index}",
        start,
        start + len(text),
        {},
        text,
        len(text),
    )


def expand(chunks, anchor, fits, filters=SearchFilters()):
    lookup = {c.chunk_id: c for c in chunks}
    return expand_local(RerankCandidate(anchor, anchor.text), lookup.get, fits, filters)


def test_index_neighbors_outside_shortlist_overlap_and_legacy_counts():
    chunks = [chunk(i, text, i * 2) for i, text in enumerate(("abc", "cde", "efg"))]
    chunks[0].token_count = None
    result = expand(chunks, chunks[1], lambda items: True)
    assert [x.text for x in result] == ["ab", "cde", "fg"]
    assert [x.chunk.chunk_id for x in result] == ["manual#0", "manual#1", "manual#2"]


def test_boundaries_do_not_cross_missing_filtered_or_foreign_chunks():
    chunks = [chunk(i, str(i), i) for i in range(6)]
    for c in chunks:
        c.metadata["version"] = ["v1"]
    anchor = chunks[2]
    for boundary in (
        replace(chunks[1], metadata={"version": "v2"}),
        replace(chunks[1], document_id="foreign"),
        None,
    ):
        neighbors = [c for c in chunks if c not in (chunks[1], chunks[4])]
        if boundary:
            neighbors.append(boundary)
        result = expand(
            neighbors, anchor, lambda _: True, SearchFilters({"version": "v1"})
        )
        assert [item.text for item in result] == ["2", "3"]


def test_prompt_limit_preserves_anchor_and_nearest_edge():
    chunks = [chunk(0, "012345", 0), chunk(1, "anchor", 6), chunk(2, "yz", 12)]

    def fits(items):
        return sum(len(c.text) for c in items) <= 10

    result = expand(chunks, chunks[1], fits)
    assert [c.text for c in result] == ["45", "anchor", "yz"]
    assert result[0].truncated
    assert expand(chunks, chunks[1], lambda _: False) == []
    tiny = expand(chunks, chunks[1], lambda items: sum(len(c.text) for c in items) <= 3)
    assert [c.text for c in tiny] == ["anc"]


def test_budget_includes_unicode_prompt_and_generation_reserve(monkeypatch):
    monkeypatch.delenv("RAG_GENERATION_TOKENIZER", raising=False)
    fits = prompt_fits("unknown", 1024, "system")
    assert answer_reserve(1024) == 128
    assert fits("a" * 800)
    assert not fits("a" * 900)
    assert not fits("界" * 300)


def test_generation_selects_reranked_anchor_and_fetches_unretrieved_neighbors():
    from unittest.mock import Mock

    from rag_engine.engine.retrieve.pipeline import retrieve_evidence
    from rag_engine.engine.vector_store.base import ChunkStore

    chunks = [chunk(i, str(i), i) for i in range(4)]
    database = Mock(spec=ChunkStore)
    database.search.return_value = [chunks[3], chunks[1]]
    database.get_chunk_by_id.side_effect = {c.chunk_id: c for c in chunks}.get
    strategy = Mock()
    strategy.rerank.side_effect = lambda question, pool: list(reversed(pool))
    result = retrieve_evidence(
        query_text="Which step comes next?",
        embedder=Mock(),
        database=database,
        rerank_strategy=strategy,
        file_limit=1,
        evidence_fits=lambda evidence: len(evidence) <= 3,
    )
    assert result.as_dict()["selected_chunk_ids"] == [
        "manual#0",
        "manual#1",
        "manual#2",
    ]


def test_expansion_preserves_table_headers_when_removing_source_overlap():
    left = replace(chunk(0, "abc", 0), table_context="Left column: ")
    anchor = chunk(1, "cde", 2)
    right = replace(chunk(2, "efg", 4), table_context="Right column: ")
    result = expand([left, anchor, right], anchor, lambda _: True)
    assert [item.text for item in result] == [
        "Left column: ab",
        "cde",
        "Right column: fg",
    ]
