from dataclasses import replace

from rag_engine.engine.llm.context import answer_reserve, prompt_fits
from rag_engine.engine.retrieve.locality import expand_local
from rag_storage.models import Chunk, Provenance, SearchFilters


def chunk(index, text, start):
    return Chunk(
        f"manual#{index}",
        [],
        text,
        len(text),
        Provenance("manual", ["manual"], f"section {index}", start, start + len(text)),
    )


def expand(chunks, anchor, fits, filters=SearchFilters()):
    lookup = {c.chunk_id: c for c in chunks}
    return expand_local([anchor], lookup.get, fits, filters, file_limit=1)


def test_index_neighbors_outside_shortlist_overlap():
    chunks = [chunk(i, text, i * 2) for i, text in enumerate(("abc", "cde", "efg"))]
    result = expand(chunks, chunks[1], lambda items: True)
    assert [x.text for x in result] == ["cde", "ab", "fg"]
    assert [x.chunk.chunk_id for x in result] == ["manual#1", "manual#0", "manual#2"]


def test_boundaries_do_not_cross_missing_filtered_or_foreign_chunks():
    chunks = [chunk(i, str(i), i) for i in range(6)]
    for c in chunks:
        c.attributes["version"] = ["v1"]
    anchor = chunks[2]
    for boundary in (
        replace(chunks[1], attributes={"version": "v2"}),
        replace(
            chunks[1], provenance=replace(chunks[1].provenance, document_id="foreign")
        ),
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
    assert [c.text for c in result] == ["anchor", "yz", "45"]
    assert result[2].truncated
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


def test_generation_selects_reranked_anchor_and_fetches_unretrieved_neighbors(tmp_path):
    from unittest.mock import Mock

    from rag_engine.engine.retrieve.pipeline import retrieve_evidence
    from rag_storage.base import ChunkStore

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
        evidence_rank_limit=1,
        file_limit=1,
        evidence_fits=lambda evidence: len(evidence) <= 3,
    )
    assert result.as_dict()["selected_chunk_ids"] == [
        "manual#1",
        "manual#0",
        "manual#2",
    ]


def test_three_anchors_preserve_repeat_pages_before_neighbours():
    from unittest.mock import Mock

    from rag_engine.engine.retrieve.pipeline import retrieve_evidence

    chunks = [chunk(i, str(i), i) for i in range(9)]
    for c in chunks:
        c.provenance.source_pages = [1 if c.provenance.start_offset < 6 else 2]
    db = Mock(spec=["search", "get_chunk_by_id"])
    db.search.return_value = [chunks[i] for i in (4, 1, 7, 8)]
    db.get_chunk_by_id.side_effect = {c.chunk_id: c for c in chunks}.get
    result = retrieve_evidence(
        query_text="Which step?",
        embedder=Mock(),
        database=db,
        reranker="none",
        evidence_char_budget=5,
    )
    assert [c.text for c in result.evidence] == ["4", "1", "7", "3", "5"]
    assert [c.chunk.text for c in result.ranked] == ["4", "1", "7", "8"]


def test_adjacent_anchors_share_neighbours_and_keep_indexed_prefix():
    chunks = [
        chunk(0, "abc", 0),
        chunk(1, "cde", 2),
        chunk(2, "efg", 4),
        chunk(3, "ghi", 6),
    ]
    chunks[1].text = "Name: cde"
    lookup = {c.chunk_id: c for c in chunks}
    result = expand_local(
        [chunks[i] for i in (0, 2)],
        lookup.get,
        lambda _: True,
        SearchFilters(),
        file_limit=1,
    )
    assert [c.text for c in result] == ["abc", "efg", "Name: d", "hi"]
    assert chunks[1].text == "Name: cde"


def test_small_budget_reserves_ranked_chunks_before_any_lookup():
    from unittest.mock import Mock

    lookup = Mock(side_effect=AssertionError("No room for neighbours"))
    anchors = [chunk(i, "abc", 3 * i) for i in range(3)]
    result = expand_local(
        anchors,
        lookup,
        lambda items: sum(len(c.text) for c in items) <= 5,
        SearchFilters(),
        file_limit=1,
    )
    assert [c.text for c in result] == ["abc", "ab"]
    assert result[-1].truncated
    assert anchors[1].text == "abc"


def test_page_numbered_index_crosses_both_page_boundaries():
    chunks = [
        replace(chunk(i, str(i), i), chunk_id=f"manual#p{key}")
        for i, key in enumerate(("2-0", "2-1", "3-0", "4-0"))
    ]
    result = expand(chunks, chunks[2], lambda _: True)
    assert [item.text for item in result] == ["2", "1", "3", "0"]


def test_distinct_pages_and_expansion_do_not_inflate_ranked_recall():
    from rag_eval.benchmarks.run import _run_case
    from rag_eval.result_evaluation import summarize_question_results

    case = {
        "id": "q",
        "question": "Which page?",
        "references": [{"source": "manual", "page": 3}],
    }
    ranked = [
        {"source": "manual", "pages": [page], "text": "sample"} for page in [1, 1, 2, 3]
    ]
    for evidence, expected in [(ranked[:3], 0), (ranked, 1)]:
        row = _run_case(
            case, lambda _: {"ranked_chunks": ranked, "evidence": evidence}, k=3
        )
        assert row["gold_page_recall"] == 0
        assert row["distinct_page_recall"] == 1
        assert row["expanded_gold_page_recall"] == expected
        assert (
            summarize_question_results([row])["mean_expanded_gold_page_recall"]
            == expected
        )


def test_unbudgeted_retrieval_keeps_whole_neighbors_and_reuses_chunks():
    from unittest.mock import Mock

    from rag_engine.engine.retrieve.pipeline import retrieve_evidence

    chunks = [chunk(i, str(i) * 7000, i * 6800) for i in range(10)]
    db = Mock(spec=["search", "get_chunk_by_id"])
    db.search.return_value = [chunks[i] for i in (3, 5, 6)]
    db.get_chunk_by_id.side_effect = {c.chunk_id: c for c in chunks}.get
    result = retrieve_evidence(
        query_text="Which step?", embedder=Mock(), database=db, reranker="none"
    )
    expected = [chunks[i] for i in (3, 5, 6, 2, 4, 7)]
    assert [item.chunk for item in result.evidence] == expected
    for passage, original in zip(result.evidence, expected, strict=True):
        assert passage.chunk is original
        assert passage.text is original.text
        assert not passage.truncated


def test_radius_counts_chunks_per_direction_and_zero_skips_lookup():
    from unittest.mock import Mock

    chunks = [chunk(i, str(i), i) for i in range(7)]
    lookup = Mock(side_effect={c.chunk_id: c for c in chunks}.get)

    def ids(radius):
        return [
            p.text
            for p in expand_local(
                [chunks[3]], lookup, None, SearchFilters(), file_limit=1, radius=radius
            )
        ]

    assert ids(0) == ["3"]
    lookup.assert_not_called()
    assert ids(2) == ["3", "2", "4", "1", "5"]


def test_prompt_and_character_limits_both_apply():
    from unittest.mock import Mock

    from rag_engine.engine.retrieve.pipeline import retrieve_evidence

    db = Mock(spec=["search"])
    db.search.return_value = [chunk(0, "abcdefghij", 0)]
    for budget, prompt_limit in [(4, 7), (7, 4)]:
        result = retrieve_evidence(
            query_text="What?",
            embedder=Mock(),
            database=db,
            reranker="none",
            evidence_char_budget=budget,
            evidence_fits=lambda items: sum(len(item.text) for item in items)
            <= prompt_limit,
        )
        assert [item.text for item in result.evidence] == ["abcd"]
