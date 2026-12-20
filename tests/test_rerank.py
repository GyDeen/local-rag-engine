"""Behavioral checks for retrieval and cross-encoder reranking; no model or network required."""

from dataclasses import asdict
from unittest.mock import Mock

import pytest

from rag_common.exceptions import SourceDocumentError
from rag_engine.engine.rerank.base import RerankStrategy
from rag_engine.engine.rerank.candidate import build_rerank_candidates
from rag_engine.engine.retrieve.evidence import Evidence, to_stored
from rag_engine.engine.retrieve.pipeline import retrieve_candidate_chunks
from rag_engine.engine.vector_store.database_metadata_model import Chunk
from rag_engine.exceptions import SourceDocumentError

LONG_TEXT = "Documented procedure for the queue transfer. " * 8


def chunk(key, path="manual.md", text="Documented procedure"):
    """A retrieved chunk carrying its indexed text."""
    return Chunk(
        chunk_id=key,
        embedding=[],
        document_id=path,
        source_path=[path],
        section="Procedure",
        start_offset=0,
        end_offset=len(text),
        text=text,
        token_count=len(text.split()) + 2,
        metadata={},
    )


DOCUMENT = "".join(f"[{index:03d}]" for index in range(200))


def embedder():
    result = Mock()
    result.encode.return_value.tolist.return_value = [1.0, 0.0]
    return result


def test_initial_candidates_keep_same_file_chunks():
    database = Mock()
    database.search.return_value = [chunk("a"), chunk("b")]
    results = retrieve_candidate_chunks("fault", embedder(), database)
    assert [candidate.chunk.chunk_id for candidate in results] == ["a", "b"]
    assert database.search.call_args.kwargs["limit"] == 50


def test_rerank_candidates_use_stored_text():
    text = "Explanation. Reset procedure."
    stored = chunk("a", text=text)

    candidates = build_rerank_candidates([stored, chunk("b")])

    assert [candidate.chunk.chunk_id for candidate in candidates] == ["a", "b"]
    assert candidates[0].chunk is stored
    assert candidates[0].score is None
    assert set(candidates[0].__slots__) == {"chunk", "score"}


def test_offset_only_record_reports_missing_indexed_text():
    from rag_engine.engine.llm.evidence import normalise_chunks

    record = asdict(chunk("manual.md#0"))
    del record["text"]
    with pytest.raises(SourceDocumentError, match="manual.md#0.*Rebuild"):
        normalise_chunks([record])


def test_cross_encoder_reranker_scores_and_sorts(monkeypatch):
    monkeypatch.delenv("RAG_RERANK_METADATA", raising=False)
    from rag_engine.engine.rerank.cross_encoder import strategy as cross_encoder

    model = Mock(prompts={}, default_prompt_name=None, max_seq_length=512)
    model.preprocess.return_value = {"input_ids": Mock(shape=(3, 512))}
    model.predict.return_value = [0.2, 0.9, 0.5]
    monkeypatch.setattr(cross_encoder, "CrossEncoder", Mock(return_value=model))

    candidates = build_rerank_candidates([chunk("a"), chunk("b"), chunk("c")])
    reranker = cross_encoder.CrossEncoderReranker("local-cross-encoder")

    assert RerankStrategy in type(reranker).__mro__

    ranked = reranker.rerank("reset the queue", candidates)

    assert [candidate.chunk.chunk_id for candidate in ranked] == ["b", "c", "a"]
    assert [candidate.score for candidate in ranked] == [0.9, 0.5, 0.2]
    assert (
        model.predict.call_args.args[0]
        == [("reset the queue", "Procedure\nDocumented procedure")] * 3
    )
    assert [candidate.chunk.chunk_id for candidate in candidates] == ["a", "b", "c"]
    assert model.predict.call_args.kwargs["processing_kwargs"] == {
        "text": {"truncation": False},
        "chat_template": {"truncation": False},
    }


def test_cross_encoder_checks_the_complete_input_before_scoring(monkeypatch):
    from rag_engine.engine.rerank.cross_encoder import strategy as cross_encoder
    from rag_engine.exceptions import RerankingError

    model = Mock(
        prompts={"query": "Search: "}, default_prompt_name="query", max_seq_length=12
    )
    model.preprocess.return_value = {"input_ids": Mock(shape=(1, 13))}
    monkeypatch.setattr(cross_encoder, "CrossEncoder", Mock(return_value=model))
    reranker = cross_encoder.CrossEncoderReranker(
        "local-cross-encoder", metadata_mode="none"
    )

    with pytest.raises(RerankingError, match="13 tokens.*12 tokens"):
        reranker.rerank("reset the queue", build_rerank_candidates([chunk("a")]))

    model.preprocess.assert_called_once_with(
        [("reset the queue", "Documented procedure")],
        prompt="Search: ",
        processing_kwargs={
            "text": {"truncation": False},
            "chat_template": {"truncation": False},
        },
    )
    model.predict.assert_not_called()


def test_cross_encoder_blends_one_model_with_stage_one_scores(monkeypatch):
    from rag_engine.engine.rerank.cross_encoder import strategy as cross_encoder

    model = Mock(prompts={}, default_prompt_name=None, max_seq_length=512)
    model.preprocess.return_value = {"input_ids": Mock(shape=(2, 100))}
    model.predict.return_value = [0.50, 0.51]
    monkeypatch.setattr(cross_encoder, "CrossEncoder", Mock(return_value=model))
    candidates = build_rerank_candidates([chunk("a"), chunk("b")])
    candidates[0].score = 1.0
    candidates[1].score = 0.9

    ranked = cross_encoder.CrossEncoderReranker(dense_weight=0.15).rerank(
        "reset the queue", candidates
    )

    assert [candidate.chunk.chunk_id for candidate in ranked] == ["a", "b"]
    assert [candidate.score for candidate in ranked] == pytest.approx([0.575, 0.5685])
    model.predict.assert_called_once()
    assert "score" not in to_stored(
        Evidence(candidates[0].chunk, candidates[0].chunk.text)
    )

    reranker = cross_encoder.CrossEncoderReranker(dense_weight=0)
    ranked = reranker.rerank("reset the queue", candidates)
    assert [candidate.chunk.chunk_id for candidate in ranked] == ["b", "a"]
    assert [candidate.score for candidate in ranked] == pytest.approx([0.51, 0.50])
    assert "activation_fn" not in model.predict.call_args.kwargs

    reranker = cross_encoder.CrossEncoderReranker(dense_weight=1)
    candidates[0].score = 1.0
    candidates[1].score = 0.9
    ranked = reranker.rerank("reset the queue", candidates)
    assert [candidate.score for candidate in ranked] == pytest.approx([1.0, 0.9])

    candidates[1].score = None
    ranked = reranker.rerank("reset the queue", candidates)
    assert [candidate.score for candidate in ranked] == pytest.approx([0.51, 0.50])
    assert "activation_fn" not in model.predict.call_args.kwargs


def test_cross_encoder_rejects_invalid_weight_before_loading_model(monkeypatch):
    from rag_engine.engine.rerank.cross_encoder import strategy as cross_encoder

    load_model = Mock()
    monkeypatch.setattr(cross_encoder, "CrossEncoder", load_model)

    with pytest.raises(ValueError, match="dense_weight"):
        cross_encoder.CrossEncoderReranker(dense_weight=1.1)

    load_model.assert_not_called()


def test_cross_encoder_reranker_skips_the_model_without_candidates(monkeypatch):
    from rag_engine.engine.rerank.cross_encoder import strategy as cross_encoder

    model = Mock()
    monkeypatch.setattr(cross_encoder, "CrossEncoder", Mock(return_value=model))

    reranker = cross_encoder.CrossEncoderReranker("local-cross-encoder")

    assert reranker.rerank("reset the queue", []) == []
    model.predict.assert_not_called()


def test_retrieval_reranks_before_generation(monkeypatch):
    from rag_engine.engine.llm.generation import generate_answer
    from rag_engine.engine.rerank.cross_encoder import strategy as cross_encoder
    from rag_engine.engine.retrieve.pipeline import retrieve_evidence

    model = Mock(prompts={}, default_prompt_name=None, max_seq_length=512)
    model.preprocess.return_value = {"input_ids": Mock(shape=(1, 100))}
    model.predict.return_value = [0.9]
    monkeypatch.setattr(cross_encoder, "CrossEncoder", Mock(return_value=model))

    database = Mock()
    database.search.return_value = [chunk("a", text=LONG_TEXT)]
    generator = Mock(
        return_value={
            "summary": "Grounded",
            "likely_causes": ["Cause"],
            "resolution_steps": ["Step"],
        }
    )

    retrieval = retrieve_evidence(
        query_text="fault",
        embedder=embedder(),
        database=database,
        chunk_limit=10,
        file_limit=3,
    )

    assert retrieval.strategy == "cross_encoder"
    assert [candidate.chunk.chunk_id for candidate in retrieval.evidence] == ["a"]

    result = generate_answer(
        question="fault",
        retrieval=retrieval,
        final_answer_fn=generator,
    )

    assert result["retrieval"]["selected_chunk_ids"] == ["a"]
    assert result["retrieval"]["selected_files"] == ["manual.md"]
    assert result["retrieval"]["strategy"] == "cross_encoder"
    assert result["answer"] == {
        "summary": "Grounded",
        "likely_causes": ["Cause"],
        "resolution_steps": ["Step"],
        "doc_refs": [{"doc": "manual.md", "path": "manual.md", "section": "Procedure"}],
        "doc_coverage": "partial",
        "notes": "Generated only from the provided chunks.",
    }

    # Generation receives the stored shape, with its text already attached.
    supplied = generator.call_args.args[1]
    assert supplied[0]["chunk_id"] == "a"
    assert supplied[0]["text"] == LONG_TEXT


def test_retrieval_serializes_only_ranking_and_evidence():
    from rag_engine.engine.retrieve.pipeline import RetrievalResult

    assert RetrievalResult(evidence=[], strategy="cross_encoder").as_dict() == {
        "strategy": "cross_encoder",
        "selected_chunk_ids": [],
        "selected_files": [],
    }


def test_reranker_none_never_constructs_a_model(monkeypatch):
    from rag_engine.engine.rerank.cross_encoder import strategy as cross_encoder
    from rag_engine.engine.retrieve.pipeline import retrieve_evidence

    def explode(*args, **kwargs):
        raise AssertionError("reranker='none' must not build a cross-encoder")

    monkeypatch.setattr(cross_encoder, "CrossEncoder", explode)

    database = Mock()
    database.search.return_value = [
        chunk("a", text=LONG_TEXT),
        chunk("b", "other.md", text=LONG_TEXT),
    ]

    retrieval = retrieve_evidence(
        query_text="fault",
        embedder=embedder(),
        database=database,
        reranker="none",
    )

    assert retrieval.strategy == "none"
    # Vector order is preserved, one chunk per file.
    assert [candidate.chunk.chunk_id for candidate in retrieval.evidence] == ["a", "b"]


def test_reranker_none_keeps_vector_order():
    from rag_engine.engine.retrieve.pipeline import retrieve_evidence

    database = Mock()
    database.search.return_value = [
        chunk("a", text=LONG_TEXT),
        chunk("b", "other.md", text=LONG_TEXT),
    ]
    bypass = retrieve_evidence(
        query_text="fault",
        embedder=embedder(),
        database=database,
        reranker="none",
    )

    # Evidence follows vector order.
    assert [candidate.chunk.chunk_id for candidate in bypass.evidence] == ["a", "b"]


@pytest.mark.parametrize(
    "reranker,error", [("bogus", "Unknown reranker"), ("llm", "Unknown reranker")]
)
def test_invalid_standalone_reranker_is_rejected_before_retrieval(reranker, error):
    from rag_engine.engine.retrieve.pipeline import retrieve_evidence

    database = Mock()
    with pytest.raises(ValueError, match=error):
        retrieve_evidence(
            query_text="fault",
            embedder=Mock(),
            database=database,
            reranker=reranker,
        )
    database.search.assert_not_called()


def test_the_same_question_drives_recall_and_reranking(monkeypatch):
    import rag_engine.engine.rerank.cross_encoder as ce_package
    import rag_engine.engine.retrieve.pipeline as retrieve_pipeline

    seen = {}

    class StubReranker:
        def __init__(self, *args, **kwargs):
            pass

        def rerank(self, query, candidates):
            seen["query"] = query
            return candidates

    monkeypatch.setattr(ce_package, "CrossEncoderReranker", StubReranker)

    embedder = Mock()
    embedder.encode.return_value.tolist.return_value = [1.0]
    database = Mock()
    database.search.return_value = []

    question = "How do I restart the worker safely?"
    retrieve_pipeline.retrieve_evidence(
        query_text=question,
        embedder=embedder,
        database=database,
        reranker="cross_encoder",
    )

    embedder.encode.assert_called_once_with(question, normalize_embeddings=True)
    assert seen["query"] == question


def test_metadata_scoring_uses_only_distinct_source_labels():
    from rag_engine.engine.rerank.metadata import scoring_passage

    candidate = build_rerank_candidates(
        [chunk("c", text="## Setup\nHold the switch.")]
    )[0]
    candidate.chunk.metadata["document_title"] = "Makita_XFD12"
    candidate.chunk.section = "Makita XFD12 > Page-0004 > Controls > Setup"

    assert scoring_passage(candidate.chunk, "none") == candidate.chunk.text
    assert (
        scoring_passage(candidate.chunk, "manual")
        == "Makita XFD12\n" + candidate.chunk.text
    )
    assert (
        scoring_passage(candidate.chunk, "section")
        == "Controls\n" + candidate.chunk.text
    )
    assert (
        scoring_passage(candidate.chunk, "both")
        == "Makita XFD12 > Controls\n" + candidate.chunk.text
    )
    assert candidate.chunk.text == "## Setup\nHold the switch."


def test_reranker_drops_only_prefixes_that_overflow(monkeypatch):
    from rag_engine.engine.rerank.cross_encoder import strategy as cross_encoder

    model = Mock(prompts={}, default_prompt_name=None, max_seq_length=7)

    def preprocess(pairs, **kwargs):
        longest = max(
            len(query.split()) + len(passage.split()) + 3 for query, passage in pairs
        )
        return {"input_ids": Mock(shape=(len(pairs), longest))}

    model.preprocess.side_effect = preprocess
    model.predict.return_value = [0.6, 0.3]
    monkeypatch.setattr(cross_encoder, "CrossEncoder", Mock(return_value=model))
    candidates = build_rerank_candidates(
        [chunk("a", text="Fits"), chunk("b", text="Longer source text")]
    )
    ranker = cross_encoder.CrossEncoderReranker()
    ranker.rerank("query", candidates)
    assert model.predict.call_args.args[0] == [
        ("query", "Procedure\nFits"),
        ("query", "Longer source text"),
    ]
    assert [candidate.chunk.text for candidate in candidates] == [
        "Fits",
        "Longer source text",
    ]
    with pytest.raises(cross_encoder.RerankingError, match="8 tokens"):
        ranker.rerank("two words", candidates)


def test_invalid_rerank_metadata_fails_before_loading_weights(monkeypatch):
    from rag_engine.engine.rerank.cross_encoder import strategy as cross_encoder

    load = Mock()
    monkeypatch.setattr(cross_encoder, "CrossEncoder", load)
    with pytest.raises(ValueError, match="rerank_metadata"):
        cross_encoder.CrossEncoderReranker(metadata_mode="unknown")
    load.assert_not_called()


@pytest.mark.parametrize(
    "metadata,heading,title",
    [
        ({"document_title": "  XFD12 Guide  "}, "# Drill", "XFD12 Guide"),
        ({}, "# Drill", "Drill"),
        ({"source_document": "manuals/XFD12.pdf"}, "", "XFD12"),
        ({}, "", "Drill"),
    ],
)
def test_index_resolves_titles_before_scoring(tmp_path, metadata, heading, title):
    from rag_engine.engine.rerank.metadata import scoring_passage
    from rag_engine.engine.vector_store.data_chunking import chunk_markdown_file

    path = tmp_path / "drill.pdf.md"
    path.write_text(f"{heading}\n## Setup\nHold the switch.")
    item = chunk_markdown_file(
        path, tmp_path, token_counter=len, document_metadata=metadata
    )[-1]
    original = asdict(item)
    assert item.metadata["document_title"] == title
    assert scoring_passage(item, "manual") == title + "\n" + item.text
    assert asdict(item) == original


def test_scoring_excludes_paths_filters_and_duplicate_headings():
    from rag_engine.engine.rerank.metadata import scoring_passage

    item = chunk("c", text="  ## Setup ##\nHold the switch.")
    item.metadata.update(
        source_document="private/file.pdf", product="unused", source_pages=[10]
    )
    item.section = "Page 10 of 15 > Settings > settings > Setup"
    assert scoring_passage(item, "manual") == item.text
    assert scoring_passage(item, "both") == "Settings\n" + item.text
