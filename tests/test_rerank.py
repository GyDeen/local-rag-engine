"""Behavioral checks for evidence exploration; no model or network required."""

import json
from dataclasses import asdict
from unittest.mock import Mock

import pytest

from rag_engine.engine.rerank.base import RerankStrategy
from rag_engine.engine.rerank.candidate import build_rerank_candidates
from rag_engine.engine.rerank.llm_reranker.pipeline import (
    ExplorationResult,
    explore_evidence,
)
from rag_engine.engine.rerank.llm_reranker.search import search_unseen
from rag_engine.engine.rerank.llm_reranker.strategy import LLMReranker
from rag_engine.engine.retrieve.evidence import Evidence, to_stored
from rag_engine.engine.retrieve.pipeline import retrieve_candidate_chunks
from rag_engine.engine.vector_store.database_metadata_model import Chunk, SearchFilters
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


def slice_chunk(key, document, start, end, path="manual.md", section="Procedure"):
    """A database chunk carrying its source span."""
    return Chunk(
        chunk_id=key,
        embedding=[],
        document_id=path,
        source_path=[path],
        section=section,
        start_offset=start,
        end_offset=end,
        text=document[start:end],
        token_count=len(document[start:end].split()) + 2,
        metadata={},
    )


def embedder():
    result = Mock()
    result.encode.return_value.tolist.return_value = [1.0, 0.0]
    return result


def verdict(ids, sufficient=True, queries=None):
    return json.dumps(
        {
            "ranked_chunk_ids": ids,
            "coverage": {"explanation": ids[:1], "resolution": ids[-1:]},
            "sufficient": sufficient,
            "missing": [] if sufficient else ["Need reset instructions"],
            "search_queries": queries or [],
            "operator_questions": [],
            "reason": "Selected passages explain the condition and action",
        }
    )


def test_search_reaches_unseen_hits_below_seen_top_ten():
    candidates = [chunk(str(index)) for index in range(15)]
    database = Mock()
    database.search.side_effect = lambda **kw: candidates[: kw["limit"]]
    encoder = embedder()
    fresh, ranking_cutoff = search_unseen(
        "queue reset procedure", encoder, database, {str(i) for i in range(10)}, limit=5
    )
    assert [chunk.chunk_id for chunk in fresh] == [str(i) for i in range(10, 15)]
    assert ranking_cutoff == 20
    encoder.encode.assert_called_once_with(
        "queue reset procedure", normalize_embeddings=True
    )


@pytest.mark.parametrize("reuse_strategy", [False, True])
def test_targeted_query_stable_ids_and_multiple_chunks_per_file(reuse_strategy):
    caller = Mock(
        side_effect=[
            verdict(["initial"], False, ["queue reset procedure"]),
            verdict(["reset", "initial"]),
        ]
    )
    database = Mock()
    database.search.return_value = [
        chunk("initial"),
        chunk("reset"),
    ]
    encoder = embedder()
    result = explore_evidence(
        query="original alarm text",
        initial_chunks=[chunk("initial"), chunk("irrelevant", "b.md")],
        embedder=encoder,
        database=database,
        llm_caller=None if reuse_strategy else caller,
        rerank_strategy=LLMReranker(caller, file_limit=1) if reuse_strategy else None,
        file_limit=1,
    )
    assert result.assessment.sufficient
    assert [c.chunk.chunk_id for c in result.ranked] == ["reset", "initial"]
    assert encoder.encode.call_args.args[0] == "queue reset procedure"
    assert len(json.loads(caller.call_args_list[0].args[1])["candidates"]) == 2
    assert result.trace["searches"][0]["returned_chunk_ids"] == ["reset"]


@pytest.mark.parametrize("reuse_strategy", [False, True])
def test_repeated_query_gets_one_reformulation_attempt_then_stops(reuse_strategy):
    """A repeat is not a dead end: ask for a reformulation once, then give up."""

    caller = Mock(return_value=verdict(["a"], False, ["reset procedure"]))
    database = Mock()
    database.search.return_value = [chunk("a")]
    result = explore_evidence(
        query="fault",
        initial_chunks=[chunk("a")],
        embedder=embedder(),
        database=database,
        llm_caller=None if reuse_strategy else caller,
        rerank_strategy=LLMReranker(caller) if reuse_strategy else None,
        max_rounds=4,
    )
    assert result.stop_reason == "no_new_query"
    # Round 0 searched, round 1 repeated, then one reformulation request.
    assert caller.call_count == 3
    assert database.search.call_count == 1
    final_payload = json.loads(caller.call_args.args[1])
    assert "reset procedure" in final_payload["instruction"]
    assert final_payload["search_history"][0]["returned_chunk_ids"] == []
    assert [entry["round"] for entry in result.trace["judgments"]] == [0, 1, 1]
    assert result.trace["judgments"][-1]["reformulation"] is True


def test_reformulation_spends_the_second_supplementary_round():
    """With max_rounds=2 a repeat must not cost the run its second search."""

    caller = Mock(
        side_effect=[
            verdict(["a"], False, ["reset procedure"]),
            verdict(["a"], False, ["reset procedure"]),
            verdict(["a"], False, ["clear the fault latch"]),
            verdict(["a"], True, []),
        ]
    )
    database = Mock()
    database.search.side_effect = [
        [chunk("b")],
        [chunk("c")],
    ]
    result = explore_evidence(
        query="fault",
        initial_chunks=[chunk("a")],
        embedder=embedder(),
        database=database,
        llm_caller=caller,
        max_rounds=2,
    )
    assert database.search.call_count == 2
    assert len(result.trace["searches"]) == 2
    assert result.stop_reason == "sufficient"
    assert result.assessment.sufficient is True


@pytest.mark.parametrize("response", [verdict(["invented"]), verdict(["a", "b"])])
def test_invalid_selection_raises_before_any_generation(response):
    with pytest.raises(ValueError):
        explore_evidence(
            query="fault",
            initial_chunks=[chunk("a"), chunk("b", "other.md")],
            embedder=embedder(),
            database=Mock(),
            llm_caller=Mock(return_value=response),
            file_limit=1,
        )


def test_generation_uses_the_retrieval_verdict_for_coverage():
    from rag_engine.engine.llm.generation import generate_answer
    from rag_engine.engine.rerank.llm_reranker.strategy import EvidenceAssessment
    from rag_engine.engine.retrieve.pipeline import RetrievalResult

    text = "Explanation. Reset procedure."
    materialised = [Evidence(chunk("a", text=text), text)]
    generator = Mock(return_value={"doc_coverage": "full", "notes": "Generated"})

    result = generate_answer(
        question="fault",
        retrieval=RetrievalResult(
            evidence=materialised,
            strategy="llm",
            stop_reason="round_budget",
            assessment=EvidenceAssessment(
                sufficient=False, missing=["Need reset instructions"]
            ),
        ),
        final_answer_fn=generator,
    )

    supplied = generator.call_args.args[1]
    assert [chunk["chunk_id"] for chunk in supplied] == ["a"]
    assert supplied[0]["text"] == text
    assert result["answer"]["doc_coverage"] == "partial"
    assert "Need reset instructions" in result["answer"]["notes"]
    assert result["retrieval"]["sufficient"] is False
    assert result["retrieval"]["stop_reason"] == "round_budget"


def test_initial_candidates_keep_same_file_chunks():
    database = Mock()
    database.search.return_value = [chunk("a"), chunk("b")]
    results = retrieve_candidate_chunks("fault", embedder(), database)
    assert [candidate.chunk.chunk_id for candidate in results] == ["a", "b"]
    assert database.search.call_args.kwargs["limit"] == 50


def test_context_budget_and_truncation_are_visible():
    caller = Mock(return_value=verdict(["a"]))
    result = explore_evidence(
        query="fault",
        initial_chunks=[chunk("a", text="x" * 30), chunk("b")],
        embedder=embedder(),
        database=Mock(),
        llm_caller=caller,
        pool_char_budget=10,
        pool_chunk_chars=10,
    )
    candidates = json.loads(caller.call_args.args[1])["candidates"]
    assert len(candidates) == 1
    assert candidates[0]["truncated"]
    assert candidates[0]["text"] == "x" * 10
    assert result.ranked[0].chunk.text == "x" * 30


def test_empty_search_can_be_reformulated_in_next_round():
    database = Mock()
    database.search.side_effect = [
        [chunk("a")],
        [chunk("b")],
    ]
    caller = Mock(
        side_effect=[
            verdict(["a"], False, ["reset worker"]),
            verdict(["a"], False, ["clear queue fault"]),
            verdict(["a", "b"]),
        ]
    )
    result = explore_evidence(
        query="fault",
        initial_chunks=[chunk("a")],
        embedder=embedder(),
        database=database,
        llm_caller=caller,
    )
    assert result.assessment.sufficient
    assert [s["query"] for s in result.trace["searches"]] == [
        "reset worker",
        "clear queue fault",
    ]
    assert len(result.trace["judgments"]) == 3


def test_missing_resolution_evidence_cannot_be_marked_sufficient():
    response = json.loads(verdict(["a"]))
    response["coverage"]["resolution"] = []
    result = explore_evidence(
        query="fault",
        initial_chunks=[chunk("a")],
        embedder=embedder(),
        database=Mock(),
        llm_caller=Mock(return_value=json.dumps(response)),
    )
    assert not result.assessment.sufficient


def test_invalid_decision_gets_one_correction_attempt():
    caller = Mock(side_effect=[verdict(["invented"]), verdict(["a"])])
    result = explore_evidence(
        query="fault",
        initial_chunks=[chunk("a")],
        embedder=embedder(),
        database=Mock(),
        llm_caller=caller,
    )
    assert result.assessment.sufficient
    assert result.trace["judgments"][0]["validation_errors"]
    assert "validation_error" in json.loads(caller.call_args.args[1])


def test_ollama_reranker_constrains_ids_and_output(monkeypatch):
    from rag_engine.engine.rerank.llm_reranker import callers

    transport = Mock(return_value=verdict(["a"]))
    monkeypatch.setattr(callers, "call_ollama_llm", transport)
    caller = callers.make_ollama_reranker(model="local", host="http://localhost")
    caller("instructions", json.dumps({"candidates": [{"chunk_id": "a"}]}))
    options = transport.call_args.kwargs
    schema = options["response_schema"]
    assert schema["properties"]["ranked_chunk_ids"]["items"]["enum"] == ["a"]
    assert options["max_new_tokens"] == 1200
    assert options["context_length"] == 16384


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


def test_llm_reranker_implements_the_shared_strategy_contract():
    candidates = build_rerank_candidates([chunk("a"), chunk("b", "other.md")])
    reranker = LLMReranker(Mock(return_value=verdict(["b", "a"])), file_limit=2)

    assert RerankStrategy in type(reranker).__mro__
    outcome = reranker.judge("alarm text", candidates)

    assert outcome.assessment.sufficient
    assert [candidate.chunk.chunk_id for candidate in outcome.ranked] == ["b", "a"]
    assert reranker.rerank("alarm text", candidates) == outcome.ranked


def test_llm_strategy_uses_its_configured_file_limit_for_every_judgment():
    candidates = build_rerank_candidates([chunk("a"), chunk("b", "other.md")])
    caller = Mock(return_value=verdict(["a", "b"]))
    reranker = LLMReranker(caller, file_limit=2, max_attempts=1)

    ranked = reranker.judge("alarm text", candidates).ranked
    assert [candidate.chunk.chunk_id for candidate in ranked] == ["a", "b"]
    assert json.loads(caller.call_args.args[1])["file_limit"] == 2

    with pytest.raises(TypeError):
        reranker.judge("alarm text", candidates, file_limit=1)
    with pytest.raises(AttributeError):
        reranker.file_limit = 1

    ranked = reranker.judge("another alarm", candidates).ranked
    assert [candidate.chunk.chunk_id for candidate in ranked] == ["a", "b"]
    assert json.loads(caller.call_args.args[1])["file_limit"] == 2


def test_exploration_rejects_a_different_file_limit_for_a_loaded_strategy():
    caller = Mock()
    strategy = LLMReranker(caller, file_limit=1)
    with pytest.raises(ValueError, match="configured LLM reranker"):
        explore_evidence(
            query="fault",
            initial_chunks=[chunk("a")],
            embedder=embedder(),
            database=Mock(),
            rerank_strategy=strategy,
            file_limit=2,
        )
    caller.assert_not_called()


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
    assert retrieval.stop_reason == "strategy_selected"
    assert retrieval.assessment is None
    assert [candidate.chunk.chunk_id for candidate in retrieval.evidence] == ["a"]

    result = generate_answer(
        question="fault",
        retrieval=retrieval,
        final_answer_fn=generator,
    )

    assert result["retrieval"]["selected_chunk_ids"] == ["a"]
    assert result["retrieval"]["selected_files"] == ["manual.md"]
    assert result["retrieval"]["strategy"] == "cross_encoder"
    assert result["retrieval"]["stop_reason"] == "strategy_selected"
    assert result["retrieval"]["sufficient"] is None
    assert result["retrieval"]["searches"] == []
    assert result["retrieval"]["judgments"] == []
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


def test_standalone_retrieval_constructs_the_llm_strategy():
    from rag_engine.engine.retrieve.pipeline import retrieve_evidence

    database = Mock()
    database.search.return_value = [chunk("a", text=LONG_TEXT)]
    caller = Mock(return_value=verdict(["a"]))

    result = retrieve_evidence(
        query_text="fault",
        embedder=embedder(),
        database=database,
        reranker="llm",
        llm_caller=caller,
        file_limit=1,
    )

    assert result.strategy == "llm"
    assert result.stop_reason == "sufficient"
    assert [candidate.chunk.chunk_id for candidate in result.evidence] == ["a"]
    caller.assert_called_once()
    assert json.loads(caller.call_args.args[1])["file_limit"] == 1


def test_retrieval_reports_llm_gaps_and_operator_questions():
    from rag_engine.engine.rerank.llm_reranker.strategy import EvidenceAssessment
    from rag_engine.engine.retrieve.pipeline import RetrievalResult

    payload = RetrievalResult(
        evidence=[],
        strategy="llm",
        stop_reason="operator_input",
        assessment=EvidenceAssessment(
            sufficient=False,
            missing=["Reset procedure is not documented"],
            search_queries=["queue reset procedure"],
            operator_questions=["Which service instance owns the queue?"],
        ),
    ).as_dict()

    assert payload["strategy"] == "llm"
    assert payload["sufficient"] is False
    assert payload["missing"] == ["Reset procedure is not documented"]
    assert payload["operator_questions"] == ["Which service instance owns the queue?"]
    assert payload["search_queries"] == ["queue reset procedure"]
    assert payload["selected_chunk_ids"] == []


def test_retrieval_omits_llm_extras_without_an_assessment():
    from rag_engine.engine.retrieve.pipeline import RetrievalResult

    payload = RetrievalResult(
        evidence=[],
        strategy="cross_encoder",
        stop_reason="strategy_selected",
    ).as_dict()

    assert payload["sufficient"] is None
    assert payload["missing"] == []
    assert payload["operator_questions"] == []
    assert payload["search_queries"] == []
    assert payload["decision"] is None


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
    assert retrieval.assessment is None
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
    "reranker,error", [("bogus", "Unknown reranker"), ("llm", "requires an llm_caller")]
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


def test_exploration_returns_full_text_for_discovered_chunks():

    caller = Mock(
        side_effect=[
            verdict(["initial"], False, ["queue reset procedure"]),
            verdict(["reset"]),
        ]
    )
    database = Mock()
    database.search.return_value = [
        chunk("initial", text=LONG_TEXT),
        chunk("reset", text=LONG_TEXT),
    ]
    result = explore_evidence(
        query="fault",
        initial_chunks=[chunk("initial", text=LONG_TEXT)],
        embedder=embedder(),
        database=database,
        llm_caller=caller,
    )

    assert [c.chunk.chunk_id for c in result.ranked] == ["reset"]
    assert result.ranked[0].chunk.text == LONG_TEXT


def test_llm_selection_restores_full_text_for_ranked_discoveries():
    from rag_engine.engine.retrieve.pipeline import retrieve_evidence

    initial = slice_chunk("first", DOCUMENT, 0, 200)
    found = slice_chunk("second", DOCUMENT, 200, 400)

    database = Mock()
    database.search.side_effect = [[initial], [found]]
    caller = Mock(
        side_effect=[
            verdict(["first"], False, ["find reset procedure"]),
            verdict(["second"]),
        ]
    )

    retrieval = retrieve_evidence(
        query_text="fault",
        embedder=embedder(),
        database=database,
        reranker="llm",
        llm_caller=caller,
        file_limit=1,
        llm_pool_chunk_chars=80,
    )

    assert retrieval.trace["searches"][0]["returned_chunk_ids"] == ["second"]
    seen_by_llm = json.loads(caller.call_args.args[1])["candidates"]
    assert all(candidate["truncated"] for candidate in seen_by_llm)
    assert len(retrieval.evidence) == 1
    assert retrieval.evidence[0].chunk.chunk_id == "second"
    assert retrieval.evidence[0].text == DOCUMENT[200:400]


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


def test_llm_chunk_limit_only_applies_to_the_llm_reranker(monkeypatch):
    """The two strategies can retrieve different numbers of candidates."""

    import rag_engine.engine.rerank.cross_encoder as ce_package
    import rag_engine.engine.retrieve.pipeline as retrieve_pipeline

    asked: list[int] = []

    def fake_candidates(**kwargs):
        asked.append(kwargs["chunk_limit"])
        return candidates

    monkeypatch.setattr(retrieve_pipeline, "retrieve_candidate_chunks", fake_candidates)
    candidates = build_rerank_candidates(
        [slice_chunk("only", LONG_TEXT, 0, len(LONG_TEXT))]
    )
    monkeypatch.setattr(
        retrieve_pipeline,
        "explore_evidence",
        Mock(return_value=ExplorationResult(candidates, None, "stub", {})),
    )

    class StubReranker:
        def __init__(self, *args, **kwargs):
            pass

        def rerank(self, query, candidates):
            return candidates

    monkeypatch.setattr(ce_package, "CrossEncoderReranker", StubReranker)

    def run(reranker):
        retrieve_pipeline.retrieve_evidence(
            query_text="fault",
            embedder=Mock(),
            database=Mock(),
            reranker=reranker,
            chunk_limit=50,
            llm_chunk_limit=10,
            llm_caller=object(),
        )

    run("cross_encoder")
    run("llm")
    assert asked == [50, 10]


def test_llm_chunk_limit_falls_back_and_is_validated(monkeypatch):
    import rag_engine.engine.retrieve.pipeline as retrieve_pipeline

    asked: list[int] = []

    def fake_candidates(**kwargs):
        asked.append(kwargs["chunk_limit"])
        return []

    monkeypatch.setattr(retrieve_pipeline, "retrieve_candidate_chunks", fake_candidates)
    monkeypatch.setattr(
        retrieve_pipeline,
        "explore_evidence",
        Mock(return_value=ExplorationResult([], None, "stub", {})),
    )

    # Unset: the LLM reranker uses chunk_limit like every other strategy.
    retrieve_pipeline.retrieve_evidence(
        query_text="fault",
        embedder=Mock(),
        database=Mock(),
        reranker="llm",
        chunk_limit=25,
        llm_caller=object(),
    )
    assert asked == [25]

    # A limit below file_limit cannot produce even one file per file slot.
    with pytest.raises(ValueError, match="LLM chunk limit"):
        retrieve_pipeline.retrieve_evidence(
            query_text="fault",
            embedder=Mock(),
            database=Mock(),
            reranker="llm",
            chunk_limit=25,
            llm_chunk_limit=2,
            file_limit=3,
            llm_caller=object(),
        )


def test_the_llm_budgets_reach_the_exploration(monkeypatch):
    """Each configured budget is handed to explore_evidence unchanged."""

    import rag_engine.engine.retrieve.pipeline as retrieve_pipeline

    monkeypatch.setattr(retrieve_pipeline, "retrieve_candidate_chunks", lambda **k: [])
    explore = Mock(return_value=ExplorationResult([], None, "stub", {}))
    monkeypatch.setattr(retrieve_pipeline, "explore_evidence", explore)

    question = "How should I diagnose a worker timeout?"
    filters = SearchFilters({"product": "North"})
    retrieve_pipeline.retrieve_evidence(
        embedder=Mock(),
        database=Mock(),
        reranker="llm",
        llm_caller=object(),
        llm_pool_char_budget=12345,
        llm_pool_chunk_chars=2345,
        llm_supplement_limit=7,
        llm_max_candidates=77,
        query_text=question,
        filters=filters,
    )

    received = explore.call_args.kwargs
    assert received["pool_char_budget"] == 12345
    assert received["pool_chunk_chars"] == 2345
    assert received["supplement_limit"] == 7
    assert received["max_candidates"] == 77
    assert received["query"] == question
    assert received["filters"] == filters


@pytest.mark.parametrize(
    "setting, value, message",
    [
        ("llm_pool_char_budget", 0, "llm_pool_char_budget"),
        ("llm_pool_chunk_chars", 0, "llm_pool_chunk_chars"),
        ("llm_supplement_limit", 0, "llm_supplement_limit"),
        ("llm_max_candidates", 0, "llm_max_candidates"),
    ],
)
def test_llm_budgets_must_be_positive(tmp_path, setting, value, message):
    from rag_engine.runtime.config import load_config

    path = tmp_path / "evaluation.json"
    path.write_text(json.dumps({"retrieval": {setting: value}}))
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_max_candidates_must_cover_the_supplement_limit(tmp_path):
    from rag_engine.runtime.config import load_config

    path = tmp_path / "evaluation.json"
    path.write_text(
        json.dumps({"retrieval": {"llm_supplement_limit": 10, "llm_max_candidates": 5}})
    )
    with pytest.raises(ValueError, match="llm_max_candidates"):
        load_config(path)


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
