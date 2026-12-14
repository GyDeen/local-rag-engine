"""Exercise resource reuse through the real pipeline without downloading models."""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rag_engine.engine.rerank.base import RerankStrategy
from rag_engine.engine.rerank.llm_reranker.strategy import (
    EvidenceAssessment,
    RerankDecision,
)
from rag_engine.engine.vector_store.database_metadata_model import Chunk
from rag_engine.runtime import RagRuntime, RagService, RetrievalSettings, resources


@pytest.fixture
def runtime_dependencies(tmp_path, monkeypatch):
    import sentence_transformers

    from rag_engine.engine.rerank.cross_encoder import strategy

    text = "Consult the documented procedure before resetting the worker. " * 6
    questions = ("How do I reset the worker?", "How do I clear the queue?")
    database = Mock()
    database.search.return_value = [
        Chunk(
            chunk_id="manual-1",
            document_id="manual.md",
            source_path=["manual.md"],
            section="Recovery",
            embedding=[1.0, 0.0],
            start_offset=0,
            end_offset=len(text),
            metadata={},
            text=text,
            token_count=len(text.split()) + 2,
        )
    ]
    encoder = Mock()
    encoder.encode.return_value.tolist.return_value = [1.0, 0.0]
    cross_encoder = Mock(prompts={}, default_prompt_name=None, max_seq_length=512)
    cross_encoder.preprocess.return_value = {"input_ids": Mock(shape=(1, 100))}
    cross_encoder.predict.return_value = [0.9]
    encoder_factory = Mock(return_value=encoder)
    cross_encoder_factory = Mock(return_value=cross_encoder)
    database_factory = Mock(return_value=database)
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", encoder_factory)
    monkeypatch.setattr(strategy, "CrossEncoder", cross_encoder_factory)
    monkeypatch.setattr(resources, "open_database", database_factory)
    return SimpleNamespace(
        questions=questions,
        docs_root=tmp_path,
        encoder=encoder,
        cross_encoder=cross_encoder,
        database=database,
        encoder_factory=encoder_factory,
        cross_encoder_factory=cross_encoder_factory,
        database_factory=database_factory,
    )


def test_different_questions_reuse_resources_and_retrieve_fresh_evidence(
    runtime_dependencies, monkeypatch
):
    from rag_engine.engine.retrieve import pipeline

    deps = runtime_dependencies
    runtime = RagRuntime.load()
    strategy_factory = Mock(side_effect=AssertionError("Reuse the runtime strategy"))
    monkeypatch.setattr(pipeline, "create_rerank_strategy", strategy_factory)
    service = RagService(runtime)

    results = [service.ask(question) for question in deps.questions]

    assert isinstance(runtime.rerank_strategy, RerankStrategy)
    for factory in (
        deps.encoder_factory,
        deps.cross_encoder_factory,
        deps.database_factory,
    ):
        factory.assert_called_once()
    assert deps.encoder.encode.call_count == 2
    assert deps.cross_encoder.predict.call_count == 2
    assert deps.database.search.call_count == 2
    strategy_factory.assert_not_called()
    assert [result["question"] for result in results] == list(deps.questions)
    assert all(result["evidence"][0]["location"] == "manual.md" for result in results)
    assert all(result["retrieval"]["strategy"] == "cross_encoder" for result in results)
    assert [call.args[0] for call in deps.encoder.encode.call_args_list] == list(
        deps.questions
    )


def test_runtime_accepts_and_reuses_a_custom_ranking_strategy(runtime_dependencies):
    deps = runtime_dependencies
    strategy = SimpleNamespace(
        rerank=Mock(side_effect=lambda query, candidates: candidates)
    )
    runtime = RagRuntime(
        embedder=deps.encoder,
        database=deps.database,
        rerank_strategy=strategy,
    )
    service = RagService(runtime)
    for question in deps.questions:
        assert service.retrieve_question(question).evidence
    assert runtime.rerank_strategy is strategy
    assert strategy.rerank.call_count == 2
    deps.cross_encoder_factory.assert_not_called()


def test_requests_do_not_share_candidate_scores_or_trace(runtime_dependencies):
    deps = runtime_dependencies
    runtime = RagRuntime.load()
    service = RagService(runtime)
    deps.cross_encoder.predict.side_effect = [[0.9], [0.2]]
    first = service.retrieve_question(deps.questions[0])
    second = service.retrieve_question(deps.questions[1])
    assert first.evidence[0] is not second.evidence[0]
    assert first.ranked[0] is not second.ranked[0]
    assert first.ranked[0].score == 0.9
    assert second.ranked[0].score == 0.2
    assert first.evidence[0].chunk is first.ranked[0].chunk
    assert not hasattr(first.evidence[0], "score")
    first.trace["request"] = "first"
    assert "request" not in second.trace


@pytest.mark.parametrize("reranker", ["none", "llm"])
@pytest.mark.parametrize("file_limit", [1, 3])
def test_optional_strategies_never_load_cross_encoder(
    runtime_dependencies, monkeypatch, reranker, file_limit
):
    from rag_engine.engine.rerank.llm_reranker import strategy

    deps = runtime_dependencies
    llm_strategy_factory = Mock(wraps=strategy.LLMReranker)
    monkeypatch.setattr(strategy, "LLMReranker", llm_strategy_factory)
    caller = Mock(
        return_value=json.dumps(
            {
                "ranked_chunk_ids": ["manual-1"],
                "coverage": {
                    "explanation": ["manual-1"],
                    "resolution": ["manual-1"],
                },
                "sufficient": True,
                "missing": [],
                "search_queries": [],
                "operator_questions": [],
                "reason": "Evidence explains the alarm and recovery",
            }
        )
    )
    runtime = RagRuntime.load(
        reranker=reranker,
        llm_caller=caller if reranker == "llm" else None,
        file_limit=file_limit,
    )
    selected_strategy = runtime.rerank_strategy
    service = RagService(
        runtime,
    )
    for question in deps.questions:
        result = service.retrieve_question(question)
        assert result.strategy == reranker
        assert result.evidence[0].chunk.chunk_id == "manual-1"
    assert runtime.rerank_strategy is selected_strategy
    if reranker == "llm":
        assert isinstance(selected_strategy, RerankStrategy)
        llm_strategy_factory.assert_called_once_with(caller, file_limit=file_limit)
        assert selected_strategy.file_limit == file_limit
        assert all(
            json.loads(call.args[1])["file_limit"] == file_limit
            for call in caller.call_args_list
        )
    else:
        assert selected_strategy is None
        llm_strategy_factory.assert_not_called()
    deps.cross_encoder_factory.assert_not_called()
    deps.encoder_factory.assert_called_once()
    assert caller.call_count == (2 if reranker == "llm" else 0)


def test_llm_runtime_follows_up_when_the_initial_evidence_is_insufficient(
    runtime_dependencies,
):
    deps = runtime_dependencies
    [initial] = deps.database.search.return_value
    recovery = replace(initial, chunk_id="manual-2", section="Queue reset")
    deps.database.search.side_effect = [[initial], [initial, recovery]]

    def decision(id, *, sufficient, queries):
        return json.dumps(
            {
                "ranked_chunk_ids": [id],
                "coverage": {
                    "explanation": [id],
                    "resolution": [id] if sufficient else [],
                },
                "sufficient": sufficient,
                "missing": [] if sufficient else ["Reset steps"],
                "search_queries": queries,
                "operator_questions": [],
                "reason": "Judged the available evidence",
            }
        )

    follow_up = "queue reset procedure"
    caller = Mock(
        side_effect=[
            decision("manual-1", sufficient=False, queries=[follow_up]),
            decision("manual-2", sufficient=True, queries=[]),
        ]
    )
    runtime = RagRuntime.load(reranker="llm", llm_caller=caller)
    service = RagService(runtime)

    result = service.retrieve_question(deps.questions[0])

    assert result.stop_reason == "sufficient"
    assert [candidate.chunk.chunk_id for candidate in result.evidence] == ["manual-2"]
    assert result.trace["searches"][0]["query"] == follow_up
    assert caller.call_count == 2
    deps.cross_encoder_factory.assert_not_called()


def test_llm_runtime_accepts_a_custom_agentic_strategy(runtime_dependencies):
    deps = runtime_dependencies
    [initial] = deps.database.search.return_value
    recovery = replace(initial, chunk_id="manual-2", section="Queue reset")
    deps.database.search.side_effect = [[initial], [initial, recovery]]
    follow_up = "queue reset procedure"

    def judge(query, candidates, **round_context):
        found = [
            candidate
            for candidate in candidates
            if candidate.chunk.chunk_id == "manual-2"
        ]
        if found:
            assert round_context["previous_decision"] == {"reason": "Need reset steps"}
            return RerankDecision(found, EvidenceAssessment(sufficient=True), {})
        return RerankDecision(
            candidates,
            EvidenceAssessment(sufficient=False, search_queries=[follow_up]),
            {"reason": "Need reset steps"},
        )

    strategy = SimpleNamespace(
        file_limit=1,
        rerank=Mock(side_effect=AssertionError("Exploration must call judge")),
        judge=Mock(side_effect=judge),
    )
    runtime = RagRuntime(
        embedder=deps.encoder,
        database=deps.database,
        reranker="llm",
        rerank_strategy=strategy,
        file_limit=strategy.file_limit,
    )
    service = RagService(runtime)

    result = service.retrieve_question(deps.questions[0])

    assert result.stop_reason == "sufficient"
    assert [candidate.chunk.chunk_id for candidate in result.evidence] == ["manual-2"]
    assert result.trace["searches"][0]["query"] == follow_up
    assert strategy.judge.call_count == 2
    strategy.rerank.assert_not_called()
    deps.cross_encoder_factory.assert_not_called()


def test_missing_index_fails_before_loading_models(runtime_dependencies):
    deps = runtime_dependencies
    deps.database_factory.side_effect = FileNotFoundError("No Chroma database")
    with pytest.raises(FileNotFoundError, match="No Chroma database"):
        RagRuntime.load()
    deps.encoder_factory.assert_not_called()
    deps.cross_encoder_factory.assert_not_called()


def test_reranker_load_failure_is_propagated(runtime_dependencies):
    deps = runtime_dependencies
    deps.cross_encoder_factory.side_effect = RuntimeError("model unavailable")
    with pytest.raises(RuntimeError, match="model unavailable"):
        RagRuntime.load()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"reranker": "invalid"},
        {"file_limit": 0},
    ],
)
def test_invalid_resource_settings_fail_before_opening_database(
    runtime_dependencies, kwargs
):
    deps = runtime_dependencies
    with pytest.raises(ValueError):
        RagRuntime.load(**kwargs)
    deps.database_factory.assert_not_called()
    deps.encoder_factory.assert_not_called()


def test_blank_question_does_not_run_inference(runtime_dependencies):
    deps = runtime_dependencies
    service = RagService(RagRuntime.load())
    with pytest.raises(ValueError, match="Question must contain nonempty text"):
        service.retrieve_question("   ")
    deps.encoder.encode.assert_not_called()
    deps.cross_encoder.predict.assert_not_called()


def test_llm_runtime_requires_caller_before_loading_models(runtime_dependencies):
    deps = runtime_dependencies
    with pytest.raises(ValueError, match="llm_caller"):
        RagRuntime.load(reranker="llm")
    deps.database_factory.assert_not_called()
    deps.encoder_factory.assert_not_called()
    deps.cross_encoder_factory.assert_not_called()


@pytest.mark.parametrize(
    "reranker,strategy_kind,error",
    [
        ("cross_encoder", "absent", ValueError),
        ("llm", "absent", ValueError),
        ("none", "ranking", ValueError),
        ("cross_encoder", "invalid", TypeError),
        ("llm", "invalid", TypeError),
    ],
)
def test_runtime_validates_selected_strategy_contract(reranker, strategy_kind, error):
    strategies = {
        "absent": None,
        "ranking": SimpleNamespace(rerank=lambda query, candidates: candidates),
        "invalid": object(),
    }
    with pytest.raises(error):
        RagRuntime(
            embedder=object(),
            database=Mock(),
            reranker=reranker,
            rerank_strategy=strategies[strategy_kind],
        )


@pytest.mark.parametrize(
    "options",
    [
        {"chunk_limit": 0},
        {"rerank_limit": 0},
        {"llm_chunk_limit": 0},
        {"llm_max_candidates": 1, "llm_supplement_limit": 2},
        {"max_rounds": -1},
        {"evidence_rank_limit": 0},
        {"evidence_rank_limit": -1},
        {"evidence_rank_limit": 1.5},
        {"evidence_char_budget": 0},
    ],
)
def test_invalid_retrieval_options_are_rejected(options):
    with pytest.raises(ValueError):
        RetrievalSettings(**options)


@pytest.mark.parametrize("options", [{"chunk_limit": 1}, {"llm_chunk_limit": 1}])
def test_service_validates_candidate_limits_against_fixed_file_cap(
    runtime_dependencies, options
):
    runtime = RagRuntime.load(file_limit=2)
    with pytest.raises(ValueError, match="configured file_limit"):
        RagService(runtime, RetrievalSettings(**options))


def test_runtime_file_cap_is_fixed_and_used_for_every_request(runtime_dependencies):
    deps = runtime_dependencies
    first_chunk = deps.database.search.return_value[0]
    deps.database.search.return_value.append(
        replace(
            first_chunk,
            chunk_id="second-1",
            document_id="second.md",
            source_path=["second.md"],
        )
    )
    deps.cross_encoder.predict.return_value = [0.9, 0.8]
    runtime = RagRuntime.load(file_limit=1)
    service = RagService(runtime)
    for question in deps.questions:
        result = service.retrieve_question(question)
        assert {tuple(item.chunk.source_path) for item in result.evidence} == {
            ("manual.md",)
        }
    with pytest.raises(FrozenInstanceError):
        runtime.file_limit = 2
    with pytest.raises(TypeError):
        service.retrieve_question(deps.questions[0], file_limit=2)


def test_package_import_does_not_import_model_or_database_libraries():
    code = (
        "import sys; import rag_engine.runtime; "
        "assert 'sentence_transformers' not in sys.modules; "
        "assert 'chromadb' not in sys.modules"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        },
        check=True,
        capture_output=True,
        text=True,
    )


def test_evaluation_config_preserves_question_batch_path_and_cutoff(tmp_path):
    from rag_engine.runtime.config import load_config

    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "retrieval": {"dense_weight": 0},
                "evaluation": {"k": 2, "cases": "batch.jsonl"},
            }
        )
    )
    config = load_config(path)
    assert config.evaluation.cases == Path("batch.jsonl")
    assert config.retrieval.dense_weight == 0
    assert config.evaluation.k == 2


@pytest.mark.parametrize("override_cases", [False, True])
def test_batch_evaluation_accepts_questions_without_ids(
    runtime_dependencies, monkeypatch, override_cases
):
    from rag_engine.cli import batch

    deps = runtime_dependencies
    cases_file = deps.docs_root / "questions.jsonl"
    cases_file.write_text(
        "\n".join(json.dumps({"question": question}) for question in deps.questions)
    )
    from rag_engine.cli import answer

    path = deps.docs_root / "evaluation.json"
    path.write_text(
        json.dumps(
            {
                "retrieval": {},
                "evaluation": {
                    "cases": str(cases_file if not override_cases else "unused.jsonl")
                },
            }
        )
    )
    flags = ["--config", str(path)]
    if override_cases:
        flags.extend(["--cases", str(cases_file)])
    config = answer._parse_arguments(flags).settings
    caller = Mock(
        return_value=json.dumps(
            {"status": "answered", "answer": "Grounded guidance [E1]"}
        )
    )
    judge = Mock(return_value={"checked": True})
    monkeypatch.setattr("rag_engine.serving.answers.call_ollama_llm", caller)
    monkeypatch.setattr(batch.judge_results, "judge", judge)
    output_dir = deps.docs_root / "results"
    arguments = argparse.Namespace(
        cases=cases_file if override_cases else None,
        case_ids=None,
        output_dir=output_dir,
    )
    references = {
        "answers": {"case-1": {"answer": "Grounded guidance", "answerable": True}}
    }
    assert batch._generate_and_judge(arguments, config, references, None) == 0
    deps.encoder_factory.assert_called_once()
    deps.cross_encoder_factory.assert_called_once()
    deps.database_factory.assert_called_once()
    assert deps.cross_encoder.predict.call_count == 2
    assert [call.args[0] for call in deps.encoder.encode.call_args_list] == list(
        deps.questions
    )
    assert [
        pair[0]
        for call in deps.cross_encoder.predict.call_args_list
        for pair in call.args[0]
    ] == list(deps.questions)
    assert caller.call_count == 2
    assert caller.call_args.kwargs["context_length"] == config.generation.context_length
    judge.assert_called_once()
    assert judge.call_args.args[3] is deps.encoder
    results = [
        json.loads(path.read_text()) for path in sorted(output_dir.glob("*.json"))
    ]
    assert [result["id"] for result in results] == ["case-1", "case-2"]
    assert [result["question"] for result in results] == list(deps.questions)
    assert all(result["evidence"][0]["text"] for result in results)
    assert all(result["status"] == "answered" for result in results)
    assert all(result["answer"] == "Grounded guidance [E1]" for result in results)
    assert results[0]["evaluation"] == {"checked": True}
    assert "evaluation" not in results[1]


@pytest.mark.parametrize("limit", [25, 7])
def test_manual_retrieval_defaults_keep_channel_depth(
    runtime_dependencies, monkeypatch, limit
):
    deps = runtime_dependencies
    monkeypatch.delenv("RAG_RERANK_METADATA", raising=False)
    sample = deps.database.search.return_value[0]
    deps.database.search.return_value = [
        replace(sample, chunk_id=f"manual.md#{i}") for i in range(50)
    ]
    deps.cross_encoder.predict.return_value = list(range(limit))
    options = (
        RetrievalSettings() if limit == 25 else RetrievalSettings(rerank_limit=limit)
    )
    runtime = RagRuntime.load()
    deps.cross_encoder_factory.assert_called_once_with(
        "Alibaba-NLP/gte-reranker-modernbert-base"
    )
    assert runtime.rerank_strategy.dense_weight == 0
    service = RagService(runtime, options)
    result = service.retrieve_question("Restart?")
    assert deps.database.search.call_args.kwargs["limit"] == 50
    pairs = deps.cross_encoder.predict.call_args.args[0]
    assert len(pairs) == limit
    assert pairs[0] == ("Restart?", "Recovery\n" + sample.text)
    assert len(result.ranked) == limit
    assert result.ranked[0].chunk.chunk_id == f"manual.md#{limit - 1}"
    baseline = RagService(RagRuntime.load(reranker="none"), options)
    assert len(baseline.retrieve_question("Restart?").ranked) == 50


def test_profile_replays_retrieval_across_cli_app_and_evaluation(
    runtime_dependencies, monkeypatch, tmp_path
):
    import asyncio

    from rag_engine.cli import index, retrieve
    from rag_engine.serving.concurrency.backend import _load_service, _server_settings

    deps = runtime_dependencies
    question = deps.questions[0]
    path = tmp_path / "profile.json"
    cases = tmp_path / "cases.jsonl"
    output = tmp_path / "report.json"
    single = tmp_path / "result.json"
    cases.write_text(
        json.dumps(
            {
                "id": "q1",
                "question": question,
                "answer": "private label",
                "references": [{"source": "manual.md", "page": 1}],
            }
        )
    )
    deps.database.search.return_value[0].metadata = {"source_pages": [1]}
    profile = json.loads(Path("configs/techmanualqa.json").read_text())
    profile["retrieval"].update(
        database_path=str(tmp_path),
        rerank_metadata="none",
        embedding_model="test-model",
    )
    profile["retrieval"].update(chunk_limit=11, rerank_limit=7, hybrid_search=False)
    profile["benchmark"].update(cases=str(cases), output=str(output))
    path.write_text(json.dumps(profile))
    monkeypatch.setenv("RAG_CONFIG", str(path))
    monkeypatch.setenv("RAG_RERANK_METADATA", "both")
    monkeypatch.setenv("RAG_RERANKER", "invalid")
    monkeypatch.setenv("RAG_RERANK_LIMIT", "invalid")
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "wrong-model")
    build = index._parse_arguments(["--config", str(path)])
    assert (
        build.settings.retrieval.database_path == tmp_path
        and build.settings.retrieval.embedding_model == "test-model"
    )
    assert build.settings.index.max_chunk_tokens == 512
    assert (
        retrieve.main([question, "--config", str(path), "--output", str(single)]) == 0
    )
    service = asyncio.run(_load_service(_server_settings(), retrieval_only=True))
    assert service.options.rerank_limit == 7
    app = service.ask(question)
    assert retrieve.main(["--config", str(path)]) == 0
    report = json.loads(output.read_text())
    assert report["settings"]["retrieval"]["rerank_metadata"] == "none"
    assert report["summary"]["mean_distinct_page_recall"] == 1
    assert report["summary"]["page_metrics"] == {
        name: {"mean": 1, "cases": 1}
        for name in ("Page@1", "Recall@3", "Recall@5", "MRR@10")
    }
    assert report["results"][0]["application"]["evidence"] == app["evidence"]
    assert (
        json.loads(single.read_text())["results"][0]["chunk_id"]
        == app["evidence"][0]["chunk_ids"][0]
    )
    assert deps.encoder_factory.call_count == 3
    assert all(c.args == ("test-model",) for c in deps.encoder_factory.call_args_list)
    assert all(c.kwargs["limit"] == 11 for c in deps.database.search.call_args_list)
    assert all(
        c.args[0] == [(question, deps.database.search.return_value[0].text)]
        for c in deps.cross_encoder.predict.call_args_list
    )
    with pytest.raises(FileExistsError):
        retrieve.main(["--config", str(path)])
    assert deps.encoder_factory.call_count == 3


@pytest.mark.parametrize(
    "changes",
    [
        {"typo": 1},
        {"rerank_limit": "3"},
        {"hybrid_search": 1},
        {"expansion_radius": -1},
    ],
)
def test_invalid_profile_fails_before_runtime_load(tmp_path, changes):
    from rag_engine.runtime.config import load_config

    profile = json.loads(Path("configs/linuxcnc.json").read_text())
    profile["retrieval"].update(changes)
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(profile))
    with pytest.raises(ValueError):
        load_config(path)


def test_profile_overrides_preserve_other_settings(tmp_path, monkeypatch):
    from rag_engine.cli import answer, index, retrieve

    monkeypatch.setenv("RAG_RERANK_LIMIT", "invalid")
    data = json.loads(Path("configs/techmanualqa.json").read_text())
    data["retrieval"].update(dense_weight=0.2, rerank_metadata="manual")
    data["index"]["overlap_tokens"] = 16
    path = tmp_path / "profile.json"
    original = json.dumps(data)
    path.write_text(original)
    flags = [
        "--config",
        str(path),
        "--dense-weight",
        "0",
        "--no-hybrid-search",
        "--expansion-radius",
        "0",
        "--rerank-metadata",
        "none",
        "--reranker",
        "none",
    ]
    for command in (answer, retrieve):
        args = command._parse_arguments(["Question?", *flags])
        assert args.settings.retrieval.reranker == "none"
        assert args.settings.retrieval.dense_weight == 0
        assert args.settings.retrieval.rerank_metadata == "none"
        assert args.settings.retrieval.rerank_limit == 25
        assert args.settings.retrieval.hybrid_search is False
        assert args.settings.retrieval.expansion_radius == 0
        assert args.settings.retrieval.collection == "benchmark"
    build = index._parse_arguments(
        [
            "--config",
            str(path),
            "--max-chunk-tokens",
            "256",
            "--overlap-tokens",
            "0",
            "--collection",
            "test",
        ]
    )
    assert (
        build.settings.index.max_chunk_tokens,
        build.settings.index.overlap_tokens,
        build.settings.retrieval.collection,
    ) == (
        256,
        0,
        "test",
    )
    assert build.settings.index.docs_root == Path(data["index"]["docs_root"])
    assert path.read_text() == original


def test_benchmark_saves_effective_overrides(runtime_dependencies, tmp_path):
    from rag_engine.cli import retrieve

    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        json.dumps(
            {"question": "test", "references": [{"source": "manual.md", "page": 1}]}
        )
    )
    path = tmp_path / "profile.json"
    data = json.loads(Path("configs/techmanualqa.json").read_text())
    data["retrieval"]["hybrid_search"] = False
    original_output = tmp_path / "original.json"
    data["benchmark"]["output"] = str(original_output)
    path.write_text(json.dumps(data))
    output = tmp_path / "override.json"
    flags = [
        "--config",
        str(path),
        "--cases",
        str(cases),
        "--output",
        str(output),
        "--k",
        "1",
        "--metrics",
        "Page@1",
        "--hybrid-search",
        "--rerank-limit",
        "7",
        "--seed",
        "0",
        "--reranker",
        "none",
    ]
    assert retrieve.main(flags) == 0
    report = json.loads(output.read_text())
    settings = report["settings"]
    assert settings["benchmark"]["k"] == 1
    assert settings["benchmark"]["seed"] == 0
    assert settings["benchmark"]["cases"] == str(cases)
    assert settings["benchmark"]["output"] == str(output)
    assert settings["retrieval"]["hybrid_search"] is True
    assert settings["retrieval"]["rerank_limit"] == 7
    assert settings["retrieval"]["chunk_limit"] == 50
    assert settings["retrieval"]["reranker"] == "none"
    assert set(report["summary"]["page_metrics"]) == {"Page@1"}
    assert not original_output.exists()
    assert json.loads(path.read_text()) == data
    runtime_dependencies.cross_encoder_factory.assert_not_called()
    with pytest.raises(FileExistsError):
        retrieve.main(flags)
    runtime_dependencies.encoder_factory.assert_called_once()


def test_invalid_merged_profile_fails_before_loading(runtime_dependencies, capsys):
    from rag_engine.cli import retrieve

    with pytest.raises(SystemExit):
        retrieve.main(["--config", "configs/techmanualqa.json", "--rerank-limit", "0"])
    assert "rerank_limit" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        retrieve.main(
            ["question", "--config", "configs/linuxcnc.json", "--cases", "other.jsonl"]
        )
    runtime_dependencies.encoder_factory.assert_not_called()


def test_distinct_page_metrics_ignore_duplicates_and_unlabelled_cases():
    from rag_eval.result_evaluation import page_metrics

    def row(gold):
        return {
            "references": [{"source": "guide", "page": page} for page in gold],
            "application": {
                "ranked_chunks": [
                    {"source": "other", "pages": [1]},
                    {"source": "other", "pages": [1]},
                    {"source": "guide", "pages": [1]},
                    {"source": "guide", "pages": [2]},
                ]
            },
        }

    scores = page_metrics(
        [row([1, 2]), row([9]), row([])],
        ("Page@1", "Recall@2", "Recall@3", "MRR@1", "MRR@10"),
    )
    assert scores["Page@1"] == {"cases": 2, "mean": 0}
    assert scores["Recall@2"]["mean"] == 0.25
    assert scores["Recall@3"]["mean"] == 0.5
    assert scores["MRR@1"]["mean"] == 0
    assert scores["MRR@10"]["mean"] == 0.25


def test_batch_never_starts_generation_even_with_output_override(tmp_path, monkeypatch):
    from rag_engine.cli import retrieve

    monkeypatch.setattr(
        RagRuntime, "load", Mock(side_effect=AssertionError("unexpected model load"))
    )
    data = json.loads(Path("configs/linuxcnc.json").read_text())
    data["benchmark"]["generate"] = True
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="answer CLI"):
        retrieve.main(["--config", str(path)])
    with pytest.raises(ValueError, match="answer CLI"):
        retrieve.main(["--config", str(path), "--output", "override.json"])
    monkeypatch.delenv("RAG_CONFIG", raising=False)
    with pytest.raises(SystemExit):
        retrieve.main([])


@pytest.mark.parametrize("command", ["index", "retrieve", "answer"])
def test_cli_requires_selected_file(command, monkeypatch, tmp_path, capsys):
    from rag_engine.cli import answer, index, retrieve

    module = {"index": index, "retrieve": retrieve, "answer": answer}[command]
    argv = [] if command == "index" else ["Question?"]
    monkeypatch.delenv("RAG_CONFIG", raising=False)
    with pytest.raises(SystemExit) as error:
        module._parse_arguments([*argv, "--reranker", "none"])
    assert error.value.code == 2
    assert "--config" in capsys.readouterr().err
    path = tmp_path / "custom.json"
    data = json.loads(Path("configs/default.json").read_text())
    data["retrieval"]["chunk_limit"] = 42
    data["generation"]["context_length"] = 4096
    data["index"]["max_chunk_tokens"] = 256
    path.write_text(json.dumps(data))
    monkeypatch.setenv("RAG_CONFIG", str(path))
    selected = module._parse_arguments(argv)
    assert selected.settings.retrieval.chunk_limit == 42
    assert selected.settings.generation.context_length == 4096
    assert selected.settings.index.max_chunk_tokens == 256
    explicit = module._parse_arguments(
        [*argv, "--config", "configs/default.json", "--reranker", "none"]
    )
    assert explicit.settings.retrieval.chunk_limit == 50
    assert explicit.settings.retrieval.reranker == "none"
    monkeypatch.setenv("RAG_CONFIG", str(tmp_path / "missing.json"))
    with pytest.raises(SystemExit):
        module._parse_arguments(argv)
    assert "missing.json" in capsys.readouterr().err


@pytest.mark.parametrize(
    "path", sorted(Path("configs").glob("*.json")), ids=lambda p: p.name
)
def test_bundled_files_use_shared_settings(path, monkeypatch):
    from rag_engine.cli import answer
    from rag_engine.serving.concurrency.backend import _server_settings

    monkeypatch.setenv("RAG_CONFIG", str(path))
    monkeypatch.setenv("OLLAMA_MODEL", "ignored")
    monkeypatch.setenv("RAG_GENERATION_CONTEXT_LENGTH", "invalid")
    settings = answer._parse_arguments(["question"]).settings
    assert settings == _server_settings()
    assert settings.generation.model != "ignored"
    if path.name.startswith("evaluation"):
        assert settings.evaluation.cases == Path("examples/questions.jsonl")
        assert settings.retrieval.llm_chunk_limit == 10


def test_benchmark_uses_shared_generation_window(tmp_path):
    from rag_engine.cli import answer

    data = json.loads(Path("configs/linuxcnc.json").read_text())
    data["benchmark"]["generate"] = True
    data["generation"] = {"context_length": 2048, "model": "local-model"}
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(data))
    settings = answer._parse_arguments(
        ["--config", str(path), "--context-length", "4096"]
    ).settings
    assert settings.benchmark.generate
    assert settings.generation.context_length == 4096
    assert settings.generation.model == "local-model"


def test_benchmark_restrictions_apply_only_to_batch_runs():
    from rag_engine.cli import retrieve

    flags = ["--config", "configs/linuxcnc.json", "--reranker", "llm"]
    assert (
        retrieve._parse_arguments(["Question?", *flags]).settings.retrieval.reranker
        == "llm"
    )
    with pytest.raises(ValueError, match="Benchmarks support"):
        retrieve.main(flags)


def test_index_metadata_paths_follow_file_and_cli_precedence(tmp_path, monkeypatch):
    from rag_engine.cli import index

    path = tmp_path / "config.json"
    data = {
        "retrieval": {},
        "index": {
            "docs_root": "docs",
            "metadata": "old.json",
            "metadata_fields": "rules.json",
        },
    }
    path.write_text(json.dumps(data))
    monkeypatch.setenv("RAG_CONFIG", str(path))
    settings = index._parse_arguments(["--metadata", "new.json"]).settings
    assert settings.index.metadata == Path("new.json")
    assert settings.index.metadata_fields == Path("rules.json")
    assert json.loads(path.read_text()) == data


def test_index_rejects_invalid_overlap_before_loading_models(capsys):
    from rag_engine.cli import index

    with pytest.raises(SystemExit):
        index._parse_arguments(
            [
                "--config",
                "configs/default.json",
                "--max-chunk-tokens",
                "100",
                "--overlap-tokens",
                "100",
            ]
        )
    assert "overlap_tokens" in capsys.readouterr().err


def test_sparse_file_uses_same_database_as_explicit_baseline(tmp_path, monkeypatch):
    from rag_engine.runtime.config import load_config

    baseline = Path("configs/default.json").resolve()
    path = tmp_path / "sparse.json"
    path.write_text('{"retrieval": {}}')
    monkeypatch.chdir(tmp_path)
    assert (
        load_config(path).retrieval.database_path.resolve()
        == load_config(baseline).retrieval.database_path.resolve()
    )
