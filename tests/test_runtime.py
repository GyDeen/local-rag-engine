"""Exercise resource reuse through the real pipeline without downloading models."""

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
from rag_engine.runtime import RagRuntime, RagService, RetrievalSettings, resources
from rag_eval import cli
from rag_storage.models import Chunk, Provenance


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
            embedding=[1.0, 0.0],
            text=text,
            token_count=len(text.split()) + 2,
            provenance=Provenance(
                document_id="manual.md",
                source_path=["manual.md"],
                section="Recovery",
                start_offset=0,
                end_offset=len(text),
            ),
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


def test_requests_do_not_share_candidate_scores(runtime_dependencies):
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


@pytest.mark.parametrize("file_limit", [1, 3])
def test_disabled_reranking_skips_model(runtime_dependencies, file_limit):
    deps = runtime_dependencies
    runtime = RagRuntime.load(reranker="none", file_limit=file_limit)
    service = RagService(runtime)
    for question in deps.questions:
        result = service.retrieve_question(question)
        assert result.strategy == "none"
        assert result.evidence[0].chunk.chunk_id == "manual-1"
    assert runtime.rerank_strategy is None
    deps.cross_encoder_factory.assert_not_called()
    deps.encoder_factory.assert_called_once()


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


def test_runtime_rejects_removed_reranker_before_loading_models(runtime_dependencies):
    deps = runtime_dependencies
    with pytest.raises(ValueError, match="Unknown reranker"):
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
        {"evidence_rank_limit": 0},
        {"evidence_rank_limit": -1},
        {"evidence_rank_limit": 1.5},
        {"evidence_char_budget": 0},
    ],
)
def test_invalid_retrieval_options_are_rejected(options):
    with pytest.raises(ValueError):
        RetrievalSettings(**options)


def test_service_validates_candidate_limits_against_fixed_file_cap(
    runtime_dependencies,
):
    runtime = RagRuntime.load(file_limit=4)
    settings = RetrievalSettings(chunk_limit=3)
    with pytest.raises(ValueError, match="configured file_limit"):
        RagService(runtime, settings)


def test_runtime_file_cap_is_fixed_and_used_for_every_request(runtime_dependencies):
    deps = runtime_dependencies
    first_chunk = deps.database.search.return_value[0]
    deps.database.search.return_value.append(
        replace(
            first_chunk,
            chunk_id="second-1",
            provenance=replace(
                first_chunk.provenance,
                document_id="second.md",
                source_path=["second.md"],
            ),
        )
    )
    deps.cross_encoder.predict.return_value = [0.9, 0.8]
    runtime = RagRuntime.load(file_limit=1)
    service = RagService(runtime)
    for question in deps.questions:
        result = service.retrieve_question(question)
        assert {
            tuple(item.chunk.provenance.source_path) for item in result.evidence
        } == {("manual.md",)}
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
    from rag_common.config import load_config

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
    deps = runtime_dependencies
    cases_file = deps.docs_root / "questions.jsonl"
    cases_file.write_text(
        "\n".join(json.dumps({"question": question}) for question in deps.questions)
    )
    reference_file = deps.docs_root / "references.json"
    reference_file.write_text(
        json.dumps(
            {"answers": {"case-1": {"answer": "Grounded guidance", "answerable": True}}}
        )
    )
    path = deps.docs_root / "evaluation.json"
    path.write_text(
        json.dumps(
            {
                "retrieval": {},
                "evaluation": {
                    "cases": str(cases_file if not override_cases else "unused.jsonl"),
                    "reference_answers": str(reference_file),
                    "judges": ["cosine"],
                },
            }
        )
    )
    flags = ["--config", str(path)]
    if override_cases:
        flags.extend(["--cases", str(cases_file)])
    config = cli._parse_arguments(flags).settings
    caller = Mock(
        return_value=json.dumps(
            {"status": "answered", "answer": "Grounded guidance [E1]"}
        )
    )
    judge = Mock(return_value={"checked": True})
    monkeypatch.setattr("rag_engine.serving.answers.call_ollama_llm", caller)
    monkeypatch.setattr("rag_eval.judge_results.judge", judge)
    output_dir = deps.docs_root / "results"
    assert cli.main([*flags, "--output-dir", str(output_dir)]) == 0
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


def test_evaluation_judges_saved_answers_without_retrieval(tmp_path, monkeypatch):
    saved = Mock(return_value=0)
    monkeypatch.setattr("rag_eval.judge_results.judge_saved_results", saved)
    load = Mock(side_effect=AssertionError("unexpected model load"))
    monkeypatch.setattr(RagRuntime, "load", load)
    path = tmp_path / "evaluation.json"
    profile = json.loads(Path("configs/evaluation.json").read_text())
    profile["evaluation"]["judges"] = ["cosine"]
    path.write_text(json.dumps(profile))
    output = tmp_path / "judged"
    assert (
        cli.main(
            [
                "--config",
                str(path),
                "--case-ids",
                "case-1",
                "--input-results",
                "old.json",
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )
    saved.assert_called_once()
    assert saved.call_args.kwargs["case_ids"] == ["case-1"]
    assert saved.call_args.kwargs["input_results"] == [Path("old.json")]
    assert saved.call_args.kwargs["output_dir"] == output
    load.assert_not_called()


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


@pytest.mark.parametrize("generate", [False, True])
def test_profile_replays_http_request_in_benchmark(
    runtime_dependencies, monkeypatch, tmp_path, generate, capsys
):
    from fastapi.testclient import TestClient

    from rag_engine.serving.app import create_app
    from rag_engine.serving.models import QuestionResponse, RetrieveResponse
    from rag_engine.serving.warmup import WARMUP_QUERIES
    from rag_index import cli as index

    deps = runtime_dependencies
    question = deps.questions[0]
    path = tmp_path / "profile.json"
    cases = tmp_path / "cases.jsonl"
    output = tmp_path / "report.json"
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
    deps.database.search.return_value[0].provenance.source_pages = [1]
    profile = json.loads(Path("configs/techmanualqa.json").read_text())
    profile["retrieval"].update(
        database_path=str(tmp_path),
        rerank_metadata="none",
        embedding_model="test-model",
    )
    profile["retrieval"].update(chunk_limit=11, rerank_limit=7, hybrid_search=False)
    profile["benchmark"].update(cases=str(cases), output=str(output), generate=generate)
    profile["generation"] = {"model": "test-generator", "context_length": 4096}
    path.write_text(json.dumps(profile))
    monkeypatch.setenv("RAG_CONFIG", str(path))
    monkeypatch.setenv("RAG_RERANK_METADATA", "both")
    monkeypatch.setenv("RAG_RERANKER", "invalid")
    monkeypatch.setenv("RAG_RERANK_LIMIT", "invalid")
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "wrong-model")
    monkeypatch.setenv("RAG_RETRIEVAL_ONLY", "0" if generate else "1")
    caller = Mock(
        return_value=json.dumps({"answer": "Check [E1]", "status": "answered"})
    )
    monkeypatch.setattr("rag_engine.serving.answers.call_ollama_llm", caller)
    monkeypatch.setattr(
        "rag_engine.serving.concurrency.backend.preload_ollama_model", Mock()
    )
    build = index._parse_arguments(["--config", str(path)])
    assert (
        build.settings.retrieval.database_path == tmp_path
        and build.settings.retrieval.embedding_model == "test-model"
    )
    assert build.settings.index.max_chunk_tokens == 512
    route = "/api/v1/ask" if generate else "/api/v1/retrieve"
    with TestClient(create_app()) as client:
        response = client.post(route, json={"question": question})
        assert response.status_code == 200
    assert cli.main(["--config", str(path)]) == 0
    report = json.loads(output.read_text())
    assert json.loads(capsys.readouterr().out) == report["summary"]
    assert report["settings"]["retrieval"]["rerank_metadata"] == "none"
    assert report["summary"]["mean_distinct_page_recall"] == 1
    assert report["summary"]["page_metrics"] == {
        name: {"mean": 1, "cases": 1}
        for name in ("Page@1", "Recall@3", "Recall@5", "MRR@10")
    }
    [row] = report["results"]
    schema = QuestionResponse if generate else RetrieveResponse
    assert schema.model_validate(row["application"]).model_dump() == response.json()
    assert row["application"]["ranked_chunks"][0]["chunk_id"] == "manual-1"
    if generate:
        http_call, benchmark_call = caller.call_args_list
        assert http_call == benchmark_call
        assert http_call.kwargs["model"] == "test-generator"
        assert http_call.kwargs["context_length"] == 4096
        assert "private label" not in http_call.args[1]
    else:
        caller.assert_not_called()
    assert deps.encoder_factory.call_count == 2
    assert all(c.args == ("test-model",) for c in deps.encoder_factory.call_args_list)
    assert all(c.kwargs["limit"] == 11 for c in deps.database.search.call_args_list)
    pairs = [c.args[0] for c in deps.cross_encoder.predict.call_args_list]
    assert pairs.count([(question, deps.database.search.return_value[0].text)]) == 2
    assert all(pair[0][0] in (*WARMUP_QUERIES, question) for pair in pairs)
    with pytest.raises(FileExistsError):
        cli.main(["--config", str(path)])
    assert deps.encoder_factory.call_count == 2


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
    from rag_common.config import load_config

    profile = json.loads(Path("configs/linuxcnc.json").read_text())
    profile["retrieval"].update(changes)
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(profile))
    with pytest.raises(ValueError):
        load_config(path)


def test_profile_overrides_preserve_other_settings(tmp_path, monkeypatch):
    from rag_index import cli as index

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
    for mode in ("--generate", "--no-generate"):
        args = cli._parse_arguments([*flags, mode])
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
    assert cli.main(flags) == 0
    report = json.loads(output.read_text())
    settings = report["settings"]
    assert settings["benchmark"]["k"] == 1
    assert settings["benchmark"]["seed"] == 0
    assert settings["benchmark"]["cases"] == str(cases)
    assert settings["benchmark"]["output"] == str(output)
    assert settings["retrieval"]["hybrid_search"] is True
    assert cli._parse_arguments(flags).settings.retrieval.rerank_limit == 7
    assert set(settings) == {"retrieval", "benchmark"}
    assert (
        not {"rerank_limit", "cross_encoder_model", "rerank_metadata", "dense_weight"}
        & settings["retrieval"].keys()
    )
    assert settings["retrieval"]["chunk_limit"] == 50
    assert settings["retrieval"]["reranker"] == "none"
    assert set(report["summary"]["page_metrics"]) == {"Page@1"}
    assert not original_output.exists()
    assert json.loads(path.read_text()) == data
    runtime_dependencies.cross_encoder_factory.assert_not_called()
    with pytest.raises(FileExistsError):
        cli.main(flags)
    runtime_dependencies.encoder_factory.assert_called_once()


def test_invalid_merged_profile_fails_before_loading(runtime_dependencies, capsys):
    with pytest.raises(SystemExit):
        cli.main(["--config", "configs/techmanualqa.json", "--rerank-limit", "0"])
    assert "rerank_limit" in capsys.readouterr().err
    runtime_dependencies.encoder_factory.assert_not_called()


@pytest.mark.parametrize("generate", [False, True])
def test_replay_exact_benchmark_case_before_sampling(
    generate, runtime_dependencies, monkeypatch, tmp_path, capsys
):
    from rag_engine.serving.warmup import WARMUP_QUERIES

    cases = tmp_path / "override.jsonl"
    cases.write_text(
        '{"id":"q1","question":"Skip me"}\n'
        '{"id":"q10","question":"Selected?","answer":"private reference"}\n'
    )
    profile = json.loads(Path("configs/linuxcnc.json").read_text())
    original = tmp_path / "full.json"
    original.write_text("existing report")
    profile["benchmark"].update(output=str(original), limit=1, seed=42)
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    output = tmp_path / "one.json"
    caller = Mock(return_value='{"status":"answered","answer":"See [E1]."}')
    monkeypatch.setattr("rag_engine.serving.answers.call_ollama_llm", caller)

    flags = [
        "--config",
        str(path),
        "--cases",
        str(cases),
        "--case-id",
        "q10",
        "--output",
        str(output),
    ]
    if generate:
        flags.append("--generate")
    assert cli.main(flags) == 0
    report = json.loads(output.read_text())
    [row] = report["results"]
    assert json.loads(capsys.readouterr().out) == row
    assert row["id"] == "q10"
    assert row["application"]["question"] == "Selected?"
    assert row["application"]["evidence"][0]["id"] == "E1"
    assert report["summary"]["cases"] == 1
    assert report["settings"]["benchmark"]["case_id"] == "q10"
    assert report["settings"]["benchmark"]["generate"] is generate
    assert json.loads(path.read_text()) == profile
    assert original.read_text() == "existing report"
    questions = [
        call.args[0] for call in runtime_dependencies.encoder.encode.call_args_list
    ]
    assert [q for q in questions if q not in WARMUP_QUERIES] == ["Selected?"]
    if generate:
        caller.assert_called_once()
        assert "private reference" not in caller.call_args.args[1]
        assert row["application"]["answer"] == "See [E1]."
    else:
        caller.assert_not_called()
        assert row["application"]["answer"] is None
        assert questions == [*WARMUP_QUERIES, "Selected?"]
    with pytest.raises(FileExistsError):
        cli.main(flags)
    runtime_dependencies.encoder_factory.assert_called_once()


def test_benchmark_case_id_accepts_assigned_line_numbers(tmp_path):
    from rag_common.config import BenchmarkSettings
    from rag_eval.benchmarks.run import load_cases

    cases = tmp_path / "cases.jsonl"
    cases.write_text('{"question":"First?"}\n\n{"question":"Third?"}\n')
    settings = BenchmarkSettings(
        dataset="demo", cases=cases, output=tmp_path / "output.json", case_id="case-3"
    )
    assert load_cases(settings) == [{"id": "case-3", "question": "Third?"}]


def test_unknown_benchmark_case_fails_before_model_load(runtime_dependencies, tmp_path):
    cases = tmp_path / "cases.jsonl"
    cases.write_text('{"id":"q10","question":"Skip me"}\n')
    output = tmp_path / "report.json"
    for mode in ("--generate", "--no-generate"):
        with pytest.raises(ValueError, match="Unknown benchmark case ID 'q1'"):
            cli.main(
                [
                    "--config",
                    "configs/linuxcnc.json",
                    mode,
                    "--cases",
                    str(cases),
                    "--output",
                    str(output),
                    "--case-id",
                    "q1",
                ]
            )
    runtime_dependencies.database_factory.assert_not_called()
    assert not output.exists()


def test_case_id_rejects_conflicting_selectors_and_judging_profiles():
    flags = ["--config", "configs/linuxcnc.json", "--case-id", "q1"]
    with pytest.raises(SystemExit):
        cli._parse_arguments([*flags, "--case-limit", "1"])
    with pytest.raises(SystemExit):
        cli._parse_arguments([*flags, "--case-ids", "q2"])
    with pytest.raises(SystemExit):
        cli._parse_arguments(["--config", "configs/evaluation.json", "--case-id", "q1"])


@pytest.mark.parametrize(
    "profile,removed",
    [
        ("linuxcnc", "Question?"),
        ("evaluation", "Question?"),
        ("evaluation", "--fresh"),
    ],
)
def test_batch_command_rejects_single_query_arguments(
    profile, removed, monkeypatch, capsys
):
    load = Mock(side_effect=AssertionError("unexpected model load"))
    monkeypatch.setattr(RagRuntime, "load", load)
    with pytest.raises(SystemExit) as error:
        cli.main(["--config", f"configs/{profile}.json", removed])
    assert error.value.code == 2
    assert removed in capsys.readouterr().err
    load.assert_not_called()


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


def test_no_generate_disables_profile_generation_and_cosine(
    runtime_dependencies, tmp_path, monkeypatch
):
    caller = Mock(side_effect=AssertionError("unexpected generation"))
    monkeypatch.setattr("rag_engine.serving.answers.call_ollama_llm", caller)
    cases = tmp_path / "cases.jsonl"
    cases.write_text(json.dumps({"id": "q1", "question": "Selected?"}))
    data = json.loads(Path("configs/linuxcnc.json").read_text())
    data["benchmark"].update(
        cases=str(cases), generate=True, cosine=True, case_id="missing"
    )
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(data))
    output = tmp_path / "report.json"
    assert (
        cli.main(
            [
                "--config",
                str(path),
                "--no-generate",
                "--case-limit",
                "1",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads(output.read_text())
    settings = report["settings"]["benchmark"]
    assert settings["generate"] is False
    assert settings["cosine"] is False
    assert settings["case_id"] is None
    assert report["results"][0]["id"] == "q1"
    assert json.loads(path.read_text()) == data
    caller.assert_not_called()


@pytest.mark.parametrize(
    "profile,flags",
    [
        ("linuxcnc", ["--input-results", "saved.json"]),
        ("linuxcnc", ["--generate", "--concurrent-requests", "2"]),
        ("evaluation", ["--output", "report.json"]),
        ("evaluation", ["--generate"]),
        ("evaluation", ["--seed", "0"]),
        ("default", []),
    ],
)
def test_eval_rejects_incompatible_profile_options(
    profile, flags, runtime_dependencies
):
    with pytest.raises(SystemExit) as error:
        cli.main(["--config", f"configs/{profile}.json", *flags])
    assert error.value.code == 2
    runtime_dependencies.database_factory.assert_not_called()


@pytest.mark.parametrize("command", ["index", "eval"])
def test_cli_requires_selected_file(command, monkeypatch, tmp_path, capsys):
    from rag_index import cli as index

    module = index if command == "index" else cli
    monkeypatch.delenv("RAG_CONFIG", raising=False)
    with pytest.raises(SystemExit) as error:
        module._parse_arguments(["--reranker", "none"])
    assert error.value.code == 2
    assert "--config" in capsys.readouterr().err
    path = tmp_path / "custom.json"
    data = json.loads(Path("configs/techmanualqa.json").read_text())
    data["retrieval"]["chunk_limit"] = 42
    data["generation"] = {"context_length": 4096}
    data["index"]["max_chunk_tokens"] = 256
    path.write_text(json.dumps(data))
    monkeypatch.setenv("RAG_CONFIG", str(path))
    selected = module._parse_arguments([])
    assert selected.settings.retrieval.chunk_limit == 42
    assert selected.settings.generation.context_length == 4096
    assert selected.settings.index.max_chunk_tokens == 256
    explicit = module._parse_arguments(
        ["--config", "configs/techmanualqa.json", "--reranker", "none"]
    )
    assert explicit.settings.retrieval.chunk_limit == 50
    assert explicit.settings.retrieval.reranker == "none"
    monkeypatch.setenv("RAG_CONFIG", str(tmp_path / "missing.json"))
    with pytest.raises(SystemExit):
        module._parse_arguments([])
    assert "missing.json" in capsys.readouterr().err


@pytest.mark.parametrize(
    "path", sorted(Path("configs").glob("*.json")), ids=lambda p: p.name
)
def test_bundled_files_use_shared_settings(path, monkeypatch):
    from rag_engine.serving.concurrency.backend import _server_settings

    monkeypatch.setenv("RAG_CONFIG", str(path))
    monkeypatch.setenv("OLLAMA_MODEL", "ignored")
    monkeypatch.setenv("RAG_GENERATION_CONTEXT_LENGTH", "invalid")
    settings = _server_settings()
    if settings.benchmark or settings.evaluation:
        assert cli._parse_arguments([]).settings == settings
    else:
        from rag_index import cli as index

        assert index._parse_arguments([]).settings == settings
    assert settings.generation.model != "ignored"
    if path.name.startswith("evaluation"):
        assert settings.evaluation.cases == Path("examples/questions.jsonl")


def test_benchmark_uses_shared_generation_window(tmp_path):
    data = json.loads(Path("configs/linuxcnc.json").read_text())
    data["benchmark"]["generate"] = True
    data["generation"] = {"context_length": 2048, "model": "local-model"}
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(data))
    settings = cli._parse_arguments(
        ["--config", str(path), "--context-length", "4096"]
    ).settings
    assert settings.benchmark.generate
    assert settings.generation.context_length == 4096
    assert settings.generation.model == "local-model"


def test_cli_rejects_removed_reranker():
    with pytest.raises(SystemExit):
        cli._parse_arguments(["--config", "configs/linuxcnc.json", "--reranker", "llm"])


@pytest.mark.parametrize(
    "field",
    [
        "max_rounds",
        "llm_chunk_limit",
        "llm_pool_char_budget",
        "llm_pool_chunk_chars",
        "llm_max_candidates",
        "llm_supplement_limit",
    ],
)
def test_config_rejects_retired_search_options(field):
    with pytest.raises(ValueError, match=field):
        RetrievalSettings(**{field: 1})


def test_index_metadata_paths_follow_file_and_cli_precedence(tmp_path, monkeypatch):
    from rag_index import cli as index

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
    from rag_index import cli as index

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
    from rag_common.config import load_config

    baseline = Path("configs/default.json").resolve()
    path = tmp_path / "sparse.json"
    path.write_text('{"retrieval": {}}')
    monkeypatch.chdir(tmp_path)
    assert (
        load_config(path).retrieval.database_path.resolve()
        == load_config(baseline).retrieval.database_path.resolve()
    )


@pytest.mark.parametrize(
    "dataset",
    [
        "linuxcnc",
        "techmanualqa",
        "techqa",
        "techqa-496",
        "nfcorpus",
        "pm209",
        "makita",
        "techmanualqa-three-shortest",
    ],
)
def test_bundled_benchmarks_expose_all_controls(dataset):
    from rag_common.config import BenchmarkSettings, load_config

    path = Path("configs") / f"{dataset}.json"
    data = json.loads(path.read_text())
    assert data["benchmark"].keys() == BenchmarkSettings.model_fields.keys()
    assert load_config(path).benchmark.model_dump(mode="json") == data["benchmark"]


def test_benchmark_warmup_is_untimed_and_unscored(runtime_dependencies, tmp_path):
    from rag_engine.serving.warmup import WARMUP_QUERIES

    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        "\n".join(json.dumps({"question": f"Question {i}?"}) for i in range(3))
    )
    path = tmp_path / "config.json"
    data = json.loads(Path("configs/linuxcnc.json").read_text())
    output = tmp_path / "report.json"
    data["benchmark"].update(
        cases=str(cases), output=str(output), concurrent_requests=2
    )
    path.write_text(json.dumps(data))
    assert cli.main(["--config", str(path)]) == 0
    expected = len(WARMUP_QUERIES)
    calls = runtime_dependencies.encoder.encode.call_args_list
    assert tuple(call.args[0] for call in calls[:expected]) == WARMUP_QUERIES
    report = json.loads(output.read_text())
    assert report["summary"]["retrieval_timing"]["warmup_requests"] == expected
    assert len(report["results"]) == 3
    assert runtime_dependencies.database.search.call_count == 3 + expected


def test_benchmark_report_includes_only_active_generation_fields(tmp_path):
    from rag_common.config import load_config
    from rag_eval.benchmarks.run import _benchmark_settings

    path = tmp_path / "config.json"
    data = json.loads(Path("configs/techmanualqa.json").read_text())
    data["generation"] = {
        "model": "demo",
        "host": "http://demo",
        "context_length": 4096,
    }
    for mode, keys in [
        (None, set()),
        ("pack_prompt", {"model", "context_length"}),
        ("generate", set(data["generation"])),
    ]:
        data["benchmark"].update(
            generate=mode == "generate", pack_prompt=mode == "pack_prompt"
        )
        path.write_text(json.dumps(data))
        settings = _benchmark_settings(load_config(path))
        assert set(settings.get("generation", {})) == keys
        assert "index" not in settings and "evaluation" not in settings
        assert settings["retrieval"]["rerank_limit"] == 25
