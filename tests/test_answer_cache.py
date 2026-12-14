"""A repeated CLI question uses its completed answer before heavy RAG startup."""

import json
import sys
from types import ModuleType

import pytest

from rag_engine.cli import answer as answer_alarm
from rag_engine.engine.retrieve.evidence import Evidence
from rag_engine.engine.retrieve.pipeline import RetrievalResult
from rag_engine.engine.vector_store.database_metadata_model import Chunk
from rag_engine.runtime import resources, service


def test_cli_reuses_answer_and_invalidates_changed_inputs(
    tmp_path, monkeypatch, capsys
):
    index_root = tmp_path / "db"
    index_root.mkdir()
    index_file = index_root / "chroma.sqlite3"
    index_file.write_bytes(b"first index")
    cache_dir = tmp_path / "answer_cache"
    question = "How do I reset the worker?"
    chunk = Chunk(
        chunk_id="stored-1",
        embedding=[],
        document_id="manual",
        source_path=["guide", "manual.md"],
        section="Reset",
        start_offset=0,
        end_offset=16,
        text="Reset the alarm.",
        token_count=5,
        metadata={},
    )
    retrieval = RetrievalResult(
        evidence=[Evidence(chunk, chunk.text)],
        strategy="none",
        stop_reason="strategy_selected",
    )
    operations = {"database": 0, "retrieval": 0, "llm": 0}

    def open_database(**_kwargs):
        operations["database"] += 1
        return object()

    def retrieve_evidence(**_kwargs):
        operations["retrieval"] += 1
        return retrieval

    def call_ollama_llm(_system, _user, **_kwargs):
        operations["llm"] += 1
        return json.dumps(
            {
                "summary": "Reset is required.",
                "likely_causes": ["A reset is pending."],
                "resolution_steps": ["Reset the alarm."],
            }
        )

    sentence_transformers = ModuleType("sentence_transformers")
    sentence_transformers.SentenceTransformer = lambda _model: object()
    monkeypatch.setitem(sys.modules, "sentence_transformers", sentence_transformers)
    monkeypatch.setattr(resources, "open_database", open_database)
    monkeypatch.setattr(service, "retrieve_evidence", retrieve_evidence)
    monkeypatch.setattr(answer_alarm, "call_ollama_llm", call_ollama_llm)
    monkeypatch.setattr(
        answer_alarm, "DEFAULT_ANSWER_CACHE_DIR", cache_dir, raising=False
    )
    args = [
        question,
        "--config",
        "configs/default.json",
        "--database-path",
        str(tmp_path / "db"),
        "--reranker",
        "none",
    ]

    assert answer_alarm.main(args) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["answer"]["summary"] == "Reset is required."
    assert "severity" not in first["answer"]
    assert answer_alarm.main(args) == 0
    assert json.loads(capsys.readouterr().out) == first
    assert operations == {"database": 1, "retrieval": 1, "llm": 1}

    cached_file = next(cache_dir.glob("*.json"))
    cached_file.write_text("not json")
    assert answer_alarm.main(args) == 0
    assert json.loads(capsys.readouterr().out) == first
    assert operations["llm"] == 2
    assert answer_alarm.main(args) == 0
    capsys.readouterr()
    assert operations["llm"] == 2

    args[0] = "How should I reset the worker after startup?"
    assert answer_alarm.main(args) == 0
    capsys.readouterr()
    assert operations["llm"] == 3

    index_file.write_bytes(b"updated index")
    assert answer_alarm.main(args) == 0
    capsys.readouterr()
    assert operations["llm"] == 4

    assert answer_alarm.main(["What happened?", *args[1:]]) == 0
    capsys.readouterr()
    assert operations["llm"] == 5

    # A model other than the default must miss the cache: the model is part of
    # the cache key.
    assert answer_alarm.main([*args, "--model", "qwen3:1.7b"]) == 0
    capsys.readouterr()
    assert operations["llm"] == 6
    assert len(list(cache_dir.glob("*.json"))) == 5

    assert answer_alarm.main([*args, "--evidence-rank-limit", "15"]) == 0
    capsys.readouterr()
    assert operations["llm"] == 7
    assert answer_alarm.main([*args, "--evidence-rank-limit", "15"]) == 0
    capsys.readouterr()
    assert operations["llm"] == 7


def _make_fresh_harness(tmp_path, monkeypatch):
    """Build an isolated CLI harness whose LLM answer changes per call."""

    from rag_engine.cli import answer as answer_module

    index_root = tmp_path / "db"
    index_root.mkdir()
    (index_root / "chroma.sqlite3").write_bytes(b"first index")
    cache_dir = tmp_path / "answer_cache"
    question = "How do I reset the worker?"
    chunk = Chunk(
        chunk_id="stored-1",
        embedding=[],
        document_id="manual",
        source_path=["guide", "manual.md"],
        section="Reset",
        start_offset=0,
        end_offset=16,
        text="Reset the alarm.",
        token_count=5,
        metadata={},
    )
    retrieval = RetrievalResult(
        evidence=[Evidence(chunk, chunk.text)],
        strategy="none",
        stop_reason="strategy_selected",
    )
    operations = {"llm": 0}

    def open_database(**_kwargs):
        return object()

    def retrieve_evidence(**_kwargs):
        return retrieval

    def call_ollama_llm(_system, _user, **_kwargs):
        operations["llm"] += 1
        return json.dumps(
            {
                "summary": f"Reset answer {operations['llm']}.",
                "likely_causes": ["A reset is pending."],
                "resolution_steps": ["Reset the alarm."],
            }
        )

    sentence_transformers = ModuleType("sentence_transformers")
    sentence_transformers.SentenceTransformer = lambda _model: object()
    monkeypatch.setitem(sys.modules, "sentence_transformers", sentence_transformers)
    monkeypatch.setattr(resources, "open_database", open_database)
    monkeypatch.setattr(service, "retrieve_evidence", retrieve_evidence)
    monkeypatch.setattr(answer_module, "call_ollama_llm", call_ollama_llm)
    monkeypatch.setattr(
        answer_module, "DEFAULT_ANSWER_CACHE_DIR", cache_dir, raising=False
    )
    args = [
        question,
        "--config",
        "configs/default.json",
        "--database-path",
        str(tmp_path / "db"),
        "--reranker",
        "none",
    ]
    return answer_module, args, operations, cache_dir


def test_fresh_flag_regenerates_and_overwrites_same_key(tmp_path, monkeypatch, capsys):
    answer_alarm, args, operations, cache_dir = _make_fresh_harness(
        tmp_path, monkeypatch
    )

    assert answer_alarm.main(args) == 0
    first = json.loads(capsys.readouterr().out)
    assert operations["llm"] == 1

    assert answer_alarm.main(args) == 0
    assert json.loads(capsys.readouterr().out) == first
    assert operations["llm"] == 1

    assert answer_alarm.main([*args, "--fresh"]) == 0
    refreshed = json.loads(capsys.readouterr().out)
    assert operations["llm"] == 2
    assert refreshed["answer"]["summary"] != first["answer"]["summary"]
    assert len(list(cache_dir.glob("*.json"))) == 1

    assert answer_alarm.main(args) == 0
    assert json.loads(capsys.readouterr().out) == refreshed
    assert operations["llm"] == 2


def test_cache_hit_miss_and_refresh_log_to_stderr(tmp_path, monkeypatch, capsys):
    answer_alarm, args, operations, _cache_dir = _make_fresh_harness(
        tmp_path, monkeypatch
    )

    assert answer_alarm.main(args) == 0
    assert "miss" in capsys.readouterr().err.lower()

    assert answer_alarm.main(args) == 0
    assert "hit" in capsys.readouterr().err.lower()
    assert operations["llm"] == 1

    assert answer_alarm.main([*args, "--fresh"]) == 0
    assert "refresh" in capsys.readouterr().err.lower()
    assert operations["llm"] == 2


@pytest.mark.parametrize(
    "invalid_answer",
    [
        {},
        {"summary": "", "likely_causes": ["cause"], "resolution_steps": ["step"]},
        {"summary": "ok", "likely_causes": [], "resolution_steps": ["step"]},
        {"summary": "ok", "likely_causes": ["cause"], "resolution_steps": "step"},
        {"summary": "ok", "likely_causes": [None], "resolution_steps": ["step"]},
    ],
)
def test_incomplete_cached_answer_is_regenerated(
    tmp_path, monkeypatch, capsys, invalid_answer
):
    answer_module, args, operations, cache_dir = _make_fresh_harness(
        tmp_path, monkeypatch
    )
    assert answer_module.main(args) == 0
    capsys.readouterr()
    cache_file = next(cache_dir.glob("*.json"))
    record = json.loads(cache_file.read_text())
    record["result"]["answer"] = invalid_answer
    cache_file.write_text(json.dumps(record))

    assert answer_module.main(args) == 0
    regenerated = json.loads(capsys.readouterr().out)
    assert operations["llm"] == 2
    assert regenerated["answer"]["summary"] == "Reset answer 2."
    assert answer_module.main(args) == 0
    assert json.loads(capsys.readouterr().out) == regenerated
    assert operations["llm"] == 2


def test_cache_key_tracks_shortlist_and_section_prefix(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_CONFIG", "configs/default.json")

    def key(*flags):
        args = answer_alarm._parse_arguments(
            ["Question?", "--database-path", str(tmp_path), *flags]
        )
        return answer_alarm._answer_cache_key(args)

    original = key()
    monkeypatch.setenv("RAG_RERANK_METADATA", "none")
    assert key() == original
    assert key("--rerank-metadata", "none") != original
    assert key("--rerank-limit", "7") != original


def test_profile_cache_tracks_retrieval_and_ignores_benchmark_labels(
    tmp_path, monkeypatch, capsys
):
    module, args, operations, _ = _make_fresh_harness(tmp_path, monkeypatch)
    path = tmp_path / "profile.json"
    profile = {"retrieval": {"database_path": str(tmp_path / "db"), "reranker": "none"}}
    for limit, expected in [(7, 1), (7, 1), (9, 2)]:
        profile["retrieval"]["rerank_limit"] = limit
        path.write_text(json.dumps(profile))
        assert module.main([args[0], "--config", str(path)]) == 0
        capsys.readouterr()
        assert operations["llm"] == expected
        profile["benchmark"] = {
            "dataset": "unused",
            "output": "unused.json",
            "cases": "unused.jsonl",
        }
