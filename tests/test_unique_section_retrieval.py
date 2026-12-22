"""Verify limits for retrieving and selecting ranked evidence."""

from unittest.mock import Mock

import pytest

from rag_engine.engine.retrieve import retrieve_evidence
from rag_eval import cli
from rag_storage.models import Chunk, Provenance


def _chunk(chunk_id: str, source_path: str, section: str, start: int = 0) -> Chunk:
    text = f"Evidence in {chunk_id}."
    return Chunk(
        chunk_id=chunk_id,
        embedding=[],
        text=text,
        token_count=len(text.split()) + 2,
        provenance=Provenance(
            document_id=source_path,
            source_path=[source_path],
            section=section,
            start_offset=start,
            end_offset=start + len(text),
        ),
    )


def _embedder() -> Mock:
    embedder = Mock()
    embedder.encode.return_value.tolist.return_value = [1.0, 0.0]
    return embedder


def test_file_limit_keeps_multiple_passages_from_the_selected_file():
    candidates = [
        _chunk("manual-a#0", "manual-a.md", "Reset worker"),
        _chunk("manual-a#1", "manual-a.md", "Reset worker", start=25),
        _chunk("manual-b#0", "manual-b.md", "Reset worker"),
        _chunk("manual-a#2", "manual-a.md", "Check wiring", start=50),
    ]
    database = Mock(spec=["search"])
    database.search.return_value = candidates

    result = retrieve_evidence(
        query_text="Worker fault",
        embedder=_embedder(),
        database=database,
        reranker="none",
        chunk_limit=4,
        file_limit=1,
    )

    assert result.as_dict()["selected_chunk_ids"] == ["manual-a#0", "manual-a#1"]
    assert database.search.call_args.kwargs["limit"] == 4


@pytest.mark.parametrize(
    "chunk_limit,file_limit,error",
    [
        (0, 1, "Chunk limit must be at least the file limit"),
        (5, 0, "File limit must be at least 1"),
        (2, 3, "Chunk limit must be at least the file limit"),
    ],
)
def test_rejects_invalid_retrieval_limits(chunk_limit, file_limit, error):
    with pytest.raises(ValueError, match=error):
        retrieve_evidence(
            query_text="Worker fault",
            embedder=_embedder(),
            database=Mock(),
            reranker="none",
            chunk_limit=chunk_limit,
            file_limit=file_limit,
        )


def test_cli_configures_chunk_and_expansion_limits():
    args = cli._parse_arguments(
        [
            "--config",
            "configs/techmanualqa.json",
            "--chunk-limit",
            "8",
            "--evidence-rank-limit",
            "4",
            "--expansion-radius",
            "0",
        ]
    )
    assert (args.chunk_limit, args.evidence_rank_limit, args.expansion_radius) == (
        8,
        4,
        0,
    )


@pytest.mark.parametrize(
    "flag",
    ["--section-limit", "--llm-file-limit", "--max-rounds"],
)
def test_retrieval_rejects_obsolete_or_inapplicable_limits(flag):
    with pytest.raises(SystemExit):
        cli._parse_arguments(["--config", "configs/techmanualqa.json", flag, "2"])


def test_case_and_file_limits_are_independent():
    args = cli._parse_arguments(
        ["--config", "configs/techmanualqa.json", "--limit", "2", "--file-limit", "4"]
    )
    assert args.settings.benchmark.limit == 2
    assert args.settings.retrieval.file_limit == 4


def test_backend_option_requires_a_choice_of_backends(monkeypatch):
    monkeypatch.setenv("RAG_CONFIG", "configs/techmanualqa.json")
    monkeypatch.setattr(cli, "available_database_backends", lambda: ("chroma",))
    with pytest.raises(SystemExit):
        cli._parse_arguments(["--database-backend", "other"])
    monkeypatch.setattr(cli, "available_database_backends", lambda: ("chroma", "other"))
    args = cli._parse_arguments(["--database-backend", "other"])
    assert args.database_backend == "other"


@pytest.mark.parametrize("count", [1, 4])
def test_ranked_anchors_have_no_implicit_source_cap(count):
    db = Mock(spec=["search"])
    db.search.return_value = [_chunk(str(i), f"{i}.md", "Reset") for i in range(count)]
    result = retrieve_evidence(
        query_text="Worker fault",
        embedder=_embedder(),
        database=db,
        reranker="none",
        chunk_limit=count,
        evidence_rank_limit=count,
    )
    assert [item.chunk for item in result.evidence] == db.search.return_value


def test_cli_dense_weight_uses_profile_then_override(monkeypatch):
    monkeypatch.setenv("RAG_CONFIG", "configs/techmanualqa.json")
    monkeypatch.delenv("RAG_DENSE_WEIGHT", raising=False)
    assert cli._parse_arguments([]).settings.retrieval.dense_weight == 0.0

    monkeypatch.setenv("RAG_DENSE_WEIGHT", "0.3")
    assert cli._parse_arguments([]).settings.retrieval.dense_weight == 0.0
    args = cli._parse_arguments(["--dense-weight", "0.2"])
    assert args.settings.retrieval.dense_weight == 0.2

    with pytest.raises(SystemExit):
        cli._parse_arguments(["--dense-weight", "invalid"])


def test_cli_can_disable_hybrid_search(monkeypatch):
    monkeypatch.setenv("RAG_CONFIG", "configs/techmanualqa.json")
    assert cli._parse_arguments([]).settings.retrieval.hybrid_search is True
    args = cli._parse_arguments(["--no-hybrid-search"])
    assert args.settings.retrieval.hybrid_search is False
