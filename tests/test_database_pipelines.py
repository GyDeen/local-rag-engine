"""Regression tests for the indexing/retrieval lifecycle boundary."""

import json
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import chromadb
import numpy as np
import pytest
from chromadb.errors import InternalError

from rag_common.exceptions import DatabaseError, IndexingError
from rag_common.settings import DEFAULT_COLLECTION_NAME, DEFAULT_CROSS_ENCODER_MODEL
from rag_engine.engine.retrieve import retrieve_evidence
from rag_eval import cli
from rag_index import cli as index_cli
from rag_index.builder import IndexBuilder
from rag_storage import backends
from rag_storage.backends import (
    open_database,
    register_database_backend,
)
from rag_storage.chroma import create_chroma_database
from rag_storage.lexical import LexicalIndex
from rag_storage.models import Chunk, Provenance, SearchFilters


class FakeEmbedder:
    """Deterministic embeddings without model downloads."""

    def __init__(self):
        self.calls = []
        self.max_seq_length = 64
        self.tokenizer = FakeTokenizer()

    def encode(self, texts, normalize_embeddings=True):
        self.calls.append(texts)
        if isinstance(texts, str):
            return np.array([1.0, 0.0, 0.0])
        return np.array([[1.0, 0.0, 0.0] for _ in texts])


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=True, truncation=False):
        count = len(text.split()) + (2 if add_special_tokens else 0)
        return {"input_ids": list(range(count))}


@pytest.fixture
def source_docs(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "manual.md").write_text(
        "# Worker\nCheck the worker settings and reset the worker.\n", encoding="utf-8"
    )
    return docs


def test_build_once_then_retrieve_without_sources_or_document_embedding(
    tmp_path, source_docs, monkeypatch
):
    path = tmp_path / "index"
    embedder = FakeEmbedder()
    count = IndexBuilder(
        embedder,
        source_docs,
        database_path=path,
        metadata_by_document={"manual.md": {"domain": "service"}},
    ).create()
    client = chromadb.PersistentClient(path=str(path))
    collection = client.get_collection(DEFAULT_COLLECTION_NAME, embedding_function=None)
    before = collection.get(include=["metadatas", "embeddings"])
    assert count == collection.count() == 1
    assert embedder.calls == [
        ["# Worker\nCheck the worker settings and reset the worker."]
    ]

    # Retrieval must not read or chunk the source corpus again.
    (source_docs / "manual.md").unlink()
    for _ in range(2):
        database = open_database(database_path=path)
        assert database._lexical_path.is_file()
        monkeypatch.setattr(
            database,
            "_stored_passages",
            Mock(side_effect=AssertionError("rescanned corpus")),
        )
        result = retrieve_evidence(
            query_text="Worker fault",
            embedder=embedder,
            database=database,
            reranker="none",
            file_limit=1,
        )
        (evidence,) = result.evidence
        assert evidence.chunk.chunk_id == "manual.md#0"
        assert evidence.chunk.provenance.source_path == ["manual.md"]
        assert evidence.text == embedder.calls[0][0]
        assert evidence.chunk.token_count == len(evidence.text.split()) + 2
    assert embedder.calls[1:] == ["Worker fault", "Worker fault"]
    after = collection.get(include=["metadatas", "embeddings"])
    assert before["ids"] == after["ids"]
    assert before["metadatas"] == after["metadatas"]
    np.testing.assert_array_equal(before["embeddings"], after["embeddings"])


def test_lexical_updates_are_visible_to_an_existing_reader(tmp_path, source_docs):
    path = tmp_path / "index"
    IndexBuilder(FakeEmbedder(), source_docs, database_path=path).create()
    writer = open_database(database_path=path)
    chunk = writer.get_chunk_by_id("manual.md#0")
    with closing(LexicalIndex(path=writer._lexical_path)) as reader:
        assert reader.search("reset", filters=None, limit=10) == [chunk.chunk_id]
        writer.upsert_chunks([replace(chunk, text="thermocouple")])
        assert reader.search("reset", filters=None, limit=10) == []
        assert reader.search("thermocouple", filters=None, limit=10) == [chunk.chunk_id]
        writer.delete_chunks([chunk.chunk_id])
        assert reader.search("thermocouple", filters=None, limit=10) == []


def test_mixed_upsert_replaces_only_matching_ids_and_can_retry(
    tmp_path, source_docs, monkeypatch
):
    path = tmp_path / "index"
    IndexBuilder(FakeEmbedder(), source_docs, database_path=path).create()
    db = open_database(database_path=path)
    original = db.get_chunk_by_id("manual.md#0")
    updated = replace(original, text="thermocouple")
    new = replace(original, chunk_id="new", text="sensor")

    with pytest.raises(DatabaseError, match="Duplicate"):
        db.upsert_chunks([original, updated])
    assert db.get_chunk_by_id(original.chunk_id) == original

    def fail_add(**kwargs):
        raise OSError("interrupted before insert")

    with monkeypatch.context() as patch:
        patch.setattr(db._collection, "add", fail_add)
        with pytest.raises(DatabaseError):
            db.upsert_chunks([updated, new])
    assert db.get_chunk_by_id(original.chunk_id) is None
    db.upsert_chunks([updated, new])
    assert db.get_chunk_by_id(original.chunk_id) == updated
    with closing(LexicalIndex(path=db._lexical_path)) as reader:
        assert reader.search("thermocouple", None) == [original.chunk_id]
        assert reader.search("sensor", None) == ["new"]

    db.upsert_chunks([updated, replace(new, chunk_id="another", text="gauge")])
    assert db.get_chunk_by_id("another").text == "gauge"
    assert db.get_chunk_by_id(original.chunk_id) == updated
    assert db.get_chunk_by_id("new") == new
    with closing(LexicalIndex(path=db._lexical_path)) as reader:
        assert reader.search("reset", None) == []
        assert reader.search("thermocouple", None) == [original.chunk_id]
        assert reader.search("sensor", None) == ["new"]


def test_missing_bm25_index_requires_rebuild(tmp_path, source_docs):
    from rag_common.exceptions import DatabaseError

    path = tmp_path / "index"
    IndexBuilder(FakeEmbedder(), source_docs, database_path=path).create()
    database = open_database(database_path=path)
    database._lexical_path.unlink()
    original = database.get_chunk_by_id("manual.md#0")
    with pytest.raises(DatabaseError, match="BM25"):
        database.hybrid_search("reset", original.embedding, SearchFilters(), 1)
    with pytest.raises(DatabaseError, match="BM25"):
        database.upsert_chunks([original])
    assert not database._lexical_path.exists()


def test_invalid_bm25_state_does_not_trigger_recovery(tmp_path, source_docs):
    import sqlite3

    from rag_common.exceptions import DatabaseError

    path = tmp_path / "index"
    IndexBuilder(FakeEmbedder(), source_docs, database_path=path).create()
    database = open_database(database_path=path)
    with closing(sqlite3.connect(database._lexical_path)) as connection:
        connection.execute("PRAGMA user_version = 0")
    original = database.get_chunk_by_id("manual.md#0")
    with pytest.raises(DatabaseError, match="Invalid BM25"):
        database.hybrid_search("reset", original.embedding, SearchFilters(), 1)
    with pytest.raises(DatabaseError, match="Invalid BM25"):
        database.delete_chunks([original.chunk_id])
    assert database.get_chunk_by_id(original.chunk_id) == original


def test_next_write_repairs_an_interrupted_lexical_update(
    tmp_path, source_docs, monkeypatch
):
    path = tmp_path / "index"
    IndexBuilder(FakeEmbedder(), source_docs, database_path=path).create()
    writer = open_database(database_path=path)
    original = writer.get_chunk_by_id("manual.md#0")
    add = writer._collection.add

    def interrupt_after_chroma(**kwargs):
        add(**kwargs)
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(writer._collection, "add", interrupt_after_chroma)
        with pytest.raises(DatabaseError):
            writer.upsert_chunks([replace(original, text="replacement")])
    with closing(LexicalIndex(path=writer._lexical_path)) as reader:
        assert reader.search("reset", filters=None, limit=10) is None
        writer.upsert_chunks([replace(original, chunk_id="new", text="second")])
        assert reader.search("reset", filters=None, limit=10) == []
        assert reader.search("replacement", filters=None, limit=10) == [
            original.chunk_id
        ]
        assert reader.search("second", filters=None, limit=10) == ["new"]


@pytest.mark.parametrize(
    "hybrid_search, expected_ids, expected_scores",
    [
        (
            True,
            ["dense_first", "lexical_only", "dense_second"],
            [(1 / 61 + 1 / 62) / (2 / 61), 0.5, (1 / 62) / (2 / 61)],
        ),
        (False, ["dense_first", "dense_second", "dense_third"], [1.0, 0.9, 0.8]),
    ],
)
def test_cross_encoder_blends_stage_one_scores_only_after_hybrid_search(
    tmp_path, monkeypatch, hybrid_search, expected_ids, expected_scores
):
    from rag_engine.engine.rerank.cross_encoder import strategy as cross_encoder

    database = create_chroma_database(tmp_path / "index")
    passages = [
        (
            "dense_first",
            [1.0, 0.0],
            "APAR-413 followed by a long service description.",
            "north",
        ),
        ("dense_second", [0.8, 0.6], "Restart the controller.", "north"),
        ("dense_third", [0.6, 0.8], "Check the power supply.", "north"),
        ("lexical_only", [0.0, 1.0], "APAR-413", "north"),
        ("filtered_out", [1.0, 0.0], "APAR-413", "south"),
    ]
    database.upsert_chunks(
        [
            Chunk(
                chunk_id=chunk_id,
                embedding=vector,
                text=text,
                token_count=len(text.split()) + 2,
                attributes={"product": product},
                provenance=Provenance(
                    document_id="manual.md",
                    source_path=["manual.md"],
                    section="Recovery",
                    start_offset=i * 64,
                    end_offset=i * 64 + len(text),
                    source_pages=[7],
                ),
            )
            for i, (chunk_id, vector, text, product) in enumerate(passages)
        ]
    )
    # Synthetic vectors exercise the raw adapter. They have no verified build.
    with pytest.raises(IndexingError, match="manifest"):
        open_database(database_path=tmp_path / "index")
    model = Mock(prompts={}, default_prompt_name=None, max_seq_length=512)
    model.preprocess.return_value = {"input_ids": Mock(shape=(3, 100))}
    model.predict.return_value = [0.5, 0.5, 0.5]
    monkeypatch.setattr(cross_encoder, "CrossEncoder", Mock(return_value=model))
    reranker = cross_encoder.CrossEncoderReranker(dense_weight=0.15)
    rerank = reranker.rerank
    initial_scores = []

    def record_scores(query, candidates, **kwargs):
        initial_scores.extend(candidate.score for candidate in candidates)
        return rerank(query, candidates, **kwargs)

    reranker.rerank = Mock(side_effect=record_scores)
    embedder = Mock()
    embedder.encode.return_value = np.array([1.0, 0.0])
    filters = SearchFilters({"product": "north"})
    dense_ids = [chunk.chunk_id for chunk in database.search([1.0, 0.0], filters, 3)]
    assert dense_ids == ["dense_first", "dense_second", "dense_third"]

    retrieve_evidence(
        query_text="APAR-413",
        embedder=embedder,
        database=database,
        rerank_strategy=reranker,
        filters=filters,
        hybrid_search=hybrid_search,
        chunk_limit=3,
        file_limit=1,
    )

    reranker.rerank.assert_called_once()
    query, candidates = reranker.rerank.call_args.args
    assert query == "APAR-413"
    assert [candidate.chunk.chunk_id for candidate in candidates] == expected_ids
    assert initial_scores == pytest.approx(expected_scores)
    rerank_scores = (
        [0.425 + 0.15 * score for score in expected_scores]
        if hybrid_search
        else [0.5, 0.5, 0.5]
    )
    assert [candidate.score for candidate in candidates] == pytest.approx(rerank_scores)
    assert ("activation_fn" in model.predict.call_args.kwargs) is hybrid_search
    assert (database._lexical_index is not None) is hybrid_search
    assert all(
        candidate.chunk.provenance.source_pages == [7] for candidate in candidates
    )
    embedder.encode.assert_called_once_with("APAR-413", normalize_embeddings=True)


def test_missing_database_is_not_created(tmp_path):
    path = tmp_path / "missing"
    with pytest.raises(FileNotFoundError, match="creation command"):
        open_database(database_path=path)
    assert not path.exists()


def test_missing_or_empty_collection_is_not_populated(tmp_path):
    path = tmp_path / "index"
    create_chroma_database(path, "empty_collection")
    client = chromadb.PersistentClient(path=str(path))
    with pytest.raises(ValueError, match="does not exist"):
        open_database(database_path=path, collection_name="missing_collection")
    with pytest.raises(ValueError, match="no indexed chunks"):
        open_database(database_path=path, collection_name="empty_collection")
    assert [item.name for item in client.list_collections()] == ["empty_collection"]


def test_build_rejects_existing_collection_and_allows_new_configuration(
    tmp_path, source_docs
):
    (source_docs / "manual.md").write_text(
        "# Worker\nCheck service settings. Reset the worker process. "
        "Inspect the power supply. Confirm encoder connection.\n",
        encoding="utf-8",
    )
    path = tmp_path / "index"
    embedder = FakeEmbedder()
    original_count = IndexBuilder(embedder, source_docs, database_path=path).create()
    with pytest.raises(InternalError, match="already exists"):
        IndexBuilder(
            embedder,
            source_docs,
            database_path=path,
            max_chunk_tokens=10,
            overlap_tokens=2,
        ).create()
    assert len(embedder.calls) == 1
    new_count = IndexBuilder(
        embedder,
        source_docs,
        database_path=path,
        collection_name="experiment_t10_o2",
        max_chunk_tokens=10,
        overlap_tokens=2,
    ).create()
    client = chromadb.PersistentClient(path=str(path))
    assert client.get_collection(DEFAULT_COLLECTION_NAME).count() == original_count
    assert client.get_collection("experiment_t10_o2").count() == new_count
    assert new_count > original_count


@pytest.mark.parametrize(
    "max_chunk_tokens,overlap_tokens",
    [(0, 0), (10, -1), (10, 10), (65, 0), (True, 0), (10, False), (10.0, 0)],
)
def test_invalid_configuration_does_not_create_database(
    tmp_path, source_docs, max_chunk_tokens, overlap_tokens
):
    path = tmp_path / "index"
    with pytest.raises(ValueError):
        IndexBuilder(
            FakeEmbedder(),
            source_docs,
            database_path=path,
            max_chunk_tokens=max_chunk_tokens,
            overlap_tokens=overlap_tokens,
        ).create()
    assert not path.exists()


def test_index_defaults_to_model_limit_and_counts_prompt_and_special_tokens(
    tmp_path, source_docs
):
    embedder = FakeEmbedder()
    embedder.max_seq_length = 8
    embedder.default_prompt_name = "passage"
    embedder.prompts = {"passage": "Search passage: "}
    tokenizer = embedder.tokenizer
    embedder.tokenizer = Mock(wraps=tokenizer)

    count = IndexBuilder(
        embedder, source_docs, database_path=tmp_path / "index"
    ).create()

    assert count > 1
    for call in embedder.tokenizer.call_args_list:
        assert call.args[0].startswith("Search passage: ")
        assert call.kwargs == {"add_special_tokens": True, "truncation": False}
    for batch in embedder.calls:
        for text in batch:
            input_ids = tokenizer(f"Search passage: {text}")["input_ids"]
            assert len(input_ids) <= embedder.max_seq_length
    database = open_database(database_path=tmp_path / "index")
    for index, text in enumerate(embedder.calls[0]):
        chunk = database.get_chunk_by_id(f"manual.md#{index}")
        assert chunk.token_count == len(
            tokenizer(f"Search passage: {text}")["input_ids"]
        )


def test_index_respects_both_model_windows(tmp_path, source_docs, monkeypatch):
    def count_passage(query, passage, add_special_tokens, truncation):
        assert query == "" and add_special_tokens and not truncation
        count = sum(
            len(word) if word == "Maintenance." else 1 for word in passage.split()
        )
        return {"input_ids": list(range(count + 1))}

    tokenizer = Mock(side_effect=count_passage, model_max_length=20)
    load_tokenizer = Mock(return_value=tokenizer)
    load_config = Mock(return_value=Mock(max_position_embeddings=13))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", load_tokenizer)
    monkeypatch.setattr("transformers.AutoConfig.from_pretrained", load_config)
    (source_docs / "manual.md").write_text(
        "# Worker\n\nMaintenance.\n\nReset the worker.\n", encoding="utf-8"
    )
    path = tmp_path / "index"
    with pytest.raises(ValueError, match="model input limit"):
        IndexBuilder(
            FakeEmbedder(),
            source_docs,
            max_chunk_tokens=14,
            cross_encoder_model="model/cross-encoder",
            database_path=path,
        ).create()
    assert not path.exists()

    count = IndexBuilder(
        FakeEmbedder(),
        source_docs,
        cross_encoder_model="model/cross-encoder",
        database_path=path,
    ).create()

    database = open_database(database_path=path)
    chunks = [database.get_chunk_by_id(f"manual.md#{index}") for index in range(count)]
    assert [(chunk.text, chunk.token_count) for chunk in chunks] == [
        ("# Worker", 4),
        ("Maintenance.", 13),
        ("Reset the worker.", 5),
    ]
    assert load_tokenizer.call_args.args == ("model/cross-encoder",)
    assert load_config.call_args.args == ("model/cross-encoder",)


@pytest.mark.parametrize("invalid_count", [None, 0, -1, True, "5"])
def test_index_requires_token_counts(tmp_path, source_docs, invalid_count):
    from rag_common.exceptions import SourceDocumentError

    path = tmp_path / "index"
    IndexBuilder(FakeEmbedder(), source_docs, database_path=path).create()
    collection = chromadb.PersistentClient(path=str(path)).get_collection(
        DEFAULT_COLLECTION_NAME, embedding_function=None
    )
    collection.update(
        ids=["manual.md#0"], metadatas=[{"rag_token_count": invalid_count}]
    )

    database = open_database(database_path=path)
    with pytest.raises(SourceDocumentError, match="token_count"):
        database.get_chunk_by_id("manual.md#0")


def test_missing_embedder_prompt_does_not_create_database(tmp_path, source_docs):
    embedder = FakeEmbedder()
    embedder.default_prompt_name = "passage"
    path = tmp_path / "index"
    with pytest.raises(ValueError, match="default_prompt_name"):
        IndexBuilder(embedder, source_docs, database_path=path).create()
    assert not path.exists()


def test_empty_source_does_not_create_database(tmp_path):
    with pytest.raises(ValueError, match="No documentation chunks"):
        IndexBuilder(
            FakeEmbedder(), tmp_path, database_path=tmp_path / "index"
        ).create()
    assert not (tmp_path / "index").exists()


def test_retrieval_uses_search_only_backend(monkeypatch):
    monkeypatch.setattr(backends, "_BACKENDS", {})
    search = Mock(spec=["search"])
    search.search.return_value = []
    builder = Mock(side_effect=AssertionError("Retrieval attempted database creation"))
    opener = Mock(return_value=search)
    register_database_backend("other", builder, opener)
    database = open_database(" OTHER ", connection="example")
    result = retrieve_evidence(
        query_text="Worker fault",
        embedder=FakeEmbedder(),
        database=database,
        reranker="none",
    )
    assert result.evidence == []
    opener.assert_called_once_with(connection="example")
    builder.assert_not_called()
    search.search.assert_called_once_with(
        query=[1.0, 0.0, 0.0], filters=SearchFilters(), limit=50
    )


def test_retrieval_benchmark_opens_database_once(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RAG_CONFIG", "configs/techmanualqa.json")
    from rag_engine.engine.rerank.cross_encoder import strategy as cross_encoder

    question = "How do I restart the worker?"
    cases = tmp_path / "cases.jsonl"
    cases.write_text(json.dumps({"question": question}))
    output_path = tmp_path / "retrieval.json"
    database = Mock(spec=["search"])
    database.search.return_value = []
    opener = Mock(return_value=database)
    from rag_engine.runtime import resources

    strategy_factory = Mock(wraps=resources.create_rerank_strategy)
    monkeypatch.setattr(resources, "open_database", opener)
    monkeypatch.setattr(resources, "create_rerank_strategy", strategy_factory)
    monkeypatch.setattr(cross_encoder, "CrossEncoder", Mock())
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        Mock(SentenceTransformer=FakeEmbedderFactory),
    )
    assert (
        cli.main(
            [
                "--cases",
                str(cases),
                "--output",
                str(output_path),
                "--dense-weight",
                "0.3",
            ]
        )
        == 0
    )
    opener.assert_called_once()
    assert strategy_factory.call_args.kwargs["dense_weight"] == 0.3
    report = json.loads(output_path.read_text(encoding="utf-8"))
    [row] = report["results"]
    assert row["application"]["question"] == question
    assert row["application"]["evidence"] == []
    assert json.loads(capsys.readouterr().out) == report["summary"]


def FakeEmbedderFactory(model):
    """Accept the CLI model argument without loading a model."""
    return FakeEmbedder()


def test_index_cli_passes_build_configuration(tmp_path, monkeypatch, capsys):
    builder = Mock()
    builder.return_value.create.return_value = 12
    embedder = FakeEmbedder()
    load_embedder = Mock(return_value=embedder)
    monkeypatch.setattr(index_cli, "IndexBuilder", builder)
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        Mock(SentenceTransformer=load_embedder),
    )
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "model/embedder")
    monkeypatch.setenv("RAG_RERANKER", "cross_encoder")
    monkeypatch.setenv("RAG_CROSS_ENCODER_MODEL", "model/cross-encoder")
    assert (
        index_cli.main(
            [
                "--config",
                "configs/default.json",
                "--embedding-model",
                "model/embedder",
                "--cross-encoder-model",
                "model/cross-encoder",
                "--docs-root",
                str(tmp_path),
                "--collection",
                "experiment",
                "--max-chunk-tokens",
                "500",
                "--overlap-tokens",
                "50",
            ]
        )
        == 0
    )
    assert builder.call_args.kwargs["docs_root"] == tmp_path
    assert builder.call_args.kwargs["max_chunk_tokens"] == 500
    assert builder.call_args.kwargs["overlap_tokens"] == 50
    assert builder.call_args.kwargs["embedder"] is embedder
    assert builder.call_args.kwargs["cross_encoder_model"] == "model/cross-encoder"
    load_embedder.assert_called_once_with("model/embedder")
    assert json.loads(capsys.readouterr().out)["indexed_chunks"] == 12


def test_index_cli_skips_the_ce_tokenizer_when_ce_is_disabled(monkeypatch):
    builder = Mock()
    builder.return_value.create.return_value = 1
    monkeypatch.setattr(index_cli, "IndexBuilder", builder)
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        Mock(SentenceTransformer=FakeEmbedderFactory),
    )
    monkeypatch.setitem(sys.modules, "transformers", None)
    monkeypatch.setenv("RAG_RERANKER", "cross_encoder")

    assert (
        index_cli.main(["--config", "configs/default.json", "--reranker", "none"]) == 0
    )

    assert builder.call_args.kwargs["cross_encoder_model"] is None


def test_index_and_retrieve_resolve_the_same_models(monkeypatch):
    monkeypatch.delenv("RAG_RERANKER", raising=False)
    monkeypatch.delenv("RAG_CROSS_ENCODER_MODEL", raising=False)
    monkeypatch.setenv("RAG_CONFIG", "configs/default.json")
    defaults = index_cli._parse_arguments([]).settings.retrieval
    assert defaults.reranker == "cross_encoder"
    assert defaults.cross_encoder_model == DEFAULT_CROSS_ENCODER_MODEL

    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "model/embedder")
    monkeypatch.setenv("RAG_CROSS_ENCODER_MODEL", "model/from-env")
    flags = [
        "--config",
        "configs/linuxcnc.json",
        "--cross-encoder-model",
        "model/from-cli",
    ]
    index_args = index_cli._parse_arguments(flags).settings.retrieval
    retrieve_args = cli._parse_arguments(flags).settings.retrieval
    assert (
        index_args.embedding_model
        == retrieve_args.embedding_model
        == "sentence-transformers/all-MiniLM-L6-v2"
    )
    assert (
        index_args.cross_encoder_model
        == retrieve_args.cross_encoder_model
        == "model/from-cli"
    )


def test_index_cli_lets_builder_resolve_default_model_budget():
    assert (
        index_cli._parse_arguments(
            ["--config", "configs/linuxcnc.json"]
        ).settings.index.max_chunk_tokens
        is None
    )


@pytest.mark.parametrize(
    "old_flag", ["--chunk-size", "--overlap", "--minimum-chunk-size"]
)
def test_index_cli_rejects_character_sizing_flags(old_flag):
    with pytest.raises(SystemExit) as error:
        index_cli._parse_arguments(["--config", "configs/default.json", old_flag, "10"])
    assert error.value.code == 2


def test_retrieval_import_does_not_load_creation_or_chroma():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, 'src'); "
            "import rag_eval.cli; "
            "assert 'chromadb' not in sys.modules; "
            "assert 'rag_index.builder' not in sys.modules; "
            "assert 'rag_index.chunking' not in sys.modules",
        ],
        cwd=root,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_table_headers_survive_embedding_storage_and_evidence(tmp_path):
    from rag_engine.engine.llm.evidence import normalise_chunks
    from rag_engine.engine.retrieve.evidence import Evidence, to_stored

    docs = tmp_path / "docs"
    docs.mkdir()
    source = docs / "spec.md"
    schema = "| Model | Voltage |\n| --- | --- |\n"
    rows = [f"| R{i} | {i}V |" for i in range(5)]
    source.write_text(schema + "\n".join(rows), encoding="utf-8")
    embedder = FakeEmbedder()
    index = tmp_path / "index"
    count = IndexBuilder(
        embedder, docs, database_path=index, max_chunk_tokens=17
    ).create()
    assert count == len(rows)
    assert embedder.calls == [[schema + row for row in rows]]
    source.unlink()
    database = open_database(database_path=index)
    stored = [database.get_chunk_by_id(f"spec.md#{i}") for i in range(count)]
    assert all(c.token_count == 17 for c in stored)
    last_passage = Evidence(stored[-1], stored[-1].text)
    [last] = normalise_chunks([to_stored(last_passage)])
    assert last["text"] == schema + rows[-1]
    assert [c.text for c in stored] == embedder.calls[0]
    assert "table_context" not in to_stored(last_passage)


@pytest.mark.parametrize("field", ["token_count", "text", "section"])
def test_incomplete_record_requires_rebuild(field):
    from rag_common.exceptions import SourceDocumentError
    from rag_storage.chroma import ChromaDatabaseAdapter

    record = dict(
        document_id="manual",
        source_path=["manual"],
        section="Items",
        start_offset=42,
        end_offset=45,
        text="red",
        token_count=1,
    )
    del record[field]
    with pytest.raises(SourceDocumentError, match="Rebuild"):
        text = record.pop("text", None)
        ChromaDatabaseAdapter._to_chunk(
            "manual#3", [], {f"rag_{key}": value for key, value in record.items()}, text
        )


def test_chroma_plain_text_and_namespaced_metadata(tmp_path):
    from rag_engine.engine.retrieve.evidence import Evidence, to_stored

    database = create_chroma_database(tmp_path / "db")
    text = '{"text": "Battery E203", "value": 42}'
    source = Provenance(
        document_id="guides/guide.md",
        source_path=["guides", "guide.md"],
        section="Maintenance > Battery",
        start_offset=10,
        end_offset=10 + len(text),
        source_document="guide.pdf",
        source_location="manuals/guide.pdf",
        document_title="Guide",
        source_pages=[7],
    )
    attributes = {
        "section": "custom",
        "rag_document_id": "user value",
        "tags": ["power", "repair"],
        "revision": 0,
        "retired": False,
    }
    chunk = Chunk("guides/guide.md#0", [1.0, 0.0], text, 12, source, attributes)
    database.upsert_chunks([chunk])
    stored = database._collection.get(
        ids=[chunk.chunk_id], include=["documents", "metadatas"]
    )
    assert stored["documents"] == [text]
    assert list(database._stored_passages()) == [(chunk.chunk_id, text)]
    [metadata] = stored["metadatas"]
    assert metadata["rag_section"] == source.section
    assert metadata["attr_section"] == "custom"
    assert metadata["rag_document_id"] == source.document_id
    assert metadata["attr_rag_document_id"] == "user value"
    assert metadata["rag_source_pages"] == [7]
    assert metadata["rag_token_count"] == 12
    assert metadata["attr_tags"] == ["power", "repair"]
    assert database.get_chunk_by_id(chunk.chunk_id) == chunk
    filters = SearchFilters(
        {"source_pages": 7, "tags": "power", "revision": 0, "retired": False}
    )
    assert database.search(chunk.embedding, filters) == [chunk]
    [(hit, _)] = database.hybrid_search("E203", chunk.embedding, filters, 1)
    assert hit == chunk
    public = to_stored(Evidence(hit, text))["metadata"]
    assert public["source_pages"] == [7]
    assert public["tags"] == attributes["tags"]
    assert "attr_tags" not in public
    assert "rag_section" not in public

    updated = replace(
        chunk, attributes={"revision": 1}, provenance=replace(source, source_pages=None)
    )
    database.upsert_chunks([updated])
    assert database.get_chunk_by_id(chunk.chunk_id) == updated
    assert database.search(chunk.embedding, SearchFilters({"source_pages": 7})) == []
    assert database.search(chunk.embedding, SearchFilters({"tags": "power"})) == []


def test_extraction_rules_cannot_replace_citation_fields(tmp_path, source_docs):
    from rag_index.metadata_extraction import MetadataFieldRule

    path = tmp_path / "db"
    with pytest.raises(ValueError, match="source fields"):
        IndexBuilder(
            FakeEmbedder(),
            source_docs,
            database_path=path,
            metadata_fields={"source_pages": MetadataFieldRule(labels=["Page"])},
        ).create()
    assert not (path / "chroma.sqlite3").exists()
