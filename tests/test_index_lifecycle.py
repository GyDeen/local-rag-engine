"""Failure injection against persistent Chroma and SQLite, using offline embeddings."""

import json
import sqlite3
from contextlib import closing
from unittest.mock import patch

import pytest

from rag_common.exceptions import IndexingError
from rag_engine.runtime.resources import RagRuntime
from rag_index.builder import create_database
from rag_storage.backends import open_database
from rag_storage.chroma import ChromaDatabaseAdapter
from rag_storage.lexical import LexicalIndex
from rag_storage.manifest import Manifest
from tests.test_database_pipelines import FakeEmbedder


@pytest.fixture
def corpus(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "stable.md").write_text("Stable content")
    source = docs / "manual.md"
    source.write_text("# Original\nobsolete\n## Trailing\noldword")
    return source, tmp_path / "index"


def test_resumes_only_uncommitted_batch_and_validates_inputs(corpus):
    source, path = corpus
    source.write_text("".join(f"# Heading {n}\nEntry {n}\n" for n in range(128)))
    model = FakeEmbedder()
    real = model.encode

    def fail_second(texts, **kwargs):
        if model.calls:
            raise RuntimeError("injected failure")
        return real(texts, **kwargs)

    model.encode = fail_second
    with pytest.raises(IndexingError):
        create_database(model, source.parent, database_path=path)
    assert len(model.calls[0]) == 128
    with pytest.raises(IndexingError, match="Incomplete"):
        open_database(database_path=path)
    with pytest.raises(IndexingError, match="settings"):
        create_database(
            FakeEmbedder(),
            source.parent,
            database_path=path,
            resume=True,
            max_chunk_tokens=20,
        )
    extra = source.parent / "extra.md"
    extra.write_text("new")
    with pytest.raises(IndexingError, match="changed inputs"):
        create_database(FakeEmbedder(), source.parent, database_path=path, resume=True)
    extra.unlink()
    retry = FakeEmbedder()
    assert create_database(retry, source.parent, database_path=path, resume=True) == 129
    assert retry.calls == [["Stable content"]]
    with pytest.raises(IndexingError, match="embedding model"):
        RagRuntime.load(database_path=path, embedding_model="different")
    with pytest.raises(IndexingError, match="already READY"):
        create_database(retry, source.parent, database_path=path, resume=True)
    clean = path.parent / "clean"
    create_database(FakeEmbedder(), source.parent, database_path=clean)

    def records(root):
        db = open_database(database_path=root)
        state = Manifest.load(db.manifest_path, db.collection_id)
        with closing(sqlite3.connect(db._lexical_path)) as conn:
            text = dict(conn.execute("SELECT chunk_id,body FROM passages"))
        return {key: (db.get_chunk_by_id(key), text[key]) for key in state.ids()}

    assert records(path) == records(clean)


def test_incremental_replace_add_prune_and_noop(corpus):
    source, path = corpus

    def build(**options):
        model = FakeEmbedder()
        create_database(model, source.parent, database_path=path, **options)
        return model.calls

    build(metadata_by_document={"manual.md": {"obsolete": "yes"}})
    old = open_database(database_path=path)
    assert old.get_chunk_by_id("manual.md#1")
    source.write_text("replacement")
    new = source.parent / "additional.md"
    new.write_text("addition")
    assert build(sync=True) == [["addition", "replacement"]]
    with pytest.raises(IndexingError, match="changed"):
        old.get_chunk_by_id("manual.md#0")
    db = open_database(database_path=path)
    assert db.get_chunk_by_id("manual.md#1") is None
    assert "obsolete" not in db.get_chunk_by_id("manual.md#0").metadata
    with closing(LexicalIndex(path=db._lexical_path)) as lex:
        assert lex.search("oldword", None) == []
        assert lex.search("replacement", None) == ["manual.md#0"]
    assert build(sync=True) == []
    assert build(sync=True, metadata_by_document={"manual.md": {"product": "A"}}) == [
        ["replacement"]
    ]
    new.unlink()
    with pytest.raises(IndexingError, match="--prune"):
        build(sync=True)
    assert open_database(database_path=path).get_chunk_by_id("additional.md#0")
    assert build(sync=True, prune=True) == [["replacement"]]
    db = open_database(database_path=path)
    assert db.get_chunk_by_id("additional.md#0") is None
    with closing(LexicalIndex(path=db._lexical_path)) as lex:
        assert lex.search("addition", None) == []
    source.unlink()
    (source.parent / "stable.md").unlink()
    with pytest.raises(ValueError, match="No documentation"):
        build(sync=True, prune=True)
    assert open_database(database_path=path).get_chunk_by_id("stable.md#0")


@pytest.mark.parametrize(
    "failure", ["after_chroma", "before_checkpoint", "after_delete"]
)
def test_replay_interrupted_sync(corpus, monkeypatch, failure):
    source, path = corpus

    def run(**kw):
        return create_database(FakeEmbedder(), source.parent, database_path=path, **kw)

    run()
    source.write_text("updated")
    with monkeypatch.context() as m:
        if failure == "before_checkpoint":
            save = Manifest.save

            def interrupt(state, path):
                if state.completed_chunks:
                    raise KeyboardInterrupt
                save(state, path)

            m.setattr(Manifest, "save", interrupt)
        else:
            from chromadb.api.models.Collection import Collection

            attr = "upsert" if failure == "after_chroma" else "delete"
            original = getattr(Collection, attr)

            def interrupt(*a, **kw):
                original(*a, **kw)
                raise KeyboardInterrupt

            m.setattr(Collection, attr, interrupt)
        with pytest.raises(KeyboardInterrupt):
            run(sync=True)
    with pytest.raises(IndexingError, match="Incomplete"):
        open_database(database_path=path)
    assert run(resume=True) == 2
    db = open_database(database_path=path)
    assert db.get_chunk_by_id("manual.md#0").text == "updated"
    with closing(LexicalIndex(path=db._lexical_path)) as lex:
        assert lex.search("updated", None) == ["manual.md#0"]
        assert lex.search("obsolete", None) == []


def test_verification_failure_blocks_publication(corpus):
    source, path = corpus
    original = ChromaDatabaseAdapter.verify_ids

    def corrupt(db, expected):
        with closing(sqlite3.connect(db._lexical_path)) as conn:
            conn.execute("UPDATE passages SET chunk_id='wrong' WHERE rowid=1")
            conn.commit()
        original(db, expected)

    with patch.object(ChromaDatabaseAdapter, "verify_ids", corrupt), pytest.raises(
        IndexingError, match="BM25"
    ):
        create_database(FakeEmbedder(), source.parent, database_path=path)
    with pytest.raises(IndexingError, match="Incomplete"):
        open_database(database_path=path)
    manifest = next(path.glob("index-*.json"))
    assert json.loads(manifest.read_text())["status"] == "BUILDING"


def test_cli_sync_resumes_with_same_options_and_prunes_only(corpus, monkeypatch):
    import sys
    from types import SimpleNamespace

    from rag_index import cli as index

    source, path = corpus
    args = [
        "--config",
        "configs/default.json",
        "--docs-root",
        str(source.parent),
        "--database-path",
        str(path),
        "--max-chunk-tokens",
        "32",
        "--reranker",
        "none",
    ]
    encoder = FakeEmbedder()
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=lambda name: encoder),
    )
    assert index.main(args) == 0
    source.write_text("fresh")
    with patch.object(
        encoder, "encode", side_effect=RuntimeError("interrupted")
    ), pytest.raises(IndexingError):
        index.main([*args, "--sync"])
    assert index.main([*args, "--resume"]) == 0
    assert encoder.calls[-1] == ["fresh"]
    source.unlink()
    encoder.calls.clear()
    assert index.main([*args, "--sync", "--prune"]) == 0
    assert encoder.calls == []
    assert open_database(database_path=path).get_chunk_by_id("manual.md#0") is None
    for invalid in (["--prune"], ["--resume", "--sync"]):
        with pytest.raises(SystemExit):
            index.main([*args, *invalid])


def test_atomic_checkpoint_preserves_previous_manifest_on_failed_replace(
    corpus, monkeypatch
):
    source, path = corpus
    create_database(FakeEmbedder(), source.parent, database_path=path)
    manifest = next(path.glob("index-*.json"))
    original = manifest.read_bytes()
    state = Manifest.model_validate_json(original)
    state.status = "BUILDING"
    with patch("pathlib.Path.replace", side_effect=OSError("disk full")), pytest.raises(
        OSError
    ):
        state.save(manifest)
    assert manifest.read_bytes() == original


def test_input_drift_during_build_prevents_publication(corpus):
    source, path = corpus
    model = FakeEmbedder()
    encode = model.encode

    def change(*a, **kw):
        source.write_text("different")
        return encode(*a, **kw)

    model.encode = change
    with pytest.raises(IndexingError, match="changed during"):
        create_database(model, source.parent, database_path=path)
    with pytest.raises(IndexingError, match="Incomplete"):
        open_database(database_path=path)
