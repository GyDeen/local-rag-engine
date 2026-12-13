"""Verify shared ingestion, indexing provenance and retrieval evaluation."""

import json
from unittest.mock import Mock

import numpy as np
import pytest

from rag_engine.engine.vector_store.backends import open_database
from rag_engine.engine.vector_store.create_database import create_database
from rag_engine.engine.vector_store.database_metadata_model import SearchFilters
from rag_engine.ingestion import ingest_documents
from rag_eval.benchmarks.run import _run_case
from rag_eval.result_evaluation import reference_coverage


class Embedder:
    def __init__(self):
        self.queries = []
        self.max_seq_length = 64
        self.tokenizer = lambda text, **kwargs: {
            "input_ids": list(range(len(text.split()) + 2))
        }

    def encode(self, texts, normalize_embeddings=True):
        if isinstance(texts, str):
            self.queries.append(texts)
            return np.array([1.0, 0.0])
        return np.array([[1.0, 0.0] for _ in texts])


def test_ingest_and_index_preserve_source_names(tmp_path):
    source = tmp_path / "incoming"
    source.mkdir()
    (source / "guide.txt").write_text(
        "Turn off the power before replacing the motor.\n"
    )
    (source / "guide.md").write_text("# Diagnostics\n\nCheck the motor wiring first.\n")
    # An existing Markdown filename must not collide with converted text.
    (source / "guide.txt.md").write_text(
        "# Separate document\n\nKeep this content too.\n"
    )
    output = tmp_path / "normalized"
    manifest = ingest_documents(source, output)
    assert len(manifest["documents"]) == 3
    assert json.loads((output / "debug/manifest.json").read_text()) == manifest
    assert (output / "documents/guide.md.md").read_text() == (
        source / "guide.md"
    ).read_text()
    embedder = Embedder()
    database_path = tmp_path / "index"
    create_database(
        embedder,
        output / "documents",
        database_path=database_path,
        collection_name="general",
    )
    database = open_database(database_path=database_path, collection_name="general")
    chunks = database.search([1.0, 0.0], SearchFilters(), limit=3)
    assert {chunk.metadata["source_document"] for chunk in chunks} == {
        "guide.txt",
        "guide.md",
        "guide.txt.md",
    }
    assert all(chunk.text for chunk in chunks)


def test_failed_ingestion_does_not_publish_partial_corpus(tmp_path):
    source = tmp_path / "incoming"
    source.mkdir()
    (source / "first.md").write_text("# Valid\nContent")
    (source / "second.txt").write_bytes(b"\xff\xfeinvalid utf8")
    destination = tmp_path / "normalized"
    with pytest.raises(UnicodeError):
        ingest_documents(source, destination)
    assert not destination.exists()


def test_ingest_can_publish_into_a_prepared_corpus(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    guide = raw / "guide.txt"
    guide.write_text("Turn off the power before replacing the motor.\n")
    labels = tmp_path / "cases.jsonl"
    labels.write_text("{}\n")

    ingest_documents(raw, tmp_path)

    assert (tmp_path / "documents/guide.txt.md").read_text() == guide.read_text()
    assert (tmp_path / "debug/manifest.json").is_file()
    assert labels.read_text() == "{}\n"
    with pytest.raises(FileExistsError):
        ingest_documents(raw, tmp_path)


def test_provenance_survives_cross_page_expansion(tmp_path):
    from rag_engine.engine.vector_store.data_chunking import chunk_documents

    docs = tmp_path / "docs"
    docs.mkdir()
    text = (
        "# Maintenance\n\n"
        + ("Disconnect power before work. " * 15)
        + ("Reconnect after inspection. " * 15)
    )
    (docs / "manual.pdf.md").write_text(text)
    midpoint = len(text) // 2
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "documents": {
                    "manual.pdf.md": {
                        "source": "manual.pdf",
                        "location": "manual.pdf",
                        "page_spans": [
                            {"start": 0, "end": midpoint, "page": 3},
                            {"start": midpoint, "end": len(text), "page": 4},
                        ],
                    }
                }
            }
        )
    )
    chunks = chunk_documents(
        docs,
        manifest_path=manifest,
        max_chunk_tokens=40,
        overlap_tokens=4,
        token_counter=lambda value: len(value.split()),
    )
    from rag_engine.engine.retrieve.locality import expand_local
    from rag_engine.engine.vector_store.database_metadata_model import SearchFilters

    for index, item in enumerate(chunks):
        assert item.chunk_id == f"manual.pdf.md#{index}"
        assert item.section == "Maintenance"
        assert item.text == text[item.start_offset : item.end_offset]
        assert item.token_count <= 40
        if item.start_offset < midpoint:
            assert item.end_offset <= midpoint
            assert item.metadata["source_pages"] == [3]
        else:
            assert item.metadata["source_pages"] == [4]

    result = expand_local(
        chunks[:1],
        {c.chunk_id: c for c in chunks}.get,
        lambda _: True,
        SearchFilters(),
        file_limit=1,
    )
    assert [c.chunk.metadata["source_pages"] for c in result] == [
        c.metadata["source_pages"] for c in chunks
    ]
    assert {page for c in result for page in c.chunk.metadata["source_pages"]} == {3, 4}


def test_benchmark_passes_only_the_question_to_retrieval():
    retrieve = Mock(return_value={"question": "What next?", "evidence": []})
    case = {
        "id": "case",
        "question": "What next?",
        "answerable": True,
        "answer": "Expected answer",
        "references": [{"source": "guide.pdf", "page": 9}],
    }
    result = _run_case(case, retrieve)
    retrieve.assert_called_once_with("What next?")
    assert result["gold_source_recall"] == 0
    assert result["gold_page_recall"] == 0


def test_correct_manual_without_correct_page_does_not_pass_page_coverage():
    coverage = reference_coverage(
        {"references": [{"source": "manual.pdf", "page": 9}]},
        [{"source": "manual.pdf", "pages": [1, 2]}],
    )
    assert coverage == {
        "gold_source_recall": 1.0,
        "gold_page_recall": 0.0,
        "gold_section_recall": None,
    }


def test_section_coverage_matches_only_labelled_sections_from_the_correct_file():
    coverage = reference_coverage(
        {"references": [{"source": "guide.html", "section": "speed_change"}]},
        [{"source": "other.html", "pages": [], "section": "2. Speed Change"}],
    )
    assert coverage["gold_section_recall"] == 0

    coverage = reference_coverage(
        {"references": [{"source": "guide.html", "section": "speed_change"}]},
        [
            {
                "source": "guide.html",
                "pages": [],
                "section": "Guide > 1. Starting | Guide > 2.1. Speed Change",
            }
        ],
    )
    assert coverage["gold_section_recall"] == 1


def test_packed_pages_follow_visible_text_after_index_round_trip(tmp_path):
    from rag_engine.engine.retrieve.evidence import to_stored
    from rag_engine.engine.retrieve.locality import expand_local
    from rag_engine.runtime.service import format_passages

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "manual.md").write_text("Alpha\n\nBravo")
    source = {
        "source": "manual.pdf",
        "location": "manual.pdf",
        "page_spans": [
            {"start": 0, "end": 5, "page": 1},
            {"start": 7, "end": 12, "page": 2},
        ],
    }
    (tmp_path / "manifest.json").write_text(
        json.dumps({"documents": {"manual.md": source}})
    )
    path = tmp_path / "index"
    create_database(Embedder(), docs, database_path=path)
    database = open_database(database_path=path)
    first = database.get_chunk_by_id("manual.md#0")
    second = database.get_chunk_by_id("manual.md#1")
    assert first.text == "Alpha"
    assert second.text == "Bravo"
    assert (second.start_offset, second.end_offset) == (7, 12)

    def pack(anchor, limit):
        return expand_local(
            [anchor],
            database.get_chunk_by_id,
            lambda items: sum(len(item.text) for item in items) <= limit,
            SearchFilters(),
            file_limit=None,
        )

    [excerpt] = pack(first, 3)
    assert excerpt.text == "Alp"
    passages = format_passages([excerpt])
    assert passages[0]["pages"] == [1]
    assert to_stored(excerpt)["metadata"]["source_pages"] == [1]
    case = {"references": [{"source": "manual.pdf", "page": 2}]}
    assert reference_coverage(case, passages)["gold_page_recall"] == 0
    assert [item["pages"] for item in format_passages(pack(first, 10))] == [[1], [2]]
    left = format_passages(pack(second, 8))
    assert left[1]["text"] == "pha"
    assert left[1]["pages"] == [1]


def test_chunks_cannot_span_multiple_pages():
    from rag_engine.engine.vector_store.database_metadata_model import Chunk
    from rag_engine.exceptions import SourceDocumentError

    with pytest.raises(SourceDocumentError, match="single page"):
        Chunk(
            "manual#0",
            [],
            "manual",
            ["manual"],
            "Guide",
            0,
            6,
            {"source_pages": [1, 2]},
            "abcdef",
            2,
        )


@pytest.mark.parametrize("second_start", [2, 5])
def test_invalid_page_spans_rejected_before_storage(tmp_path, second_start):
    from rag_engine.engine.vector_store.data_chunking import chunk_markdown_file

    path = tmp_path / "manual.md"
    path.write_text("abcdef")
    with pytest.raises(ValueError, match="page spans"):
        chunk_markdown_file(
            path,
            tmp_path,
            token_counter=len,
            page_spans=[
                {"page": 1, "start": 0, "end": 3},
                {"page": 2, "start": second_start, "end": 6},
            ],
        )
