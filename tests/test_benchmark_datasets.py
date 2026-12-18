import json
import sys
from math import log2
from pathlib import Path

import pytest

from rag_eval.benchmarks import prepare
from rag_eval.result_evaluation import source_metrics


def test_source_metrics_deduplicate_chunks_and_use_grades():
    row = {
        "references": [{"source": "a", "grade": 1}, {"source": "b", "grade": 2}],
        "application": {
            "ranked_chunks": [{"source": name} for name in ["x", "x", "a", "a", "b"]]
        },
    }
    scores = source_metrics(
        [row, dict(row, references=[])],
        ("Hit@1", "Hit@2", "SourceRecall@2", "SourceMRR@3", "nDCG@3"),
    )
    assert scores["Hit@1"] == {"mean": 0, "cases": 1}
    assert scores["Hit@2"]["mean"] == 1
    assert scores["SourceRecall@2"]["mean"] == 0.5
    assert scores["SourceMRR@3"]["mean"] == 0.5
    assert scores["nDCG@3"]["mean"] == pytest.approx(
        (1 / log2(3) + 3 / 2) / (3 + 1 / log2(3))
    )


def run_prepare(monkeypatch, data, dataset):
    monkeypatch.setattr(sys, "argv", ["prepare", dataset, "--data-root", str(data)])
    assert prepare.main() == 0
    output = data / "processed/benchmarks" / dataset
    cases = (output / "cases.jsonl").read_text().splitlines()
    return output, [json.loads(row) for row in cases]


def test_nfcorpus_labels_never_enter_documents(tmp_path, monkeypatch):
    raw = tmp_path / "raw/benchmarks/nfcorpus"
    (raw / "qrels").mkdir(parents=True)
    (raw / "corpus.jsonl").write_text(
        "\n".join(
            json.dumps({"_id": f"MED-{i}", "text": "Body", "title": "Paper"})
            for i in range(2)
        )
    )
    (raw / "queries.jsonl").write_text(
        json.dumps({"_id": "q", "text": "Private question"})
    )
    (raw / "qrels/test.tsv").write_text("query-id\tcorpus-id\tscore\nq\tMED-1\t2\n")
    output, cases = run_prepare(monkeypatch, tmp_path, "nfcorpus-test")
    assert cases == [
        {
            "id": "q",
            "question": "Private question",
            "references": [{"source": "MED-1.md", "grade": 2}],
        }
    ]
    docs = list((output / "documents").glob("*.md"))
    assert len(docs) == 2
    assert all(doc.read_text() == "Paper\n\nBody" for doc in docs)


def test_pm209_records_empty_release_questions(tmp_path, monkeypatch):
    raw = tmp_path / "raw/benchmarks/pm209/test"
    raw.mkdir(parents=True)
    (raw / "cases.jsonl").write_text(
        '{"id":"blank","question":" " }\n{"id":"ok","question":"How?"}'
    )
    output, cases = run_prepare(monkeypatch, tmp_path, "pm209-test")
    assert cases == [{"id": "ok", "question": "How?"}]
    assert json.loads((output / "empty-questions.json").read_text()) == ["blank"]


def test_techqa_dev_selects_questions_and_preserves_curated_documents(
    tmp_path, monkeypatch
):
    raw = tmp_path / "raw/benchmarks/techqa"
    raw.mkdir(parents=True)
    corpus = tmp_path / "processed/general-ingestion/techqa"
    (corpus / "documents").mkdir(parents=True)
    (corpus / "debug").mkdir()
    names = Path(prepare.__file__).with_name("techqa-496.txt").read_text().splitlines()
    documents = {name + ".md": {} for name in names}
    for filename in documents:
        (corpus / "documents" / filename).write_text(filename)
    (corpus / "debug/manifest.json").write_text(json.dumps({"documents": documents}))
    dev = {"id": "DEV_1", "question": "How?", "references": [{"source": names[0]}]}
    train = {
        "id": "TRAIN_1",
        "question": "Why?",
        "references": [{"source": "other.txt"}],
    }
    (raw / "cases.jsonl").write_text(json.dumps(train) + "\n" + json.dumps(dev))

    output, cases = run_prepare(monkeypatch, tmp_path, "techqa-dev")
    assert cases == [dev]
    curated = output / "curated"
    assert len(list((curated / "documents").iterdir())) == 496
    assert (
        json.loads((curated / "debug/manifest.json").read_text())["documents"]
        == documents
    )
