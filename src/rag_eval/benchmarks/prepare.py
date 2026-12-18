"""Prepare benchmark documents and evaluation cases from public or local datasets."""

import argparse
import csv
import json
import re
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
from zipfile import ZipFile

from rag_engine.cli.errors import run_cli

from .linuxcnc import LINUXCNC_CASES, LINUXCNC_DOCUMENTS

TECHQA_RELEASE = "0b5bbc84b7f07d6d09d063130e90b716d8d4a32a"
TECHQA_BASE = (
    f"https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval/resolve/{TECHQA_RELEASE}"
)
TECHMANUALQA_ARCHIVE = "https://zenodo.org/records/17410809/files/TechManualQA_700.zip"


def _download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=120) as response, path.open("wb") as output:
        shutil.copyfileobj(response, output)


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_sources(root: Path, sources: dict[str, str]) -> None:
    (root / "sources.json").write_text(
        json.dumps(sources, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _techqa(root: Path, scratch: Path) -> None:
    corpus = scratch / "corpus.zip"
    labels = scratch / "train.json"
    _download(f"{TECHQA_BASE}/corpus.zip", corpus)
    _download(f"{TECHQA_BASE}/train.json", labels)
    indexed = set()
    with ZipFile(corpus) as archive:
        for member in archive.infolist():
            source = PurePosixPath(member.filename)
            if source.suffix != ".txt":
                continue
            relative = source.name
            with (root / "documents" / relative).open("xb") as output:
                output.write(archive.read(member))
            indexed.add(relative)

    def cases() -> Iterator[dict]:
        for row in json.loads(labels.read_text(encoding="utf-8")):
            references = [
                {
                    "source": PurePosixPath(context["filename"]).name,
                }
                for context in row["contexts"]
            ]
            missing = {ref["source"] for ref in references} - indexed
            if missing:
                raise ValueError(
                    f"TechQA evidence missing from the corpus: {sorted(missing)}"
                )
            yield {
                "id": row["id"],
                "question": row["question"],
                "answerable": not row["is_impossible"],
                "answer": None if row["is_impossible"] else row["answer"],
                "references": references,
            }

    _write_jsonl(root / "cases.jsonl", cases())
    _write_sources(
        root,
        {
            name: f"https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval/tree/{TECHQA_RELEASE}"
            for name in sorted(indexed)
        },
    )


def _manuals(root: Path, scratch: Path, pdf_dir: Path) -> None:
    zip_path = scratch / "manual-qa.zip"
    _download(TECHMANUALQA_ARCHIVE, zip_path)
    with ZipFile(zip_path) as archive:
        with archive.open("TechManualQA_700/TechManualQA_700.jsonl") as source:
            labels = [json.loads(line) for line in source]

    manual_ids = {row["doc_id"] for row in labels}
    # Every supplied manual is eligible evidence, including distractors.
    pdfs = sorted(pdf for pdf in pdf_dir.iterdir() if pdf.suffix.lower() == ".pdf")
    if not pdfs:
        raise ValueError(
            f"No matching manuals in {pdf_dir}. Expected: {', '.join(sorted(manual_ids))}"
        )
    sources = {}
    for pdf in pdfs:
        shutil.copyfile(pdf, root / "documents" / pdf.name)
        sources[pdf.name] = str(pdf.resolve())

    def cases() -> Iterator[dict]:
        available = {pdf.name for pdf in pdfs}
        for row in labels:
            if row["doc_id"] not in available:
                continue
            answerable = row["category"] != "Unanswerable"
            references = []
            if answerable:
                page = int(row["gt_page_number"])
                references.append({"source": row["doc_id"], "page": page})
            yield {
                "id": row["question_id"],
                "question": row["question_text"],
                "document": row["doc_id"],
                "category": row["category"],
                "answerable": answerable,
                "answer": row["gt_answer_snippet"] if answerable else None,
                "required_steps": row["parsed_steps"] or [],
                "references": references,
            }

    _write_jsonl(root / "cases.jsonl", cases())
    _write_sources(root, sources)
    missing = sorted(manual_ids - {pdf.name for pdf in pdfs})
    if missing:
        print(f"TechManualQA imported {len(pdfs)} of {len(manual_ids)} manuals.")
        print(f"Remaining PDF filenames: {', '.join(missing)}")


def _linuxcnc(root: Path, scratch: Path) -> None:
    # Download whole documents. Labelled anchors never guide extraction.
    for relative, url in LINUXCNC_DOCUMENTS.items():
        _download(url, root / "documents" / relative)
    _write_jsonl(root / "cases.jsonl", LINUXCNC_CASES)
    _write_sources(root, LINUXCNC_DOCUMENTS)


def _techqa_dev(data: Path, destination: Path) -> list[dict]:
    """Use identical DEV questions for the full corpus and fixed 496-article corpus."""
    source = data / "raw/benchmarks/techqa/cases.jsonl"
    with source.open(encoding="utf-8") as rows:
        cases = [row for row in map(json.loads, rows) if row["id"].startswith("DEV_")]
    corpus = data / "processed/general-ingestion/techqa"
    manifest = json.loads((corpus / "debug/manifest.json").read_bytes())
    names = (
        Path(__file__)
        .with_name("techqa-496.txt")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    sources = set(names)
    if len(sources) != 496 or any(Path(name).name != name for name in names):
        raise ValueError("Expected 496 distinct TechQA article filenames")
    if any(
        ref["source"] not in sources for case in cases for ref in case["references"]
    ):
        raise ValueError("Missing DEV references in curated TechQA corpus")
    curated = destination / "curated"
    (curated / "documents").mkdir(parents=True)
    (curated / "debug").mkdir()
    subset = {}
    for name in names:
        filename = name + ".md"
        subset[filename] = manifest["documents"][filename]
        shutil.copyfile(
            corpus / "documents" / filename, curated / "documents" / filename
        )
    manifest["documents"] = subset
    (curated / "debug/manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return cases


def _pm209_test(data: Path, destination: Path) -> list[dict]:
    """Keep a record of release rows that cannot be submitted to retrieval."""
    source = data / "raw/benchmarks/pm209/test/cases.jsonl"
    cases, excluded = [], []
    with source.open(encoding="utf-8") as rows:
        for case in map(json.loads, rows):
            if case["question"].strip():
                cases.append(case)
            else:
                excluded.append(case["id"])
    (destination / "empty-questions.json").write_text(
        json.dumps(excluded), encoding="utf-8"
    )
    print(f"Excluded {len(excluded)} empty questions")
    return cases


def _nfcorpus_test(data: Path, destination: Path) -> list[dict]:
    """Index every NFCorpus document. Only the evaluator receives graded qrels."""
    root = data / "raw/benchmarks/nfcorpus"
    documents = destination / "documents"
    documents.mkdir()
    with (root / "corpus.jsonl").open(encoding="utf-8") as rows:
        for doc in map(json.loads, rows):
            identifier = doc["_id"]
            if not re.fullmatch(r"MED-[0-9]+", identifier):
                raise ValueError(f"Unexpected NFCorpus identifier {identifier!r}")
            text = f"{doc['title']}\n\n{doc['text']}".strip()
            with (documents / f"{identifier}.md").open("x", encoding="utf-8") as output:
                output.write(text)
    with (root / "queries.jsonl").open(encoding="utf-8") as rows:
        queries = {row["_id"]: row["text"] for row in map(json.loads, rows)}
    labels = defaultdict(list)
    with (root / "qrels/test.tsv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            source = row["corpus-id"] + ".md"
            if (
                not re.fullmatch(r"MED-[0-9]+\.md", source)
                or not (documents / source).is_file()
            ):
                raise ValueError(f"Unknown NFCorpus document {source!r}")
            grade = int(row["score"])
            if grade > 0:
                labels[row["query-id"]].append({"source": source, "grade": grade})
    return [
        {"id": key, "question": queries[key], "references": refs}
        for key, refs in labels.items()
    ]


LOCAL_DATASETS = {
    "techqa-dev": _techqa_dev,
    "pm209-test": _pm209_test,
    "nfcorpus-test": _nfcorpus_test,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", choices=("techqa", "techmanualqa", "linuxcnc", *LOCAL_DATASETS)
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--pdf-dir", type=Path, help="Directory of source PDFs for TechManualQA"
    )
    args = parser.parse_args()
    if args.dataset == "techmanualqa" and (
        not args.pdf_dir or not args.pdf_dir.is_dir()
    ):
        parser.error("TechManualQA requires --pdf-dir pointing to the source PDFs")
    local = LOCAL_DATASETS.get(args.dataset)
    if args.output is None:
        args.output = args.data_root / (
            "processed/benchmarks" if local else "raw/benchmarks"
        )
    destination = args.output / args.dataset
    if destination.exists():
        parser.error(
            f"{destination} already exists. Choose another --output directory."
        )

    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as working:
        scratch = Path(working)
        root = scratch / "dataset"
        if local:
            root.mkdir()
            cases = local(args.data_root, root)
            if not cases:
                raise ValueError(f"No cases for {args.dataset}")
            _write_jsonl(root / "cases.jsonl", cases)
            root.rename(destination)
            print(f"Prepared {len(cases):,} cases in {destination}")
            return 0
        (root / "documents").mkdir(parents=True)
        if args.dataset == "techqa":
            _techqa(root, scratch)
        elif args.dataset == "techmanualqa":
            _manuals(root, scratch, args.pdf_dir)
        else:
            _linuxcnc(root, scratch)
        root.rename(destination)

    with (destination / "cases.jsonl").open(encoding="utf-8") as labels:
        cases = sum(1 for _ in labels)
    documents = len(
        json.loads((destination / "sources.json").read_text(encoding="utf-8"))
    )
    print(f"Prepared {documents:,} raw documents and {cases:,} cases in {destination}")

    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
