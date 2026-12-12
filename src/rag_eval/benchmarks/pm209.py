"""Prepare the official PM209 test pages and evaluator-only QA labels."""

import argparse
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from rag_engine.settings import PROJECT_ROOT


def prepare(archive: Path, destination: Path) -> tuple[int, int]:
    documents = destination / "documents"
    documents.mkdir(parents=True, exist_ok=True)
    cases = []
    seen = set()
    with ZipFile(archive) as release, release.open("PM209/data/test.jsonl") as rows:
        for line in rows:
            page = json.loads(line)
            image = PurePosixPath(page["image_filename"])
            page_id = page["id"]
            if Path(page_id).name != page_id:
                raise ValueError(f"Invalid release page ID: {page_id}")
            if page_id in seen:
                raise ValueError(f"Duplicate page identifier: {page_id}")
            seen.add(page_id)
            source = page_id + ".md"
            paragraphs = []
            for region in page["bounding_boxes"]:
                words = [word["word"] for word in region.get("ocr_info", [])]
                if words:
                    text = " ".join(words)
                    paragraphs.append(
                        f"## {text}" if region["structure"] == "Title" else text
                    )
            (documents / source).write_text("\n\n".join(paragraphs), encoding="utf-8")
            for index, qa in enumerate(page["qa_data"]):
                cases.append(
                    {
                        "id": f"{page_id}-q{index}",
                        "question": qa["question"]["text"],
                        "answer": qa["answer"]["text"],
                        "answerable": True,
                        "references": [{"source": source}],
                        "release_image": str(image),
                        "relevant_regions": qa["answer"]["relevant"],
                    }
                )
    (destination / "cases.jsonl").write_text(
        "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases),
        encoding="utf-8",
    )
    return len(seen), len(cases)


if __name__ == "__main__":
    root = PROJECT_ROOT / "data/raw/benchmarks/pm209"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=root / "PM209.zip")
    parser.add_argument("--destination", type=Path, default=root / "test")
    args = parser.parse_args()
    pages, cases = prepare(args.archive, args.destination)
    print(f"Prepared {pages} pages and {cases} questions")
