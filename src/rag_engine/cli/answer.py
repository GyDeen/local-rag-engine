"""Run structured answer generation for one development question.

Builds the index once with ``python -m rag_index --config configs/default.json``, then ask:

    PYTHONPATH=src python -m rag_engine.cli.answer --config configs/default.json "How do I restart the worker?"

Requires a local Ollama server with the default model pulled:

    ollama pull qwen3:4b
"""

import argparse
import hashlib
import json
import logging
import sys
import tempfile
from functools import partial
from pathlib import Path
from typing import Any

from rag_common.errors import run_cli
from rag_common.logging_config import configure_logging
from rag_common.model_arguments import (
    add_config_argument,
    add_model_arguments,
    add_retrieval_arguments,
    resolve_arguments,
)
from rag_common.settings import (
    PROJECT_ROOT,
)
from rag_engine.engine.llm.context import answer_reserve, prompt_fits
from rag_engine.engine.llm.evidence import normalise_chunks
from rag_engine.engine.llm.generation import build_ollama_final_answer, generate_answer
from rag_engine.engine.llm.llm_callers import call_ollama_llm
from rag_engine.engine.llm.prompts import SYSTEM_PROMPT, build_user_prompt
from rag_engine.engine.retrieve.evidence import to_stored
from rag_engine.runtime.service import build_service

DEFAULT_ANSWER_CACHE_DIR = PROJECT_ROOT / "data/answer_cache"
CACHE_FORMAT_VERSION = 2


def _file_versions(root: Path, pattern: str) -> list[tuple[str, int, int]]:
    """Collect file paths, modification times and sizes for cache invalidation."""

    if not root.is_dir():
        raise FileNotFoundError(f"Cache version source does not exist: {root}")
    versions = []
    for path in sorted(root.rglob(pattern)):
        if path.name.endswith((".lock", "-shm")):
            continue
        try:
            if path.is_file():
                stat = path.stat()
                versions.append(
                    (path.relative_to(root).as_posix(), stat.st_mtime_ns, stat.st_size)
                )
        except FileNotFoundError:
            # SQLite may checkpoint and remove its WAL between listing and stat.
            continue
    return versions


def _answer_cache_key(arguments: argparse.Namespace) -> str:
    """Include every CLI input and the corpus/code versions that can change an answer."""

    payload = {
        "format": CACHE_FORMAT_VERSION,
        "question": arguments.question,
        "index": _file_versions(arguments.settings.retrieval.database_path, "*"),
        "code": {
            package: _file_versions(
                Path(__file__).resolve().parents[2] / package, "*.py"
            )
            for package in ("rag_engine", "rag_common", "rag_storage")
        },
        "settings": {
            "retrieval": arguments.settings.retrieval.model_dump(mode="json"),
            "database_path": str(arguments.settings.retrieval.database_path.resolve()),
            "generation": arguments.settings.generation.model_dump(mode="json"),
        },
    }
    encoded = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_cached_answer(key: str) -> dict[str, Any] | None:
    try:
        record = json.loads(
            (DEFAULT_ANSWER_CACHE_DIR / f"{key}.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("key") != key:
        return None
    result = record.get("result")
    if not isinstance(result, dict) or not isinstance(result.get("answer"), dict):
        return None
    answer = result["answer"]
    summary = answer.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        return None
    for field in ("likely_causes", "resolution_steps"):
        items = answer.get(field)
        if not isinstance(items, list) or not items:
            return None
        if any(not isinstance(item, str) or not item.strip() for item in items):
            return None
    if not isinstance(result.get("retrieval"), dict):
        return None
    return result


def _save_cached_answer(key: str, result: dict[str, Any]) -> None:
    """Publish a completed answer atomically for future CLI processes."""

    DEFAULT_ANSWER_CACHE_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=DEFAULT_ANSWER_CACHE_DIR,
            prefix=f".{key}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump({"key": key, "result": result}, temporary, ensure_ascii=False)
        temporary_path.replace(DEFAULT_ANSWER_CACHE_DIR / f"{key}.json")
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Generate a structured answer for one question.",
    )
    parser.add_argument(
        "question", nargs="?", help="Question to submit to document retrieval."
    )
    parser.add_argument(
        "--model",
        help="Ollama model used for answering.",
    )
    parser.add_argument("--host", help="Ollama server address.")
    parser.add_argument("--context-length", type=int)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help=(
            "Skip the stored answer and regenerate. The fresh answer "
            "overwrites the same cache entry so later repeats reuse it."
        ),
    )
    add_config_argument(parser)
    batch = parser.add_argument_group("Batch evaluation only")
    batch.add_argument("--cases", type=Path)
    batch.add_argument("--case-ids", nargs="+")
    batch.add_argument("--input-results", type=Path, nargs="+")
    batch.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--database-backend",
        help="Registered vector database backend.",
    )
    parser.add_argument(
        "--database-path",
        type=Path,
        help="Path used by the selected vector database backend.",
    )
    parser.add_argument(
        "--collection",
        help="Vector collection or index name.",
    )
    add_model_arguments(parser)
    add_retrieval_arguments(parser)
    parser.add_argument(
        "--file-limit",
        "--limit",
        dest="file_limit",
        type=int,
        help="Maximum selected source files; multiple chunks per file are allowed.",
    )
    args = parser.parse_args(argv)
    if args.question is None:
        if args.fresh:
            parser.error("Batch evaluation requires --config and no --fresh")
        return resolve_arguments(parser, args)
    if args.cases or args.input_results or args.case_ids or args.output_dir:
        parser.error("Batch options cannot accompany a single question")
    return resolve_arguments(parser, args)


def main(argv: list[str] | None = None) -> int:
    """Retrieve evidence for one question and print the structured answer."""

    configure_logging()
    arguments = _parse_arguments(argv)
    if arguments.question is None:
        from rag_engine.cli.batch import answer_batch

        return answer_batch(arguments)
    cache_key = _answer_cache_key(arguments)
    if arguments.fresh:
        print(
            "Answer cache refresh requested; regenerating answer.",
            file=sys.stderr,
        )
    else:
        cached_answer = _load_cached_answer(cache_key)
        if cached_answer is not None:
            print(
                "Answer cache hit; reusing stored answer.",
                file=sys.stderr,
            )
            print(json.dumps(cached_answer, indent=2, ensure_ascii=False))
            return 0
        print("Answer cache miss; generating answer.", file=sys.stderr)

    service = build_service(arguments.settings)
    generation = arguments.settings.generation
    ollama_caller = partial(
        call_ollama_llm,
        model=generation.model,
        host=generation.host,
        context_length=generation.context_length,
        max_new_tokens=answer_reserve(generation.context_length),
    )
    final_answer_fn = build_ollama_final_answer(ollama_caller)

    fits = prompt_fits(generation.model, generation.context_length, SYSTEM_PROMPT)
    retrieval = service.retrieve_question(
        arguments.question,
        evidence_fits=lambda candidates: fits(
            build_user_prompt(
                arguments.question, normalise_chunks([to_stored(c) for c in candidates])
            )
        ),
    )
    result = generate_answer(
        question=arguments.question,
        retrieval=retrieval,
        final_answer_fn=final_answer_fn,
    )

    response = {"question": arguments.question, **result}
    try:
        _save_cached_answer(cache_key, response)
    except OSError as error:
        logging.getLogger("rag_engine.cli.answer").warning(
            "Could not write answer cache: %s", error, exc_info=True
        )
    print(json.dumps(response, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
