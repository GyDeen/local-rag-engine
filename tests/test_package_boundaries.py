"""Protect package direction and executable entry points after reorganization."""

import ast
import os
import subprocess
import sys
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"


def _imported_modules(path: Path) -> Iterator[str]:
    package = ".".join(path.relative_to(SOURCE_ROOT).parts[:-1])
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (name.name for name in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = resolve_name("." * node.level + module, package)
            yield module
            yield from (f"{module}.{name.name}" for name in node.names)


@pytest.mark.parametrize("layer", ["engine", "runtime"])
def test_engine_and_runtime_do_not_depend_on_application_adapters(layer):
    forbidden = (
        "rag_engine.serving",
        "rag_engine.cli",
        "fastapi",
        "starlette",
        "uvicorn",
    )
    if layer == "engine":
        forbidden += ("rag_engine.runtime",)
    for path in (SOURCE_ROOT / "rag_engine" / layer).rglob("*.py"):
        for module in _imported_modules(path):
            assert not any(
                module == prefix or module.startswith(prefix + ".")
                for prefix in forbidden
            ), f"{path.relative_to(SOURCE_ROOT)} imports forbidden dependency {module}"


def test_only_batch_cli_can_import_offline_evaluation():
    for path in (SOURCE_ROOT / "rag_engine").rglob("*.py"):
        if path == SOURCE_ROOT / "rag_engine/cli/batch.py":
            continue
        for module in _imported_modules(path):
            assert (
                module.partition(".")[0] != "rag_eval"
            ), f"{path.relative_to(SOURCE_ROOT)} imports offline evaluation: {module}"


@pytest.mark.parametrize(
    "module",
    [
        "rag_engine.cli",
        "rag_index",
        "rag_engine.cli.retrieve",
        "rag_engine.cli.answer",
        "rag_index.ingestion",
        "rag_eval.benchmarks.prepare",
    ],
)
def test_cli_entry_points_provide_help_without_http_or_model_startup(module):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import runpy
import sys

sys.argv = [sys.argv[1], '--help']
try:
    runpy.run_module(sys.argv[0], run_name='__main__')
except SystemExit as error:
    assert error.code == 0
if sys.argv[0] in ('rag_index', 'rag_index.ingestion'):
    assert 'rag_engine' not in sys.modules
if sys.argv[0].startswith('rag_engine.'):
    assert 'rag_index' not in sys.modules
assert 'fastapi' not in sys.modules
assert 'sentence_transformers' not in sys.modules
assert 'chromadb' not in sys.modules
""",
            module,
        ],
        env={**os.environ, "PYTHONPATH": str(SOURCE_ROOT)},
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


@pytest.mark.parametrize(
    ("package", "allowed"),
    [
        ("rag_common", set()),
        ("rag_storage", {"rag_common"}),
        ("rag_index", {"rag_common", "rag_storage"}),
        ("rag_engine", {"rag_common", "rag_storage", "rag_eval"}),
    ],
)
def test_indexing_and_query_dependencies(package, allowed):
    for path in (SOURCE_ROOT / package).rglob("*.py"):
        for module in _imported_modules(path):
            dependency = module.partition(".")[0]
            if dependency.startswith("rag_") and dependency != package:
                assert dependency in allowed, f"{path} imports {module}"
