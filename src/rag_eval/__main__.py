"""Run benchmarks or judge answers with python -m rag_eval."""

from rag_common.errors import run_cli

from .cli import main

raise SystemExit(run_cli(main))
