"""Size the rendered generation request, including space for the answer."""

import os
from collections.abc import Callable
from functools import lru_cache

from rag_engine.engine.llm.llm_callers import _without_thinking
from rag_engine.settings import PROJECT_ROOT


def answer_reserve(context_length: int) -> int:
    if context_length < 1:
        raise ValueError("context_length must be positive")
    return min(1024, max(1, context_length // 8))


@lru_cache(maxsize=8)
def _tokenizer(path: str):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(path)
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def prompt_fits(model: str, context_length: int, system: str) -> Callable[[str], bool]:
    """Count message content with the local tokenizer; allow for chat delimiters."""
    path = os.getenv("RAG_GENERATION_TOKENIZER")
    if not path and model.split(":")[0] == "qwen3":
        # The dense Qwen3 embedding and generation models share the base vocabulary.
        local = PROJECT_ROOT / "data/model-cache/qwen3-embedding-4b/tokenizer.json"
        if local.is_file():
            path = str(local)
    tokenizer = _tokenizer(path) if path else None

    def count(text: str) -> int:
        if tokenizer is None:
            # Conservative bound for byte-fallback tokenizers without a local vocab.
            return len(text.encode("utf-8"))
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    available = context_length - answer_reserve(context_length) - 32
    available -= count(_without_thinking(system))
    return lambda user: count(user) <= available
