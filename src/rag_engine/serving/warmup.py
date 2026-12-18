"""Exercise retrieval before accepting traffic or measuring latency."""

from collections.abc import Awaitable, Callable

WARMUP_QUERIES = (
    "How do I reset the device?",
    "What should I check if the connection keeps dropping after a restart?",
)


async def warmup_retrieval(retrieve: Callable[[str], Awaitable[object]]) -> int:
    """Use fixed inputs independent of evaluation cases, even with a single worker."""
    for question in WARMUP_QUERIES:
        await retrieve(question)
    return len(WARMUP_QUERIES)
