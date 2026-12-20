import json
from pathlib import Path
from typing import Literal, get_args

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs/default.json"
# Library callers and partial profiles share the checked-in baseline.
_BASE = json.loads(DEFAULT_CONFIG_PATH.read_bytes())
_INDEX = _BASE["index"]
DEFAULT_RETRIEVAL = _BASE["retrieval"]
DEFAULT_DOCS_ROOT = PROJECT_ROOT / _INDEX["docs_root"]
DEFAULT_MAX_CHUNK_TOKENS = _INDEX["max_chunk_tokens"]
DEFAULT_OVERLAP_TOKENS = _INDEX["overlap_tokens"]
DEFAULT_EMBEDDING_MODEL = DEFAULT_RETRIEVAL["embedding_model"]
DEFAULT_RERANKER = DEFAULT_RETRIEVAL["reranker"]
DEFAULT_CROSS_ENCODER_MODEL = DEFAULT_RETRIEVAL["cross_encoder_model"]
DEFAULT_DENSE_WEIGHT = DEFAULT_RETRIEVAL["dense_weight"]
DEFAULT_RERANK_LIMIT = DEFAULT_RETRIEVAL["rerank_limit"]
RerankMetadata = Literal["none", "section", "manual", "both"]
RERANK_METADATA_MODES = get_args(RerankMetadata)
DEFAULT_RERANK_METADATA: RerankMetadata = DEFAULT_RETRIEVAL["rerank_metadata"]
DEFAULT_CHUNK_LIMIT = DEFAULT_RETRIEVAL["chunk_limit"]
DEFAULT_HYBRID_SEARCH = DEFAULT_RETRIEVAL["hybrid_search"]


# Generation defaults; environment variables can override deployment settings.
DEFAULT_OLLAMA_MODEL = _BASE["generation"]["model"]
DEFAULT_OLLAMA_HOST = _BASE["generation"]["host"]
DEFAULT_CONTEXT_LENGTH = _BASE["generation"]["context_length"]
DEFAULT_OLLAMA_TIMEOUT = 300
DEFAULT_GENERATION_CONCURRENCY = 1
DEFAULT_GENERATION_QUEUE_SIZE = 32

DEFAULT_RETRIEVAL_CONCURRENCY = 1
DEFAULT_RETRIEVAL_QUEUE_SIZE = 32

DEFAULT_DATABASE_BACKEND = DEFAULT_RETRIEVAL["database_backend"]
DEFAULT_DATABASE_PATH = Path(DEFAULT_RETRIEVAL["database_path"])
DEFAULT_COLLECTION_NAME = DEFAULT_RETRIEVAL["collection"]


def validate_dense_weight(value: float) -> None:
    """Validate the hybrid Stage 1 score weight for cross-encoder reranking."""
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("dense_weight must be a number between 0 and 1")


def validate_rerank_limit(value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError("rerank_limit must be a positive integer")


def validate_evidence_rank_limit(value: int | None) -> None:
    """An unset cutoff uses the default anchor count."""
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError("evidence_rank_limit must be a positive integer or None")


# Evidence selection strategies accepted by retrieval.
Reranker = Literal["none", "cross_encoder"]
RERANKERS = get_args(Reranker)

# More files reduced retrieval quality in the evidence-budget experiment.
DEFAULT_FILE_LIMIT = DEFAULT_RETRIEVAL["file_limit"]

DEFAULT_EVIDENCE_ANCHORS = DEFAULT_RETRIEVAL["evidence_rank_limit"]
DEFAULT_EXPANSION_RADIUS = 1


def validate_expansion_radius(radius: int | None) -> None:
    if radius is not None and (type(radius) is not int or radius < 0):
        raise ValueError("expansion_radius must be a nonnegative integer or None")
