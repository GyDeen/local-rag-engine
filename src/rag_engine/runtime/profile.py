"""Validated configuration shared by the CLI, HTTP server and evaluator."""

import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from rag_engine.settings import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_CROSS_ENCODER_MODEL,
    DEFAULT_DATABASE_BACKEND,
    DEFAULT_DATABASE_PATH,
    DEFAULT_DENSE_WEIGHT,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_FILE_LIMIT,
    DEFAULT_MAX_CHUNK_TOKENS,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OVERLAP_TOKENS,
    DEFAULT_RERANK_METADATA,
    DEFAULT_RERANKER,
    DEFAULT_RETRIEVAL,
    PROJECT_ROOT,
)

from .resources import RagRuntime

if TYPE_CHECKING:
    from .service import RagService

RESOURCE_FIELDS = frozenset(
    {
        "database_path",
        "database_backend",
        "collection",
        "embedding_model",
        "reranker",
        "cross_encoder_model",
        "rerank_metadata",
        "dense_weight",
        "file_limit",
    }
)


class IndexSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    docs_root: Path
    manifest: Path | None = None
    max_chunk_tokens: PositiveInt | None = DEFAULT_MAX_CHUNK_TOKENS
    overlap_tokens: NonNegativeInt = DEFAULT_OVERLAP_TOKENS


class RetrievalSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)
    database_path: Path = DEFAULT_DATABASE_PATH
    database_backend: str = Field(default=DEFAULT_DATABASE_BACKEND, min_length=1)
    collection: str = Field(default=DEFAULT_COLLECTION_NAME, min_length=1)
    embedding_model: str = Field(default=DEFAULT_EMBEDDING_MODEL, min_length=1)
    reranker: Literal["none", "cross_encoder", "llm"] = DEFAULT_RERANKER
    cross_encoder_model: str = Field(default=DEFAULT_CROSS_ENCODER_MODEL, min_length=1)
    rerank_metadata: Literal["none", "section", "manual", "both"] = (
        DEFAULT_RERANK_METADATA
    )
    dense_weight: float = Field(default=DEFAULT_DENSE_WEIGHT, ge=0, le=1)
    file_limit: PositiveInt = DEFAULT_FILE_LIMIT

    chunk_limit: PositiveInt = DEFAULT_RETRIEVAL["chunk_limit"]
    rerank_limit: PositiveInt = DEFAULT_RETRIEVAL["rerank_limit"]
    llm_chunk_limit: PositiveInt | None = DEFAULT_RETRIEVAL["llm_chunk_limit"]
    max_rounds: NonNegativeInt = DEFAULT_RETRIEVAL["max_rounds"]
    evidence_char_budget: PositiveInt | None = DEFAULT_RETRIEVAL["evidence_char_budget"]
    expansion_radius: NonNegativeInt | None = DEFAULT_RETRIEVAL["expansion_radius"]
    llm_pool_char_budget: PositiveInt = DEFAULT_RETRIEVAL["llm_pool_char_budget"]
    llm_pool_chunk_chars: PositiveInt = DEFAULT_RETRIEVAL["llm_pool_chunk_chars"]
    llm_supplement_limit: PositiveInt = DEFAULT_RETRIEVAL["llm_supplement_limit"]
    llm_max_candidates: PositiveInt = DEFAULT_RETRIEVAL["llm_max_candidates"]
    evidence_rank_limit: PositiveInt | None = DEFAULT_RETRIEVAL["evidence_rank_limit"]
    hybrid_search: bool = DEFAULT_RETRIEVAL["hybrid_search"]

    @model_validator(mode="after")
    def check_limits(self) -> Self:
        for key in ("chunk_limit", "llm_chunk_limit"):
            limit = getattr(self, key)
            if limit is not None and limit < self.file_limit:
                raise ValueError(f"{key} must be at least the configured file_limit")
        if self.llm_max_candidates < self.llm_supplement_limit:
            raise ValueError("llm_max_candidates must be at least llm_supplement_limit")
        return self


class GenerationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    model: str = Field(default=DEFAULT_OLLAMA_MODEL, min_length=1)
    host: str = Field(default=DEFAULT_OLLAMA_HOST, min_length=1)
    context_length: PositiveInt = DEFAULT_CONTEXT_LENGTH


class JudgeSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    model: str = DEFAULT_OLLAMA_MODEL
    provider: Literal["ollama", "openai", "openai-compatible"] = "ollama"
    base_url: str = DEFAULT_OLLAMA_HOST
    api: Literal["chat_completions", "responses"] = "chat_completions"
    api_key_env: str = "OPENAI_API_KEY"
    reasoning_effort: str | None = None
    max_output_tokens: PositiveInt = 8192
    timeout: PositiveFloat = 300


class EvaluationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    cases: Path = PROJECT_ROOT / "examples/questions.jsonl"
    judges: tuple[Literal["llm", "cosine"], ...] = Field(
        default=("llm", "cosine"), min_length=1
    )
    model: str = DEFAULT_EMBEDDING_MODEL
    k: PositiveInt = 5
    reference_answers: Path = PROJECT_ROOT / "examples/reference-answers.json"
    llm: JudgeSettings = JudgeSettings()


class BenchmarkSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    dataset: str = Field(min_length=1)
    cases: Path
    output: Path
    k: PositiveInt = 5
    metrics: tuple[
        Annotated[str, Field(pattern=r"^(Page@1|Recall@[1-9][0-9]*|MRR@[1-9][0-9]*)$")],
        ...,
    ] = ()
    seed: int = 42
    limit: PositiveInt | None = None
    retrieval_workers: PositiveInt = 1
    concurrent_requests: PositiveInt = 1
    pack_prompt: bool = False
    generate: bool = False
    cosine: bool = False

    @model_validator(mode="after")
    def check_generation(self) -> Self:
        if self.generate and (
            self.retrieval_workers != 1 or self.concurrent_requests != 1
        ):
            raise ValueError("Concurrent benchmarks require retrieval-only mode")
        if self.cosine and not self.generate:
            raise ValueError("cosine requires a generation model")
        return self


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    retrieval: RetrievalSettings
    index: IndexSettings | None = None
    generation: GenerationSettings = GenerationSettings()

    benchmark: BenchmarkSettings | None = None
    evaluation: EvaluationSettings | None = None

    @model_validator(mode="after")
    def check_batch(self) -> Self:
        if self.benchmark is None:
            return self
        if self.evaluation is not None:
            raise ValueError("Choose either benchmark or evaluation")
        if self.retrieval.reranker == "llm":
            raise ValueError("Benchmarks support none or cross_encoder reranking")
        if self.retrieval.evidence_char_budget is not None and (
            self.benchmark.generate or self.benchmark.pack_prompt
        ):
            raise ValueError("Choose either a character budget or a generation window")
        return self

    def build_service(self) -> "RagService":
        from .service import RagService

        caller = None
        if self.retrieval.reranker == "llm":
            from rag_engine.engine.rerank.llm_reranker.callers import (
                make_ollama_reranker,
            )

            caller = make_ollama_reranker(**self.generation.model_dump())
        runtime = RagRuntime.load(
            **self.retrieval.model_dump(include=RESOURCE_FIELDS), llm_caller=caller
        )
        return RagService(runtime, self.retrieval)


def load_config(path: Path, overrides: dict[str, dict] | None = None) -> Settings:
    """Apply explicit flags to the selected file before validating it once."""
    raw = path.read_bytes()
    if not overrides:
        return Settings.model_validate_json(raw, strict=True)
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Configuration must be a JSON object")
    for name, values in (overrides or {}).items():
        if not values or (name not in data and name != "generation"):
            continue
        section = data.setdefault(name, {})
        if not isinstance(section, dict):
            raise ValueError(f"{name} must be an object")
        section.update(values)
    return Settings.model_validate_json(json.dumps(data), strict=True)
