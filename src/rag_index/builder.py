from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from filelock import FileLock

from rag_common.exceptions import IndexingError
from rag_common.logging_config import log_operation
from rag_common.settings import (
    DEFAULT_DATABASE_BACKEND,
    DEFAULT_DATABASE_PATH,
    DEFAULT_DOCS_ROOT,
    DEFAULT_MAX_CHUNK_TOKENS,
    DEFAULT_OVERLAP_TOKENS,
)
from rag_index.chunking import (
    TokenCounter,
    chunk_documents,
)
from rag_index.embedding import embed_and_store_chunks
from rag_index.lifecycle import build_manifest, fingerprints, plan_update
from rag_index.metadata_extraction import MetadataFieldRule
from rag_storage.backends import get_database_backend
from rag_storage.manifest import BuildSettings, Manifest
from rag_storage.models import AttributeValue

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


Tokenizer = Callable[..., Mapping[str, Any]]


def _count_tokens(tokenizer: Tokenizer, *texts: str) -> int:
    input_ids = tokenizer(*texts, add_special_tokens=True, truncation=False)[
        "input_ids"
    ]
    # Tolerate a one-item batch in addition to a flat list.
    if input_ids and isinstance(input_ids[0], list):
        input_ids = input_ids[0]
    return len(input_ids)


def _embedder_token_counter(embedder: "SentenceTransformer") -> TokenCounter:
    """Return an exact, non-truncating counter for the embedder's input path."""
    tokenizer = getattr(embedder, "tokenizer", None)
    if tokenizer is None or not callable(tokenizer):
        raise ValueError(
            "Token-budgeted indexing requires an embedder with a callable tokenizer"
        )
    default_prompt_name = getattr(embedder, "default_prompt_name", None)
    prompt = ""
    if default_prompt_name is not None:
        prompts = getattr(embedder, "prompts", None)
        if not isinstance(prompts, Mapping) or default_prompt_name not in prompts:
            raise ValueError(
                "Embedder default_prompt_name is not present in its prompts mapping"
            )
        prompt = prompts[default_prompt_name]

    return lambda text: _count_tokens(tokenizer, f"{prompt}{text}")


def _cross_encoder_budget(model_name: str) -> tuple[int, TokenCounter]:
    """Load tokenizer and window configuration without loading model weights."""
    from transformers import AutoConfig, AutoTokenizer
    from transformers.tokenization_utils_base import LARGE_INTEGER

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    config = AutoConfig.from_pretrained(model_name)
    limits = [
        limit
        for limit in (
            tokenizer.model_max_length,
            getattr(config, "max_position_embeddings", None),
        )
        if type(limit) is int and 0 < limit < LARGE_INTEGER
    ]
    if not limits:
        raise ValueError(f"Cross-encoder {model_name!r} must define an input window")
    # An empty query keeps the pair's special tokens in the passage budget.
    return min(limits), lambda text: _count_tokens(tokenizer, "", text)


class IndexBuilder:
    """Configure once and read the current corpus and index on each operation."""

    def __init__(
        self,
        embedder: "SentenceTransformer",
        docs_root: str | Path = DEFAULT_DOCS_ROOT,
        *,
        metadata_by_document: Mapping[str, Mapping[str, AttributeValue]] | None = None,
        backend: str = DEFAULT_DATABASE_BACKEND,
        manifest_path: str | Path | None = None,
        metadata_fields: Mapping[str, MetadataFieldRule] | None = None,
        max_chunk_tokens: int | None = None,
        overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
        cross_encoder_model: str | None = None,
        embedding_model: str | None = None,
        **settings: Any,
    ) -> None:
        """Resolve shared input, model and storage settings before taking the lock."""
        invalid = settings.keys() & {"sync", "resume", "prune"}
        if invalid:
            raise TypeError(f"Unexpected lifecycle options: {sorted(invalid)}")

        docs_path = Path(docs_root).resolve()
        if not docs_path.is_dir():
            raise FileNotFoundError(
                f"Documentation directory does not exist: {docs_path}"
            )
        effective_max = getattr(embedder, "max_seq_length", None)
        if type(effective_max) is not int or effective_max < 1:
            raise ValueError("Embedder must expose a positive integer max_seq_length")
        embedder_counter = _embedder_token_counter(embedder)
        token_counter = embedder_counter
        if cross_encoder_model is not None:
            cross_encoder_limit, count_passage = _cross_encoder_budget(
                cross_encoder_model
            )
            effective_max = min(effective_max, cross_encoder_limit)

            def count_for_both_models(text: str) -> int:
                return max(embedder_counter(text), count_passage(text))

            token_counter = count_for_both_models

        if max_chunk_tokens is None:
            max_chunk_tokens = min(DEFAULT_MAX_CHUNK_TOKENS, effective_max)
        if (
            type(max_chunk_tokens) is not int
            or not 1 <= max_chunk_tokens <= effective_max
        ):
            raise ValueError(
                f"max_chunk_tokens must be between 1 and the model input limit ({effective_max})"
            )

        self.docs_root = docs_path
        self.manifest_path = Path(manifest_path) if manifest_path is not None else None
        self.metadata_by_document = metadata_by_document
        self.metadata_fields = metadata_fields
        self.embedder = embedder
        self.embedder_counter = embedder_counter
        self.token_counter = token_counter
        self.factory = get_database_backend(backend)
        self.settings = settings
        self.path = Path(settings.get("database_path", DEFAULT_DATABASE_PATH))
        model = embedding_model or getattr(embedder.tokenizer, "name_or_path", None)
        prompt_name = getattr(embedder, "default_prompt_name", None)
        self.config = BuildSettings(
            embedding_model=(
                model
                if isinstance(model, str) and model
                else type(embedder).__qualname__
            ),
            embedding_prompt=(
                embedder.prompts[prompt_name] if prompt_name is not None else ""
            ),
            cross_encoder_model=cross_encoder_model,
            max_chunk_tokens=max_chunk_tokens,
            overlap_tokens=overlap_tokens,
        )
        if self.config.overlap_tokens >= self.config.max_chunk_tokens:
            raise ValueError("overlap_tokens must be smaller than max_chunk_tokens")

    @log_operation("Index construction")
    def create(self) -> int:
        """Build a fresh collection and return its chunk count."""
        if self.factory.open_writer is None:
            chunks = self._chunks(self._scan())
            embed_and_store_chunks(
                chunks,
                self.embedder,
                self.factory.create(**self.settings),
                token_counter=self.embedder_counter,
                max_chunk_tokens=self.config.max_chunk_tokens,
            )
            return len(chunks)

        if not any(self.docs_root.rglob("*.md")):
            raise ValueError(f"No documentation chunks found in {self.docs_root}")
        self.path.mkdir(parents=True, exist_ok=True)
        with self._writer_lock():
            inputs = self._scan()
            changed = list(inputs)
            chunks = self._chunks(changed)
            db = self.factory.create(**self.settings)
            plan = build_manifest(
                db.collection_id, self.config, inputs, {}, changed, {}, chunks
            )
            plan.save(db.manifest_path)
            return self._execute(db, plan, chunks, inputs)

    @log_operation("Index synchronization")
    def sync(self, *, prune: bool = False) -> int:
        """Update changed documents and optionally prune missing documents."""
        with self._writer_lock():
            db, state = self._open(ready=True)
            inputs = self._scan()
            changed, remove = plan_update(state.documents, inputs, prune)
            db.verify_ids(state.ids())
            if not changed and not remove:
                return state.total
            chunks = self._chunks(changed)
            plan = build_manifest(
                db.collection_id,
                self.config,
                inputs,
                state.documents,
                changed,
                remove,
                chunks,
            )
            plan.save(db.manifest_path)
            return self._execute(db, plan, chunks, inputs)

    @log_operation("Index recovery")
    def resume(self) -> int:
        """Continue an interrupted build or sync from its saved checkpoint."""
        with self._writer_lock():
            db, state = self._open(ready=False)
            if state.status != "BUILDING":
                raise IndexingError("Index already READY. Use --sync to apply changes.")
            inputs = self._scan()
            if inputs != {name: d.fingerprint for name, d in state.documents.items()}:
                raise IndexingError(
                    "Cannot resume with changed inputs. Restore the source snapshot or rebuild."
                )
            chunks = self._chunks(state.changed)
            plan = build_manifest(
                db.collection_id,
                self.config,
                inputs,
                state.documents,
                state.changed,
                state.remove,
                chunks,
            )
            size = self.config.batch_size
            if (
                plan.plan_digest != state.plan_digest
                or plan.documents != state.documents
                or state.completed_chunks > len(chunks)
                or (
                    state.completed_chunks != len(chunks)
                    and state.completed_chunks % size
                )
                or (state.remove and state.completed_chunks)
            ):
                raise IndexingError("Cannot resume a different chunk plan")
            return self._execute(db, state, chunks, inputs)

    def _execute(self, db, plan: Manifest, chunks, inputs) -> int:
        """Apply a persisted plan under the writer lock and publish after verification."""
        size = self.config.batch_size
        # Until the first embedding batch commits, replaying deletes is safe.
        if plan.remove:
            obsolete = [
                f"{name}#{i}" for name, n in plan.remove.items() for i in range(n)
            ]
            for start in range(0, len(obsolete), size):
                db.delete_chunks(obsolete[start : start + size])
            plan.remove = {}
            plan.save(db.manifest_path)

        def commit(end):
            plan.completed_chunks = end
            plan.save(db.manifest_path)

        embed_and_store_chunks(
            chunks,
            embedder=self.embedder,
            token_counter=self.embedder_counter,
            max_chunk_tokens=self.config.max_chunk_tokens,
            database=db,
            batch_size=size,
            start_at=plan.completed_chunks,
            checkpoint=commit,
        )
        db.verify_ids(plan.ids())
        if self._scan() != inputs:
            raise IndexingError(
                "Source documents changed during indexing. Restore inputs and resume or rebuild."
            )
        plan.changed = []
        plan.plan_digest = ""
        plan.completed_chunks = 0
        plan.status = "READY"
        plan.save(db.manifest_path)
        return plan.total

    def _writer_lock(self):
        if self.factory.open_writer is None:
            raise IndexingError("This backend does not support incremental indexing")
        if not self.path.is_dir():
            raise FileNotFoundError(f"No index at {self.path}")
        return FileLock(str(self.path / ".index-writer.lock"), timeout=0)

    def _open(self, *, ready: bool):
        db = self.factory.open_writer(**self.settings)
        state = Manifest.load(db.manifest_path, db.collection_id, ready=ready)
        if state.settings != self.config:
            raise IndexingError(
                "Index build settings changed. Restore the original configuration or rebuild."
            )
        return db, state

    def _provenance(self) -> Path | None:
        if self.manifest_path is not None:
            return self.manifest_path
        root = self.docs_root.parent
        for path in (root / "debug" / "manifest.json", root / "manifest.json"):
            if path.is_file():
                return path
        return None

    def _scan(self) -> dict[str, str]:
        inputs = fingerprints(
            self.docs_root,
            self._provenance(),
            self.metadata_by_document,
            self.metadata_fields,
        )
        if not inputs:
            raise ValueError(f"No documentation chunks found in {self.docs_root}")
        return inputs

    def _chunks(self, changed):
        if not changed:
            return []
        chunks = chunk_documents(
            docs_root=self.docs_root,
            manifest_path=self._provenance(),
            metadata_by_document=self.metadata_by_document,
            metadata_fields=self.metadata_fields,
            max_chunk_tokens=self.config.max_chunk_tokens,
            token_counter=self.token_counter,
            overlap_tokens=self.config.overlap_tokens,
            include_documents=set(changed),
        )
        if set(changed) != {c.provenance.document_id for c in chunks}:
            raise IndexingError(
                "A changed document produced no chunks. Check the source before replacing it."
            )
        return chunks
