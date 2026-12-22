"""Persisted collection identity, build settings and checkpoint state."""

import os
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt, ValidationError

from rag_common.exceptions import IndexingError

BATCH_SIZE = 128
SCHEMA_VERSION = 2


class BuildSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    embedding_model: str
    embedding_prompt: str
    cross_encoder_model: str | None
    max_chunk_tokens: PositiveInt
    overlap_tokens: NonNegativeInt
    batch_size: PositiveInt = BATCH_SIZE


class Document(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    fingerprint: str
    chunks: NonNegativeInt


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[SCHEMA_VERSION]
    collection_id: str
    settings: BuildSettings
    documents: dict[str, Document]
    status: Literal["BUILDING", "READY"]
    # Only present while building. Each replacement first removes the entire
    # old document, including stale metadata and trailing sequential IDs.
    remove: dict[str, NonNegativeInt] = {}
    changed: list[str] = []
    plan_digest: str = ""
    completed_chunks: NonNegativeInt = 0

    @property
    def total(self) -> int:
        return sum(d.chunks for d in self.documents.values())

    def ids(self) -> set[str]:
        return {
            f"{name}#{n}"
            for name, doc in self.documents.items()
            for n in range(doc.chunks)
        }

    def save(self, path: Path) -> None:
        # Temp file and destination must share a filesystem.
        out = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        tmp = Path(out.name)
        try:
            with out:
                out.write(self.model_dump_json().encode())
                out.flush()
                os.fsync(out.fileno())
            tmp.replace(path)
            if hasattr(os, "O_DIRECTORY"):
                fd = os.open(path.parent, os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path, collection_id: str, *, ready: bool = True):
        try:
            state = cls.model_validate_json(path.read_bytes())
        except ValidationError as exc:
            if any(error["loc"] == ("schema_version",) for error in exc.errors()):
                raise IndexingError(
                    "Incompatible index schema. Rebuild into a fresh collection."
                ) from exc
            raise IndexingError(
                "Invalid index manifest. Rebuild into a fresh collection."
            ) from exc
        except FileNotFoundError as exc:
            raise IndexingError(
                "Missing or invalid index manifest. Rebuild into a fresh collection."
            ) from exc
        if state.collection_id != collection_id:
            raise IndexingError("Index manifest belongs to a different collection")
        if ready and (
            state.status != "READY"
            or state.changed
            or state.remove
            or state.plan_digest
            or state.completed_chunks
        ):
            raise IndexingError("Incomplete index. Run the index CLI with --resume.")
        return state
