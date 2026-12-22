# Offline indexing

`rag_index` turns a directory of Markdown documents and optional provenance into a searchable collection. It owns chunking, metadata extraction, embedding, update planning and recovery. The [Python API](builder.py) exposes three operations. Each returns the total chunk count after success.

Configure the builder once. Each operation reads the current documents and collection state.

```python
from rag_index.builder import IndexBuilder

builder = IndexBuilder(embedder, docs_root, database_path="data/index")
builder.create()
# After editing the source documents
builder.sync()
```

| Python call | CLI flags | Required collection state |
|---|---|---|
| `builder.create()` | None | New collection |
| `builder.sync(prune=False)` | `--sync`, optionally `--prune` | `READY` |
| `builder.resume()` | `--resume` | `BUILDING` |

Use `builder.resume()` only after an interrupted build or sync. It reuses the saved removal plan, including any pruning. Pass shared options such as `collection_name`, `embedding_model` and `max_chunk_tokens` to the constructor.

For raw documents, run [ingestion](ingestion/) first with `python -m rag_index.ingestion /path/to/documents --output /path/to/corpus`. It writes Markdown under `documents/` and provenance to `debug/manifest.json`. You can reuse that output across index builds or skip conversion when you already have Markdown.

Run from the repository root with the [project environment](../../SETUP.md) active. Choose one command for the current state of the collection.

```sh
export PYTHONPATH=src
profile=configs/default.json

# Create a fresh collection
python -m rag_index --config "$profile"

# Continue an interrupted build or update
python -m rag_index --config "$profile" --resume

# Add new documents and replace changed ones
python -m rag_index --config "$profile" --sync

# Also remove documents missing from the source directory
python -m rag_index --config "$profile" --sync --prune
```

**Stop readers before writing and reopen them after the collection is ready.** If a manual shrinks from ten chunks to six, sync removes all ten old chunks before writing the six replacements. A reader that was already open could observe an intermediate result. New readers reject a collection marked `BUILDING`.

## Recovery and limits

- A writer lock covers one database directory. Updates happen in place. There is no version history, automatic rollback or live switchover. Use a separate collection for a rebuild if you need to retain the previous one.
- The indexer checkpoints sequential batches of 128 chunks after both Chroma and SQLite FTS5 accept the writes. Resume regenerates and checks the chunk plan, skips completed embedding batches and retries from the first unconfirmed batch. It requires the original inputs and build settings. The stores and checkpoint have no shared transaction.
- Sync scans and fingerprints the full Markdown tree. Only new or changed documents are chunked and embedded. Metadata changes also trigger replacement. Relative paths identify documents, so a rename counts as a removal and an addition. Missing files abort sync unless you explicitly pass `--prune`. An empty source tree is rejected.
- Model identity uses the configured model name. If weights change under the same name, rebuild into a fresh collection. Schema 1 collections and collections without a valid lifecycle manifest require a fresh build. [Schema 2](../../docs/database-architecture.md#chunk-storage-schema-2) stores plain text, provenance and user attributes separately.
- The built-in Chroma backend implements recovery and sync. A custom backend registered with only create and open operations supports fresh builds. Raw adapter writes bypass the lifecycle checks.

## Package boundary

This is a top-level Python package in the same repository and environment as the query engine. It shares configuration and logging through [rag_common](../rag_common/) and the persisted format and adapters through [rag_storage](../rag_storage/). It has no independent distribution or dependency lockfile.

Follow the build flow in [builder.py](builder.py). [lifecycle.py](lifecycle.py) computes fingerprints, update plans and manifests. Changes to the persisted format belong in [manifest.py](../rag_storage/manifest.py) because both readers and writers must understand it. See the [storage design](../../docs/database-architecture.md) for publication checks and recovery details.
