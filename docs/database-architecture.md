# Database adapter and hybrid search

Keep the current Chroma and SQLite implementation for the retrieval experiment. Revisit the adapter boundary when adding a second backend or when supporting a dense-only deployment that should build just one index.

## Current design

| Component | Responsibility |
| --- | --- |
| `DatabaseAdapter.search(query, filters, limit)` | Shared method shape with backend-specific query, filter, and result types. |
| `ChunkSearch` | The retrieval-facing specialization of that interface. It takes an embedding and metadata filters and returns ranked `Chunk` objects. |
| `ChunkStore` | Extends `ChunkSearch` with upsert, delete, and lookup by ID. The backend registry uses this interface for building an index and `ChunkSearch` for opening one. This is a typing boundary. Both factories can return the same concrete adapter. |
| `ChromaDatabaseAdapter` | Owns the Chroma collection and coordinates the SQLite sidecar. Chroma holds the full chunk records, embeddings, and metadata. |
| `LexicalIndex` | Searches chunk text with SQLite FTS5 and BM25. It takes text and an optional set of allowed chunk IDs and returns ranked IDs. |

During indexing, the Chroma adapter writes the chunk records and updates the persistent FTS5 file for the collection. The sidecar uses a dirty marker to track interrupted paired writes. A dirty sidecar can serve lexical search from Chroma's stored text via the in-memory fallback. The next chunk write repairs the persistent index. A missing sidecar prevents hybrid search.

## Chunk storage (schema 2)

A [Chunk](../src/rag_storage/models.py) carries its ID, embedding, plain text, token count, typed provenance and user attributes. Provenance identifies the Markdown document, section, path and offsets, plus the original source and page when available. A tag list is an attribute such as `tags: ["power", "repair"]`.

Only the [Chroma adapter](../src/rag_storage/chroma.py) knows the physical field names.

| Chunk data | Chroma representation |
| --- | --- |
| ID, embedding and text | Native ID, embedding and document |
| Token count and provenance | Flat metadata keys such as `rag_token_count` and `rag_section` |
| User attributes | Flat metadata keys such as `attr_product` and `attr_tags` |

The two prefixes keep an attribute named `section` independent of the Markdown section. Public filters and CLI output keep their unprefixed names.

All inserts and replacements go through `upsert_chunks()`. Chroma merges metadata on native upsert, so the adapter looks up IDs only, deletes matching records and adds the entire batch under one lock. Both public operations share `_write_transaction()`. The private `_delete_chunks()` and `_insert_chunks()` methods write to Chroma and stage the corresponding FTS5 changes by ID. For a replacement, the new text supersedes the pending deletion before SQLite commits. The two Chroma writes are not atomic. If insertion fails after deletion, retry the batch or resume the interrupted index build. The FTS5 recovery path reads plain document text directly. Neither the embedding input nor the BM25 body includes extra attributes.

Schema 1 stored a JSON object in each document. Opening, syncing or resuming that format requires a fresh build in a new collection. The lifecycle and ingestion manifests remain JSON files.

## Offline lifecycle

[The index CLI](../SETUP.md#resume-or-update-an-offline-index) owns offline writes. One file lock per database directory serializes writers. A JSON manifest per Chroma collection tracks the document fingerprints, chunk counts and effective build settings. The separate ingestion manifest describes source provenance.

The indexer atomically publishes `BUILDING` before changing records. For replacements it first deletes all previous chunk IDs for each affected document, then clears the pending deletion list in the manifest. A crash before that checkpoint can repeat the deletes safely. This avoids leaving stale metadata and trailing chunks after a document shrinks.

Embedding proceeds sequentially in batches of 128. The checkpoint advances only after both Chroma and FTS5 accept the batch. The two stores and the JSON file do not share a transaction. If the process dies between writes, resume replays the uncommitted batch with deterministic IDs and the lexical dirty marker triggers repair. Resume checks source fingerprints, settings and the ordered chunk plan before writing.

Publication requires the planned IDs to match Chroma and the FTS5 rows, a clean lexical marker and a final check of the input fingerprints. Only `READY` collections can open for retrieval. The normal opener checks collection identity and count, and the runtime supplies the expected embedding model. Readers must reopen after sync. Raw adapter writes bypass these lifecycle guarantees and are reserved for storage internals and tests.

## Retrieval

During hybrid retrieval, the adapter searches both indexes, fuses the rankings with reciprocal rank fusion, and loads lexical-only hits from Chroma by chunk ID. Disabling hybrid search skips the lexical query. The current build still maintains both indexes.

See [the adapter and dispatch code](../src/rag_storage/base.py), [the backend registry](../src/rag_storage/backends.py), and [the Chroma implementation](../src/rag_storage/chroma.py).

## Why it differs from the original

Before hybrid retrieval, the backend registry already exposed two interfaces. Retrieval used `VectorSearch.similarity_search()`, and indexing used `VectorDatabaseAdapter` for search and full chunk storage. One Chroma object supplied the operations. A replacement backend could implement the vector search and storage methods, register its factories, and serve the same retrieval path.

The current design gives the dense and lexical searches a common `search()` method. The generic types let Chroma accept an embedding and return full chunks while SQLite accepts text and returns IDs. Putting coordination in the Chroma adapter lets the existing create and open paths manage both indexes for a collection and reuse the BM25 index across runs.

| Trade-off | Practical effect |
| --- | --- |
| Backend portability | A relational backend can implement the chunk contract and register its factories to serve dense retrieval. For hybrid parity, it also needs a way to supply lexical results and fuse them. Today, the implementation of that behavior lives in the Chroma adapter. |
| Shared interface | Both indexes use the same method shape. Switching between them still requires the caller to supply the right query and filters and interpret the different result types. |
| Capability discovery | `search_index()` looks for `hybrid_search()` and `search_with_scores()` at runtime. A backend offering only `search()` supplies a dense ranking with no Stage 1 scores, even when the request enables hybrid search. |
| Index maintenance | Persisting FTS5 avoids a corpus scan on the first hybrid query for newly built collections. Maintaining a second index adds indexing work, disk use, and recovery logic. |

## When to revisit

- **Return to the original boundary for dense-only retrieval.** Keep the backend registry and a chunk database contract for search, upsert, delete, and lookup. The `search()` name can stay. Whether retrieval needs a smaller search-only interface depends on whether there are search-only callers or backends.
- **Keep hybrid retrieval and make the storage backend replaceable.** Move rank fusion and lexical-hit lookup into the retrieval layer. Define the dense search, metadata filtering, and chunk lookup operations there explicitly. Have ingestion coordinate lexical index updates and recovery with the chunk store. Then Chroma and a relational backend can share the same hybrid retrieval path.

Before changing the boundary, use the same corpus and queries to verify metadata filtering, lexical-only hits, and dense fallback. Compare the Stage 1 and final rankings separately so a backend swap and a ranking change can be evaluated independently.
