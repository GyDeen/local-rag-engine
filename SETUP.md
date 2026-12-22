# FastAPI service setup

For labelled public corpus experiments, use the [benchmark setup](docs/benchmarks.md).

Run commands from the repository root. Use Python 3.14 as specified in
`.python-version`. Docker setups also require Docker and Compose.

## Select a configuration

The index and benchmark commands require a JSON profile. For the demo index
and HTTP service, pass `--config configs/default.json` to the indexer or set
the path once in your shell.

```bash
export RAG_CONFIG=configs/default.json
```

An explicit `--config` selects a different file for one command. Individual
flags override fields in that file. The CLI ignores per-setting retrieval
environment variables. If neither selector is present, the CLI shows usage
and exits before loading models. Paths in the file are relative to the working
directory. Run from the repository root.

[Default profile](configs/default.json) contains the bundled demo settings.
The [benchmark configurations](docs/benchmarks.md#run-an-experiment-from-one-json-file)
cover LinuxCNC, TechManualQA and its subsets, TechQA, PM209 and NFCorpus.
Use the [HTTP API](#try-a-request) for individual questions.

## Local Python

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements/requirements-dev.txt
```

Start Ollama separately if it is not already running, then prepare its model.
For an evidence-only quick start, see [Retrieval-only service](#retrieval-only-service).

```bash
ollama serve
```

In another terminal with the environment activated:

```bash
ollama pull qwen3:4b
PYTHONPATH=src python -m rag_index --config configs/default.json
PYTHONPATH=src python -m uvicorn rag_engine.serving.app:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

Indexing also downloads the embedding model when it is not cached. Runtime
startup loads the configured models and runs two fixed retrieval queries through
the worker pool before logging `Service ready`. Warmup discards the results and
does not generate answers. A retrieval error aborts startup and closes the pools.

Press Ctrl+C to stop the HTTP app. Stop a separately launched Ollama process
in its own terminal when finished.

## Serve your own documents

Choose a fresh output directory for the converted documents and index. See
[document ingestion](docs/ingestion.md) for supported formats and output files.

```bash
python -m pip install -r requirements/requirements-ingestion.txt -r requirements/requirements-service.txt
export PYTHONPATH=src

corpus=data/processed/my-corpus
embedding=sentence-transformers/all-MiniLM-L6-v2
python -m rag_index.ingestion /path/to/documents --output "$corpus"
python -m rag_index --config configs/default.json --docs-root "$corpus/documents" \
  --database-path "$corpus/index" --collection my-documents \
  --embedding-model "$embedding" --max-chunk-tokens 256

RAG_CONFIG= RAG_DATABASE_PATH="$corpus/index" \
RAG_COLLECTION=my-documents RAG_EMBEDDING_MODEL="$embedding" \
RAG_RETRIEVAL_ONLY=1 python -m uvicorn rag_engine.serving.app:create_app --factory
```

Open [Swagger UI](http://127.0.0.1:8000/docs) or send a request from another terminal.

```bash
curl -X POST http://127.0.0.1:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What should I check before replacing the motor?"}'
```

For cited answers, start Ollama with the configured `OLLAMA_MODEL` and start the
service with `RAG_RETRIEVAL_ONLY=0`. Send `"generate": false` to `/api/v1/ask` for
evidence only. `/api/v1/retrieve` accepts the same request and always returns
evidence only. Set `retrieval.reranker` to `none` to keep Stage 1 order or
`cross_encoder` to rerank the shortlist. Both modes work without Ollama when
generation is disabled.

## Retrieval profiles

Use the [same JSON profile](docs/benchmarks.md#run-an-experiment-from-one-json-file)
with the index and benchmark commands via `--config`. For a retrieval
benchmark, run
`PYTHONPATH=src python -m rag_eval --config configs/techmanualqa.json`
after building the index. To change one setting for a single run, append a
flag such as `--rerank-limit 10` and choose a new report with `--output`.
Explicit CLI settings take priority over JSON fields. Missing fields use
the baseline in [default.json](configs/default.json). The profile on disk stays unchanged.

For HTTP startup set `RAG_CONFIG` and restart the service. This selects
the retrieval and generation settings from the file. For Docker, set
`generation.host` to the Ollama address reachable from the container. The deployment Compose service mounts `configs/` read-only. Point
`retrieval.database_path` at a collection available inside the container,
such as the database under `/app/data/vector_db`.

Start with the manual profile for technical PDFs. For a new corpus, compare
the top result and the first three distinct pages or articles on labelled questions.
Choose the index and ranking policy together. Build a fresh collection when
the embedding model, chunk boundaries or token budget changes.

| Profile | Chunk budget | Cross-encoder and input window | Ranking |
| --- | ---: | --- | --- |
| Manual retrieval (default) | 512 | `Alibaba-NLP/gte-reranker-modernbert-base`, 8,192 tokens | Top 25 with section headings, 0% Stage 1 weight |
| Smaller CPU model | 384 suggested | `cross-encoder/ms-marco-MiniLM-L6-v2`, 512 tokens | Top 50, passage only, 15% Stage 1 weight |
| Short-document baseline | 512 or smaller | Disabled | Keep hybrid order |

The smaller CPU profile is a starting point. Its 384-token budget leaves room
for the query and optional labels but cannot guarantee that every query fits.
The model checks the entire pair, drops an oversized optional prefix, then rejects
any remaining overflow. The indexer uses the smaller of the configured model
limits by default. Keep the 512-token chunk budget separate from the
[ModernBERT input window](https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base).

The default needs no overrides. To try the smaller CPU profile on the bundled
corpus, run these commands in a separate shell after installing dependencies.

```bash
export PYTHONPATH=src
profile=configs/default.json
encoder=cross-encoder/ms-marco-MiniLM-L6-v2
python -m rag_index --config "$profile" --collection demo_minilm_384 \
  --cross-encoder-model "$encoder" --max-chunk-tokens 384
RAG_CONFIG= RAG_COLLECTION=demo_minilm_384 RAG_RETRIEVAL_ONLY=1 \
  RAG_CROSS_ENCODER_MODEL="$encoder" RAG_RERANK_METADATA=none \
  RAG_DENSE_WEIGHT=0.15 RAG_RERANK_LIMIT=50 \
  python -m uvicorn rag_engine.serving.app:create_app --factory
```

From another terminal, send a request to `POST /api/v1/retrieve` using
[Swagger UI](http://127.0.0.1:8000/docs).

For a hybrid-only baseline on an existing compatible index use `--reranker none`
or set `RAG_RERANKER=none` before starting the service.

### Search and reranking controls

By default, dense search and BM25 each return up to 50 candidates. Reciprocal
rank fusion merges duplicate chunk IDs and keeps different chunks from the
same page eligible. The cross-encoder scores the first 25 fused candidates.
It determines their final order using only its own scores.

| Decision | Benchmark CLI | Service | JSON under `retrieval` |
| --- | --- | --- | --- |
| Stage 1 depth per channel | `--chunk-limit` | 50 | `chunk_limit` |
| Maximum chunks sent to the cross-encoder | `--rerank-limit` | `RAG_RERANK_LIMIT` | `rerank_limit` |
| Stage 1 contribution to hybrid reranking | `--dense-weight` | `RAG_DENSE_WEIGHT` | `dense_weight` |

Set the rerank limit at least as high as the requested ranking cutoff.
With a positive weight, the runtime blends the normalized hybrid score with
the sigmoid of the model score. Dense-only retrieval skips this blend.
With reranking disabled, the cross-encoder limit is ignored.

Use `--no-hybrid-search` or set `retrieval.hybrid_search` to `false` in
evaluation JSON to retrieve by dense similarity alone. Indexing writes an FTS5
file (`lexical-<collection-id>.sqlite3`) in the Chroma database directory and
updates it with each chunk batch. Hybrid search reopens that file across runs.
Hybrid search and chunk writes require this file. If it is missing, build a
fresh collection. Dense-only reads can still use the stored vectors.

## Resume or update an offline index

Use `python -m rag_index` for offline indexing. See the [package documentation](src/rag_index/README.md) for recovery limits and deployment assumptions.

Stop the service and other readers before changing a collection. Run the index
CLI from the repository root with the same profile and build overrides each time.
Choose one command per operation.

```bash
export PYTHONPATH=src
profile=configs/default.json

# First build into a fresh collection
python -m rag_index --config "$profile"

# Resume an interrupted build or update with the original inputs
python -m rag_index --config "$profile" --resume

# Add new documents and replace modified documents
python -m rag_index --config "$profile" --sync

# Also remove indexed documents missing from the complete source tree
python -m rag_index --config "$profile" --sync --prune
```

- **Input.** Supply the complete Markdown tree in `index.docs_root`. For converted
  documents, refresh the Markdown and ingestion manifest together before syncing.
  The CLI scans the whole tree but chunks and embeds only new or changed documents.
  Fingerprints include source bytes, provenance, per-document metadata and extraction
  rules. Changing a global extraction rule can affect every document.
- **Removal.** Paths relative to the root identify documents. Renames count as a
  deletion and an addition. Missing paths abort a normal sync before any changes.
  Use `--prune` only after checking the complete tree. Empty corpora are refused.
- **Recovery.** Updates happen in place. If interrupted, keep the same inputs and
  use `--resume` alone, including after an interrupted prune. The indexer recreates
  the plan, skips committed embedding batches and verifies both stores before
  publishing. The CLI prints the total number of chunks in the resulting collection.
  Restart the service after success.
- **Compatibility.** Keep the collection's `index-<collection-id>.json` alongside
  Chroma and the lexical SQLite file. Schema 2 stores plain chunk text in Chroma.
  For schema 1 or missing manifests, build in a fresh collection and point the
  retrieval profile at it. You can reuse the original Markdown and provenance.
  For a different embedding model, chunk budget, overlap or indexing cross-encoder,
  build a new collection too.
  The runtime checks the configured embedding model identifier. Pin model files
  yourself if a model can change under the same name.
- **Availability.** A failed in-place update stays unavailable until resumed.
  To keep the previous corpus available or support manual rollback, build in a
  separate directory and switch the profile after verification. If original
  inputs cannot be restored, build a fresh collection.

## Chunk sizing

Indexing defaults to 512 tokens per chunk, capped by the embedder and the
configured cross-encoder. Set `--max-chunk-tokens` within that limit.
`--overlap-tokens` defaults to zero and sets the overlap when splitting oversized
blocks. Use `--reranker none` to use only the embedder's token budget.

Build a fresh collection to apply chunking changes and set `RAG_COLLECTION`
to the new collection. Each record requires a positive token count and the
complete indexed text. See [PDF page boundaries](docs/ingestion.md#pdf-page-boundaries)
for citation requirements.

## Index and filter document metadata

Pass `--metadata-fields fields.json` to `rag_index` to extract fields
from labelled Markdown lines such as `Model: North` and `Revision: 2`.

```json
{
  "product": {"labels": ["Product", "Model"]},
  "revision": {"labels": ["Revision"], "type": "integer"}
}
```

The indexer keeps extracted properties in `Chunk.attributes`. You can also supply
a list of tags in the per-document JSON, for example `{"guide.md": {"tags": ["power", "repair"]}}`.
Use `{"tags": "power"}` as a filter. The names `document_title`, `source_document`,
`source_location` and `source_pages` belong to provenance. They remain available
for filtering and explicit source metadata, and are reserved in extraction rules.

The indexer applies each extracted value to the document's chunks. Supported
types are `string` (the default), `integer`, `number`, and `boolean`. Fields with
missing, conflicting, or invalid values are omitted. Use `--metadata` with a
JSON map from relative document paths to metadata objects to supply or override
values. Run `--sync` to apply metadata changes to existing documents.

Send explicit `filters` with `POST /api/v1/ask`. Each field must match the
indexed scalar value or an item in an indexed array. Multiple fields must all
match. Filter strings are case-sensitive.

```json
{"question": "How do I reset the controller?", "filters": {"product": "North", "revision": 2}}
```

## Docker

```bash
docker compose build
docker compose up -d ollama
docker compose exec ollama ollama pull qwen3:4b
docker compose run --rm app python -m rag_index --config configs/default.json
docker compose up -d app
```

For later starts, use `docker compose up -d app`. View logs with
`docker compose logs -f app` and stop with `docker compose down`.
The database and model volumes survive a normal stop.

For development against host Ollama, use `compose.dev.yaml` instead:

```bash
docker compose -f compose.dev.yaml build
docker compose -f compose.dev.yaml run --rm dev python -m rag_index --config configs/default.json
docker compose -f compose.dev.yaml up -d dev
```

Stop with `docker compose -f compose.dev.yaml down`. Run one stack at a time
because both use port 8000.

## Try a request

Open `http://localhost:8000/docs`, or run:

```bash
curl http://localhost:8000/health/ready
curl -X POST http://localhost:8000/api/v1/ask -H 'Content-Type: application/json' -d '{"question":"What should I check when the demo worker stops responding?"}'
```

`/api/v1/ask` and `/api/v1/resolve` return `question`, `evidence`, `answer`, and
`status`. Answer text cites passages inline, for example `[E1]`. The status is
`answered` or `insufficient_evidence`. Evidence-only requests return `null` for
`answer` and `status`. All three endpoints use `doc`, `path`, and `pages` for evidence.
All three endpoints use the supplied `question` for retrieval and accept explicit
document filters. `/api/v1/resolve` can also pass optional `code`, `env`, `context`,
and `text` fields to answer generation. The service has no alarm catalogue lookup.
Use `filters` for environment details that have matching indexed metadata. Include
other relevant environment details in the question so they can inform text search.
Invalid input returns `422`, and a busy or unavailable backend returns `503`.

## Benchmark CLI

Use `python -m rag_eval` for both retrieval and generation. A `benchmark` profile
selects the dataset and defaults. After indexing LinuxCNC, run the batch or
[replay one benchmark question](docs/benchmarks.md#replay-one-benchmark-question).

```bash
export PYTHONPATH=src
python -m rag_eval --config configs/linuxcnc.json
python -m rag_eval --config configs/linuxcnc.json --generate \
  --case-id linuxcnc-03 --output output/linuxcnc/03-answer.json
```

Omit `--case-id` to use the profile's case selection. Use `--generate` or
`--no-generate` to override `benchmark.generate` for one run. Generation
requires Ollama. Choose a fresh `--output` path for each benchmark report.

For answer judging, use `python -m rag_eval --config configs/evaluation.json`.
It generates and judges answers from the configured cases. Pass `--input-results`
with saved answer files to skip retrieval and generation.

Run `python -m rag_eval --help` for options. Both `rag_index` and `rag_eval`
accept `--embedding-model`, `--reranker` and `--cross-encoder-model` to override
the corresponding fields in the selected profile.

Use `--database-path` to select the database directory and `--collection` to
select a named index inside it. Chroma is the sole built-in database backend.

Use `--chunk-limit` for Stage 1 depth, `--rerank-limit` for the cross-encoder
shortlist, `--evidence-rank-limit` for the number of ranked anchors and
`--expansion-radius` for neighbours per side. Use `--case-limit` (or `--limit`)
to sample benchmark questions and `--file-limit` to cap the number of evidence
sources per question.

## Retrieval-only service

Activate the Python 3.14 environment and install the service dependencies if
needed. Build a fresh collection from the bundled example documents and start
the service.

```bash
python -m pip install -r requirements/requirements-service.txt
export PYTHONPATH=src
python -m rag_index --config configs/default.json --collection demo-docs
RAG_CONFIG= RAG_COLLECTION=demo-docs RAG_RETRIEVAL_ONLY=1 \
  python -m uvicorn rag_engine.serving.app:create_app --factory --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs) or query the service from another
terminal.

```bash
curl -X POST http://127.0.0.1:8000/api/v1/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"question":"What should I check if the demo worker is unavailable?"}'
```

This mode skips answer generation. `/api/v1/ask` and `/api/v1/resolve` return
evidence with `answer` and `status` set to `null`. Hybrid search and cross-encoder
reranking can run without Ollama.

## Logging and errors

The HTTP service and executable commands write logs to stderr. Set
`RAG_LOG_LEVEL` to `DEBUG`, `INFO` (default), `WARNING`, `ERROR`, or
`CRITICAL`. Both Compose files pass this setting to the app. Use
`docker compose logs -f app` to follow service logs.

HTTP responses include `X-Request-ID`. The same ID appears in the request
summary and in retrieval and generation logs. Logs record stage timing and
failure details. Request summaries omit query strings and request bodies.

| Status | Failure |
| --- | --- |
| 422 | Invalid request |
| 502 | Invalid answer or reranker response |
| 503 | Busy service or unavailable dependency |
| 500 | Unexpected error with a request ID for diagnosis |

## Configuration and storage

Use `.env.example` as a template for deployment settings. Compose reads `.env`
by default. To switch configurations, pass `--env-file <file>` to `docker compose`.
For local Python, export settings in the terminal before starting the app.
Settings include `OLLAMA_MODEL`, `OLLAMA_HOST`, `RAG_RETRIEVAL_ONLY`,
`RAG_GENERATION_CONCURRENCY`, and `RAG_GENERATION_QUEUE_SIZE`.

`RAG_RETRIEVAL_CONCURRENCY` sets the number of simultaneous retrieval calls per
server process and defaults to 1. `RAG_RETRIEVAL_QUEUE_SIZE` defaults to 32 waiting
calls. When both limits are reached, the service returns HTTP 503 for new retrievals.

Set `RAG_EVIDENCE_RANK_LIMIT` to the number of ranked chunks to reserve before
expanding neighbours. The default is three. `rag_eval` accepts
the same cutoff via `--evidence-rank-limit`.
If changing the model, pull its weights before startup.

The default corpus path is in `configs/default.json`.
The local vector index lives in `data/vector_db`. Docker stores it in the
`vector-db` volume. The default collection is `docs_bge_m3_c1000_o100`.
Generated data, outputs, local credentials, and virtual environments are excluded from Git.

Build the index once before starting the service. The builder rejects an
existing collection. For corpus changes, use [offline sync](#resume-or-update-an-offline-index) or build
a replacement in a fresh path or collection. Keep the consumer's database path,
collection, and embedding model consistent with the build. Indexing and CLI
commands support path and collection options. For HTTP deployments without `RAG_CONFIG`, set `RAG_DATABASE_PATH`, `RAG_COLLECTION`, and
`RAG_EMBEDDING_MODEL` to serve a different index. Use `RAG_RERANKER` to choose `none` or `cross_encoder`,
and `RAG_CROSS_ENCODER_MODEL` to select the cross-encoder. Use matching model and collection settings for indexing and serving. With
Compose, paths refer to files inside the container.

Set `RAG_RERANK_METADATA` to `section`, `manual`, or `both` to prepend stored
headings or the document title when scoring cross-encoder candidates. The
default is `section`. Use `none` for passage text alone. This setting works with an existing index. The reranker
omits a prefix if the full query–passage pair would exceed the model window.
