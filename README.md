# Local RAG Engine

A local retrieval-augmented generation (RAG) engine for technical support. It
searches indexed manuals and support articles for relevant passages and can
use those passages to generate a cited answer.

## Finding the right manual page

A support question may identify a symptom without naming the manual. The engine
searches across documents using BGE-M3 and BM25, then scores the top 25 chunks
with ModernBERT and their section headings. The goal is to put the correct page
first and keep it within the first three distinct pages when the top hit is wrong.

| Manual unknown | Scored questions | Page@1 | Page Hit@3 |
| --- | ---: | ---: | ---: |
| TechManualQA · page-bounded index | 594 | **83.33%** | **94.44%** |
| PM209 · 512-token OCR index | 3,924 | **70.49%** | **84.07%** |

On TechManualQA, adding ModernBERT to hybrid retrieval raised Page@1 from
68.69% to 83.33%. On TechQA Full, ModernBERT led at rank one (50.00%),
while blending in the hybrid score led at rank three (70.00%).
See [selected runs and published baselines](docs/benchmark-results/README.md).

[Setup choices](SETUP.md#retrieval-profiles) · [Ablations and limitations](docs/benchmark-results/README.md#manual-retrieval-ablations) · [Run an evaluation](docs/benchmarks.md)

## What it supports

- **Document ingestion** for PDF, Word (`.docx`), HTML, Markdown, and plain text.
  The index preserves source references, including PDF page numbers when available.
- **Structure-aware indexing** with token budgets for Markdown chunks and
  document metadata filters for searches such as product or revision.
- **[Resumable offline indexing](SETUP.md#resume-or-update-an-offline-index)** with batch checkpoints, document replacement and explicit pruning.
- **Hybrid evidence retrieval** combining BM25 keyword search and dense vector
  search. An optional cross-encoder reranks the shortlist.
- **Cited answers** through Ollama, including questions with optional alarm
  context. The API can also return evidence on its own.
- **Offline evaluation** of retrieval and generated answers against labeled
  questions.

## Tech stack

| Area | Technology | Role |
| --- | --- | --- |
| Backend | Python 3.14, FastAPI, Pydantic, Uvicorn | JSON API, request and response schemas, and the local server. |
| Ingestion | Docling | Converts PDF, Word, and HTML into Markdown. |
| Embeddings and reranking | Sentence Transformers | Uses BGE-M3 for embeddings and a ModernBERT cross-encoder by default. |
| Search indexes | Chroma and SQLite FTS5 | Chroma stores embeddings, chunk text, and metadata. SQLite FTS5 ranks keyword matches with BM25. |
| Local LLM | Ollama, with Qwen3 4B by default | Generates answers and optionally judges them during evaluation. |
| Deployment | Docker and Compose | Run the API and Ollama together locally. |

## Architecture

```mermaid
flowchart TD
    Sources["Source documents"] --> Ingest["Ingestion"]
    Ingest --> Markdown["Markdown and source provenance"]
    Markdown --> Indexing["Chunking and embedding"]
    Indexing --> Index[("Chroma and SQLite FTS5 indexes")]

    HTTP["FastAPI"] --> Runtime["Shared retrieval runtime"]
    Evaluation["Offline evaluation"] --> Runtime
    Runtime --> Retrieval["Hybrid search, rerank, and expand"]
    Index --> Retrieval
    Retrieval --> Evidence["Cited evidence"]
    Evidence --> Answer["Optional answer generation"]
```

| Component | Responsibility |
| --- | --- |
| [Ingestion](src/rag_index/ingestion/) | Converts source documents into Markdown with provenance. |
| [Indexing](src/rag_index/README.md) | Builds, resumes and updates document indexes offline. |
| [Storage](src/rag_storage/) | Shares the manifest format, chunk models and Chroma and SQLite adapters between writers and readers. |
| [Common](src/rag_common/) | Provides configuration, logging and errors across packages. |
| [Engine](src/rag_engine/engine/) | Prepares queries, ranks results, selects evidence and generates answers. |
| [Runtime](src/rag_engine/runtime/) | Loads and shares retrieval resources across requests. |
| [HTTP service](src/rag_engine/serving/) | Serves evidence and optional cited answers through FastAPI. |
| [Benchmark CLI](src/rag_eval/cli.py) | Runs retrieval, optional generation and answer judging with `python -m rag_eval`. |
| [Evaluation](src/rag_eval/) | Exercises the application and scores results against reference labels. |

See the [database architecture note](docs/database-architecture.md) for the adapter design, its trade-offs, and the options for switching storage backends.

## HTTP API for a UI

The API returns evidence separately from generated answer text. A UI can show
each passage with its source document, section, and page numbers when available.

| Endpoint | Purpose |
| --- | --- |
| `POST /api/v1/retrieve` | Ranked evidence for a question, with optional metadata filters. |
| `POST /api/v1/ask` | Evidence and an optional cited answer. |
| `POST /api/v1/resolve` | The same response as `/ask`, with support for alarm details in the request. |

With the service running, open [Swagger UI](http://localhost:8000/docs) to try
requests or use the [OpenAPI schema](http://localhost:8000/openapi.json) for
client integration.

[Service setup](SETUP.md) · [Document ingestion](docs/ingestion.md) · [Example corpus](examples/README.md) · [Benchmark guide](docs/benchmarks.md)

### Retrieval and generation evidence

Retrieval keeps the first three ranked chunks, including repeated pages.
By default it adds one whole chunk on each side of every anchor in the same
document. Shared chunks appear once. Use `--expansion-radius 0` to return
the anchors alone or `--expansion-radius 2` to look two chunks in each direction.
Retrieval alone has no character or generation token cutoff.

Generation reserves the anchors first, then packs neighbours by distance.
Overlapping source text is trimmed and the final passage may be partial.
The prompt budget includes the question,
instructions, passage labels, request context, 32 tokens for chat formatting, and
an answer allowance of one eighth of the window capped at 1,024 tokens.
An oversized passage contributes the portion closest to the anchor.

HTTP and benchmarks use `generation.context_length` from the selected file (16,384 tokens in the default configuration). Use `--context-length` to override the window for one `rag_eval` run. HTTP deployments without a file can set `RAG_GENERATION_CONTEXT_LENGTH`.
Set `RAG_GENERATION_TOKENIZER` to a matching local tokenizer.json. For Qwen3 the
engine also checks the local Qwen3 embedding model cache for its shared vocabulary.
Without a local tokenizer it budgets one token per UTF-8 byte of message content.

To test prompt packing without generating an answer, set
`benchmark.pack_prompt` to `true` and `generation.context_length` to 1024 in the [experiment profile](docs/benchmarks.md#run-an-experiment-from-one-json-file). For whole-chunk
experiments, leave `benchmark.pack_prompt` and `benchmark.generate` off and omit the character budget.
