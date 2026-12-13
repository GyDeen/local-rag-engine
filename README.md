# Local RAG Engine

A local retrieval-augmented generation (RAG) engine for technical support. It
searches indexed manuals and support articles for relevant passages and can
use those passages to generate a cited answer.

## What it supports

- **Document ingestion** for PDF, Word (`.docx`), HTML, Markdown, and plain text.
  The index preserves source references, including PDF page numbers when available.
- **Structure-aware indexing** with token budgets for Markdown chunks and
  document metadata filters for searches such as product or revision.
- **Hybrid evidence retrieval** combining BM25 keyword search and dense vector
  search. Each query can use a cross-encoder or an LLM-driven reranker.
- **Cited answers** through Ollama, including questions with optional alarm
  context. The API can also return evidence on its own.
- **Offline evaluation** of retrieval and generated answers against labeled
  questions.

## Tech stack

| Area | Technology | Role |
| --- | --- | --- |
| Backend | Python 3.14, FastAPI, Pydantic, Uvicorn | JSON API, request and response schemas, and the local server. |
| Ingestion | Docling | Converts PDF, Word, and HTML into Markdown. |
| Embeddings and reranking | Sentence Transformers | Uses BGE-M3 for embeddings and a MiniLM cross-encoder by default. |
| Search indexes | Chroma and SQLite FTS5 | Chroma stores embeddings, chunk text, and metadata. SQLite FTS5 ranks keyword matches with BM25. |
| Local LLM | Ollama, with Qwen3 4B by default | Runs answer generation and agentic reranking. |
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
| [Ingestion](src/rag_engine/ingestion/) | Converts source documents into Markdown with provenance. |
| [Engine](src/rag_engine/engine/) | Builds the index and runs query preparation, retrieval, ranking, and evidence selection. |
| [Runtime](src/rag_engine/runtime/) | Loads and shares retrieval resources across requests. |
| [HTTP service](src/rag_engine/serving/) | Serves evidence and optional cited answers through FastAPI. |
| [CLI](src/rag_engine/cli/) | Runs ingestion, indexing, and local queries. |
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

### Generation evidence

Retrieval reserves the first three ranked chunks in order, including chunks
from the same page. Each keeps its citation ID. Remaining space goes to nearby
chunks in the same document, one distance at a time across anchors. Overlapping
source text is trimmed. If the anchors exceed the budget, the last one that
fits may be partial. The prompt budget includes the question,
instructions, passage labels, request context, 32 tokens for chat formatting, and
an answer allowance of one eighth of the window capped at 1,024 tokens.
An oversized passage contributes the portion closest to the anchor.

The HTTP answer endpoint uses an 8,192-token window by default
(`RAG_GENERATION_CONTEXT_LENGTH`). The answer CLI accepts `--context-length`.
Set `RAG_GENERATION_TOKENIZER` to a matching local tokenizer.json. For Qwen3 the
engine also checks the local Qwen3 embedding model cache for its shared vocabulary.
Without a local tokenizer it budgets one token per UTF-8 byte of message content.

To measure the expanded evidence without running generation, pass
`--generation-context-length 1024` to `rag_eval.benchmarks.run`. Omitting the
option in retrieval-only runs uses a 6,000-character budget by default.
