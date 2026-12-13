# Document ingestion

Ingestion takes a file or a directory of documents and produces Markdown for
indexing. It preserves relative paths and appends `.md` to each filename, so
`manual.pdf` becomes `manual.pdf.md` and `notes.md` becomes `notes.md.md`.

## Supported formats

| Input | What ingestion does |
| --- | --- |
| Plain text (`.txt`) and Markdown (`.md`, `.markdown`) | Preserves the source text. |
| PDF (`.pdf`) | Uses Docling to recover text, headings, and tables in page order. |
| Word (`.docx`) and HTML (`.html`, `.htm`) | Uses Docling to convert document structure to Markdown. |

## Output

- `documents/` contains one Markdown file per source. A PDF stays together in
  a single file, with Docling recovering the reading order within each page.
- `debug/manifest.json` maps each Markdown file to its original source. For
  PDFs, it records the Markdown character spans that belong to each page.
  An optional source map can supply original URLs or file paths.
- `debug/structure/` contains Docling's structured JSON for inspecting recovered
  elements, layout, and extraction issues. Complex tables and diagrams can
  lose information in the Markdown export.

Ingestion logs unsupported files and empty PDF pages. If a supported document
produces no usable text or fails to convert, the batch stops before publishing
partial output. Existing `documents/` and `debug/` directories are protected
from overwrites.

## PDF page boundaries

The indexer reads page spans from the ingestion manifest before splitting
the Markdown. Each PDF chunk stays on one page, even when a sentence continues
on the next page. Overlap stops at the page break. Heading paths and sequential
chunk IDs continue across pages so evidence expansion can recover both halves
with separate page citations. Documents without page spans use section and
token boundaries alone.

Build a fresh collection to apply these boundaries to existing documents.
Clipping a passage preserves its page citation.

## Table chunks

When a Markdown pipe table exceeds the indexing token budget, the chunker
groups complete rows and repeats the column headers for each continuation. If
a row and its header cannot fit together, the chunker splits the row by column
and labels each fragment when the label fits. The token count includes these
labels. The indexed text includes the labels for embedding, BM25, reranking
and generation. Source offsets still point to the original text for page citations.
A table that spans
PDF pages needs a recognizable Markdown header on each separate table block.
