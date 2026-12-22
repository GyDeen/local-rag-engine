# Public data benchmarks through the application

TechManualQA searches for a page inside long, product-focused manuals. IBM TechQA and BEIR NFCorpus search across shorter documents whose topics can overlap. TechQA labels a support article for each answerable question. NFCorpus can grade multiple studies as relevant to one query. See the [corpus comparison and results](benchmark-results/README.md#corpus-structure). NFCorpus uses the same benchmark CLI with BEIR’s test queries and graded relevance judgments.

For the application benchmarks below, each row of `cases.jsonl` supplies a `question` to `RagService.retrieve_question()`. Optional generation receives that question and the
retrieved evidence. Expected answers, manual identities,
reference pages, and procedure steps remain evaluator-only.
For a retrieval batch without labels, each line needs only a `question` string.
The runner assigns a case ID when omitted and reports coverage for labelled cases.

Current timings cover the benchmark runner's retrieval pool. Its queue capacity
depends on client concurrency, and generation bypasses the HTTP worker pools.
Use these figures for comparisons within the same runner and workload. The
[service refactor plan](rag-service-refactor.md) describes how HTTP and
benchmarks will share execution policy.

## Acquire raw documents and labels

```bash
export PYTHONPATH=src
python -m pip install -r requirements/requirements-ingestion.txt
python -m rag_eval.benchmarks.prepare linuxcnc
python -m rag_eval.benchmarks.prepare techqa
python -m rag_eval.benchmarks.prepare techmanualqa \
  --pdf-dir data/raw/verified-manuals
```

TechQA downloads the complete article corpus and supplied labels. TechManualQA
requires your separately obtained manufacturer PDFs; every PDF you supply is
included, even if it has no evaluation questions. Only questions whose source
manual is available are eligible. LinuxCNC downloads two complete version 2.9
HTML documents, rather than extracting the sections mentioned by the labels.
Its ten project-authored questions remain a small development evaluation set.

Each acquisition goes under `data/raw/benchmarks/<dataset>/` and contains
the following files.

- `documents/`: original files, with no answer-driven conversion or selection.
- `cases.jsonl`: questions, answerability, reference answers, and source locations.
- `sources.json`: original source locations, independent of the question labels.

The original sources are [TechQA-RAG-Eval](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval),
[TechManualQA labels](https://zenodo.org/records/17410809) and
[manual source list](https://github.com/tduricic/techmanualqa#covered-manuals), and
LinuxCNC's [stepper diagnostics](https://linuxcnc.org/docs/2.9/html/config/stepper-diagnostics.html)
and [latency testing](https://linuxcnc.org/docs/2.9/html/install/latency-test.html).

## Run an experiment from one JSON file

Run from the repository root. Relative paths use the working directory.
Each configuration selects its own index and report destination.

| Configuration | Corpus | Questions | Ranking unit |
| --- | --- | ---: | --- |
| [LinuxCNC](../configs/linuxcnc.json) | 2 documents | 10 | Section |
| [Makita](../configs/makita.json) | 1 manual | 35 | Page |
| [Three shortest manuals](../configs/techmanualqa-three-shortest.json) | 3 manuals | 105 | Page |
| [TechManualQA](../configs/techmanualqa.json) | 20 manuals | 700 | Page |
| [TechQA](../configs/techqa.json) | 28,481 articles | 310 DEV | Article |
| [TechQA curated](../configs/techqa-496.json) | 496 articles | 310 DEV | Article |
| [PM209](../configs/pm209.json) | 2,003 OCR pages | 3,924 | Page file |
| [NFCorpus](../configs/nfcorpus.json) | 3,633 documents | 323 | Graded document |

### Prepare a dataset once

For TechQA, after downloading the raw dataset above, run the following commands.
The second command selects the DEV split for both configurations and copies
the [fixed article list](../src/rag_eval/benchmarks/techqa-496.txt) into a separate corpus.
The 160 answerable DEV cases have article labels. The other 150 test abstention.
Training questions are excluded.

```bash
python -m rag_index.ingestion data/raw/benchmarks/techqa/documents \
  --output data/processed/general-ingestion/techqa \
  --sources data/raw/benchmarks/techqa/sources.json
python -m rag_eval.benchmarks.prepare techqa-dev
```

For PM209, place `PM209.zip` in `data/raw/benchmarks/pm209/`. Run
`python -m rag_eval.benchmarks.pm209` to extract the OCR pages, then
`python -m rag_eval.benchmarks.prepare pm209-test`. One release question has
empty text. Its ID is recorded in `data/processed/benchmarks/pm209-test/empty-questions.json`.
Historical reports counting all 3,925 rows use a different denominator.

For NFCorpus, place the BEIR files `corpus.jsonl`, `queries.jsonl` and
`qrels/test.tsv` in `data/raw/benchmarks/nfcorpus/`. Run
`python -m rag_eval.benchmarks.prepare nfcorpus-test`. The index receives
only titles and abstracts. Relevance grades are used only for scoring.
This dataset has no reference answers.

For the manual configurations, use the prepared `techmanualqa-full`, `makita`
or `techmanualqa-three-shortest` folders under `data/raw/benchmarks/` and
`data/processed/general-ingestion/`. For a new acquisition, set the paths
in the JSON file to match the prepared folders. The three-manual subset uses
`lg_home_theater.pdf`, `makita_drill.pdf` and `omron_monitor.pdf`.

After acquiring LinuxCNC, ingest its source documents once into a fresh directory.

```bash
export PYTHONPATH=src
raw=data/raw/benchmarks/linuxcnc
python -m rag_index.ingestion "$raw/documents" \
  --output data/processed/general-ingestion/linuxcnc --sources "$raw/sources.json"
```

Build the index once. Evaluation opens the specified collection and never
creates or replaces an index.

```bash
profile=configs/linuxcnc.json
python -m rag_index --config "$profile"
python -m rag_eval --config "$profile"
```

Keep the JSON file as a baseline. Explicit flags override individual fields
for one invocation. For example, to compare dense retrieval with the LinuxCNC
hybrid baseline on the same index, run the following command.

```bash
python -m rag_eval --config "$profile" \
  --no-hybrid-search --output output/linuxcnc/retrieval/dense.json
```

The file stays unchanged. Reports record case IDs, the benchmark controls
and the retrieval settings used by the run. They omit index construction,
standalone judging and disabled reranker settings. Prompt packing records the
model and context length. Generation also records the host. Choose a fresh output path for each run. The CLI refuses to
overwrite an existing benchmark report. Use `--case-limit 10 --seed 42` for
a reproducible sample or `--cases` to supply a different JSONL file.

| Section | What it controls |
| --- | --- |
| `index` | Source documents, optional manifest, metadata files (`metadata` and `metadata_fields`), token cap and overlap. Required only for index creation. |
| `retrieval` | Existing database, collection, embedder, reranker, metadata prefix, weight, file limit, hybrid search, candidate depth, shortlist size and evidence expansion. |
| `generation` | Model, host and context length for answering. |
| `evaluation` | Question cases, reference answers and judges for answer evaluation. |
| `benchmark` | Dataset name, case file, output, cutoff, sampling, concurrency and optional answer scoring. Only the evaluator reads the cases. |

For an individual question, start the HTTP service with the same profile.

```bash
RAG_CONFIG="$profile" RAG_RETRIEVAL_ONLY=1 python -m uvicorn rag_engine.serving.app:create_app --factory
```

From a second terminal, request the evidence.

```bash
curl -X POST http://127.0.0.1:8000/api/v1/retrieve \
  -H 'Content-Type: application/json' -d '{"question":"How do I test latency?"}'
```

For a cited answer, start the service with `RAG_RETRIEVAL_ONLY=0` and Ollama
available, then post the same body to `/api/v1/ask`.

The index and benchmark commands resolve retrieval settings in this order,
from highest to lowest priority.

1. Explicit CLI flags, including zero values and `--no-hybrid-search`.
2. Fields in the selected JSON file.
3. Shared retrieval defaults from [default.json](../configs/default.json).

Select the file with `--config` or export `RAG_CONFIG` in your shell.
The explicit path wins when both are provided. The CLI requires one of them
even if you specify individual flags. Retrieval supports `none` and
`cross_encoder` for both HTTP requests and benchmarks. HTTP deployments read
`RAG_CONFIG` at startup. CLI overrides apply only to the command that received them.

For answer judging, use [evaluation.json](../configs/evaluation.json). Choose either `evaluation` or `benchmark` in a file. Both share the same retrieval and generation settings.

## Replay one benchmark question

Copy an exact `id` from the dataset's JSONL file or a previous report's
`results` array. If a row has no ID, use `case-<line number>`, counting from
one in the original file. For example, after preparing and indexing LinuxCNC,
run either command from the repository root.

```bash
export PYTHONPATH=src
python -m rag_eval --config configs/linuxcnc.json \
  --case-id linuxcnc-03 --output output/linuxcnc/03-retrieval.json
python -m rag_eval --config configs/linuxcnc.json --generate \
  --case-id linuxcnc-03 --output output/linuxcnc/03-answer.json
```

The first run uses the LinuxCNC profile's retrieval-only default. The second
adds a cited answer or an abstention using the configured Ollama model.
`--case-id` only selects the question. Either mode works for one case or a batch.

The runner selects the ID from the full case file before sampling. A missing
ID fails before model loading. The usual benchmark pipeline scores one row,
prints that row as JSON and saves the full report. Look in `application` for
the question, passages, answer and status. Use a fresh `--output` path to
preserve earlier reports. Omit `--case-id` to use the profile's selection.

Use `--case-limit 1` for a random sample. An explicit case limit replaces a
profile's `case_id`. Pass only one of `--case-limit` and `--case-id` per run.
The plural `--case-ids` option belongs to judging profiles.

## Compare retrieval setups

Build the TechManualQA index with the cross-encoder enabled so both tokenizers
constrain each chunk. Keep that index for all rows below. Use the saved
profile for the section prefix run and override only the settings you want
to compare.

```bash
profile=configs/techmanualqa.json
python -m rag_eval --config "$profile"
python -m rag_eval --config "$profile" --reranker none \
  --output output/techmanualqa/token-budget-512/hybrid/retrieval.json
python -m rag_eval --config "$profile" --rerank-metadata none \
  --output output/techmanualqa/token-budget-512/passage/retrieval.json
```

| Experiment | `retrieval.reranker` | `retrieval.rerank_metadata` | `retrieval.dense_weight` |
| --- | --- | --- | ---: |
| Hybrid only | `none` | unused | 0 |
| ModernBERT, passage only | `cross_encoder` | `none` | 0 |
| ModernBERT, section prefix | `cross_encoder` | `section` | 0 |

The cross-encoder reads `retrieval.rerank_metadata` once per run. Choose
`none` for passage text, `section` for section headings, `manual` for the stored
document title, or `both` for title followed by headings. Indexing resolves
`document_title` from supplied metadata, the first Markdown H1 outside code
blocks, or the source filename stem, in that order. Changing the mode reuses
the index. Changing stored titles requires reindexing.

The scoring prefix skips repeated headings and page numbers. If a prefix
would exceed the model window, the cross-encoder drops it for that passage.
Embeddings and cited text use the original chunks.

Keep `chunk_limit` at 50 and `rerank_limit` at 25. The TechManualQA profile
requests `Page@1`, `Recall@3`, `Recall@5` and `MRR@10` in `benchmark.metrics`.
The evaluator scores each ranking at all requested cutoffs in one pass.
See `summary.page_metrics` for each mean and number of labelled cases.
Page ranks count distinct document–page pairs. MRR uses the first matching
pair, with zero credit beyond the cutoff. Cases without page labels are
excluded. The separate `benchmark.k` controls per-case coverage and citations.

Changing the embedder, source documents or chunking requires a fresh index.
Check the tokenizer budget before
changing reranker models. See [previous results](benchmark-results/README.md).

### Benchmark controls

All dataset files list every field in `benchmark`. The `index` section lets
you build the collection from the same file. A benchmark opens that existing
collection and never reads the source documents.

| Field | Effect |
| --- | --- |
| `dataset`, `cases`, `output` | Label the report, select the input JSONL and choose a new output file. |
| `k`, `metrics` | Set the coverage cutoff and optional ranking metrics. LinuxCNC uses an empty list because its references identify sections. |
| `case_id` | Select one exact ID. Leave it `null` to use normal sampling. |
| `limit`, `seed` | With no selected ID, a `null` limit runs every case. Set a smaller limit to sample reproducibly. |
| `retrieval_workers`, `concurrent_requests` | Set worker count and maximum in-flight requests. Both must be 1 for generation. |
| `pack_prompt` | Fit evidence into the generation context window without calling the model. Generation always packs the prompt. |
| `generate`, `cosine` | Generate cited answers and optionally compare them with reference answers using the retrieval embedder. Cosine scoring requires generation. |

Run `python -m rag_eval --config "$profile"` to follow `benchmark.generate`.
Override it for one run with `--generate` or `--no-generate`. The latter also
disables answer cosine scoring. Use `--case-limit` (alias `--limit`) to cap the
number of questions and `--file-limit` to cap evidence sources per question.

Before timing a retrieval-only run, the runner sends the same two fixed retrieval
queries as HTTP startup. These queries are independent of the dataset and do not count
toward scores, latency or throughput. The report records their count in
`summary.retrieval_timing.warmup_requests`. Retrieval timing includes worker
queue time and excludes scoring.

For a generation batch, run
`python -m rag_eval --config "$profile" --generate --output output/answers.json`.
The model, host and context length come from [default.json](../configs/default.json)
unless you supply a `generation` section. Generation benchmarks skip retrieval warmup.

## Read the results

For document labels, `summary.source_metrics` ranks each source once, at its
first appearance in the ranked chunks. `Hit@k` measures whether any relevant
source appears, `SourceRecall@k` measures the fraction of relevant sources found,
and `SourceMRR@k` uses the reciprocal rank of the first hit. NFCorpus also reports
`nDCG@k` with exponential gains. Cases without positive references are excluded
from those means. The separate `gold_source_recall` uses the first k chunks,
where repeated sources consume positions. The new indexes use token-budgeted
chunks, so compare runs built with the same configuration.

Each case saves the complete application result: question, retrieval metadata,
exact evidence text, original source and PDF pages, and optional cited answer.
Evaluation fields sit beside that result and are never passed to the service.
Use `benchmark.k` to score the first $k$ returned passages and the first $k$ distinct
citations in answer order. The default is 5. Retrieval, generation, and full-answer
cosine similarity use their existing inputs.

- **Gold source recall:** fraction of labelled original documents represented
  in the first `benchmark.k` ranked chunks, averaged per labelled case.
- **Gold page recall:** fraction of labelled PDF pages represented in the first
  `benchmark.k` ranked chunks. Repeated pages consume rank positions.
- **Distinct page recall** uses the first `benchmark.k` unique source and page pairs
  for comparison only. It never changes evidence selection.
- **Expanded gold page recall** measures coverage in the complete supplied
  evidence. Set `retrieval.evidence_rank_limit` to choose the number of ranked anchors
  (default three) independently of the scoring cutoff. The retrieval-only
  default returns one complete neighbour per side. Use `expansion_radius` of 0
  for anchors alone. A positive radius counts chunks per side. Shared chunk
  IDs count once. Explicit `retrieval.evidence_char_budget` or `benchmark.pack_prompt` set to `true` with `generation.context_length`
  enables packing until the budget is reached, subject to any explicit radius.
  When both limits apply, evidence must fit the character budget and the rendered prompt window.
  Partial passages count as page presence, which does not guarantee answer support.
- **Gold section recall:** fraction of labelled headings represented in the first
  `benchmark.k` ranked chunks from the correct document. LinuxCNC uses this alongside document
  coverage. Heading matches measure section coverage, and the saved evidence
  lets readers check whether it contains the relevant passage.
- **Answerability counts:** answered on answerable questions and abstained on
  unanswerable questions.
- **Answer quality:** requires review against the passages and reference answer.
  Check applicability, prerequisite warnings, required steps, and step order.

PDF conversion is an extraction stage with its own possible failures. Inspect
normalized Markdown and structured output against the source pages; source/page
coverage cannot establish correct table interpretation or complete procedures.
The benchmark documents are development data. Claims about generalization need
additional documents and questions held out from implementation choices.

## Retrieval through the shared application

The [local data guide](../data/README.md) maps each report to its normalized
documents, index, and labels.

The TechQA run covered all 910 rows in NVIDIA's release, including 300 marked
unanswerable. The LinuxCNC run covered all 10 locally authored questions across
the two selected documents. TechManualQA's release has 20 manuals and 700
questions, including 100 procedural and 100 unanswerable cases. We prepared 12
source PDFs and 420 matching labels, and completed retrieval on three manuals
with 105 questions. The separate Makita run uses a subset of those same questions.

These runs use MiniLM embeddings, 50 candidates, vector ranking, a three-file
limit, and a 6,000-character evidence budget. The runner used retrieval only.

| Corpus | Questions | Labelled sources found | Labelled locations found |
| --- | ---: | ---: | ---: |
| LinuxCNC, both full HTML documents | 10 | 7 of 7 answerable cases | 8 of 8 section references |
| TechQA, all 28,481 articles | 910 | 291 of 610 answerable cases (47.7%) | |
| TechManualQA, three shortest available manuals | 105 | 90 of 90 answerable cases | 81 of 90 labelled pages (90.0%) |
| TechManualQA, Makita manual only | 35 | 30 of 30 answerable cases | 29 of 30 labelled pages (96.7%) |

For TechQA, 182 of the 319 missed sources appeared in the initial 50 vector
candidates, and 137 were absent. The full index contains 97,076 chunks. The
rebuild reused 97,075 MiniLM vectors for identical chunk text and encoded one
new chunk. A comparison of 25 reused vectors with fresh encodings found a
minimum dot product of 0.99999988.

The three-manual corpus used LG, Makita, and Omron, selected by PDF page count.
All nine missed pages were present in the conversion manifest. On visual
inspection of Makita pages 5–7, the Markdown kept the main section order and the
speed-change table. It lost the indicator-lamp symbols in the page 5
battery-capacity table.

The reports are `output/linuxcnc/retrieval/linuxcnc-application-retrieval.json`,
`output/techqa/retrieval/techqa-application-retrieval.json`,
`output/techmanualqa/retrieval/techmanualqa-three-manual-application-retrieval.json`, and
`output/techmanualqa/retrieval/techmanualqa-makita-application-retrieval.json`.

## Historical results before the ingestion migration

The results below used the previous benchmark-specific conversion and runner.
They are retained as history and are not directly comparable with the general
application path: corpus boundaries, source identifiers, evidence rules, and
query construction have changed.

## Initial LinuxCNC results

The ten-case retrieval run used the MiniLM embeddings, vector ranking, up to
three files, and a 6,000-character budget. Both retrieval conditions returned
every labelled source across the seven answerable cases. Stitched evidence
averaged 4,195 characters per case. Individual chunks averaged 2,219.

A separate three-case generation run used Qwen3 4B and seed 42. Both retrieval
conditions supplied the requested answer for the two answerable cases. Both
failed to abstain when asked to identify the exact peripheral that caused a
realtime delay. The cited docs described possible causes and diagnostic tests.
They supplied no evidence identifying that peripheral on the user's machine.

## Initial retrieval comparison

Both 40-question samples used seed 42, MiniLM embeddings, vector ranking, 50
candidate chunks, up to three files, and a 6,000-character text budget. Gold
source recall averages over the answerable cases.

| Corpus | Answerable cases | Individual chunks | Stitched sections |
| --- | ---: | ---: | ---: |
| Full TechQA corpus, 97,076 chunks | 27 | 55.6% | 44.4% |
| TechManualQA subset, 2,560 chunks | 34 | 67.6% | 67.6% |

The TechManualQA subset used 12 PDFs for a total of 420 eligible cases.
The filenames were `apple_watch.pdf`, `bosch_oven.pdf`, `dji_mavic_pro.pdf`,
`electrolux_oven.pdf`, `ford_mach_e.pdf`, `laptop_lenovo_tc_x1.pdf`,
`lg_home_theater.pdf`, `makita_drill.pdf`, `nintendo_2ds_xl.pdf`,
`omron_monitor.pdf`, `prusa_3d-printer.pdf`, and `spot_boston_dynamics.pdf`.

## Evaluate the bundled question batch

The evaluator reads questions from JSONL and uses case IDs to look up reference
answers when available. An ID may be supplied or assigned from the line number.
Batch answers use the same `answer`, `status`, and `evidence` fields as the API.
Set `evaluation.k` in the evaluation JSON to change the cosine judge's citation cutoff.
Use `--input-results` to evaluate saved responses using their original evidence.
Use `--case-ids` to restrict judging to selected cases and `--output-dir` to
choose the directory for per-case results.
The default judge runs locally through Ollama. Follow the [service setup](../SETUP.md)
to prepare the index and model, then run the example batch.

```bash
PYTHONPATH=src python -m rag_eval --config configs/evaluation.json
```
