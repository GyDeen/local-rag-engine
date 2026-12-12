# Public data benchmarks through the application

TechManualQA searches for a page inside long, product-focused manuals. IBM TechQA and BEIR NFCorpus search across shorter documents whose topics can overlap. TechQA labels a support article for each answerable question. NFCorpus can grade multiple studies as relevant to one query. See the [corpus comparison and results](benchmark-results/README.md#corpus-structure). NFCorpus uses BEIR’s corpus, queries and relevance judgments with a separate ranking evaluator.

For the application benchmarks below, each row of `cases.jsonl` supplies a `question` to `RagService.ask()`. Optional generation receives that question and the
retrieved evidence. Expected answers, manual identities,
reference pages, and procedure steps remain evaluator-only.
For a retrieval batch without labels, each line needs only a `question` string.
The runner assigns a case ID when omitted and reports coverage for labelled cases.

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

## Use the regular application pipeline

```bash
raw=data/raw/benchmarks/linuxcnc
dataset=data/processed/general-ingestion/linuxcnc
embedding=sentence-transformers/all-MiniLM-L6-v2

python -m rag_engine.cli.ingest "$raw/documents" \
  --output "$dataset" --sources "$raw/sources.json"
python -m rag_engine.cli.index --docs-root "$dataset/documents" \
  --database-path "$dataset/index" --collection benchmark \
  --embedding-model "$embedding" --reranker none

# Evaluate that same application interface over labelled questions:
python -m rag_eval.benchmarks.run "$dataset" --cases "$raw/cases.jsonl" \
  --embedding-model "$embedding" --reranker none \
  --output output/linuxcnc/retrieval/linuxcnc-application.json
```

For interactive questions, [serve the index with FastAPI](../SETUP.md#serve-your-own-documents)
and set `RAG_RERANKER=none` to use the same hybrid search order as this example.
Pass `--reranker cross_encoder --cross-encoder-model MODEL_OR_PATH` to both
indexing and evaluation to include the selected reranker's tokenizer at build
time. The evaluator also accepts `--chunk-limit`, `--file-limit`,
`--char-budget`, and `--evidence-rank-limit` for experiments. Use `--model qwen3:4b`
to evaluate generation through Ollama. The default evaluates retrieval only.
`--limit 40 --seed 42` selects a reproducible sample
with both answerability classes when possible; omit `--limit` for all cases.

For a retrieval-only concurrency comparison, use `--concurrent-requests 4` in
both runs and vary `--retrieval-workers` between 1 and 4. The report includes
queries per second and retrieval latency percentiles, including time waiting for
a worker. The runner warms the shared runtime before timing and scores results
after the timed batch.

Use fresh ingestion directories, indexes, and output files. Earlier prepared
corpora and indexes used different source identifiers; rebuild through the new
pipeline rather than mixing them with new evaluation labels.

## Read the results

Each case saves the complete application result: question, retrieval metadata,
exact evidence text, original source and PDF pages, and optional cited answer.
Evaluation fields sit beside that result and are never passed to the service.
Use `--k` to score the first $k$ returned passages and the first $k$ distinct
citations in answer order. The default is 5. Retrieval, generation, and full-answer
cosine similarity use their existing inputs.

- **Gold source recall:** fraction of labelled original documents represented
  in selected evidence, averaged per labelled case.
- **Gold page recall:** fraction of labelled PDF pages represented in selected
  evidence. Finding the right manual alone does not pass this measure.
- **Gold section recall:** fraction of labelled headings represented in selected
  evidence from the correct document. LinuxCNC uses this alongside document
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

See the [retrieval baseline](benchmark-results/README.md#retrieval-baseline) for the
controlled comparisons of hybrid search and reranking. The runs below measure
coverage in evidence returned by the application.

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
The default judge runs locally through Ollama. Follow the [service setup](../SETUP.md)
to prepare the index and model, then run the example batch.

```bash
PYTHONPATH=src python -m rag_eval.run_all --cases examples/questions.jsonl
```
