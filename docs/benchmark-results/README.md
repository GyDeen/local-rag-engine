# Retrieval benchmark results

**Previous results.** All measurements below predate the new index requirements. The [planned TechManualQA run](long-manuals/techmanualqa-token-budget.md) will use a fresh, token-budgeted index.

TechManualQA uses page-bounded chunks verified to fit the embedder. TechQA uses tokenizer-budgeted chunks with zero embedding truncation. Stage 1 retrieves candidate chunks. Stage 2 optionally reranks them or combines reranker and retrieval scores. Each Stage 2 input limit applies to the query and passage together.

**Model names.** MiniLM dense uses `sentence-transformers/all-MiniLM-L6-v2`. MiniLM CE uses `cross-encoder/ms-marco-MiniLM-L6-v2`. Qwen 0.6B denotes `Qwen3-Reranker-0.6B`, and Qwen 4B embedding runs use `Qwen3-Embedding-4B`.

## Corpus structure

| Benchmark | Typical source and length | Where similar material occurs | What the ranking must identify |
|---|---|---|---|
| TechManualQA | Long manual for a product or product family · about 17,586 words | Within a manual, the same component can appear in a specification table, operating procedure and safety warning. Similar products can also share instructions. | The labeled PDF page, even when another section gives the same answer |
| IBM TechQA | Short IBM support article · 433 words in the curated corpus | Separate articles can describe the same product, symptom or error. The distinguishing detail may be a version, cause or resolution. | The particular support article labeled for the question |
| BEIR NFCorpus | Biomedical research title and abstract · 250 words | Independent studies can address the same topic. Several documents can have positive relevance judgments for one query. | An ordering that places relevant studies early, with graded credit for nDCG |

Lengths are median word counts per source before chunking, using word sequences from the local Markdown for 20 manuals and 496 curated support articles, and title plus abstract for 3,633 NFCorpus records. Topic overlap describes shared subject matter. These runs did not measure duplicate text or establish that overlap caused the reranking results.


## Results by benchmark group

Matched runs use BGE-M3 + BM25, followed by ModernBERT on the same top 25 candidates. Each arrow runs from Stage 1 to Stage 2. Hits count queries with a relevant page or document at the indicated depth.

| Corpus group | Benchmark and scope | Hit@1 | Hit@3 | nDCG@10 |
|---|---|---:|---:|---:|
| Long manuals | TechManualQA · 594 queries, manual unknown | 408 (68.7%) → 495 (83.3%) | 525 (88.4%) → 561 (94.4%) | — |
| Long manuals | PM209 · 3,925 queries, manual unknown | 2,133 (54.3%) → 2,768 (70.5%) | 2,903 (74.0%) → 3,326 (84.7%) | — |
| Short documents | IBM TechQA · 160 queries, 496 articles | 136 (85.0%) → 114 (71.2%) | 152 (95.0%) → 144 (90.0%) | — |
| Short documents | BEIR NFCorpus · 323 queries, 3,633 documents | 155 (48.0%) → 142 (44.0%) | 208 (64.4%) → 195 (60.4%) | 0.3430 → 0.3371 |

## Manual retrieval ablations

We selected the default ranking policy by Page@1 on TechManualQA, with MRR@10
as the tie-breaker. Hit@3 counts the first three distinct manual–page pairs.
For a product that shows three suggestions, the preferred settings may differ.

### Which stage helped?

The 594 questions cover 20 manuals. The target manual was hidden. On the same
page-bounded BGE-M3 index, dense retrieval found the right page first for
392 questions (66.0%) and within three for 508 (85.5%). Adding BM25 and
reciprocal rank fusion raised those counts to 408 (68.7%) and 525 (88.4%).

The following rows reuse the same top 25 chunks after fusing up to 50 hits
per channel. The ModernBERT rows vary one setting at a time relative to the
section-only, zero-weight row. Stage 1 weight refers to the final score blend.

| Ranking | Prefix | Stage 1 weight | Page@1 | Hit@3 | MRR@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| Hybrid only | — | 100% | 408 (68.7%) | 525 (88.4%) | 0.7944 |
| ModernBERT | None | 0% | 494 (83.2%) | 563 (94.8%) | 0.8906 |
| ModernBERT | Title | 0% | 485 (81.6%) | 558 (93.9%) | 0.8833 |
| ModernBERT | Title + section | 0% | 487 (82.0%) | 559 (94.1%) | 0.8851 |
| ModernBERT | Section | 0% | 495 (83.3%) | 561 (94.4%) | 0.8916 |
| ModernBERT | Section | 5% | 492 (82.8%) | 564 (94.9%) | 0.8918 |
| ModernBERT | Section | 15% | 489 (82.3%) | 567 (95.5%) | 0.8888 |
| ModernBERT | Section | 30% | 485 (81.6%) | 563 (94.8%) | 0.8832 |

Adding section headings to passage-only ModernBERT gained one net first-page
hit and lost two top-three hits. Relative to hybrid search, the selected
configuration corrected 105 first-page misses and displaced 18 correct pages.
A 15% blend with section headings placed six more pages in the top three
than the selected row, at a cost of six first-place hits.

### What transfers to the application?

- The saved manual runs used page-local chunks targeting 1,000 characters
  with up to 100 characters of overlap. The current default uses up to 512
  tokens with zero overlap. Both keep chunks within a PDF page.
- The saved scorer allowed passage truncation at 512 pair tokens. The runtime
  uses ModernBERT's native 8,192-token window. The historical weight sweep used
  per-query min-max normalization. The runtime's optional blend uses sigmoid
  model scores and normalized RRF scores. At zero weight only CE ordering matters.
- PM209 tested OCR text without a separate heading prefix. Its [sensitivity
  analysis](long-manuals/current/pm209.md) covers possible manual overlap.
  Both short-document datasets favoured hybrid search alone at ranks one and three.
- A warm 12-question CPU sample with eight threads and batches of eight measured
  median scoring time for 25 candidates. MiniLM with manual titles took 0.234 s,
  ModernBERT with headings 1.442 s, and DeBERTa with titles 13.561 s. These
  timings exclude candidate search and generation. Production latency is unknown.

[Configure retrieval](../../SETUP.md#retrieval-profiles) · [Run the current pipeline](../benchmarks.md#compare-retrieval-setups)

## Detailed results

| Corpus group | Benchmark | Current setups | Legacy setups |
|---|---|---|---|
| Long manuals | TechManualQA | [Current](long-manuals/current/techmanualqa.md) | [Legacy](long-manuals/legacy/techmanualqa.md) |
| Long manuals | PM209 · held-out transfer | [Current](long-manuals/current/pm209.md) | — |
| Short documents | IBM TechQA | [Current](short-documents/current/techqa.md) | [Legacy](short-documents/legacy/techqa.md) |
| Short documents | BEIR NFCorpus | [Current](short-documents/current/nfcorpus.md) | — |
| Section retrieval | LinuxCNC | — | [Legacy](section-retrieval/legacy/linuxcnc.md) |
