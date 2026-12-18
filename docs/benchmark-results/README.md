# Retrieval benchmark results

The tables report retrieval quality before answer generation. Hit@1 measures the first suggestion. Hit@3 credits a relevant result anywhere in the first three distinct pages or articles. For NFCorpus, nDCG@10 also rewards placing more relevant studies higher.

## Selected results

| Benchmark | Search space | Scored queries | Ranking | Hit@1 | Hit@3 | Comparison |
|---|---|---:|---|---:|---:|---|
| [TechQA Full](short-documents/current/techqa.md) | 28,481 articles | 160 | ModernBERT | **50.00%** | 63.75% | 11 more first-place hits than hybrid alone |
| [TechQA Full](short-documents/current/techqa.md) | 28,481 articles | 160 | 75% hybrid blend | 45.63% | **70.00%** | 10 more top-three hits than ModernBERT alone |
| [TechQA curated](short-documents/current/techqa.md) | 496 articles | 160 | 75% hybrid blend | **85.63%** | 90.63% | Three more first-place hits than hybrid on the same index |
| [TechQA curated](short-documents/current/techqa.md) | 496 articles | 160 | Hybrid, 256-token index | 85.00% | **95.00%** | Highest top-three coverage across curated indexes |
| [NFCorpus](short-documents/current/nfcorpus.md) | 3,633 studies | 323 | 50% hybrid blend | **48.92%** | **63.16%** | Project nDCG@10 rose from 0.3392 to 0.3499 over hybrid |
| [PM209](long-manuals/current/pm209.md) | 2,003 OCR pages | 3,924 | ModernBERT | **70.49%** | **84.07%** | 67 more first-place hits than the 15% hybrid blend |

[LinuxCNC](section-retrieval/current/linuxcnc.md) tied at 100% mean section recall@5 for both rankings on seven labelled questions. The separate [TechManualQA ablations](#manual-retrieval-ablations) use the earlier audited 594-question evaluation.

Hybrid retrieval combines BGE-M3 and BM25 with reciprocal rank fusion. In the 512-token runs, ModernBERT scores the first 25 chunks. A blend percentage is the share of the final score assigned to hybrid retrieval. Each row describes one observed run. Selection on these questions makes these development comparisons.

## Published benchmarks

| Dataset | Published reference | Interpretation |
|---|---|---|
| NFCorpus | [BEIR, Table 2](https://arxiv.org/pdf/2104.08663#page=7) · BM25 0.325, BM25 + cross-encoder 0.350 | Using linear gains, the project blend scored 0.3490 nDCG@10. |
| TechQA | [NAACL Industry, Table 3](https://aclanthology.org/2021.naacl-industry.23/) · BERT retriever 45.58% R@1 | Published ranking uses 50 candidates per query. The project searches the selected corpus end to end. |
| PM209 | [MPMQA, Table 4](https://ojs.aaai.org/index.php/AAAI/article/view/26634) · URA 81.8% R@1 | Published scores are page-weighted within manuals. The project searches across manuals and averages over questions. |

## Corpus structure

| Benchmark | Typical source and length | Where similar material occurs | What the ranking must identify |
|---|---|---|---|
| TechManualQA | Long manual for a product or product family · about 17,586 words | Within a manual, the same component can appear in a specification table, operating procedure and safety warning. Similar products can also share instructions. | The labeled PDF page, even when another section gives the same answer |
| IBM TechQA | Short IBM support article · 433 words in the curated corpus | Separate articles can describe the same product, symptom or error. The distinguishing detail may be a version, cause or resolution. | The particular support article labeled for the question |
| BEIR NFCorpus | Biomedical research title and abstract · 250 words | Independent studies can address the same topic. Several documents can have positive relevance judgments for one query. | An ordering that places relevant studies early, with graded credit for nDCG |

Lengths are median word counts per source before chunking, using word sequences from the local Markdown for 20 manuals and 496 curated support articles, and title plus abstract for 3,633 NFCorpus records. Topic overlap describes shared subject matter. These runs did not measure duplicate text or establish that overlap caused the reranking results.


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
  analysis](long-manuals/legacy/pm209.md) covers possible manual overlap.
  The latest short-document runs favour different blends by metric.
- A warm 12-question CPU sample with eight threads and batches of eight measured
  median scoring time for 25 candidates. MiniLM with manual titles took 0.234 s,
  ModernBERT with headings 1.442 s, and DeBERTa with titles 13.561 s. These
  timings exclude candidate search and generation. Production latency is unknown.

[Configure retrieval](../../SETUP.md#retrieval-profiles) · [Run the current pipeline](../benchmarks.md#compare-retrieval-setups)

## Detailed results

| Corpus group | Benchmark | Current setups | Legacy setups |
|---|---|---|---|
| Long manuals | TechManualQA | [Current](long-manuals/current/techmanualqa.md) | [Legacy](long-manuals/legacy/techmanualqa.md) |
| Long manuals | PM209 · held-out transfer | [Current](long-manuals/current/pm209.md) | [Legacy](long-manuals/legacy/pm209.md) |
| Short documents | IBM TechQA | [Current](short-documents/current/techqa.md) | [Legacy](short-documents/legacy/techqa.md) |
| Short documents | BEIR NFCorpus | [Current](short-documents/current/nfcorpus.md) | [Legacy](short-documents/legacy/nfcorpus.md) |
| Section retrieval | LinuxCNC | [Current](section-retrieval/current/linuxcnc.md) | [Legacy](section-retrieval/legacy/linuxcnc.md) |
