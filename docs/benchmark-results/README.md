# Retrieval benchmark results

TechManualQA uses page-bounded chunks verified to fit the embedder. TechQA uses tokenizer-budgeted chunks with zero embedding truncation. Stage 1 retrieves candidate chunks. Stage 2 optionally reranks them or combines reranker and retrieval scores. Each Stage 2 input limit applies to the query and passage together.

**Model names.** MiniLM dense uses `sentence-transformers/all-MiniLM-L6-v2`. MiniLM CE uses `cross-encoder/ms-marco-MiniLM-L6-v2`. Qwen 0.6B denotes `Qwen3-Reranker-0.6B`, and Qwen 4B embedding runs use `Qwen3-Embedding-4B`.

## Corpus structure

| Benchmark | Typical source and length | Where similar material occurs | What the ranking must identify |
|---|---|---|---|
| TechManualQA | Long manual for a product or product family · about 17,586 words | Within a manual, the same component can appear in a specification table, operating procedure and safety warning. Similar products can also share instructions. | The labeled PDF page, even when another section gives the same answer |
| IBM TechQA | Short IBM support article · 433 words in the curated corpus | Separate articles can describe the same product, symptom or error. The distinguishing detail may be a version, cause or resolution. | The particular support article labeled for the question |
| BEIR NFCorpus | Biomedical research title and abstract · 250 words | Independent studies can address the same topic. Several documents can have positive relevance judgments for one query. | An ordering that places relevant studies early, with graded credit for nDCG |

Lengths are median word counts per source before chunking, using word sequences from the local Markdown for 20 manuals and 496 curated support articles, and title plus abstract for 3,633 NFCorpus records. Topic overlap describes shared subject matter. These runs did not measure duplicate text or establish that overlap caused the reranking results.


## Retrieval baseline

Use these [PR #6](https://github.com/GyDeen/local-rag-engine/pull/6) runs as the comparison for future retrieval changes. Keep the queries, labels, index and candidate budget fixed when comparing ranking methods. Each arrow shows the change from hybrid search to reranking.

1. Search the full corpus using the question alone. Retrieve up to 50 candidates each from BGE-M3 and BM25. Combine their ranks using equal-weight reciprocal rank fusion with a rank constant of 60. Keep the first 25 chunks.
2. Score those same chunks with `gte-reranker-modernbert-base` using a 512-token query and passage limit and zero Stage 1 score weight. Include section headings for TechManualQA and TechQA. Use stored text for PM209 and title plus abstract for NFCorpus.
3. Count each distinct page or document once, in order of first appearance, before stitching or expanding evidence. Hit@1 and Hit@3 count questions with at least one relevant result at that depth.

The application defaults use a MiniLM cross-encoder and a 15% Stage 1 weight. The benchmark settings above apply to the recorded experiments only.

| Corpus group | Benchmark and scope | Hit@1 | Hit@3 | nDCG@10 |
|---|---|---:|---:|---:|
| Long manuals | TechManualQA · 594 queries, manual unknown | 408 (68.7%) → 495 (83.3%) | 525 (88.4%) → 561 (94.4%) | — |
| Long manuals | PM209 · 3,925 queries, manual unknown | 2,133 (54.3%) → 2,768 (70.5%) | 2,903 (74.0%) → 3,326 (84.7%) | — |
| Short documents | IBM TechQA · 160 queries, 496 articles | 136 (85.0%) → 114 (71.2%) | 152 (95.0%) → 144 (90.0%) | — |
| Short documents | BEIR NFCorpus · 323 queries, 3,633 documents | 155 (48.0%) → 142 (44.0%) | 208 (64.4%) → 195 (60.4%) | 0.3430 → 0.3371 |

The gold page was present in the 25 chunks for **587/594 (98.8%)** TechManualQA queries and **3,618/3,925 (92.2%)** PM209 queries. Report this coverage alongside Hit@1 and Hit@3 when changing candidate selection.

## Detailed results

| Corpus group | Benchmark | Current setups | Legacy setups |
|---|---|---|---|
| Long manuals | TechManualQA | [Current](long-manuals/current/techmanualqa.md) | [Legacy](long-manuals/legacy/techmanualqa.md) |
| Long manuals | PM209 · held-out transfer | [Current](long-manuals/current/pm209.md) | — |
| Short documents | IBM TechQA | [Current](short-documents/current/techqa.md) | [Legacy](short-documents/legacy/techqa.md) |
| Short documents | BEIR NFCorpus | [Current](short-documents/current/nfcorpus.md) | — |
| Section retrieval | LinuxCNC | — | [Legacy](section-retrieval/legacy/linuxcnc.md) |
