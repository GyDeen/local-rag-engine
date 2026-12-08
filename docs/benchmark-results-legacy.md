# Historical retrieval benchmarks

[Current retrieval benchmarks](benchmark-results.md)

**Model names.** MiniLM dense uses `sentence-transformers/all-MiniLM-L6-v2`. MiniLM CE uses `cross-encoder/ms-marco-MiniLM-L6-v2`. Qwen 0.6B denotes `Qwen3-Reranker-0.6B`, and Qwen 4B embedding runs use `Qwen3-Embedding-4B`.

## TechManualQA · legacy or truncated indexes

### Page-bounded Markdown · MiniLM embedder · embedding truncation

Same page-bounded chunk text as the BGE-M3 index. Some chunks exceed MiniLM's **256-token** embedding cap. The run retrieves 50 chunks and ranks distinct pages by their first occurrence in the ranked chunks.

| Manual | Ranking | Page Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---|---:|---:|---:|---:|
| Unknown | Dense | 320/594 | 439/594 | 478/594 | 0.6503 |
| Unknown | MiniLM CE | 427/594 | 518/594 | 536/594 | 0.7978 |
| Supplied | Dense | 391/594 | 526/594 | 553/594 | 0.7738 |
| Supplied | MiniLM CE | 471/594 | 560/594 | 570/594 | 0.8688 |

[Saved page ranks](../output/techmanualqa/retrieval/techmanualqa-page-bounded-known-manual-20261125.json)

### Legacy Markdown · MiniLM embedder · embedding truncation

Chunks can cross PDF page boundaries. Some exceed MiniLM's 256-token cap. The full run uses 50 candidates, up to three manuals and stitched evidence. These columns score page coverage within returned evidence.

| Corpus | Manual | Ranking | Gold page in first stitched passage | Gold page anywhere in evidence |
|---|---|---|---:|---:|
| Full 20 manuals | Unknown | Dense | — | 467/594 |
| Full 20 manuals | Unknown | MiniLM CE | 417/594 | 533/594 |

[Legacy retrieval](../data/README.md#completed-shared-ingestion-runs) · [First-passage audit](../output/techmanualqa/diagnostics/evidence-quality/techmanualqa-top1-audit-20261125.md)

### Legacy Markdown · BGE-M3 · no embedding truncation

Same cross-page chunk text as the legacy MiniLM index. All chunks fit BGE-M3. The full run uses 50 candidates and returns evidence across up to three manuals.

| Corpus | Manual | Ranking | Gold page anywhere in evidence |
|---|---|---|---:|
| Full 20 manuals | Unknown | Dense | 526/594 |

[Legacy embedding comparison](../data/README.md#completed-shared-ingestion-runs)

### Historical 12-manual subset · page-per-file export · MiniLM embedder

The older converter exported one Markdown file per PDF page. Embedding truncation was unaudited. This run sampled 40 questions, used 50 candidates and returned evidence from up to three source files.

| Ranking | Evidence setup | Gold source recall on 34 answerable questions |
|---|---|---:|
| Dense | Individual chunks | 67.6% |
| Dense | Stitched sections | 67.6% |

[Historical subset results](benchmarks.md#initial-retrieval-comparison)

## IBM TechQA · legacy indexes

Article ranking uses 160 answerable DEV questions. Stitched exact match uses 158 nonempty answers.

### Full corpus · legacy Markdown · MiniLM embedder · embedding truncation

Article chunks can exceed the 256-token embedding cap. Exact cosine retrieves 100 candidates and keeps one chunk per article across up to five articles when the article is unknown. With the gold article supplied, it keeps up to five chunks from that article. MiniLM CE and Qwen 0.6B use 512-token reranker inputs. Fusion uses equal-weight min-max scores.

| Gold article | Metric | Dense | MiniLM CE | Qwen 0.6B | Dense + MiniLM CE | Dense + Qwen 0.6B |
|---|---|---:|---:|---:|---:|---:|
| Unknown | Article Recall@1 | 62/160 | 61/160 | 62/160 | **68/160** | 65/160 |
| Unknown | Article Recall@3 | — | — | — | — | — |
| Unknown | Article Recall@5 | — | — | — | — | — |
| Unknown | Article MRR@10 | — | — | — | — | — |
| Unknown | Stitched exact match | 51/158 | 52/158 | 55/158 | **56/158** | 55/158 |
| Supplied | Stitched exact match | 123/158 | **126/158** | **126/158** | 125/158 | 124/158 |

[Saved full-corpus results](../output/techqa/diagnostics/full-corpus-manual-scope-20261203/RESULTS.md)

### Curated 496 articles · legacy Markdown · MiniLM embedder at 256 tokens · embedding truncation

The legacy full index was filtered to the curated articles. The repeatable CE baseline retrieves 50 chunks, keeps up to two per article across ten articles, picks each article's best chunk by CE and fuses dense and CE ranks.

| Retrieval | Ranking setup | Article Recall@1 | Recall@3 | Recall@5 | MRR@10 | Stitched exact match |
|---|---|---:|---:| ---: | ---: | ---: |
| Filtered vector index search | Dense + MiniLM CE, best of two + equal reciprocal-rank fusion | 132/160 | — | — | — | 107/158 |
| Exact cosine | Dense | 125/160 | — | — | — | 99/158 |
| Exact cosine | Dense + MiniLM CE, best of two + equal reciprocal-rank fusion | 131/160 | — | — | — | 106/158 |

[Original CE baseline](../output/techqa/diagnostics/reranking/matched-496-stitch-results.json)

### Curated 496 articles · legacy Markdown · MiniLM embedder at 512 tokens · embedding truncation

The same legacy article chunks were re-embedded at 512 tokens. Some chunks still exceed the cap. The original Qwen comparison used 100 candidates, five articles and one chunk per article. The later embedding-window run used exact cosine with 50 candidates and ten articles. This table preserves those settings by row.

| Candidate setup | Ranking setup | Article Recall@1 | Recall@3 | Recall@5 | MRR@10 | Stitched exact match |
|---|---|---:|---:| ---: | ---: | ---: |
| 100 → 5 articles, one chunk each | Dense | 125/160 | — | — | — | 96/158 |
| 100 → 5 articles, one chunk each | MiniLM CE, 512 tokens | 120/160 | — | — | — | 96/158 |
| 100 → 5 articles, one chunk each | Qwen 0.6B, 256 tokens | 122/160 | — | — | — | 97/158 |
| 100 → 5 articles, one chunk each | Dense + MiniLM CE, reciprocal-rank fusion | 125/160 | — | — | — | 98/158 |
| 100 → 5 articles, one chunk each | Dense + Qwen 0.6B, reciprocal-rank fusion | 126/160 | — | — | — | 100/158 |
| 50 → 10 articles | Dense, exact cosine | 125/160 | — | — | — | 96/158 |
| 50 → 10 articles, up to two chunks each | Dense + MiniLM CE, CE selects best chunk and ranks are fused | 130/160 | — | — | — | 106/158 |

[Embedding-window comparison](../output/techqa/diagnostics/reranking/window-512/comparison.md)

## LinuxCNC · historical section retrieval

### Legacy Markdown · MiniLM embedder · embedding truncation unaudited

The index uses two converted HTML documents. The transfer run retrieves 50 candidates and keeps up to ten distinct candidates. The score requires the correct source and section heading at rank 1.

| Ranking setup | Section Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---:|---:|---:|---:|
| Dense | 3/7 | 6/7 | 7/7 | 0.6786 |
| MiniLM CE | 5/7 | 7/7 | 7/7 | 0.8571 |
| Dense + MiniLM CE, equal fusion | 5/7 | 7/7 | 7/7 | 0.8095 |
| Dense + MiniLM CE, frozen learned fusion | 5/7 | 7/7 | 7/7 | 0.8571 |

[Saved section ranking](../output/techmanualqa/diagnostics/reranking/frozen-transfer-techqa-linuxcnc-20261201.json)
