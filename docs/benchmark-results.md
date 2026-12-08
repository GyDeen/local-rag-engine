# Retrieval benchmark results by index

**Dense** ranks by embedding similarity. **MiniLM embedder** is `sentence-transformers/all-MiniLM-L6-v2`. **MiniLM CE** is `cross-encoder/ms-marco-MiniLM-L6-v2`. **BGE-M3** is `BAAI/bge-m3`. **Qwen 0.6B** is `Qwen/Qwen3-Reranker-0.6B`. **Qwen 4B** below is the separate embedding model `Qwen/Qwen3-Embedding-4B`.

Embedding truncation refers to the stored chunk fed to the embedder. Reranker truncation depends on the combined query and chunk, plus the template for Qwen. A supplied manual or article filters the search to the gold document before retrieval.

A dash in a rank metric column means the saved output lacks the ranks needed to compute it. Page metrics deduplicate PDF-page pairs in first-occurrence order.

## TechManualQA · PDF page retrieval

Page Recall@1 requires the correct PDF and page at rank 1. Scores use the audited labels. The full run covers 594 scoreable questions. The curated run covers 90 answerable questions from LG, Makita, and Omron.

### December 8 reranker comparison · hybrid top 25 · manual unknown

BGE-M3 dense retrieval and BM25 selected 25 chunks per question from all 20 manuals. Both rerankers completed all 594 questions. Each row shows the metadata prefix and Stage 1 score weight that gave that model its best Page@1. A 0% weight uses the reranker alone to order the hybrid shortlist.

| Reranker | Metadata prefix | Stage 1 weight | Page@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| **ModernBERT** | Section heading | 0% | **495/594 (83.3%)** | **561/594 (94.4%)** | **573/594 (96.5%)** | **586/594 (98.7%)** | **0.8916** |
| DeBERTa | Manual title | 30% | 452/594 (76.1%) | 546/594 (91.9%) | 561/594 (94.4%) | 584/594 (98.3%) | 0.8435 |

ModernBERT scored 494/594 at Page@1 with passage text alone. The section heading added one net hit. Median reranking time on the Mac CPU was 1.44 s per query for ModernBERT. DeBERTa took 13.56 s per query in a separate 12-query timing sample. These timings cover reranking 25 chunks.

### Page-bounded Markdown · BGE-M3 · no embedding truncation

Chunks stay within a PDF page. The chunker targets 1,000 characters with up to 100 characters of page-local overlap. All chunks fit the BGE-M3 embedding window. Some Qwen prompts exceed its 512-token cap.

The matched runs use exact cosine. With the manual unknown, they keep the highest dense-ranked page representative from each of up to ten manuals. With the manual supplied, they keep up to ten distinct pages. Both rerankers use a 512-token cap. Fusion uses equal-weight per-query min-max scores. The original CE run scores the chunk pool before deduplicating pages.

| Corpus | Manual | Candidates | Dense | MiniLM CE | Qwen 0.6B | Dense + MiniLM CE | Dense + Qwen 0.6B | Original CE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Curated 3 manuals | Unknown | 50 or 100 | 67/90 | 69/90 | **70/90** | 68/90 | 69/90 | — |
| Curated 3 manuals | Supplied | 50 or 100 | 71/90 | 76/90 | 70/90 | **77/90** | 74/90 | — |
| Full 20 manuals | Unknown | 50 | 392/594 | 407/594 | **411/594** | 404/594 | 406/594 | 437/594 |
| Full 20 manuals | Unknown | 100 | 392/594 | 407/594 | **411/594** | 405/594 | 406/594 | — |
| Full 20 manuals | Supplied | 50 | 446/594 | 459/594 | 446/594 | 471/594 | **472/594** | 474/594 |
| Full 20 manuals | Supplied | 100 | 446/594 | 459/594 | 446/594 | 471/594 | **472/594** | — |

[Saved original CE](../output/techmanualqa/embeddings/techmanualqa-page-bounded-bge-m3-20261125.json) · [Curated Qwen](../output/techmanualqa/diagnostics/page-retrieval/CURATED-PAGE-RECALL-RESULTS.md) · [Full Qwen](../output/techmanualqa/diagnostics/page-retrieval/CANDIDATE-BUDGET-RESULTS.md)

**Saved BGE-M3 dense and original cross-encoder page ranks**

| Manual | Ranking | Page Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---|---:|---:|---:|---:|
| Unknown | Dense | 392/594 | 508/594 | 539/594 | 0.7667 |
| Unknown | MiniLM CE | 437/594 | 538/594 | 557/594 | 0.8235 |
| Supplied | Dense | 446/594 | 562/594 | 579/594 | 0.8502 |
| Supplied | MiniLM CE | 474/594 | 563/594 | 576/594 | 0.8748 |

### Hybrid search weight sweep · page-bounded BGE-M3 · manual unknown

Reused the page-bounded BGE-M3 Chroma index and the audited TechManualQA labels. Dense and BM25 each contributed up to 50 candidates to reciprocal rank fusion (RRF), and reranking used a shortlist of up to 50 candidates in each mode. Page Recall@1 scores the PDF and page of the highest-ranked chunk before stitching.

The MiniLM cross-encoder used a 512-token input cap for this benchmark. The weight controls the contribution of the normalized hybrid Stage 1 score during reranking. A weight of zero uses the cross-encoder alone on the hybrid shortlist. A weight of one reproduces the hybrid Stage 1 ranking.

| Stage 1 | Ranking | Stage 1 weight | Page Recall@1 | Page Recall@3 | Page Recall@5 | Page MRR@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Dense only | Stage 1 | — | 392/594 (66.0%) | 508/594 | 539/594 | 0.7667 |
| Hybrid RRF | Stage 1 | — | 408/594 (68.7%) | 525/594 | 551/594 | 0.7944 |
| Dense only | MiniLM cross-encoder | — | 437/594 (73.6%) | 538/594 | 557/594 | 0.8235 |
| Hybrid RRF | MiniLM cross-encoder | 0 | 438/594 (73.7%) | 540/594 | 561/594 | 0.8258 |
| Hybrid RRF | MiniLM cross-encoder | 0.05 | 439/594 (73.9%) | 542/594 | 563/594 | 0.8298 |
| Hybrid RRF | MiniLM cross-encoder | 0.15 | **442/594 (74.4%)** | 540/594 | 562/594 | 0.8336 |
| Hybrid RRF | MiniLM cross-encoder | 0.3 | 439/594 (73.9%) | 540/594 | 563/594 | 0.8319 |
| Hybrid RRF | MiniLM cross-encoder | 0.5 | **442/594 (74.4%)** | 539/594 | 565/594 | 0.8334 |
| Hybrid RRF | MiniLM cross-encoder | 0.75 | 438/594 (73.7%) | 539/594 | 561/594 | 0.8289 |
| Hybrid RRF | MiniLM cross-encoder | 1 | 408/594 (68.7%) | 525/594 | 551/594 | 0.7944 |

The correct page was in the shortlist for 587/594 dense queries (98.8%) and 590/594 hybrid queries (99.3%). Warm Stage 1 median latency was 12.1 ms for dense and 25.5 ms for hybrid, timed before reranking with query embeddings already available.

### Hybrid RRF · Qwen 0.6B and MiniLM fusion · manual unknown

Reused the page-bounded BGE-M3 index and audited TechManualQA labels. Hybrid retrieval used the same Stage 1 budget as the weight sweep above, then kept the highest-ranked chunk per manual for up to ten manuals, following the earlier matched page benchmark. Every row below scores the same shortlist. Both rerankers used a 512-token input cap, including the full Qwen template.

Fusion averages the models’ per-query min-max scores, using MiniLM logits and Qwen yes/no log-odds. The Stage 1 weight blends that average with the normalized RRF score. Page Recall@1 scores the PDF and page of the top-ranked chunk before stitching.

| Ranking | Stage 1 weight | Page Recall@1 | Page Recall@3 | Page Recall@5 | Page MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hybrid RRF (Stage 1) | — | 408/594 (68.7%) | 444/594 | 454/594 | 0.7203 |
| MiniLM cross-encoder | 0 | 423/594 (71.2%) | 453/594 | 455/594 | 0.7360 |
| Qwen3-Reranker-0.6B | 0 | 421/594 (70.9%) | 455/594 | 456/594 | 0.7350 |
| MiniLM + Qwen 0.6B | 0 | 427/594 (71.9%) | 454/594 | 456/594 | 0.7416 |
| MiniLM + Qwen 0.6B | 0.15 | **429/594 (72.2%)** | 455/594 | 456/594 | 0.7434 |
| MiniLM + Qwen 0.6B | 0.50 | 426/594 (71.7%) | 455/594 | 456/594 | 0.7400 |

### Hybrid RRF · Qwen 0.6B and MiniLM fusion · full chunk shortlist

Reused the page-bounded BGE-M3 index and audited TechManualQA labels. Hybrid retrieval passed the full top-50 chunk shortlist to reranking with the manual unknown. Every row below scores the same shortlist. Both rerankers used a 512-token input cap, including the full Qwen template.

Fusion averages the models’ per-query min-max scores, using MiniLM logits and Qwen yes/no log-odds. The Stage 1 weight blends that average with the normalized RRF score. Page Recall@1 scores the PDF and page of the top-ranked chunk before stitching.

| Ranking | Stage 1 weight | Page Recall@1 | Page Recall@3 | Page Recall@5 | Page MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hybrid RRF (Stage 1) | — | 408/594 (68.7%) | 525/594 | 551/594 | 0.7944 |
| MiniLM cross-encoder | 0 | 438/594 (73.7%) | 540/594 | 561/594 | 0.8258 |
| Qwen3-Reranker-0.6B | 0 | 419/594 (70.5%) | 547/594 | 572/594 | 0.8163 |
| MiniLM + Qwen 0.6B | 0 | 450/594 (75.8%) | 549/594 | 571/594 | 0.8459 |
| MiniLM + Qwen 0.6B | 0.15 | **453/594 (76.3%)** | 550/594 | 574/594 | 0.8495 |
| MiniLM + Qwen 0.6B | 0.50 | 450/594 (75.8%) | 546/594 | 572/594 | 0.8445 |

### Page-bounded Markdown · MiniLM embedder · embedding truncation

Same page-bounded chunk text as the BGE-M3 index. Some chunks exceed MiniLM's **256-token** embedding cap. The run retrieves 50 chunks and ranks distinct pages by their first occurrence in the ranked chunks.

| Manual | Ranking | Page Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---|---:|---:|---:|---:|
| Unknown | Dense | 320/594 | 439/594 | 478/594 | 0.6503 |
| Unknown | MiniLM CE | 427/594 | 518/594 | 536/594 | 0.7978 |
| Supplied | Dense | 391/594 | 526/594 | 553/594 | 0.7738 |
| Supplied | MiniLM CE | 471/594 | 560/594 | 570/594 | 0.8688 |

[Saved page ranks](../output/techmanualqa/retrieval/techmanualqa-page-bounded-known-manual-20261125.json)

### Page-bounded Markdown · Qwen 4B embedder · no embedding truncation

Same page-bounded chunk text, full 20-manual corpus, plain queries without a retrieval prompt, and 50 candidates. MiniLM CE scores chunks before deduplicating pages.

| Manual | Ranking | Page Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---|---:|---:|---:|---:|
| Unknown | Dense | 368/594 | 499/594 | 526/594 | 0.7352 |
| Unknown | MiniLM CE | 439/594 | 540/594 | 556/594 | 0.8248 |
| Supplied | Dense | 429/594 | 548/594 | 573/594 | 0.8247 |
| Supplied | MiniLM CE | 474/594 | 564/594 | 577/594 | 0.8763 |

[Saved embedding comparison](../output/techmanualqa/embeddings/techmanualqa-page-bounded-qwen3-4b-unprompted-20261125.json)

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

## IBM TechQA · article retrieval

All tables use the same 160 answerable DEV questions. Article Recall@1 scores the top-ranked Technote. Stitched exact match checks for the normalized answer in stitched evidence from the winning gold article, on the 158 questions with a nonempty reference.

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

### Full corpus · token-aligned Markdown · MiniLM embedder · no embedding truncation

Each chunk fits the 256-token embedding window, with zero token overlap. Retrieval and ranking use the same settings as the full legacy run. Some Qwen prompts still exceed 512 tokens.

| Gold article | Metric | Dense | MiniLM CE | Qwen 0.6B | Dense + MiniLM CE | Dense + Qwen 0.6B |
|---|---|---:|---:|---:|---:|---:|
| Unknown | Article Recall@1 | 63/160 | 68/160 | **71/160** | 70/160 | 65/160 |
| Unknown | Article Recall@3 | — | — | — | — | — |
| Unknown | Article Recall@5 | — | — | — | — | — |
| Unknown | Article MRR@10 | — | — | — | — | — |
| Unknown | Stitched exact match | 48/158 | 54/158 | **57/158** | 54/158 | 53/158 |
| Supplied | Stitched exact match | 119/158 | **121/158** | 119/158 | **121/158** | 120/158 |

[Saved full-corpus results](../output/techqa/diagnostics/full-corpus-manual-scope-20261203/RESULTS.md) · [Truncation audit](../output/techqa/diagnostics/full-corpus-manual-scope-20261203/INDEX-AUDIT.md)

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

### Curated 496 articles · token-aligned Markdown · MiniLM embedder · no embedding truncation

Chunks fit the 256-token embedding window with zero token overlap. The five-article comparison uses exact cosine. The separate ten-article CE runs use best-of-two chunk selection and equal reciprocal-rank fusion. The hybrid runs take 100 candidates per retriever before reciprocal-rank fusion with constant 60. Qwen's token cap covers the complete prompt.

| Candidate setup | Ranking setup | Article Recall@1 | Recall@3 | Recall@5 | MRR@10 | Stitched exact match |
|---|---|---:|---:| ---: | ---: | ---: |
| 100 → 5 articles, one chunk each | Dense | 124/160 | — | — | 0.8450 | 97/158 |
| 100 → 5 articles, one chunk each | MiniLM CE, 512 tokens | 118/160 | — | — | 0.8116 | 94/158 |
| 100 → 5 articles, one chunk each | Dense + MiniLM CE, min-max | 129/160 | — | — | 0.8646 | 101/158 |
| 100 → 5 articles, one chunk each | Qwen 0.6B, 256 tokens | 120/160 | — | — | 0.8315 | 97/158 |
| 100 → 5 articles, one chunk each | Qwen 0.6B, 512 tokens | 130/160 | — | — | 0.8716 | 102/158 |
| 100 → 5 articles, one chunk each | Dense + Qwen 0.6B, 256 tokens, min-max | 129/160 | — | — | 0.8658 | 100/158 |
| 100 → 5 articles, one chunk each | Dense + Qwen 0.6B, 512 tokens, min-max | **134/160** | — | — | 0.8859 | **105/158** |
| 100 → 5 articles, one chunk each | Dense + MiniLM CE + Qwen 0.6B, 256 tokens, z-score | 127/160 | — | — | 0.8575 | 99/158 |
| 100 → 5 articles, one chunk each | Dense + MiniLM CE + Qwen 0.6B, 512 tokens, z-score or min-max | 133/160 | — | — | 0.8786 | 103/158 |
| 100 → 5 articles, one chunk each | Z-score cascade, 512-token Qwen on 46 of 160 queries | 133/160 | — | — | 0.8781 | 103/158 |
| 50 or 100 → 10 articles, up to two chunks each | Dense + MiniLM CE, best of two | 126/160 | — | — | — | 102/158 |
| 50 → 10 articles, up to two chunks each | Dense + GTE ModernBERT reranker, best of two | 120/160 | — | — | — | 97/158 |
| 50 → 10 articles, up to two chunks each | Dense + Mixedbread DeBERTa reranker, best of two | 124/160 | — | — | — | 94/158 |
| BM25 + Dense → 10 articles, up to two chunks each | Stage 1 reciprocal-rank fusion | 134/160 | — | — | 0.8766 | 100/158 |
| BM25 + Dense → 10 articles, up to two chunks each | Stage 1 + MiniLM CE, min-max | 129/160 | — | — | 0.8616 | 103/158 |
| BM25 + Dense → 10 articles, up to two chunks each | Stage 1 + MiniLM CE + gated 512-token Qwen, z-score | 133/160 | — | — | 0.8749 | 105/158 |

The larger CE runs used `gte-reranker-modernbert-base` and `mixedbread-ai/mxbai-rerank-base-v1`, each with a 512-token pair cap.

[Fusion results](../output/techqa/diagnostics/reranker-fusion-20261203/RESULTS.md) · [CE model comparison](../output/techqa/diagnostics/chunker-comparison/reranker-summary.json) · [100-candidate CE run](../output/techqa/diagnostics/chunker-comparison/minilm-100.json)

### Curated 496 articles · token-aligned Markdown · BGE-M3 · no embedding truncation

The same articles were split with a 256-token budget measured using BGE-M3's tokenizer and zero token overlap. Both the chunk boundaries and the embedder differ from the MiniLM index.

| Candidate setup | Ranking setup | Article Recall@1 | Recall@3 | Recall@5 | MRR@10 | Stitched exact match |
|---|---|---:|---:| ---: | ---: | ---: |
| 100 → 10 articles, up to two chunks each | Dense + MiniLM CE, best of two + equal reciprocal-rank fusion | 129/160 | — | — | — | 96/158 |

[BGE-M3 run](../output/techqa/diagnostics/chunker-comparison/bge-m3-100.json)

## LinuxCNC · section retrieval

### Legacy Markdown · MiniLM embedder · embedding truncation unaudited

The index uses two converted HTML documents. The transfer run retrieves 50 candidates and keeps up to ten distinct candidates. The score requires the correct source and section heading at rank 1.

| Ranking setup | Section Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---:|---:|---:|---:|
| Dense | 3/7 | 6/7 | 7/7 | 0.6786 |
| MiniLM CE | 5/7 | 7/7 | 7/7 | 0.8571 |
| Dense + MiniLM CE, equal fusion | 5/7 | 7/7 | 7/7 | 0.8095 |
| Dense + MiniLM CE, frozen learned fusion | 5/7 | 7/7 | 7/7 | 0.8571 |

[Saved section ranking](../output/techmanualqa/diagnostics/reranking/frozen-transfer-techqa-linuxcnc-20261201.json)
