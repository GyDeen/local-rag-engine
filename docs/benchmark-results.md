# Historical retrieval benchmark results by index

See [selected results and published baselines](benchmark-results/README.md) for the latest comparisons.

**Dense** ranks by embedding similarity. **MiniLM embedder** is `sentence-transformers/all-MiniLM-L6-v2`. **MiniLM CE** is `cross-encoder/ms-marco-MiniLM-L6-v2`. **BGE-M3** is `BAAI/bge-m3`. **Qwen 0.6B** is `Qwen/Qwen3-Reranker-0.6B`. **Qwen 4B** below is the separate embedding model `Qwen/Qwen3-Embedding-4B`.

Embedding truncation refers to the stored chunk fed to the embedder. Reranker truncation depends on the combined query and chunk, plus the template for Qwen. A supplied manual or article filters the search to the gold document before retrieval.

## TechManualQA · PDF page retrieval

Page Recall@1 requires the correct PDF and page at rank 1. Scores use the audited labels. The full run covers 594 scoreable questions. The curated run covers 90 answerable questions from LG, Makita, and Omron.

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

#### MiniLM reranking with section and manual metadata

All four inputs use identical chunk shortlists from the existing 7,480-chunk BGE-M3 index. Dense retrieval uses exact cosine. Hybrid retrieval uses the top 50 dense and 50 BM25 hits with equal-weight RRF, then keeps the first 25 or 50 chunks. MiniLM alone orders each shortlist. The 594 audited questions cover 20 manuals. A hit requires the correct PDF and page.

| Retrieval · manual · chunks | MiniLM input | Page@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | Gained / lost at rank 1¹ |
|---|---|---:|---:|---:|---:|---:|---:|
| Dense · unknown · 25 | Passage only | 437/594 | 537/594 | 556/594 | 569/594 | 0.8210 | — |
| Dense · unknown · 25 | Section | 438/594 | 540/594 | 559/594 | 568/594 | 0.8232 | 5 / 4 |
| Dense · unknown · 25 | Manual | 439/594 | 535/594 | 559/594 | 569/594 | 0.8233 | 12 / 10 |
| Dense · unknown · 25 | Manual + section | 437/594 | 537/594 | 558/594 | 568/594 | 0.8216 | 13 / 13 |
| Dense · supplied · 25 | Passage only | 474/594 | 564/594 | 576/594 | 587/594 | 0.8750 | — |
| Dense · supplied · 25 | Section | 477/594 | 564/594 | 576/594 | 587/594 | 0.8792 | 5 / 2 |
| Dense · supplied · 25 | Manual | 475/594 | 562/594 | 577/594 | 587/594 | 0.8761 | 11 / 10 |
| Dense · supplied · 25 | Manual + section | 475/594 | 563/594 | 576/594 | 587/594 | 0.8769 | 12 / 11 |
| Hybrid · unknown · 25 | Passage only | 438/594 | 540/594 | 562/594 | 579/594 | 0.8272 | — |
| Hybrid · unknown · 25 | Section | 439/594 | 543/594 | 565/594 | 578/594 | 0.8290 | 5 / 4 |
| Hybrid · unknown · 25 | Manual | 442/594 | 540/594 | 564/594 | 578/594 | 0.8311 | 13 / 9 |
| Hybrid · unknown · 25 | Manual + section | 440/594 | 541/594 | 566/594 | 578/594 | 0.8293 | 13 / 11 |
| Hybrid · unknown · 50 | Passage only | 438/594 | 540/594 | 561/594 | 575/594 | 0.8258 | — |
| Hybrid · unknown · 50 | Section | 439/594 | 543/594 | 564/594 | 577/594 | 0.8282 | 5 / 4 |
| Hybrid · unknown · 50 | Manual | 441/594 | 541/594 | 563/594 | 576/594 | 0.8297 | 14 / 11 |
| Hybrid · unknown · 50 | Manual + section | 438/594 | 541/594 | 565/594 | 576/594 | 0.8268 | 13 / 13 |

¹ Paired against passage-only MiniLM on the same questions. Manual titles and section paths come from each candidate. Duplicates and generic page labels are omitted. Prefixes count toward MiniLM’s 512-token window. For historical index pairs that already exceed it, the benchmark truncates the passage identically across modes. The runtime retains its strict overflow check.

| Retrieval · manual · chunks | Gold page in shortlist | Oversized passage-only pairs | Questions with every pair within 512 | Page@1 on those questions (passage / section / manual / both) |
|---|---:|---:|---:|---|
| Dense · unknown · 25 | 578/594 | 270/14,850 | 394/594 | 298 / 297 / 298 / 295 |
| Dense · supplied · 25 | 590/594 | 259/14,850 | 421/594 | 344 / 346 / 342 / 344 |
| Hybrid · unknown · 25 | 587/594 | 267/14,850 | 384/594 | 288 / 289 / 291 / 289 |
| Hybrid · unknown · 50 | 590/594 | 539/29,700 | 264/594 | 200 / 200 / 200 / 199 |

On the 25-chunk hybrid shortlist, manual titles corrected 13 top pages and displaced 9. MRR@10 rose from 0.8272 to 0.8311. The correct manual ranked first on 546 questions in both runs. On the 25-chunk known-manual shortlist, section headings corrected 5 top pages and displaced 2. These small net gains support keeping metadata opt-in.

[Per-question ranks and paired changes](../output/techmanualqa/diagnostics/rerank-metadata/results.json)

#### ModernBERT and DeBERTa hybrid reranking

Best development settings on 594 audited TechManualQA questions, manual unknown. BGE-M3 and BM25 each retrieve 50 chunks. All models rerank the same top 25 RRF chunks with a 512-token pair or prompt cap. Each score stream is min-max normalized within the shortlist. Selection maximizes Page@1 with MRR@10 as tiebreaker.

| Model | Prefix | Stage 1 weight | Page@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| modernbert | section | 0 | 495/594 | 561/594 | 573/594 | 586/594 | 0.8916 |
| deberta | manual | 0.3 | 452/594 | 546/594 | 561/594 | 584/594 | 0.8435 |

[All prefix and weight combinations](../output/techmanualqa/diagnostics/rerank-metadata/three-models/weight-sweep.json)

#### CPU reranking latency on the 25-chunk hybrid shortlist

A warm timing sample used the same 12 TechManualQA questions, eight CPU threads, batch size 8, and one prefix per model. Timing covers tokenization and scoring after candidate construction.

| Reranker | Prefix | Median per query | Observed range |
|---|---|---:|---:|
| MiniLM CE | Manual | 0.234 s | 0.151–0.297 s |
| ModernBERT | Section | 1.442 s | 1.204–1.645 s |
| DeBERTa | Manual | 13.561 s | 7.456–17.549 s |

### Page-bounded Markdown · MiniLM embedder · embedding truncation

Same page-bounded chunk text as the BGE-M3 index. Some chunks exceed MiniLM's **256-token** embedding cap. The run retrieves 50 chunks and ranks distinct pages by their first occurrence in the ranked chunks.

| Corpus | Manual | Dense Page Recall@1 | MiniLM CE Page Recall@1 |
|---|---|---:|---:|
| Full 20 manuals | Unknown | 320/594 | **427/594** |
| Full 20 manuals | Supplied | 391/594 | **471/594** |

[Saved page ranks](../output/techmanualqa/retrieval/techmanualqa-page-bounded-known-manual-20261125.json)

### Page-bounded Markdown · Qwen 4B embedder · no embedding truncation

Same page-bounded chunk text, full 20-manual corpus, plain queries without a retrieval prompt, and 50 candidates. MiniLM CE scores chunks before deduplicating pages.

| Manual | Dense Page Recall@1 | MiniLM CE Page Recall@1 |
|---|---:|---:|
| Unknown | 368/594 | **439/594** |
| Supplied | 429/594 | **474/594** |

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
| Unknown | Stitched exact match | 51/158 | 52/158 | 55/158 | **56/158** | 55/158 |
| Supplied | Stitched exact match | 123/158 | **126/158** | **126/158** | 125/158 | 124/158 |

[Saved full-corpus results](../output/techqa/diagnostics/full-corpus-manual-scope-20261203/RESULTS.md)

### Full corpus · token-aligned Markdown · MiniLM embedder · no embedding truncation

Each chunk fits the 256-token embedding window, with zero token overlap. Retrieval and ranking use the same settings as the full legacy run. Some Qwen prompts still exceed 512 tokens.

| Gold article | Metric | Dense | MiniLM CE | Qwen 0.6B | Dense + MiniLM CE | Dense + Qwen 0.6B |
|---|---|---:|---:|---:|---:|---:|
| Unknown | Article Recall@1 | 63/160 | 68/160 | **71/160** | 70/160 | 65/160 |
| Unknown | Stitched exact match | 48/158 | 54/158 | **57/158** | 54/158 | 53/158 |
| Supplied | Stitched exact match | 119/158 | **121/158** | 119/158 | **121/158** | 120/158 |

[Saved full-corpus results](../output/techqa/diagnostics/full-corpus-manual-scope-20261203/RESULTS.md) · [Truncation audit](../output/techqa/diagnostics/full-corpus-manual-scope-20261203/INDEX-AUDIT.md)

### Curated 496 articles · legacy Markdown · MiniLM embedder at 256 tokens · embedding truncation

The legacy full index was filtered to the curated articles. The repeatable CE baseline retrieves 50 chunks, keeps up to two per article across ten articles, picks each article's best chunk by CE and fuses dense and CE ranks.

| Retrieval | Ranking setup | Article Recall@1 | Stitched exact match |
|---|---|---:|---:|
| Filtered vector index search | Dense + MiniLM CE, best of two + equal reciprocal-rank fusion | 132/160 | 107/158 |
| Exact cosine | Dense | 125/160 | 99/158 |
| Exact cosine | Dense + MiniLM CE, best of two + equal reciprocal-rank fusion | 131/160 | 106/158 |

[Original CE baseline](../output/techqa/diagnostics/reranking/matched-496-stitch-results.json)

### Curated 496 articles · legacy Markdown · MiniLM embedder at 512 tokens · embedding truncation

The same legacy article chunks were re-embedded at 512 tokens. Some chunks still exceed the cap. The original Qwen comparison used 100 candidates, five articles and one chunk per article. The later embedding-window run used exact cosine with 50 candidates and ten articles. This table preserves those settings by row.

| Candidate setup | Ranking setup | Article Recall@1 | Stitched exact match |
|---|---|---:|---:|
| 100 → 5 articles, one chunk each | Dense | 125/160 | 96/158 |
| 100 → 5 articles, one chunk each | MiniLM CE, 512 tokens | 120/160 | 96/158 |
| 100 → 5 articles, one chunk each | Qwen 0.6B, 256 tokens | 122/160 | 97/158 |
| 100 → 5 articles, one chunk each | Dense + MiniLM CE, reciprocal-rank fusion | 125/160 | 98/158 |
| 100 → 5 articles, one chunk each | Dense + Qwen 0.6B, reciprocal-rank fusion | 126/160 | 100/158 |
| 50 → 10 articles | Dense, exact cosine | 125/160 | 96/158 |
| 50 → 10 articles, up to two chunks each | Dense + MiniLM CE, CE selects best chunk and ranks are fused | 130/160 | 106/158 |

[Embedding-window comparison](../output/techqa/diagnostics/reranking/window-512/comparison.md)

### Curated 496 articles · token-aligned Markdown · MiniLM embedder · no embedding truncation

Chunks fit the 256-token embedding window with zero token overlap. The five-article comparison uses exact cosine. The separate ten-article CE runs use best-of-two chunk selection and equal reciprocal-rank fusion. The hybrid runs take 100 candidates per retriever before reciprocal-rank fusion with constant 60. Qwen's token cap covers the complete prompt.

| Candidate setup | Ranking setup | Article Recall@1 | Stitched exact match |
|---|---|---:|---:|
| 100 → 5 articles, one chunk each | Dense | 124/160 | 97/158 |
| 100 → 5 articles, one chunk each | MiniLM CE, 512 tokens | 118/160 | 94/158 |
| 100 → 5 articles, one chunk each | Dense + MiniLM CE, min-max | 129/160 | 101/158 |
| 100 → 5 articles, one chunk each | Qwen 0.6B, 256 tokens | 120/160 | 97/158 |
| 100 → 5 articles, one chunk each | Qwen 0.6B, 512 tokens | 130/160 | 102/158 |
| 100 → 5 articles, one chunk each | Dense + Qwen 0.6B, 256 tokens, min-max | 129/160 | 100/158 |
| 100 → 5 articles, one chunk each | Dense + Qwen 0.6B, 512 tokens, min-max | **134/160** | **105/158** |
| 100 → 5 articles, one chunk each | Dense + MiniLM CE + Qwen 0.6B, 256 tokens, z-score | 127/160 | 99/158 |
| 100 → 5 articles, one chunk each | Dense + MiniLM CE + Qwen 0.6B, 512 tokens, z-score or min-max | 133/160 | 103/158 |
| 100 → 5 articles, one chunk each | Z-score cascade, 512-token Qwen on 46 of 160 queries | 133/160 | 103/158 |
| 50 or 100 → 10 articles, up to two chunks each | Dense + MiniLM CE, best of two | 126/160 | 102/158 |
| 50 → 10 articles, up to two chunks each | Dense + GTE ModernBERT reranker, best of two | 120/160 | 97/158 |
| 50 → 10 articles, up to two chunks each | Dense + Mixedbread DeBERTa reranker, best of two | 124/160 | 94/158 |
| BM25 + Dense → 10 articles, up to two chunks each | Stage 1 reciprocal-rank fusion | 134/160 | 100/158 |
| BM25 + Dense → 10 articles, up to two chunks each | Stage 1 + MiniLM CE, min-max | 129/160 | 103/158 |
| BM25 + Dense → 10 articles, up to two chunks each | Stage 1 + MiniLM CE + gated 512-token Qwen, z-score | 133/160 | 105/158 |

The larger CE runs used `gte-reranker-modernbert-base` and `mixedbread-ai/mxbai-rerank-base-v1`, each with a 512-token pair cap.

[Fusion results](../output/techqa/diagnostics/reranker-fusion-20261203/RESULTS.md) · [CE model comparison](../output/techqa/diagnostics/chunker-comparison/reranker-summary.json) · [100-candidate CE run](../output/techqa/diagnostics/chunker-comparison/minilm-100.json)

### Curated 496 articles · token-aligned Markdown · BGE-M3 · no embedding truncation

The same articles were split with a 256-token budget measured using BGE-M3's tokenizer and zero token overlap. Both the chunk boundaries and the embedder differ from the MiniLM index.

| Candidate setup | Ranking setup | Article Recall@1 | Stitched exact match |
|---|---|---:|---:|
| 100 → 10 articles, up to two chunks each | Dense + MiniLM CE, best of two + equal reciprocal-rank fusion | 129/160 | 96/158 |

[BGE-M3 run](../output/techqa/diagnostics/chunker-comparison/bge-m3-100.json)

## LinuxCNC · section retrieval

### Legacy Markdown · MiniLM embedder · embedding truncation unaudited

The index uses two converted HTML documents. The transfer run retrieves 50 candidates and keeps up to ten distinct candidates. The score requires the correct source and section heading at rank 1.

| Ranking setup | Section Recall@1 |
|---|---:|
| Dense | 3/7 |
| MiniLM CE | 5/7 |
| Dense + MiniLM CE, equal fusion | 5/7 |
| Dense + MiniLM CE, frozen learned fusion | 5/7 |

[Saved section ranking](../output/techmanualqa/diagnostics/reranking/frozen-transfer-techqa-linuxcnc-20261201.json)
