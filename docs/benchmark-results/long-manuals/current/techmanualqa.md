# TechManualQA · page retrieval on page-bounded indexes

Across 594 questions with the manual unknown, adding BM25 to BGE-M3 dense retrieval raised Page@1 from 392 to 408 and Page Recall@3 from 508 to 525. Reranking the full hybrid top 50 with MiniLM CE raised those counts to 438 and 540. On a 25-chunk hybrid shortlist, ModernBERT with section headings reached 495 at rank 1 and 561 in the top 3.

These runs used character-based page-local chunking. Their chunks fit the indicated embedder. The tables preserve the page-level comparisons, including the setup transferred to TechQA. The full corpus has 594 scoreable questions and the curated corpus has 90.

## BGE-M3 + BM25 · top 25 chunks · ModernBERT and DeBERTa · manual unknown

BGE-M3 dense retrieval and BM25 selected 25 chunks per question from all 20 manuals. Both rerankers completed all 594 questions. Each row shows the metadata prefix and Stage 1 score weight that gave that model its best Page@1. A 0% weight uses the reranker alone to order the hybrid shortlist.

| Reranker | Metadata prefix | Stage 1 weight | Page@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| **ModernBERT** | Section heading | 0% | **495/594 (83.3%)** | **561/594 (94.4%)** | **573/594 (96.5%)** | **586/594 (98.7%)** | **0.8916** |
| DeBERTa | Manual title | 30% | 452/594 (76.1%) | 546/594 (91.9%) | 561/594 (94.4%) | 584/594 (98.3%) | 0.8435 |

ModernBERT scored 494/594 at Page@1 with passage text alone. The section heading added one net hit. Median reranking time on the Mac CPU was 1.44 s per query for ModernBERT. DeBERTa took 13.56 s per query in a separate 12-query timing sample. These timings cover reranking 25 chunks.

**ModernBERT miss audit.** The frozen top 25 contained the gold page for 587/594 questions. Of the 99 Page@1 misses, 92 had a scored gold chunk and seven had none. Three of those seven had a gold chunk at Stage 1 ranks 28, 28 and 39. The other four were absent at depth 50.

| Winning chunk relative to gold | Gold at 2–3 | Gold at 4–10 | Gold below 10 in shortlist | Gold absent | Total |
|---|---:|---:|---:|---:|---:|
| Adjacent page in same manual | 7 | 3 | 0 | 0 | 10 |
| Nonadjacent page, different stored heading | 40 | 10 | 1 | 2 | 53 |
| Nonadjacent page, same stored heading | 0 | 1 | 0 | 0 | 1 |
| Another manual | 19 | 11 | 0 | 5 | 35 |

Ranks count distinct manual/page pairs. Heading comparisons use the indexed chunk heading and do not establish a PDF section boundary. The audit pairs each winner with the highest-scoring gold chunk, or an explicitly unscored example when gold was absent.

### CPU reranking latency on the 25-chunk hybrid shortlist

A warm timing sample used the same 12 TechManualQA questions, eight CPU threads, batch size 8, and one prefix per model. Timing covers tokenization and scoring after candidate construction.

| Reranker | Prefix | Median per query | Observed range |
|---|---|---:|---:|
| MiniLM CE | Manual | 0.234 s | 0.151–0.297 s |
| ModernBERT | Section | 1.442 s | 1.204–1.645 s |
| DeBERTa | Manual | 13.561 s | 7.456–17.549 s |

## Page-bounded Markdown · BGE-M3 · no embedding truncation

Chunks stay within a PDF page. The chunker targets 1,000 characters with up to 100 characters of page-local overlap. All chunks fit the BGE-M3 embedding window. Some Qwen prompts exceed its 512-token cap.

The matched runs use exact cosine. With the manual unknown, they keep the highest dense-ranked page representative from each of up to ten manuals. With the manual supplied, they keep up to ten distinct pages. Both rerankers use a 512-token cap. Fusion uses equal-weight per-query min-max scores. The original CE run scores the chunk pool before deduplicating pages.

| Corpus | Manual | Candidates | Dense | MiniLM CE | Qwen 0.6B | Dense + MiniLM CE | Dense + Qwen 0.6B | Original CE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Curated 3 manuals | Unknown | 50 or 100 | 67/90 (74.4%) | 69/90 (76.7%) | **70/90 (77.8%)** | 68/90 (75.6%) | 69/90 (76.7%) | — |
| Curated 3 manuals | Supplied | 50 or 100 | 71/90 (78.9%) | 76/90 (84.4%) | 70/90 (77.8%) | **77/90 (85.6%)** | 74/90 (82.2%) | — |
| Full 20 manuals | Unknown | 50 | 392/594 (66.0%) | 407/594 (68.5%) | **411/594 (69.2%)** | 404/594 (68.0%) | 406/594 (68.4%) | 437/594 (73.6%) |
| Full 20 manuals | Unknown | 100 | 392/594 (66.0%) | 407/594 (68.5%) | **411/594 (69.2%)** | 405/594 (68.2%) | 406/594 (68.4%) | — |
| Full 20 manuals | Supplied | 50 | 446/594 (75.1%) | 459/594 (77.3%) | 446/594 (75.1%) | 471/594 (79.3%) | **472/594 (79.5%)** | 474/594 (79.8%) |
| Full 20 manuals | Supplied | 100 | 446/594 (75.1%) | 459/594 (77.3%) | 446/594 (75.1%) | 471/594 (79.3%) | **472/594 (79.5%)** | — |

**Saved BGE-M3 dense and original cross-encoder page ranks**

| Manual | Ranking | Page Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---|---:|---:|---:|---:|
| Unknown | Dense | 392/594 (66.0%) | 508/594 (85.5%) | 539/594 (90.7%) | 0.7667 |
| Unknown | MiniLM CE | 437/594 (73.6%) | 538/594 (90.6%) | 557/594 (93.8%) | 0.8235 |
| Supplied | Dense | 446/594 (75.1%) | 562/594 (94.6%) | 579/594 (97.5%) | 0.8502 |
| Supplied | MiniLM CE | 474/594 (79.8%) | 563/594 (94.8%) | 576/594 (97.0%) | 0.8748 |

### MiniLM reranking with section and manual metadata

All four inputs use identical chunk shortlists from the existing 7,480-chunk BGE-M3 index. Dense retrieval uses exact cosine. Hybrid retrieval uses the top 50 dense and 50 BM25 hits with equal-weight RRF, then keeps the first 25 or 50 chunks. MiniLM alone orders each shortlist. The 594 audited questions cover 20 manuals. A hit requires the correct PDF and page.

| Retrieval · manual · chunks | MiniLM input | Page@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | Gained / lost at rank 1¹ |
|---|---|---:|---:|---:|---:|---:|---:|
| Dense · unknown · 25 | Passage only | 437/594 (73.6%) | 537/594 (90.4%) | 556/594 (93.6%) | 569/594 (95.8%) | 0.8210 | — |
| Dense · unknown · 25 | Section | 438/594 (73.7%) | 540/594 (90.9%) | 559/594 (94.1%) | 568/594 (95.6%) | 0.8232 | 5 / 4 |
| Dense · unknown · 25 | Manual | 439/594 (73.9%) | 535/594 (90.1%) | 559/594 (94.1%) | 569/594 (95.8%) | 0.8233 | 12 / 10 |
| Dense · unknown · 25 | Manual + section | 437/594 (73.6%) | 537/594 (90.4%) | 558/594 (93.9%) | 568/594 (95.6%) | 0.8216 | 13 / 13 |
| Dense · supplied · 25 | Passage only | 474/594 (79.8%) | 564/594 (94.9%) | 576/594 (97.0%) | 587/594 (98.8%) | 0.8750 | — |
| Dense · supplied · 25 | Section | 477/594 (80.3%) | 564/594 (94.9%) | 576/594 (97.0%) | 587/594 (98.8%) | 0.8792 | 5 / 2 |
| Dense · supplied · 25 | Manual | 475/594 (80.0%) | 562/594 (94.6%) | 577/594 (97.1%) | 587/594 (98.8%) | 0.8761 | 11 / 10 |
| Dense · supplied · 25 | Manual + section | 475/594 (80.0%) | 563/594 (94.8%) | 576/594 (97.0%) | 587/594 (98.8%) | 0.8769 | 12 / 11 |
| Hybrid · unknown · 25 | Passage only | 438/594 (73.7%) | 540/594 (90.9%) | 562/594 (94.6%) | 579/594 (97.5%) | 0.8272 | — |
| Hybrid · unknown · 25 | Section | 439/594 (73.9%) | 543/594 (91.4%) | 565/594 (95.1%) | 578/594 (97.3%) | 0.8290 | 5 / 4 |
| Hybrid · unknown · 25 | Manual | 442/594 (74.4%) | 540/594 (90.9%) | 564/594 (94.9%) | 578/594 (97.3%) | 0.8311 | 13 / 9 |
| Hybrid · unknown · 25 | Manual + section | 440/594 (74.1%) | 541/594 (91.1%) | 566/594 (95.3%) | 578/594 (97.3%) | 0.8293 | 13 / 11 |
| Hybrid · unknown · 50 | Passage only | 438/594 (73.7%) | 540/594 (90.9%) | 561/594 (94.4%) | 575/594 (96.8%) | 0.8258 | — |
| Hybrid · unknown · 50 | Section | 439/594 (73.9%) | 543/594 (91.4%) | 564/594 (94.9%) | 577/594 (97.1%) | 0.8282 | 5 / 4 |
| Hybrid · unknown · 50 | Manual | 441/594 (74.2%) | 541/594 (91.1%) | 563/594 (94.8%) | 576/594 (97.0%) | 0.8297 | 14 / 11 |
| Hybrid · unknown · 50 | Manual + section | 438/594 (73.7%) | 541/594 (91.1%) | 565/594 (95.1%) | 576/594 (97.0%) | 0.8268 | 13 / 13 |

¹ Paired against passage-only MiniLM on the same questions. Manual titles and section paths come from each candidate. Duplicates and generic page labels are omitted. Prefixes count toward MiniLM’s 512-token window. For historical index pairs that already exceed it, the benchmark truncates the passage identically across modes. The runtime retains its strict overflow check.

| Retrieval · manual · chunks | Gold page in shortlist | Oversized passage-only pairs | Questions with every pair within 512 | Page@1 on those questions (passage / section / manual / both) |
|---|---:|---:|---:|---|
| Dense · unknown · 25 | 578/594 (97.3%) | 270/14,850 (1.8%) | 394/594 (66.3%) | 298 / 297 / 298 / 295 |
| Dense · supplied · 25 | 590/594 (99.3%) | 259/14,850 (1.7%) | 421/594 (70.9%) | 344 / 346 / 342 / 344 |
| Hybrid · unknown · 25 | 587/594 (98.8%) | 267/14,850 (1.8%) | 384/594 (64.6%) | 288 / 289 / 291 / 289 |
| Hybrid · unknown · 50 | 590/594 (99.3%) | 539/29,700 (1.8%) | 264/594 (44.4%) | 200 / 200 / 200 / 199 |

On the 25-chunk hybrid shortlist, manual titles corrected 13 top pages and displaced 9. MRR@10 rose from 0.8272 to 0.8311. The correct manual ranked first on 546 questions in both runs. On the 25-chunk known-manual shortlist, section headings corrected 5 top pages and displaced 2. These small net gains support keeping metadata opt-in.

## Hybrid search weight sweep · page-bounded BGE-M3 · manual unknown

Reused the page-bounded BGE-M3 Chroma index and the audited TechManualQA labels. Dense and BM25 each contributed up to 50 candidates to reciprocal rank fusion (RRF), and reranking used a shortlist of up to 50 candidates in each mode. Page Recall@1 scores the PDF and page of the highest-ranked chunk before stitching.

The MiniLM cross-encoder used a 512-token input cap for this benchmark. The weight controls the contribution of the normalized hybrid Stage 1 score during reranking. A weight of zero uses the cross-encoder alone on the hybrid shortlist. A weight of one reproduces the hybrid Stage 1 ranking.

| Stage 1 | Ranking | Stage 1 weight | Page Recall@1 | Page Recall@3 | Page Recall@5 | Page MRR@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Dense only | Stage 1 | — | 392/594 (66.0%) | 508/594 (85.5%) | 539/594 (90.7%) | 0.7667 |
| Hybrid RRF | Stage 1 | — | 408/594 (68.7%) | 525/594 (88.4%) | 551/594 (92.8%) | 0.7944 |
| Dense only | MiniLM cross-encoder | — | 437/594 (73.6%) | 538/594 (90.6%) | 557/594 (93.8%) | 0.8235 |
| Hybrid RRF | MiniLM cross-encoder | 0 | 438/594 (73.7%) | 540/594 (90.9%) | 561/594 (94.4%) | 0.8258 |
| Hybrid RRF | MiniLM cross-encoder | 0.05 | 439/594 (73.9%) | 542/594 (91.2%) | 563/594 (94.8%) | 0.8298 |
| Hybrid RRF | MiniLM cross-encoder | 0.15 | **442/594 (74.4%)** | 540/594 (90.9%) | 562/594 (94.6%) | 0.8336 |
| Hybrid RRF | MiniLM cross-encoder | 0.3 | 439/594 (73.9%) | 540/594 (90.9%) | 563/594 (94.8%) | 0.8319 |
| Hybrid RRF | MiniLM cross-encoder | 0.5 | **442/594 (74.4%)** | 539/594 (90.7%) | 565/594 (95.1%) | 0.8334 |
| Hybrid RRF | MiniLM cross-encoder | 0.75 | 438/594 (73.7%) | 539/594 (90.7%) | 561/594 (94.4%) | 0.8289 |
| Hybrid RRF | MiniLM cross-encoder | 1 | 408/594 (68.7%) | 525/594 (88.4%) | 551/594 (92.8%) | 0.7944 |

The correct page was in the shortlist for 587/594 dense queries (98.8%) and 590/594 hybrid queries (99.3%). Warm Stage 1 median latency was 12.1 ms for dense and 25.5 ms for hybrid, timed before reranking with query embeddings already available.

## Hybrid RRF · one chunk per manual, up to ten manuals · Qwen and MiniLM fusion

Reused the page-bounded BGE-M3 index and audited TechManualQA labels. Hybrid retrieval used the same Stage 1 budget as the weight sweep above, then kept the highest-ranked chunk per manual for up to ten manuals, following the earlier matched page benchmark. Every row below scores the same shortlist. Both rerankers used a 512-token input cap, including the full Qwen template.

Fusion averages the models’ per-query min-max scores, using MiniLM logits and Qwen yes/no log-odds. The Stage 1 weight blends that average with the normalized RRF score. Page Recall@1 scores the PDF and page of the top-ranked chunk before stitching.

| Ranking | Stage 1 weight | Page Recall@1 | Page Recall@3 | Page Recall@5 | Page MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hybrid RRF (Stage 1) | — | 408/594 (68.7%) | 444/594 (74.7%) | 454/594 (76.4%) | 0.7203 |
| MiniLM cross-encoder | 0 | 423/594 (71.2%) | 453/594 (76.3%) | 455/594 (76.6%) | 0.7360 |
| Qwen3-Reranker-0.6B | 0 | 421/594 (70.9%) | 455/594 (76.6%) | 456/594 (76.8%) | 0.7350 |
| MiniLM + Qwen 0.6B | 0 | 427/594 (71.9%) | 454/594 (76.4%) | 456/594 (76.8%) | 0.7416 |
| MiniLM + Qwen 0.6B | 0.15 | **429/594 (72.2%)** | 455/594 (76.6%) | 456/594 (76.8%) | 0.7434 |
| MiniLM + Qwen 0.6B | 0.50 | 426/594 (71.7%) | 455/594 (76.6%) | 456/594 (76.8%) | 0.7400 |

## Hybrid RRF · top 50 chunks · Qwen and MiniLM fusion

Reused the page-bounded BGE-M3 index and audited TechManualQA labels. Hybrid retrieval passed the full top-50 chunk shortlist to reranking with the manual unknown. Every row below scores the same shortlist. Both rerankers used a 512-token input cap, including the full Qwen template.

Fusion averages the models’ per-query min-max scores, using MiniLM logits and Qwen yes/no log-odds. The Stage 1 weight blends that average with the normalized RRF score. Page Recall@1 scores the PDF and page of the top-ranked chunk before stitching.

| Ranking | Stage 1 weight | Page Recall@1 | Page Recall@3 | Page Recall@5 | Page MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hybrid RRF (Stage 1) | — | 408/594 (68.7%) | 525/594 (88.4%) | 551/594 (92.8%) | 0.7944 |
| MiniLM cross-encoder | 0 | 438/594 (73.7%) | 540/594 (90.9%) | 561/594 (94.4%) | 0.8258 |
| Qwen3-Reranker-0.6B | 0 | 419/594 (70.5%) | 547/594 (92.1%) | 572/594 (96.3%) | 0.8163 |
| MiniLM + Qwen 0.6B | 0 | 450/594 (75.8%) | 549/594 (92.4%) | 571/594 (96.1%) | 0.8459 |
| MiniLM + Qwen 0.6B | 0.15 | **453/594 (76.3%)** | 550/594 (92.6%) | 574/594 (96.6%) | 0.8495 |
| MiniLM + Qwen 0.6B | 0.50 | 450/594 (75.8%) | 546/594 (91.9%) | 572/594 (96.3%) | 0.8445 |

## Page-bounded Markdown · Qwen 4B embedder · no embedding truncation

Same page-bounded chunk text, full 20-manual corpus, plain queries without a retrieval prompt, and 50 candidates. MiniLM CE scores chunks before deduplicating pages.

| Manual | Ranking | Page Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---|---:|---:|---:|---:|
| Unknown | Dense | 368/594 (62.0%) | 499/594 (84.0%) | 526/594 (88.6%) | 0.7352 |
| Unknown | MiniLM CE | 439/594 (73.9%) | 540/594 (90.9%) | 556/594 (93.6%) | 0.8248 |
| Supplied | Dense | 429/594 (72.2%) | 548/594 (92.3%) | 573/594 (96.5%) | 0.8247 |
| Supplied | MiniLM CE | 474/594 (79.8%) | 564/594 (94.9%) | 577/594 (97.1%) | 0.8763 |
