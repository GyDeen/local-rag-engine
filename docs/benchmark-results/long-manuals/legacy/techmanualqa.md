# TechManualQA · legacy or truncated indexes

## Page-bounded Markdown · MiniLM embedder · embedding truncation

Same page-bounded chunk text as the BGE-M3 index. Some chunks exceed MiniLM's **256-token** embedding cap. The run retrieves 50 chunks and ranks distinct pages by their first occurrence in the ranked chunks.

| Manual | Ranking | Page Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---|---:|---:|---:|---:|
| Unknown | Dense | 320/594 (53.9%) | 439/594 (73.9%) | 478/594 (80.5%) | 0.6503 |
| Unknown | MiniLM CE | 427/594 (71.9%) | 518/594 (87.2%) | 536/594 (90.2%) | 0.7978 |
| Supplied | Dense | 391/594 (65.8%) | 526/594 (88.6%) | 553/594 (93.1%) | 0.7738 |
| Supplied | MiniLM CE | 471/594 (79.3%) | 560/594 (94.3%) | 570/594 (96.0%) | 0.8688 |

## Legacy Markdown · MiniLM embedder · embedding truncation

Chunks can cross PDF page boundaries. Some exceed MiniLM's 256-token cap. The full run uses 50 candidates, up to three manuals and stitched evidence. These columns score page coverage within returned evidence.

| Corpus | Manual | Ranking | Gold page in first stitched passage | Gold page anywhere in evidence |
|---|---|---|---:|---:|
| Full 20 manuals | Unknown | Dense | — | 467/594 (78.6%) |
| Full 20 manuals | Unknown | MiniLM CE | 417/594 (70.2%) | 533/594 (89.7%) |

## Legacy Markdown · BGE-M3 · no embedding truncation

Same cross-page chunk text as the legacy MiniLM index. All chunks fit BGE-M3. The full run uses 50 candidates and returns evidence across up to three manuals.

| Corpus | Manual | Ranking | Gold page anywhere in evidence |
|---|---|---|---:|
| Full 20 manuals | Unknown | Dense | 526/594 (88.6%) |

## Historical 12-manual subset · page-per-file export · MiniLM embedder

The older converter exported one Markdown file per PDF page. Embedding truncation was unaudited. This run sampled 40 questions, used 50 candidates and returned evidence from up to three source files.

| Ranking | Evidence setup | Gold source recall on 34 answerable questions |
|---|---|---:|
| Dense | Individual chunks | 67.6% |
| Dense | Stitched sections | 67.6% |
