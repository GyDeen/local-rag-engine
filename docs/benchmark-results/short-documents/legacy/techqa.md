# IBM TechQA · legacy indexes

Article ranking uses 160 answerable DEV questions. Stitched exact match uses 158 nonempty answers.

## Full corpus · legacy Markdown · MiniLM embedder · embedding truncation

Article chunks can exceed the 256-token embedding cap. Exact cosine retrieves 100 candidates and keeps one chunk per article across up to five articles when the article is unknown. With the gold article supplied, it keeps up to five chunks from that article. MiniLM CE and Qwen 0.6B use 512-token reranker inputs. Fusion uses equal-weight min-max scores.

| Gold article | Metric | Dense | MiniLM CE | Qwen 0.6B | Dense + MiniLM CE | Dense + Qwen 0.6B |
|---|---|---:|---:|---:|---:|---:|
| Unknown | Article Recall@1 | 62/160 (38.8%) | 61/160 (38.1%) | 62/160 (38.8%) | **68/160 (42.5%)** | 65/160 (40.6%) |
| Unknown | Article Recall@3 | — | — | — | — | — |
| Unknown | Article Recall@5 | — | — | — | — | — |
| Unknown | Article MRR@10 | — | — | — | — | — |
| Unknown | Stitched exact match | 51/158 (32.3%) | 52/158 (32.9%) | 55/158 (34.8%) | **56/158 (35.4%)** | 55/158 (34.8%) |
| Supplied | Stitched exact match | 123/158 (77.8%) | **126/158 (79.7%)** | **126/158 (79.7%)** | 125/158 (79.1%) | 124/158 (78.5%) |

## Curated 496 articles · legacy Markdown · MiniLM embedder at 256 tokens · embedding truncation

The legacy full index was filtered to the curated articles. The repeatable CE baseline retrieves 50 chunks, keeps up to two per article across ten articles, picks each article's best chunk by CE and fuses dense and CE ranks.

| Retrieval | Ranking setup | Article Recall@1 | Recall@3 | Recall@5 | MRR@10 | Stitched exact match |
|---|---|---:|---:| ---: | ---: | ---: |
| Filtered vector index search | Dense + MiniLM CE, best of two + equal reciprocal-rank fusion | 132/160 (82.5%) | — | — | — | 107/158 (67.7%) |
| Exact cosine | Dense | 125/160 (78.1%) | — | — | — | 99/158 (62.7%) |
| Exact cosine | Dense + MiniLM CE, best of two + equal reciprocal-rank fusion | 131/160 (81.9%) | — | — | — | 106/158 (67.1%) |

## Curated 496 articles · legacy Markdown · MiniLM embedder at 512 tokens · embedding truncation

The same legacy article chunks were re-embedded at 512 tokens. Some chunks still exceed the cap. The original Qwen comparison used 100 candidates, five articles and one chunk per article. The later embedding-window run used exact cosine with 50 candidates and ten articles. This table preserves those settings by row.

| Candidate setup | Ranking setup | Article Recall@1 | Recall@3 | Recall@5 | MRR@10 | Stitched exact match |
|---|---|---:|---:| ---: | ---: | ---: |
| 100 → 5 articles, one chunk each | Dense | 125/160 (78.1%) | — | — | — | 96/158 (60.8%) |
| 100 → 5 articles, one chunk each | MiniLM CE, 512 tokens | 120/160 (75.0%) | — | — | — | 96/158 (60.8%) |
| 100 → 5 articles, one chunk each | Qwen 0.6B, 256 tokens | 122/160 (76.2%) | — | — | — | 97/158 (61.4%) |
| 100 → 5 articles, one chunk each | Dense + MiniLM CE, reciprocal-rank fusion | 125/160 (78.1%) | — | — | — | 98/158 (62.0%) |
| 100 → 5 articles, one chunk each | Dense + Qwen 0.6B, reciprocal-rank fusion | 126/160 (78.8%) | — | — | — | 100/158 (63.3%) |
| 50 → 10 articles | Dense, exact cosine | 125/160 (78.1%) | — | — | — | 96/158 (60.8%) |
| 50 → 10 articles, up to two chunks each | Dense + MiniLM CE, CE selects best chunk and ranks are fused | 130/160 (81.2%) | — | — | — | 106/158 (67.1%) |

## Earlier token-aligned article retrieval

| Benchmark and scope | Stage 1 retrieval and shortlist | Stage 2 change on the same shortlist | Effect on rank 1 | Effect on top 3 |
|---|---|---|---|---|
| TechQA · 496 articles | BGE-M3 + BM25, top 25 chunks | Add ModernBERT with section heading | 136 (85.0%) → 114 (71.2%) (−22) | 152 (95.0%) → 144 (90.0%) (−8) |
| TechQA · 496 articles | MiniLM dense, 100 chunks → 5 articles | Fuse dense and Qwen 0.6B scores, 512-token input | 124 (77.5%) → 134 (83.8%) (+10) | Unreported |
| TechQA · full corpus | MiniLM dense, 100 chunks → 5 articles | Rank by Qwen 0.6B alone, 512-token input | 63 (39.4%) → 71 (44.4%) (+8) | Unreported |

All three comparisons use the same 160 answerable DEV questions with the gold article unknown. The full corpus and the curated corpus have different candidate populations. Recall counts distinct articles in ranked order. Stitched exact match checks the winning gold article’s evidence against the 158 nonempty reference answers. A dash marks an unavailable metric.

## Curated 496 articles · token-aligned Markdown · BGE-M3 · no embedding truncation

The same articles were split with a 256-token budget measured using BGE-M3's tokenizer and zero token overlap. Both the chunk boundaries and the embedder differ from the MiniLM index.

### Dense top 100 · up to two chunks per article · MiniLM CE fusion

| Stage 1 retrieval and shortlist | Stage 2 reranking or fusion | Article Recall@1 | Recall@3 | Recall@5 | MRR@10 | Stitched exact match |
|---|---|---:|---:| ---: | ---: | ---: |
| Dense, 100 → 10 articles, up to two chunks each | Dense + MiniLM CE, best of two + equal reciprocal-rank fusion | 129/160 (80.6%) | — | — | — | 96/158 (60.8%) |

### Hybrid top 25 · Stage 1 alone and ModernBERT with section headings

The gold article was unknown. Hybrid search retrieved 50 chunks per retriever and fused their ranks. ModernBERT reranked the first 25 chunks with a 512-token pair cap and 0% Stage 1 score weight. Article ranks use the first occurrence of each distinct article. Two long queries were shortened to 384 query tokens for reranking.

| Stage 1 retrieval | Stage 2 reranking | Article Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---:|---:|---:|---:|---:|
| BGE-M3 + BM25, top 25 | None | 136/160 (85.0%) | 152/160 (95.0%) | 153/160 (95.6%) | 155/160 (96.9%) | 0.8981 |
| Same hybrid top 25 | ModernBERT, section heading | 114/160 (71.2%) | 144/160 (90.0%) | 148/160 (92.5%) | 155/160 (96.9%) | 0.8087 |

## Curated 496 articles · token-aligned Markdown · MiniLM embedder · no embedding truncation

Chunks fit the 256-token embedding window with zero token overlap. The five-article comparison uses exact cosine. The separate ten-article CE runs use best-of-two chunk selection and equal reciprocal-rank fusion. The hybrid runs take 100 candidates per retriever before reciprocal-rank fusion with constant 60. Qwen's token cap covers the complete prompt.

| Stage 1 retrieval and shortlist | Stage 2 reranking or fusion | Article Recall@1 | Recall@3 | Recall@5 | MRR@10 | Stitched exact match |
|---|---|---:|---:| ---: | ---: | ---: |
| 100 → 5 articles, one chunk each | None | 124/160 (77.5%) | — | — | 0.8450 | 97/158 (61.4%) |
| 100 → 5 articles, one chunk each | MiniLM CE, 512 tokens | 118/160 (73.8%) | — | — | 0.8116 | 94/158 (59.5%) |
| 100 → 5 articles, one chunk each | Dense + MiniLM CE, min-max | 129/160 (80.6%) | — | — | 0.8646 | 101/158 (63.9%) |
| 100 → 5 articles, one chunk each | Qwen 0.6B, 256 tokens | 120/160 (75.0%) | — | — | 0.8315 | 97/158 (61.4%) |
| 100 → 5 articles, one chunk each | Qwen 0.6B, 512 tokens | 130/160 (81.2%) | — | — | 0.8716 | 102/158 (64.6%) |
| 100 → 5 articles, one chunk each | Dense + Qwen 0.6B, 256 tokens, min-max | 129/160 (80.6%) | — | — | 0.8658 | 100/158 (63.3%) |
| 100 → 5 articles, one chunk each | Dense + Qwen 0.6B, 512 tokens, min-max | **134/160 (83.8%)** | — | — | 0.8859 | **105/158 (66.5%)** |
| 100 → 5 articles, one chunk each | Dense + MiniLM CE + Qwen 0.6B, 256 tokens, z-score | 127/160 (79.4%) | — | — | 0.8575 | 99/158 (62.7%) |
| 100 → 5 articles, one chunk each | Dense + MiniLM CE + Qwen 0.6B, 512 tokens, z-score or min-max | 133/160 (83.1%) | — | — | 0.8786 | 103/158 (65.2%) |
| 100 (62.5%) → 5 (3.1%) articles, one chunk each | Z-score cascade, 512-token Qwen on 46 of 160 queries | 133/160 (83.1%) | — | — | 0.8781 | 103/158 (65.2%) |
| 50 or 100 → 10 articles, up to two chunks each | Dense + MiniLM CE, best of two | 126/160 (78.8%) | — | — | — | 102/158 (64.6%) |
| 50 → 10 articles, up to two chunks each | Dense + GTE ModernBERT reranker, best of two | 120/160 (75.0%) | — | — | — | 97/158 (61.4%) |
| 50 → 10 articles, up to two chunks each | Dense + Mixedbread DeBERTa reranker, best of two | 124/160 (77.5%) | — | — | — | 94/158 (59.5%) |
| BM25 + Dense → 10 articles, up to two chunks each | None (RRF order) | 134/160 (83.8%) | — | — | 0.8766 | 100/158 (63.3%) |
| BM25 + Dense → 10 articles, up to two chunks each | Stage 1 + MiniLM CE, min-max | 129/160 (80.6%) | — | — | 0.8616 | 103/158 (65.2%) |
| BM25 + Dense → 10 articles, up to two chunks each | Stage 1 + MiniLM CE + gated 512-token Qwen, z-score | 133/160 (83.1%) | — | — | 0.8749 | 105/158 (66.5%) |

The larger CE runs used `gte-reranker-modernbert-base` and `mixedbread-ai/mxbai-rerank-base-v1`, each with a 512-token pair cap.

## Full corpus · token-aligned Markdown · MiniLM embedder · no embedding truncation

Each chunk fits the 256-token embedding window, with zero token overlap. Stage 1 retrieves 100 chunks by exact cosine. For unknown articles the shortlist keeps one chunk per article across five articles. For a supplied article it keeps up to five chunks from that article. Stage 2 uses a 512-token input cap and equal-weight min-max scores for fusion. Some Qwen prompts still exceed 512 tokens.

| Gold article | Metric | Dense | MiniLM CE | Qwen 0.6B | Dense + MiniLM CE | Dense + Qwen 0.6B |
|---|---|---:|---:|---:|---:|---:|
| Unknown | Article Recall@1 | 63/160 (39.4%) | 68/160 (42.5%) | **71/160 (44.4%)** | 70/160 (43.8%) | 65/160 (40.6%) |
| Unknown | Article Recall@3 | — | — | — | — | — |
| Unknown | Article Recall@5 | — | — | — | — | — |
| Unknown | Article MRR@10 | — | — | — | — | — |
| Unknown | Stitched exact match | 48/158 (30.4%) | 54/158 (34.2%) | **57/158 (36.1%)** | 54/158 (34.2%) | 53/158 (33.5%) |
| Supplied | Stitched exact match | 119/158 (75.3%) | **121/158 (76.6%)** | 119/158 (75.3%) | **121/158 (76.6%)** | 120/158 (75.9%) |

## Colab · 512-token BGE-M3 index

Both corpora use the same 160 answerable DEV questions. Hybrid combines BGE-M3 and BM25 with reciprocal rank fusion. ModernBERT reranks the top 25 chunks without a metadata prefix. The [selected runs](../current/techqa.md) retain the best first-place and top-three results for each corpus.

| Articles | Ranking | Hit@1 | Hit@3 | Recall@5 | MRR@10 |
|---:|---|---:|---:|---:|---:|
| 28,481 | Hybrid only | 69/160 (43.13%) | 108/160 (67.50%) | 73.13% | 0.5635 |
| 496 | Hybrid only | 134/160 (83.75%) | 146/160 (91.25%) | 93.13% | 0.8797 |
| 496 | ModernBERT only after hybrid retrieval | 116/160 (72.50%) | 140/160 (87.50%) | 93.75% | 0.8073 |

On the curated corpus the 75% hybrid blend took 224.1 seconds versus 18.4 seconds for hybrid alone across 310 queries. It gained three first-place hits and lost one top-three hit.
