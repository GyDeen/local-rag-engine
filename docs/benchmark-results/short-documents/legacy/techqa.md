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
