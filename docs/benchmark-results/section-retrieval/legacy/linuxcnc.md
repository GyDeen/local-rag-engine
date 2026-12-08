# LinuxCNC · historical section retrieval

## Legacy Markdown · MiniLM embedder · embedding truncation unaudited

The index uses two converted HTML documents. The transfer run retrieves 50 candidates and keeps up to ten distinct candidates. The score requires the correct source and section heading at rank 1.

| Ranking setup | Section Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---:|---:|---:|---:|
| Dense | 3/7 | 6/7 | 7/7 | 0.6786 |
| MiniLM CE | 5/7 | 7/7 | 7/7 | 0.8571 |
| Dense + MiniLM CE, equal fusion | 5/7 | 7/7 | 7/7 | 0.8095 |
| Dense + MiniLM CE, frozen learned fusion | 5/7 | 7/7 | 7/7 | 0.8571 |
