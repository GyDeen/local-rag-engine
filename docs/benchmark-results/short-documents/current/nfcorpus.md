# BEIR NFCorpus · graded document retrieval

The test split contains 323 queries and 3,633 documents. Each title and abstract forms one indexed document. BGE-M3 and BM25 each retrieved up to 50 documents for RRF. ModernBERT scored the top 25 using title and abstract text, a 512-token pair limit and 0% Stage 1 score weight.

| Ranking | Hit@1 | Hit@3 | nDCG@5 | nDCG@10 | Recall@5 | Recall@10 | Recall@25 | MRR@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hybrid Stage 1 | 155/323 (48.0%) | 208/323 (64.4%) | 0.3714 | 0.3430 | 13.25% | 16.31% | 20.57% | 0.5658 |
| Same 25 documents + ModernBERT | 142/323 (44.0%) | 195/323 (60.4%) | 0.3587 | 0.3371 | 12.65% | 16.38% | 20.57% | 0.5351 |

Hit counts queries with at least one positively judged document in the first K. Recall averages the fraction of each query’s relevant documents retrieved. The saved runner uses exponential relevance gains for nDCG. ModernBERT lowered Hit@1 and Hit@3 by 13 queries each, while Recall@10 rose slightly. Recall@25 is identical because both rankings contain the same documents.
