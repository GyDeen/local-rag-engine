# BEIR NFCorpus · graded document retrieval

**Equal weighting of hybrid retrieval and ModernBERT achieved 0.3499 nDCG@10** across 323 test queries and 3,633 biomedical titles and abstracts. The project scorer gives exponentially more credit to higher relevance grades.

| Hit@1 | Hit@3 | nDCG@5 | nDCG@10 | Recall@5 | Recall@10 | Recall@25 | MRR@10 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 158/323 (48.92%) | 204/323 (63.16%) | 0.3774 | 0.3499 | 13.46% | 16.67% | 19.96% | 0.5691 |

The blend gained five first-place hits over hybrid alone and 17 over ModernBERT alone. Hybrid alone still had the highest Recall@25 (20.27%). Hit@1 asks whether the first study is relevant. Recall@25 measures the share of all relevant studies found. [Baseline runs](../legacy/nfcorpus.md)

## Published reference · linear-gain nDCG@10

| System | nDCG@10 |
|---|---:|
| BEIR BM25 | 0.325 |
| Project hybrid retrieval | 0.3384 |
| Project hybrid + ModernBERT blend | **0.3490** |
| BEIR BM25 + cross-encoder | 0.350 |

For this comparison we rescored the saved rankings using the relevance grade directly as the gain. The blend was about 0.024 above published BM25 and within 0.001 of the published reranked result. The runs used different retrieval pipelines. [BEIR, Table 2](https://arxiv.org/pdf/2104.08663#page=7)

## Setup

BGE-M3 and BM25 each retrieve up to 50 chunks from a 512-token index with zero overlap. ModernBERT scores the first 25 candidates without a heading prefix. The final score gives equal weight to normalized reciprocal rank fusion and the sigmoid reranker score. Documents count once at their first rank.
