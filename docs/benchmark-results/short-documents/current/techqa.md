# IBM TechQA · support article retrieval

On the full corpus, **ModernBERT ranked the correct article first for 80 of 160 questions**. Giving hybrid retrieval 75% of the final score raised the top-three count from 102 to 112, at a cost of seven first-place hits.

## Full corpus · 28,481 articles

| Ranking objective | Final ranking | Hit@1 | Hit@3 | Recall@5 | MRR@10 |
|---|---|---:|---:|---:|---:|
| First result | ModernBERT | **50.00%** | 63.75% | 68.75% | 0.5817 |
| Three suggestions | 75% hybrid + 25% ModernBERT | 45.63% | **70.00%** | **74.38%** | **0.5838** |

The two runs had identical sets of 25 candidate chunks for all 160 questions. The correct article appeared in 137 shortlists (85.63%). Reranking alone could recover at most 57 of the 80 first-place misses in the ModernBERT run.

The [hybrid-only baseline](../legacy/techqa.md#colab--512-token-bge-m3-index) reached 43.13% Hit@1 and 67.50% Hit@3. ModernBERT added 11 first-place hits. The blend added four top-three hits.

## Curated corpus · 496 articles

| Ranking objective | Chunk budget | Final ranking | Hit@1 | Hit@3 | Recall@5 | MRR@10 |
|---|---:|---|---:|---:|---:|---:|
| First result | 512 tokens | 75% hybrid + 25% ModernBERT | **85.63%** | 90.63% | 93.75% | 0.8892 |
| Three suggestions | 256 tokens | Hybrid only | 85.00% | **95.00%** | **95.63%** | **0.8981** |

The first-place difference is one question. The index also changed between these runs. On the same 512-token index, hybrid alone reached 83.75% Hit@1 and 91.25% Hit@3. With the same 75% blend, expanding the corpus from 496 to 28,481 articles reduced Hit@1 by 40 percentage points.

## Evaluation and published reference

Both corpora use the same 310 DEV questions. Article metrics cover the 160 with a gold article. Each article counts once at its first appearance. The 150 unanswerable questions have no gold article. These scores measure retrieval. IBM’s official QA leaderboard scores answer spans and abstention. [IBM TechQA, §5](https://aclanthology.org/2020.acl-main.117/)

BGE-M3 and BM25 each return up to 50 chunks. Reciprocal rank fusion (RRF) orders the candidates. The 512-token runs use zero overlap and pass the first 25 chunks to ModernBERT without a heading prefix. The blend combines normalized RRF scores and sigmoid reranker scores.

The published BERT document retriever scored 45.58% R@1 and 58.23% R@5 on question-specific lists of 50 Technotes. Our engine searches the entire selected corpus. The candidate pools differ, so the published scores provide context only. [Technical Question Answering across Tasks and Domains, Table 3 and §4](https://aclanthology.org/2021.naacl-industry.23/)

[Earlier runs and baselines](../legacy/techqa.md)
