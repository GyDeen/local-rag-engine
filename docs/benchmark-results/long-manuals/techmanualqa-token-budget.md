# TechManualQA · token-budgeted baseline

**Planned. No scores recorded yet.** [Previous results](current/techmanualqa.md) used character-based chunks within each page.

## Evaluation set

Search across all 20 manuals with the target manual hidden. The local
`techmanualqa-full/cases.jsonl` contains 600 answerable questions and 100
unanswerable questions. All 600 reference pages occur in the existing ingestion
manifest. Verify page coverage again after rebuilding the index.

Report Page@1 and Hit@3 over distinct manual–page pairs, with hit counts,
denominators and percentages. Exclude questions without a reference page from
these two metrics. The previous report scored 594 questions. Compare changes
only on verified matching question IDs. If the earlier IDs cannot be recovered,
report each run separately.

## Runs on one fresh index

Use BGE-M3 with a 512-token cap checked against both model tokenizers,
zero overlap and hard PDF page boundaries. Store table headers in the chunk
text. Keep the same index and labels across both retrieval runs.

| Run | Candidate retrieval | Reranking | Status |
|---|---|---|---|
| Hybrid | BGE-M3 and BM25, 50 per channel, reciprocal rank fusion | None | Pending |
| Hybrid + ModernBERT | Same hybrid ranking | Top 25, section prefix, 0% Stage 1 weight | Pending |

Save new reports under `output/techmanualqa/token-budget-512/<run-id>/`.
Use one report per mode with all four page metrics. Preserve the previous reports
and indexes. Record the commit, index path and case IDs with the new results.
