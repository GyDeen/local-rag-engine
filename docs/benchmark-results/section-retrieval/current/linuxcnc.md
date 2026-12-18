# LinuxCNC · section retrieval

Both rankings recovered every labelled source and section within the first five chunks. The ten project-authored questions include seven with references to two LinuxCNC 2.9 documents. This small development set serves as a regression check.

| Retrieval | Mean source recall@5 | Mean section recall@5 |
|---|---:|---:|
| MiniLM dense | 100% | 100% |
| MiniLM dense + BM25 | 100% | 100% |

Both runs used the same MiniLM index without a reranker. The tie at depth five leaves first-place accuracy undetermined. The [earlier evaluation](../legacy/linuxcnc.md) used a different index and reported section ranks.
