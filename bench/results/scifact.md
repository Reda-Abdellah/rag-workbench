| System | nDCG@10 | Recall@10 | Recall@100 | Latency p50 (ms/query) |
|---|---:|---:|---:|---:|
| BM25 | 0.665 | 0.782 | 0.886 | 11.6 |
| Dense · e5-small, no prefixes | 0.669 | 0.805 | 0.922 | 48.4 |
| Dense · e5-small | 0.677 | 0.807 | 0.925 | 46.9 |
| Dense · e5-base | 0.694 | 0.807 | 0.939 | 41.9 |
| Dense · bge-m3 | 0.644 | 0.783 | 0.904 | 65.1 |
| Hybrid · BM25 + e5-base (RRF) | **0.704** | 0.831 | 0.952 | 81.3 |
| Hybrid + cross-encoder rerank | 0.696 | 0.828 | — | 342.5 |

BEIR SciFact test split, 300 queries over 5183 documents. Hardware: x86_64, NVIDIA GeForce RTX 4060 Laptop GPU, Python 3.12.3. Latency covers retrieval (and reranking) only, after a warm-up query; corpus embedding time is excluded.
