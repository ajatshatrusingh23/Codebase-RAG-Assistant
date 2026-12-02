Dataset `requests-v2.32.3`: 66 questions on psf/requests @ `0e322af877` (v2.32.3).
Embedding model `BAAI/bge-small-en-v1.5`; 50 candidates per retriever; RRF k = 60.

| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| vector | 63.6% | 92.4% | 95.5% | 0.746 |
| keyword | 39.4% | 75.8% | 86.4% | 0.544 |
| hybrid | 57.6% | 92.4% | 95.5% | 0.722 |

Recall@5 by question type:

| Retriever | concept (n=55) | identifier (n=11) |
|---|---|---|
| vector | 92.7% | 90.9% |
| keyword | 70.9% | 100.0% |
| hybrid | 90.9% | 100.0% |

Hybrid minus vector, Recall@5: +0.0 points (95% paired bootstrap CI -6.1 to +6.1).
Hybrid minus keyword, Recall@5: +16.7 points (95% paired bootstrap CI +7.6 to +27.3).
Hybrid misses at 5: see-other-method, redirect-history, cert-verify, chunked-upload, top-level-get.
