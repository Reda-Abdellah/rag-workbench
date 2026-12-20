"""Query latency before and after the 0.6 retrieval fixes, on the SciFact corpus.

The "before" functions reproduce the 0.5 implementations: BM25 re-tokenised the whole
corpus on every query, and cosine search was a pure-Python loop over every vector.
Both return the same rankings as the current code; only the cost changes.

    python bench/speed.py      # needs bench/data/scifact (run bench/scifact.py once)
"""

from __future__ import annotations

import json
import math
import random
import re
import statistics
import time
from collections import Counter
from pathlib import Path

from rag_workbench.core.types import Chunk
from rag_workbench.modules.retrieval.bm25 import BM25Retriever
from rag_workbench.modules.storage.cosine import InMemoryCosineVectorStore
from rag_workbench.modules.storage.memory import InMemoryDocumentStore

HERE = Path(__file__).resolve().parent
ROOT = HERE / "data" / "scifact"
DIM = 384  # e5-small; search cost does not depend on the vector values


def naive_bm25(chunks, query, top_k=10, k1=1.5, b=0.75):
    tok = lambda t: re.findall(r"[a-z0-9]+", t.lower())  # noqa: E731
    corpus = [tok(c.content) for c in chunks]
    avgdl = sum(len(d) for d in corpus) / len(corpus)
    df = Counter(t for doc in corpus for t in set(doc))
    n = len(corpus)
    scores = []
    for chunk, doc in zip(chunks, corpus):
        tf = Counter(doc)
        s = sum(
            math.log((n - df[t] + 0.5) / (df[t] + 0.5) + 1)
            * tf[t]
            * (k1 + 1)
            / (tf[t] + k1 * (1 - b + b * len(doc) / avgdl))
            for t in tok(query)
            if t in tf
        )
        scores.append((chunk.id, s))
    scores.sort(key=lambda x: -x[1])
    return scores[:top_k]


def naive_cosine(vectors, query, top_k=10):
    def cos(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        na = sum(x * x for x in a) ** 0.5
        nb = sum(x * x for x in b) ** 0.5
        return dot / (na * nb) if na and nb else 0.0

    return sorted(((i, cos(query, v)) for i, v in vectors.items()), key=lambda x: -x[1])[:top_k]


def median_ms(fn, args_list) -> float:
    times = []
    for args in args_list:
        t0 = time.perf_counter()
        fn(*args)
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def main() -> None:
    lines = (ROOT / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
    chunks = []
    for line in lines:
        d = json.loads(line)
        chunks.append(Chunk(id=d["_id"], content=f"{d['title']}\n{d['text']}"))
    # the same 300 test queries as bench/scifact.py
    test_ids = {
        line.split("\t")[0] for line in (ROOT / "qrels" / "test.tsv").read_text().splitlines()[1:]
    }
    sample = [
        q["text"]
        for q in map(json.loads, (ROOT / "queries.jsonl").read_text().splitlines())
        if q["_id"] in test_ids
    ]

    store = InMemoryDocumentStore()
    store.upsert(chunks)
    bm25 = BM25Retriever(store)
    bm25.retrieve(sample[0])  # build the index once, as a long-running service would
    bm25_before = median_ms(naive_bm25, [(chunks, q, 100) for q in sample[:5]])
    bm25_after = median_ms(bm25.retrieve, [(q, 100) for q in sample])

    rng = random.Random(0)
    vectors = {c.id: [rng.gauss(0, 1) for _ in range(DIM)] for c in chunks}
    probes = [[rng.gauss(0, 1) for _ in range(DIM)] for _ in range(50)]
    vs = InMemoryCosineVectorStore()
    vs.upsert([Chunk(id=k, content="", embedding=v) for k, v in vectors.items()])
    vs.search(probes[0])  # build the matrix once
    cos_before = median_ms(naive_cosine, [(vectors, p, 100) for p in probes[:5]])
    cos_after = median_ms(vs.search, [(p, 100) for p in probes])

    rows = [
        ("BM25 query", bm25_before, bm25_after),
        (f"Cosine search ({DIM}-d)", cos_before, cos_after),
    ]
    out = ["| Operation (5,183 docs) | 0.5 (ms) | 0.6 (ms) | Speed-up |", "|---|---:|---:|---:|"]
    for name, before, after in rows:
        out.append(f"| {name} | {before:,.0f} | {after:,.1f} | ×{before / after:,.0f} |")
    table = "\n".join(out) + "\n"
    print(table)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "speed.md").write_text(table)


if __name__ == "__main__":
    main()
