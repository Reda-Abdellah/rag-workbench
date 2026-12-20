"""Retrieval benchmark on BEIR SciFact (5,183 scientific abstracts, 300 test queries).

Every system below is a rag-workbench pipeline built from a config dict, so the numbers
measure the toolkit's own retrievers, vector store and reranker, not an external engine.

    pip install -e ".[bench]"
    python bench/scifact.py              # every system (GPU recommended, ~5 min)
    python bench/scifact.py --quick      # BM25 + one small dense model

Outputs land in bench/results/: scifact.json (raw), scifact.md (table), scifact.svg (chart).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import statistics
import time
import urllib.request
import zipfile
from pathlib import Path

from rag_workbench.core.types import Chunk
from rag_workbench.orchestrator.pipeline import from_config

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"
URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"

E5_SMALL = "intfloat/multilingual-e5-small"
E5_BASE = "intfloat/multilingual-e5-base"
BGE_M3 = "BAAI/bge-m3"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
E5_PREFIXES = {"query_prefix": "query: ", "passage_prefix": "passage: "}

_BASE = {
    "ingestor": {"type": "file"},
    "chunker": {"type": "fixed"},
    "document_store": {"type": "memory"},
}


def _dense(model: str, batch_size: int = 64, **prefixes) -> dict:
    return {
        "type": "sentence-transformer",
        "model_name": model,
        "batch_size": batch_size,
        **prefixes,
    }


# name -> (pipeline modules, rerank depth or None)
SYSTEMS: dict[str, tuple[dict, int | None]] = {
    "BM25": ({"embedder": {"type": "mock"}, "retriever": {"type": "bm25"}}, None),
    "Dense · e5-small, no prefixes": (
        {
            "embedder": _dense(E5_SMALL),
            "vector_store": {"type": "cosine"},
            "retriever": {"type": "dense"},
        },
        None,
    ),
    "Dense · e5-small": (
        {
            "embedder": _dense(E5_SMALL, **E5_PREFIXES),
            "vector_store": {"type": "cosine"},
            "retriever": {"type": "dense"},
        },
        None,
    ),
    "Dense · e5-base": (
        {
            "embedder": _dense(E5_BASE, **E5_PREFIXES),
            "vector_store": {"type": "cosine"},
            "retriever": {"type": "dense"},
        },
        None,
    ),
    "Dense · bge-m3": (
        {
            "embedder": _dense(BGE_M3, batch_size=16),  # 568M params: keep 8 GB GPUs happy
            "vector_store": {"type": "cosine"},
            "retriever": {"type": "dense"},
        },
        None,
    ),
    "Hybrid · BM25 + e5-base (RRF)": (
        {
            "embedder": _dense(E5_BASE, **E5_PREFIXES),
            "vector_store": {"type": "cosine"},
            "retriever": {"type": "hybrid", "sparse": {"type": "bm25"}, "dense": {"type": "dense"}},
        },
        None,
    ),
    "Hybrid + cross-encoder rerank": (
        {
            "embedder": _dense(E5_BASE, **E5_PREFIXES),
            "vector_store": {"type": "cosine"},
            "retriever": {"type": "hybrid", "sparse": {"type": "bm25"}, "dense": {"type": "dense"}},
            "reranker": {"type": "cross_encoder", "model_name": RERANKER},
        },
        50,
    ),
}
QUICK = ["BM25", "Dense · e5-small"]


# ── data ─────────────────────────────────────────────────────────────────────


def load_scifact() -> tuple[list[Chunk], dict[str, str], dict[str, dict[str, int]]]:
    root = DATA / "scifact"
    if not root.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        archive = DATA / "scifact.zip"
        print(f"Downloading {URL} …")
        urllib.request.urlretrieve(URL, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(DATA)
        archive.unlink()

    corpus = []
    for line in (root / "corpus.jsonl").read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        corpus.append(Chunk(id=d["_id"], content=f"{d['title']}\n{d['text']}".strip()))

    qrels: dict[str, dict[str, int]] = {}
    for line in (root / "qrels" / "test.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        qid, did, score = line.split("\t")
        qrels.setdefault(qid, {})[did] = int(score)

    queries = {}
    for line in (root / "queries.jsonl").read_text(encoding="utf-8").splitlines():
        q = json.loads(line)
        if q["_id"] in qrels:
            queries[q["_id"]] = q["text"]
    return corpus, queries, qrels


# ── metrics ──────────────────────────────────────────────────────────────────


def ndcg_at(ranked: list[str], rel: dict[str, int], k: int) -> float:
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def recall_at(ranked: list[str], rel: dict[str, int], k: int) -> float:
    relevant = {d for d, r in rel.items() if r > 0}
    return len(relevant & set(ranked[:k])) / len(relevant) if relevant else 0.0


# ── runner ───────────────────────────────────────────────────────────────────

_EMBEDDINGS: dict[tuple[str, str], list[list[float]]] = {}


def index(pipeline, corpus: list[Chunk]) -> float:
    """Load the corpus into the pipeline's stores; returns seconds spent embedding."""
    t0 = time.perf_counter()
    chunks = [Chunk(id=c.id, content=c.content) for c in corpus]
    if pipeline.vector_store is not None:
        emb = pipeline.embedder
        key = (emb.model_name, getattr(emb, "passage_prefix", ""))
        if key not in _EMBEDDINGS:  # identical encoders share one pass over the corpus
            _EMBEDDINGS[key] = emb.embed([c.content for c in chunks])
        for chunk, vec in zip(chunks, _EMBEDDINGS[key]):
            chunk.embedding = vec
        pipeline.vector_store.upsert(chunks)
    pipeline.document_store.upsert(chunks)
    return time.perf_counter() - t0


def run(name: str, modules: dict, rerank_depth: int | None, corpus, queries, qrels) -> dict:
    pipeline = from_config({"pipeline": name, "modules": {**_BASE, **modules}})
    index_s = index(pipeline, corpus)
    first_query = next(iter(queries.values()))
    pipeline.retriever.retrieve(first_query, top_k=10)  # warm-up: lazy model load, index build

    ndcg, r10, r100, latency = [], [], [], []
    for qid, text in queries.items():
        t0 = time.perf_counter()
        if rerank_depth:
            candidates = pipeline.retriever.retrieve(text, top_k=rerank_depth)
            hits = pipeline.reranker.rerank(text, candidates, top_n=rerank_depth)
        else:
            hits = pipeline.retriever.retrieve(text, top_k=100)
        latency.append((time.perf_counter() - t0) * 1000)
        ranked = [h.id for h in hits]
        ndcg.append(ndcg_at(ranked, qrels[qid], 10))
        r10.append(recall_at(ranked, qrels[qid], 10))
        if not rerank_depth:
            r100.append(recall_at(ranked, qrels[qid], 100))

    row = {
        "system": name,
        "ndcg@10": round(statistics.mean(ndcg), 4),
        "recall@10": round(statistics.mean(r10), 4),
        "recall@100": round(statistics.mean(r100), 4) if r100 else None,
        "latency_ms_p50": round(statistics.median(latency), 1),
        "index_s": round(index_s, 1),
    }
    print(
        f"{name:34s} nDCG@10={row['ndcg@10']:.3f}  R@10={row['recall@10']:.3f}  "
        f"p50={row['latency_ms_p50']:.1f} ms"
    )
    return row


def free_gpu() -> None:
    """Drop the finished pipeline's models before loading the next ones."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def hardware() -> str:
    gpu = ""
    try:
        import torch

        if torch.cuda.is_available():
            gpu = f", {torch.cuda.get_device_name(0)}"
    except ImportError:
        pass
    return f"{platform.processor() or platform.machine()}{gpu}, Python {platform.python_version()}"


# ── reporting ────────────────────────────────────────────────────────────────


def write_markdown(rows: list[dict], meta: dict) -> str:
    lines = [
        "| System | nDCG@10 | Recall@10 | Recall@100 | Latency p50 (ms/query) |",
        "|---|---:|---:|---:|---:|",
    ]
    best = max(r["ndcg@10"] for r in rows)
    for r in rows:
        ndcg = f"**{r['ndcg@10']:.3f}**" if r["ndcg@10"] == best else f"{r['ndcg@10']:.3f}"
        r100 = f"{r['recall@100']:.3f}" if r["recall@100"] is not None else "—"
        lines.append(
            f"| {r['system']} | {ndcg} | {r['recall@10']:.3f} | {r100} | {r['latency_ms_p50']:.1f} |"
        )
    lines.append("")
    lines.append(
        f"BEIR SciFact test split, {meta['queries']} queries over {meta['documents']} documents. "
        f"Hardware: {meta['hardware']}. Latency covers retrieval (and reranking) only, "
        "after a warm-up query; corpus embedding time is excluded."
    )
    return "\n".join(lines) + "\n"


def write_svg(rows: list[dict]) -> str:
    """Horizontal bar chart of nDCG@10, dependency-free."""
    bar_h, gap, left, width = 26, 10, 250, 420
    height = len(rows) * (bar_h + gap) + 50
    top = max(r["ndcg@10"] for r in rows)
    scale = width / max(top * 1.1, 0.01)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{left + width + 70}" height="{height}" '
        'font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif" font-size="13">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="20" font-weight="600" fill="#1f2328">nDCG@10 on BEIR SciFact '
        "(higher is better)</text>",
    ]
    for i, r in enumerate(rows):
        y = 36 + i * (bar_h + gap)
        w = r["ndcg@10"] * scale
        color = "#2f6feb" if r["ndcg@10"] == top else "#8fb3f5"
        parts += [
            f'<text x="{left - 10}" y="{y + bar_h * 0.68}" text-anchor="end" fill="#1f2328">'
            f"{r['system']}</text>",
            f'<rect x="{left}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="3" fill="{color}"/>',
            f'<text x="{left + w + 6:.1f}" y="{y + bar_h * 0.68}" fill="#1f2328">'
            f"{r['ndcg@10']:.3f}</text>",
        ]
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="BM25 + e5-small only")
    parser.add_argument("--systems", nargs="*", help="subset of system names to run")
    args = parser.parse_args()

    corpus, queries, qrels = load_scifact()
    names = args.systems or (QUICK if args.quick else list(SYSTEMS))
    rows = []
    for name in names:
        rows.append(run(name, *SYSTEMS[name], corpus, queries, qrels))
        free_gpu()

    meta = {"documents": len(corpus), "queries": len(queries), "hardware": hardware()}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "scifact.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=2))
    (RESULTS / "scifact.md").write_text(write_markdown(rows, meta))
    (RESULTS / "scifact.svg").write_text(write_svg(rows))
    print(f"\nWrote {RESULTS}/scifact.{{json,md,svg}}")


if __name__ == "__main__":
    main()
