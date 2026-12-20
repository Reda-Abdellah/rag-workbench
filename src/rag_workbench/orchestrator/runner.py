from __future__ import annotations

from rag_workbench.orchestrator.cache import QueryCache
from rag_workbench.orchestrator.incremental import IncrementalIndexer


def _rrf_merge(result_lists, k=60):
    scores = {}
    index = {}
    for results in result_lists:
        for rank, r in enumerate(results):
            scores[r.id] = scores.get(r.id, 0) + 1.0 / (k + rank + 1)
            index[r.id] = r
    return [index[id_] for id_, _ in sorted(scores.items(), key=lambda x: -x[1])]


def index_documents(
    source, pipeline, incremental=True, state_path=".rag/index_state.db", build_graph=True
):
    indexer = IncrementalIndexer(state_path=state_path) if incremental else None
    documents = pipeline.ingestor.ingest(source)
    stats = {
        "total_docs": len(documents),
        "indexed": 0,
        "skipped": 0,
        "total_chunks": 0,
        "total_entities": 0,
        "total_relations": 0,
    }
    for doc in documents:
        mtime = doc.metadata.get("mtime")
        src = doc.source or doc.id
        if indexer and indexer.is_unchanged(src, doc.content, mtime):
            stats["skipped"] += 1
            continue
        if indexer:
            stale = indexer.get_stale_chunk_ids(src)
            if stale:
                pipeline.document_store.delete(stale)
                if pipeline.vector_store:
                    pipeline.vector_store.delete(stale)
                if pipeline.graph_store:
                    pipeline.graph_store.delete_by_chunk(stale)
        chunks = pipeline.chunker.chunk(doc)
        embed_chunks = [c for c in chunks if c.metadata.get("level") != "parent"] or chunks
        if pipeline.vector_store:
            vecs = pipeline.embedder.embed([c.content for c in embed_chunks])
            for ch, vec in zip(embed_chunks, vecs):
                ch.embedding = vec
        pipeline.document_store.upsert(chunks)
        if pipeline.vector_store:
            pipeline.vector_store.upsert(embed_chunks)
        if build_graph and pipeline.graph_store and pipeline.entity_extractor:
            for chunk in embed_chunks:
                ents, rels = pipeline.entity_extractor.extract(chunk)
                if ents:
                    pipeline.graph_store.add_entities(ents)
                    stats["total_entities"] += len(ents)
                if rels:
                    pipeline.graph_store.add_relations(rels)
                    stats["total_relations"] += len(rels)
        if indexer:
            indexer.commit(src, doc.content, chunks, mtime)
        stats["indexed"] += 1
        stats["total_chunks"] += len(chunks)
    return stats


def query_pipeline(query, pipeline, top_k=10, top_n=5, use_cache=False, cache=None, evaluate=False):
    _cache = cache or (QueryCache(pipeline_id=pipeline.name) if use_cache else None)
    if _cache:
        hit = _cache.get(query)
        if hit:
            return hit
    queries = pipeline.query_processor.process(query)
    candidates = (
        pipeline.retriever.retrieve(queries[0], top_k=top_k)
        if len(queries) == 1
        else _rrf_merge([pipeline.retriever.retrieve(q, top_k=top_k) for q in queries])[:top_k]
    )
    reranked = pipeline.reranker.rerank(query, candidates, top_n=top_n)
    result = pipeline.generator.generate(query, reranked)
    if evaluate and pipeline.evaluator:
        pipeline.evaluator.evaluate(query, result)
    if _cache:
        _cache.set(query, result)
    return result
