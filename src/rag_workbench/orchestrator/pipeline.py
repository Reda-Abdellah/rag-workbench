from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass, field
from typing import Any, Optional

import rag_workbench.core.registry as registry
from rag_workbench.core.interfaces import (
    Chunker,
    DocumentStore,
    Embedder,
    EntityExtractor,
    Evaluator,
    Generator,
    GraphStore,
    Ingestor,
    LLMClient,
    QueryProcessor,
    Reranker,
    Retriever,
    VectorStore,
)


@dataclass
class Pipeline:
    name: str
    ingestor: Ingestor
    chunker: Chunker
    embedder: Embedder
    document_store: DocumentStore
    vector_store: Optional[VectorStore]
    graph_store: Optional[GraphStore]
    entity_extractor: Optional[EntityExtractor]
    query_processor: QueryProcessor
    retriever: Retriever
    reranker: Reranker
    generator: Generator
    evaluator: Optional[Evaluator] = None
    llm: Optional[LLMClient] = None
    meta: dict[str, Any] = field(default_factory=dict)


def _build(cfg, extra_kwargs=None):
    cfg = dict(cfg)
    module_type = cfg.pop("module_type")
    name = cfg.pop("type")
    cls = registry.get(module_type, name)
    sig = inspect.signature(cls.__init__)
    params = set(sig.parameters) - {"self"}
    kwargs = {k: v for k, v in cfg.items() if k in params}
    if extra_kwargs:
        kwargs.update({k: v for k, v in extra_kwargs.items() if k in params})
    return cls(**kwargs)


def _auto_import_all():
    pkgs = [
        "rag_workbench.modules.ingestion.file",
        "rag_workbench.modules.ingestion.database",
        "rag_workbench.modules.ingestion.pymupdf4llm_ingestor",
        "rag_workbench.modules.chunking.fixed",
        "rag_workbench.modules.chunking.recursive",
        "rag_workbench.modules.chunking.hierarchical",
        "rag_workbench.modules.chunking.heading_aware",
        "rag_workbench.modules.embedding.mock",
        "rag_workbench.modules.embedding.sentence_transformer",
        "rag_workbench.modules.embedding.openai_embedder",
        "rag_workbench.modules.embedding.cached",
        "rag_workbench.modules.embedding.ollama_embedder",
        "rag_workbench.modules.storage.memory",
        "rag_workbench.modules.storage.sqlite_store",
        "rag_workbench.modules.storage.cosine",
        "rag_workbench.modules.storage.chroma",
        "rag_workbench.modules.storage.qdrant_store",
        "rag_workbench.modules.storage.pgvector_store",
        "rag_workbench.modules.llm.mock",
        "rag_workbench.modules.llm.openai_client",
        "rag_workbench.modules.llm.ollama_client",
        "rag_workbench.modules.llm.anthropic_client",
        "rag_workbench.modules.query_processing.identity",
        "rag_workbench.modules.query_processing.multi_query",
        "rag_workbench.modules.query_processing.hyde",
        "rag_workbench.modules.retrieval.bm25",
        "rag_workbench.modules.retrieval.tfidf",
        "rag_workbench.modules.retrieval.dense",
        "rag_workbench.modules.retrieval.hybrid",
        "rag_workbench.modules.retrieval.graph",
        "rag_workbench.modules.retrieval.agentic",
        "rag_workbench.modules.reranking.identity",
        "rag_workbench.modules.reranking.mmr",
        "rag_workbench.modules.reranking.cross_encoder",
        "rag_workbench.modules.reranking.llm_reranker",
        "rag_workbench.modules.generation.search_engine",
        "rag_workbench.modules.generation.standard",
        "rag_workbench.modules.generation.chain_of_thought",
        "rag_workbench.modules.evaluation.simple",
        "rag_workbench.modules.evaluation.ragas_evaluator",
        "rag_workbench.modules.evaluation.deepeval_evaluator",
        "rag_workbench.modules.graph_store.networkx_store",
        "rag_workbench.modules.graph_store.neo4j_store",
        "rag_workbench.modules.entity_extraction.regex_extractor",
        "rag_workbench.modules.entity_extraction.llm_extractor",
        "rag_workbench.modules.entity_extraction.spacy_extractor",
    ]
    for pkg in pkgs:
        try:
            importlib.import_module(pkg)
        except ImportError:
            pass


def from_config(cfg):
    _auto_import_all()
    m = cfg.get("modules", cfg)
    name = cfg.get("pipeline", "unnamed")
    llm = _build({"module_type": "llm", **m["llm"]}) if "llm" in m else None
    document_store = _build({"module_type": "document_store", **m["document_store"]})
    vector_store = (
        _build({"module_type": "vector_store", **m["vector_store"]})
        if "vector_store" in m
        else None
    )
    graph_store = (
        _build({"module_type": "graph_store", **m["graph_store"]}) if "graph_store" in m else None
    )
    entity_extractor = (
        _build(
            {"module_type": "entity_extractor", **m["entity_extractor"]},
            extra_kwargs={"llm": llm} if llm else None,
        )
        if "entity_extractor" in m
        else None
    )
    emb_cfg = dict(m["embedder"])
    inner_cfg = emb_cfg.pop("inner", None)
    embedder = (
        _build(
            {"module_type": "embedder", **emb_cfg},
            extra_kwargs={"inner": _build({"module_type": "embedder", **inner_cfg})},
        )
        if inner_cfg
        else _build({"module_type": "embedder", **emb_cfg})
    )
    ingestor = _build({"module_type": "ingestor", **m["ingestor"]})
    chunker = _build({"module_type": "chunker", **m["chunker"]})
    qp = _build(
        {"module_type": "query_processor", **dict(m.get("query_processor", {"type": "identity"}))},
        extra_kwargs={"llm": llm} if llm else None,
    )
    reranker = _build(
        {"module_type": "reranker", **dict(m.get("reranker", {"type": "identity"}))},
        extra_kwargs={"llm": llm} if llm else None,
    )
    generator = _build(
        {"module_type": "generator", **dict(m.get("generator", {"type": "search_engine"}))},
        extra_kwargs={"llm": llm} if llm else None,
    )
    evaluator = _build({"module_type": "evaluator", **m["evaluator"]}) if "evaluator" in m else None
    extras = {
        "document_store": document_store,
        "embedder": embedder,
        "vector_store": vector_store,
        "graph_store": graph_store,
        "entity_extractor": entity_extractor,
        "llm": llm,
    }
    ret_cfg = dict(m["retriever"])
    ret_type = ret_cfg.get("type")
    if ret_type == "hybrid":
        sparse_cfg = ret_cfg.pop("sparse", {"type": "bm25"})
        dense_cfg = ret_cfg.pop("dense", {"type": "dense"})
        sparse = _build({"module_type": "retriever", **sparse_cfg}, extra_kwargs=extras)
        dense_r = _build({"module_type": "retriever", **dense_cfg}, extra_kwargs=extras)
        retriever = _build(
            {"module_type": "retriever", **ret_cfg},
            extra_kwargs={"sparse": sparse, "dense": dense_r},
        )
    elif ret_type == "agentic":
        base_cfg = ret_cfg.pop(
            "base_retriever",
            {"type": "hybrid", "sparse": {"type": "bm25"}, "dense": {"type": "dense"}},
        )
        inner_p = from_config(
            {
                "pipeline": "_inner",
                "modules": {
                    **{k: m[k] for k in ["ingestor", "chunker", "embedder", "document_store"]},
                    **({"vector_store": m["vector_store"]} if "vector_store" in m else {}),
                    "query_processor": {"type": "identity"},
                    "retriever": base_cfg,
                    "reranker": {"type": "identity"},
                    "generator": {"type": "search_engine"},
                },
            }
        )
        retriever = _build(
            {"module_type": "retriever", **ret_cfg},
            extra_kwargs={"base_retriever": inner_p.retriever, "llm": llm},
        )
    else:
        retriever = _build({"module_type": "retriever", **ret_cfg}, extra_kwargs=extras)
    return Pipeline(
        name=name,
        ingestor=ingestor,
        chunker=chunker,
        embedder=embedder,
        document_store=document_store,
        vector_store=vector_store,
        graph_store=graph_store,
        entity_extractor=entity_extractor,
        query_processor=qp,
        retriever=retriever,
        reranker=reranker,
        generator=generator,
        evaluator=evaluator,
        llm=llm,
    )


def from_yaml(path):
    import yaml

    with open(path) as f:
        return from_config(yaml.safe_load(f))
