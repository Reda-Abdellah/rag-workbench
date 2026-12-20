# Configuration Guide

## YAML Structure

Every YAML config follows the same schema:

```yaml
pipeline: <name>       # arbitrary label, used as cache key
modules:
  ingestor:        {type: <name>, ...params}
  chunker:         {type: <name>, ...params}
  embedder:        {type: <name>, ...params}
  document_store:  {type: <name>, ...params}
  vector_store:    {type: <name>, ...params}   # optional
  graph_store:     {type: <name>, ...params}   # optional
  entity_extractor:{type: <name>, ...params}   # optional
  llm:             {type: <name>, ...params}   # optional
  query_processor: {type: <name>}
  retriever:       {type: <name>, ...params}
  reranker:        {type: <name>, ...params}
  generator:       {type: <name>, ...params}
  evaluator:       {type: <name>}              # optional
```

## All Module Types and Options

### Ingestors
```yaml
ingestor:
  type: file        # supports .txt .md .csv .json .py .html .yaml .pdf .docx
  # no extra params

ingestor:
  type: database    # reads from SQL tables
  query: "SELECT id, content, source FROM documents"
```

### Chunkers
```yaml
chunker:
  type: fixed
  chunk_size: 512   # characters
  overlap: 64

chunker:
  type: recursive
  chunk_size: 512
  overlap: 64

chunker:
  type: hierarchical   # recommended for RAG
  parent_size: 1024
  child_size: 256
  overlap: 32
```

### Embedders
```yaml
embedder:
  type: mock         # random vectors — for tests only
  dim: 16

embedder:
  type: sentence-transformer
  model_name: BAAI/bge-m3     # or any HuggingFace sentence-transformer

embedder:
  type: openai
  model: text-embedding-3-small
  api_key: ""                  # reads OPENAI_API_KEY env var if empty

embedder:
  type: cached       # wraps any embedder with SQLite cache
  cache_path: .embedding_cache.db
  inner:
    type: sentence-transformer
    model_name: BAAI/bge-m3
```

### Document Stores
```yaml
document_store:
  type: memory       # dict-based, no persistence

document_store:
  type: sqlite
  path: .rag.db
```

### Vector Stores
```yaml
vector_store:
  type: cosine       # in-memory cosine similarity, no deps

vector_store:
  type: chroma
  path: .chroma
  collection: rag

vector_store:
  type: qdrant       # recommended for production
  path: .qdrant_data    # local mode; use url: for remote
  collection: rag
  vector_size: 768

vector_store:
  type: pgvector
  dsn: postgresql://user:pass@localhost:5432/ragdb
  collection: rag_chunks
  vector_size: 768
```

### Graph Stores
```yaml
graph_store:
  type: networkx
  persist_path: .rag_graph.json   # optional; omit for in-memory only

graph_store:
  type: neo4j
  uri: bolt://localhost:7687
  user: neo4j
  password: password
  database: neo4j
```

### Entity Extractors
```yaml
entity_extractor:
  type: regex        # zero deps

entity_extractor:
  type: llm          # uses the llm: block above; 1 call per chunk at index time

entity_extractor:
  type: spacy
  model: en_core_web_sm   # pip install spacy && python -m spacy download en_core_web_sm
```

### LLM Clients
```yaml
llm:
  type: mock
  response: "Fixed response for tests"

llm:
  type: openai
  model: gpt-4o-mini      # or gpt-4o, gpt-4-turbo, ...
  api_key: ""             # reads OPENAI_API_KEY env var

llm:
  type: anthropic
  model: claude-3-haiku-20240307
  api_key: ""             # reads ANTHROPIC_API_KEY env var

llm:
  type: ollama
  model: llama3           # any model pulled via `ollama pull`
  base_url: http://localhost:11434
```

### Query Processors
```yaml
query_processor: {type: identity}     # pass-through

query_processor:                      # generates N paraphrases
  type: multi_query
  n: 3

query_processor: {type: hyde}         # hypothetical document embedding
```

### Retrievers
```yaml
retriever: {type: bm25}
retriever: {type: tfidf}
retriever: {type: dense}

retriever:                            # recommended default
  type: hybrid
  sparse: {type: bm25}
  dense:  {type: dense}

retriever:                            # graph traversal
  type: graph
  depth: 2

retriever:                            # agentic loop
  type: agentic
  max_iterations: 3
  min_results: 3
  base_retriever:
    type: hybrid
    sparse: {type: bm25}
    dense:  {type: dense}
```

### Rerankers
```yaml
reranker: {type: identity}

reranker:
  type: mmr
  lambda_: 0.6    # 0=max diversity, 1=max relevance

reranker: {type: cross_encoder}   # requires sentence-transformers

reranker: {type: llm}             # uses llm: block; 1 call per candidate
```

### Generators
```yaml
generator: {type: search_engine, max_results: 10}   # no LLM needed

generator:
  type: standard
  max_context_chunks: 5

generator:
  type: chain_of_thought
  max_context_chunks: 5
```

### Evaluators
```yaml
evaluator: {type: simple}      # heuristic, no external deps
evaluator: {type: ragas}       # pip install ragas datasets
evaluator: {type: deepeval}    # pip install deepeval
```

---

## Loading a Config in Python

```python
from rag_workbench.orchestrator.pipeline import from_yaml, from_config
from rag_workbench.orchestrator.runner import index_documents, query_pipeline

# From YAML file
pipeline = from_yaml("configs/phase5_graph_rag.yaml")

# From dict (useful in notebooks)
pipeline = from_config({
    "pipeline": "my_pipeline",
    "modules": {
        "ingestor":  {"type": "file"},
        "chunker":   {"type": "hierarchical", "parent_size": 1024, "child_size": 256, "overlap": 32},
        "embedder":  {"type": "mock", "dim": 16},
        "document_store": {"type": "memory"},
        "vector_store":   {"type": "cosine"},
        "llm":       {"type": "mock", "response": "test"},
        "query_processor": {"type": "identity"},
        "retriever": {"type": "hybrid", "sparse": {"type": "bm25"}, "dense": {"type": "dense"}},
        "reranker":  {"type": "identity"},
        "generator": {"type": "standard", "max_context_chunks": 3},
    }
})

# Index
stats = index_documents("./my_docs/", pipeline, incremental=True, build_graph=True)
print(stats)  # {indexed: N, skipped: M, total_chunks: K, total_entities: E}

# Query
result = query_pipeline("What is RAG?", pipeline, top_k=20, top_n=5)
print(result.answer)
for s in result.sources:
    print(f"  [{s.score:.3f}] {s.source}")
```
