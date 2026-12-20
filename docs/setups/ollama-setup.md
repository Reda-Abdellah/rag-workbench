# Ollama + Qdrant Setup

Complete guide for the fully local, zero-cloud RAG stack.

---

## Why this stack?

| Component | Choice | Why |
|-----------|--------|-----|
| Generation | Ollama | Runs any open model locally, simple REST API |
| Embeddings | Ollama (nomic-embed-text) | Same server, no extra infra |
| Vector store | Qdrant | Local path mode (no Docker), production Docker path |
| Document store | SQLite | Zero infra, stdlib |

No API keys. No data leaves your machine. Works offline.

---

## Step 1 — Install Ollama

```bash
# Linux / macOS
curl -fsSL https://ollama.com/install.sh | sh

# Windows
# Download installer from https://ollama.com
```

Start the server (keep this terminal open):

```bash
ollama serve
```

---

## Step 2 — Pull models

### Recommended combination (any machine with 4GB+ RAM)

```bash
ollama pull phi4-mini         # generation
ollama pull nomic-embed-text  # embeddings
```

### Full model menu

| Model | Type | Size | VRAM | Best for |
|-------|------|------|------|----------|
| `phi4-mini` | Generation | 3.8B | ~3GB | **Best quality/size — top RAG pick** |
| `llama3.2:3b` | Generation | 3B | ~2GB | Fastest responses |
| `qwen3:4b` | Generation | 4B | ~3GB | Multilingual documents |
| `gemma3:4b` | Generation | 4B | ~3GB | Alternative quality option |
| `llama3.2:1b` | Generation | 1B | ~1GB | Ultra-low VRAM / CPU-only |
| `nomic-embed-text` | Embedding | 137M | 274MB | **Default — 768-dim, 8K context** |
| `mxbai-embed-large` | Embedding | 335M | 670MB | Best English precision (1024-dim) |
| `all-minilm` | Embedding | 23M | 46MB | Minimal hardware, CPU-only (384-dim) |

---

## Step 3 — Install Python deps

```bash
pip install qdrant-client streamlit pandas
# Already included in pip install -e ".[all]"
```

---

## Step 4 — Qdrant

### Local path mode (default — no Docker)

No server needed. Qdrant runs inside the Python process:

```yaml
# in any YAML config
vector_store:
  type: qdrant
  path: .qdrant_data      # created automatically
  collection: rag
  vector_size: 768        # must match embedding model
```

### Docker server (optional — for production or web dashboard)

```bash
docker run -d -p 6333:6333 -p 6334:6334 \
  -v $(pwd)/qdrant_storage:/qdrant/storage \
  qdrant/qdrant

# Web dashboard → http://localhost:6333/dashboard
```

Then update the YAML:

```yaml
vector_store:
  type: qdrant
  url: http://localhost:6333   # ← instead of path:
  collection: rag
  vector_size: 768
```

---

## Step 5 — Run the Ollama debug app

```bash
streamlit run app/debug_ollama_app.py
```

Open http://localhost:8501. The **Setup** tab has pull commands.
The **Models** tab shows what is pulled and ready.

---

## Step 6 — Or use a YAML config directly

```python
from rag_workbench.orchestrator.pipeline import from_yaml
from rag_workbench.orchestrator.runner import index_documents, query_pipeline

pipeline = from_yaml("configs/ollama_nomic_qdrant.yaml")

stats = index_documents("my_docs/", pipeline, incremental=True)
print(stats)

result = query_pipeline("What is RAG?", pipeline)
print(result.answer)
```

### Available Ollama configs

| Config | Gen model | Embed model | Embed dim |
|--------|-----------|-------------|-----------|
| `ollama_nomic_qdrant.yaml` | phi4-mini | nomic-embed-text | 768 |
| `ollama_mxbai_qdrant.yaml` | llama3.2:3b | mxbai-embed-large | 1024 |
| `ollama_minilm_light.yaml` | llama3.2:3b | all-minilm | 384 |
| `ollama_graph_rag.yaml` | phi4-mini | nomic-embed-text | 768 + graph |

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `Cannot reach Ollama` | Run `ollama serve` in a separate terminal |
| `model not found` | Run `ollama pull <model_name>` |
| `vector_size mismatch` | Qdrant collection was created with a different dim — delete `.qdrant_*` folder and re-index |
| Slow first query | Model loading into VRAM — subsequent queries are faster |
| Out of VRAM | Switch to `llama3.2:1b` + `all-minilm` (lowest footprint combo) |
| `qdrant-client not installed` | `pip install qdrant-client` |
