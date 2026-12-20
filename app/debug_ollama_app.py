"""
RAG System — Ollama + Qdrant Debug UI
Fully local — no API keys, no cloud.
Run: streamlit run app/debug_ollama_app.py
"""

import json
import pathlib
import tempfile
import time
import urllib.error
import urllib.request

import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parent.parent

st.set_page_config(
    page_title="RAG · Ollama + Qdrant",
    page_icon="🦙",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Model catalogue ──────────────────────────────────────────────────────────
GEN_MODELS = {
    "phi4-mini    (3.8B · ~3GB · best quality/size)": "phi4-mini",
    "llama3.2:3b  (3B   · ~2GB · fastest)": "llama3.2:3b",
    "qwen3:4b     (4B   · ~3GB · multilingual)": "qwen3:4b",
    "gemma3:4b    (4B   · ~3GB · Google)": "gemma3:4b",
    "llama3.2:1b  (1B   · ~1GB · ultra-light)": "llama3.2:1b",
}

EMBED_MODELS = {
    "nomic-embed-text  (768-dim · 274MB · 8K ctx · recommended)": ("nomic-embed-text", 768),
    "mxbai-embed-large (1024-dim · 670MB · best English precision)": ("mxbai-embed-large", 1024),
    "all-minilm        (384-dim  · 46MB  · CPU-only, minimal HW)": ("all-minilm", 384),
}

OLLAMA_BASE = "http://localhost:11434"


# ── Helpers ──────────────────────────────────────────────────────────────────
def ollama_reachable(base=OLLAMA_BASE) -> bool:
    try:
        urllib.request.urlopen(f"{base}/api/tags", timeout=3)
        return True
    except Exception:
        return False


def ollama_list_models(base=OLLAMA_BASE) -> list[str]:
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=5) as r:
            data = json.loads(r.read())
        return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


@st.cache_resource(show_spinner="Assembling pipeline…")
def build_pipeline(gen_model, embed_model, embed_dim, use_graph, base_url):
    from rag_workbench.orchestrator.pipeline import from_config

    modules = {
        "ingestor": {"type": "file"},
        "chunker": {"type": "hierarchical", "parent_size": 1024, "child_size": 256, "overlap": 32},
        "embedder": {"type": "ollama", "model_name": embed_model, "base_url": base_url},
        "document_store": {
            "type": "sqlite",
            "path": f".rag/ollama_{embed_model.replace(':', '_')}.db",
        },
        "vector_store": {
            "type": "qdrant",
            "path": f".qdrant_ollama_{embed_model.replace(':', '_')}",
            "collection": f"rag_{embed_model.replace(':', '_').replace('-', '_')}",
            "vector_size": embed_dim,
        },
        "llm": {"type": "ollama", "model": gen_model, "base_url": base_url},
        "query_processor": {"type": "identity"},
        "retriever": {"type": "hybrid", "sparse": {"type": "bm25"}, "dense": {"type": "dense"}},
        "reranker": {"type": "mmr", "lambda_": 0.6},
        "generator": {"type": "standard", "max_context_chunks": 5},
        "evaluator": {"type": "simple"},
    }
    if use_graph:
        modules["graph_store"] = {
            "type": "networkx",
            "persist_path": f".rag/ollama_graph_{gen_model.replace(':', '_')}.json",
        }
        modules["entity_extractor"] = {"type": "regex"}
    return from_config({"pipeline": f"ollama_{gen_model}_{embed_model}", "modules": modules})


# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.title("🦙 Ollama + Qdrant RAG")
st.sidebar.markdown("---")

base_url = st.sidebar.text_input("Ollama base URL", value=OLLAMA_BASE)

alive = ollama_reachable(base_url)
if alive:
    st.sidebar.success("✅ Ollama reachable")
else:
    st.sidebar.error("❌ Ollama not reachable — see Setup tab")

pulled = ollama_list_models(base_url)

gen_label = st.sidebar.selectbox("Generation model", list(GEN_MODELS.keys()))
gen_model = GEN_MODELS[gen_label]
gen_pulled = gen_model in pulled or any(gen_model in p for p in pulled)

embed_label = st.sidebar.selectbox("Embedding model", list(EMBED_MODELS.keys()))
embed_model, embed_dim = EMBED_MODELS[embed_label]
embed_pulled = embed_model in pulled or any(embed_model in p for p in pulled)

st.sidebar.markdown("---")
top_k = st.sidebar.slider("top_k", 5, 50, 20)
top_n = st.sidebar.slider("top_n", 1, 10, 5)
use_graph = st.sidebar.toggle("Knowledge graph", value=False)
run_eval = st.sidebar.toggle("Run evaluator", value=False)

st.sidebar.markdown("---")
col_g, col_e = st.sidebar.columns(2)
col_g.metric("Gen model", "✅ pulled" if gen_pulled else "⚠️ not pulled")
col_e.metric("Embed model", "✅ pulled" if embed_pulled else "⚠️ not pulled")

# ── Load pipeline ─────────────────────────────────────────────────────────────
pipeline = None
if alive and gen_pulled and embed_pulled:
    try:
        pipeline = build_pipeline(gen_model, embed_model, embed_dim, use_graph, base_url)
    except Exception as e:
        st.sidebar.error(f"Pipeline error: {e}")

# ── Session state ─────────────────────────────────────────────────────────────
if "index_stats" not in st.session_state:
    st.session_state.index_stats = None
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "index_log" not in st.session_state:
    st.session_state.index_log = []

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_setup, tab_models, tab_index, tab_query, tab_eval = st.tabs(
    ["🛠️ Setup", "🤖 Models", "📥 Index", "🔍 Query", "📊 Evaluate"]
)

# ─── Tab 1: Setup ─────────────────────────────────────────────────────────────
with tab_setup:
    st.header("🛠️ Setup Guide")

    st.markdown("### 1 — Install Ollama")
    st.code("curl -fsSL https://ollama.com/install.sh | sh    # Linux / macOS", language="bash")
    st.caption("Windows: download the installer from https://ollama.com")

    st.markdown("### 2 — Start Ollama server")
    st.code("ollama serve   # keep this terminal open", language="bash")

    st.markdown("### 3 — Pull models")
    st.markdown("**Pick one generation model + one embedding model:**")

    st.code(
        """# Generation models (pick one)
ollama pull phi4-mini       # 3.8B · ~3GB  ← RECOMMENDED (best quality/size)
ollama pull llama3.2:3b     # 3B   · ~2GB  ← fastest
ollama pull qwen3:4b        # 4B   · ~3GB  ← multilingual
ollama pull gemma3:4b       # 4B   · ~3GB  ← Google
ollama pull llama3.2:1b     # 1B   · ~1GB  ← ultra-light / low-VRAM

# Embedding models (pick one)
ollama pull nomic-embed-text    # 274MB · 768-dim · 8K ctx ← RECOMMENDED
ollama pull mxbai-embed-large   # 670MB · 1024-dim · best English precision
ollama pull all-minilm          # 46MB  · 384-dim  · CPU-only, minimal HW""",
        language="bash",
    )

    st.markdown("### 4 — Install Python deps")
    st.code("pip install qdrant-client streamlit pandas", language="bash")

    st.markdown("### 5 — Install Qdrant (local path mode — no Docker needed)")
    st.info(
        "The configs use Qdrant in **local path mode** (`path: .qdrant_data`). "
        "No server or Docker required — just `pip install qdrant-client`."
    )

    with st.expander("Optional: Qdrant as a Docker server (for production)"):
        st.code(
            """docker run -d -p 6333:6333 -p 6334:6334 \
  -v $(pwd)/qdrant_storage:/qdrant/storage \
  qdrant/qdrant

# Web dashboard → http://localhost:6333/dashboard""",
            language="bash",
        )
        st.caption("Then change `path:` to `url: http://localhost:6333` in any YAML config.")

    st.markdown("### 6 — Launch this app")
    st.code("streamlit run app/debug_ollama_app.py", language="bash")

# ─── Tab 2: Models ────────────────────────────────────────────────────────────
with tab_models:
    st.header("🤖 Available Models")

    if not alive:
        st.warning("Ollama is not reachable. Start with `ollama serve`.")
    elif not pulled:
        st.warning("No models pulled yet. Run `ollama pull phi4-mini` to start.")
    else:
        import pandas as pd

        gen_names = list(GEN_MODELS.values())
        embed_names = [v[0] for v in EMBED_MODELS.values()]

        rows = []
        for name in pulled:
            base = name.split(":")[0]
            is_gen = any(name == g or base in g for g in gen_names)
            is_embed = any(name == e or base in e for e in embed_names)
            role = "🗣️ Generation" if is_gen else ("🔢 Embedding" if is_embed else "🔀 Both / Other")
            rows.append({"Model": name, "Role": role, "Status": "✅ ready"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("### Model comparison")
    import pandas as pd

    cmp = pd.DataFrame(
        [
            {
                "Model": "phi4-mini",
                "Type": "Generation",
                "Params": "3.8B",
                "VRAM": "~3GB",
                "Strength": "Best quality/size — top RAG pick",
                "Pull": "ollama pull phi4-mini",
            },
            {
                "Model": "llama3.2:3b",
                "Type": "Generation",
                "Params": "3B",
                "VRAM": "~2GB",
                "Strength": "Fastest small model",
                "Pull": "ollama pull llama3.2:3b",
            },
            {
                "Model": "qwen3:4b",
                "Type": "Generation",
                "Params": "4B",
                "VRAM": "~3GB",
                "Strength": "Best multilingual",
                "Pull": "ollama pull qwen3:4b",
            },
            {
                "Model": "gemma3:4b",
                "Type": "Generation",
                "Params": "4B",
                "VRAM": "~3GB",
                "Strength": "Google quality",
                "Pull": "ollama pull gemma3:4b",
            },
            {
                "Model": "llama3.2:1b",
                "Type": "Generation",
                "Params": "1B",
                "VRAM": "~1GB",
                "Strength": "Ultra-light / CPU only",
                "Pull": "ollama pull llama3.2:1b",
            },
            {
                "Model": "nomic-embed-text",
                "Type": "Embedding",
                "Params": "137M",
                "VRAM": "274MB",
                "Strength": "768-dim · 8K ctx · best default",
                "Pull": "ollama pull nomic-embed-text",
            },
            {
                "Model": "mxbai-embed-large",
                "Type": "Embedding",
                "Params": "335M",
                "VRAM": "670MB",
                "Strength": "1024-dim · best English precision",
                "Pull": "ollama pull mxbai-embed-large",
            },
            {
                "Model": "all-minilm",
                "Type": "Embedding",
                "Params": "23M",
                "VRAM": "46MB",
                "Strength": "384-dim · CPU-only · minimal HW",
                "Pull": "ollama pull all-minilm",
            },
        ]
    )
    st.dataframe(cmp, use_container_width=True, hide_index=True)

# ─── Tab 3: Index ─────────────────────────────────────────────────────────────
with tab_index:
    st.header("📥 Index Documents")
    if pipeline is None:
        st.warning("Pull the selected models first (see Setup tab), then reload.")
    else:
        col1, col2 = st.columns([2, 1])
        with col1:
            source_path = st.text_input("Document folder or file path", placeholder="/path/to/docs")
        with col2:
            build_graph = st.toggle("Knowledge graph", value=use_graph)
            incremental = st.toggle("Incremental", value=True)

        uploaded = st.file_uploader(
            "…or upload files",
            accept_multiple_files=True,
            type=["txt", "md", "csv", "json", "py", "yaml"],
        )

        if st.button("▶ Run indexing", type="primary"):
            from rag_workbench.orchestrator.runner import index_documents

            if uploaded:
                tmp = tempfile.mkdtemp()
                for uf in uploaded:
                    (pathlib.Path(tmp) / uf.name).write_bytes(uf.read())
                source = tmp
            elif source_path.strip():
                source = source_path.strip()
            else:
                st.error("Provide a folder path or upload files.")
                st.stop()

            with st.spinner(f"Indexing with {embed_model} embeddings + Qdrant…"):
                t0 = time.time()
                try:
                    stats = index_documents(
                        source,
                        pipeline,
                        incremental=incremental,
                        state_path=str(ROOT / ".rag" / "debug_ollama_state.db"),
                        build_graph=build_graph,
                    )
                    elapsed = time.time() - t0
                    st.session_state.index_stats = stats
                    st.session_state.index_log.append(
                        {
                            "gen": gen_model,
                            "embed": embed_model,
                            "elapsed_s": round(elapsed, 2),
                            **stats,
                        }
                    )
                    st.success(f"Done in {elapsed:.1f}s")
                except Exception as e:
                    st.error(f"Indexing failed: {e}")

        if st.session_state.index_stats:
            s = st.session_state.index_stats
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Docs", s.get("total_docs", "—"))
            c2.metric("Indexed", s.get("indexed", "—"))
            c3.metric("Skipped", s.get("skipped", "—"))
            c4.metric("Chunks", s.get("total_chunks", "—"))
            c5.metric("Entities", s.get("total_entities", "—"))

        if st.session_state.index_log:
            import pandas as pd

            st.dataframe(
                pd.DataFrame(st.session_state.index_log), use_container_width=True, hide_index=True
            )

# ─── Tab 4: Query ─────────────────────────────────────────────────────────────
with tab_query:
    st.header("🔍 Query")
    if pipeline is None:
        st.warning("Pull the selected models first (see Setup tab).")
    else:
        query_text = st.text_area(
            "Your question", height=80, placeholder="What is retrieval-augmented generation?"
        )
        if st.button("▶ Run query", type="primary"):
            if not query_text.strip():
                st.warning("Please enter a query.")
            else:
                from rag_workbench.orchestrator.runner import query_pipeline

                with st.spinner(f"Querying with {gen_model}…"):
                    t0 = time.time()
                    try:
                        result = query_pipeline(
                            query_text,
                            pipeline,
                            top_k=top_k,
                            top_n=top_n,
                            evaluate=run_eval,
                        )
                        elapsed = time.time() - t0
                        st.session_state.last_result = (result, elapsed)
                    except Exception as e:
                        st.error(f"Query failed: {e}")

        if st.session_state.last_result:
            result, elapsed = st.session_state.last_result
            st.markdown("#### Answer")
            st.info(result.answer)
            st.caption(f"Generated in {elapsed:.2f}s  ·  {gen_model}  ·  embed: {embed_model}")

            st.markdown(f"#### Sources ({len(result.sources)})")
            for i, src in enumerate(result.sources):
                label = (
                    f"[{i + 1}] score={src.score:.4f}  "
                    f"method={src.retrieval_method or '—'}  "
                    f"{src.source or src.id}"
                )
                with st.expander(label):
                    st.text(src.content)

# ─── Tab 5: Evaluate ─────────────────────────────────────────────────────────
with tab_eval:
    st.header("📊 Evaluate")
    if not run_eval:
        st.info("Enable **Run evaluator** in the sidebar, then run a query.")
    elif not st.session_state.last_result:
        st.info("Run a query first.")
    else:
        result, _ = st.session_state.last_result
        metrics = result.metadata.get("evaluation") or result.metadata.get("eval") or {}
        if metrics:
            cols = st.columns(len(metrics))
            for col, (k, v) in zip(cols, metrics.items()):
                col.metric(
                    k.replace("_", " ").title(), f"{v:.3f}" if isinstance(v, float) else str(v)
                )
        if result.sources:
            ctx = " ".join(s.content for s in result.sources)
            overlap = len(set(result.answer.lower().split()) & set(ctx.lower().split())) / max(
                len(result.answer.split()), 1
            )
            st.progress(min(overlap, 1.0), text=f"Word overlap with context: {overlap:.0%}")
        st.json({k: str(v) for k, v in result.metadata.items()})
