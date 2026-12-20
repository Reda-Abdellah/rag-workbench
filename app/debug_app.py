"""
RAG System — Streamlit Debug UI
Run: streamlit run app/debug_app.py
"""

import pathlib
import sys
import tempfile
import time

import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parent.parent

st.set_page_config(
    page_title="RAG Debug",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Assembling pipeline…")
def load_pipeline(config_path: str):
    from rag_workbench.orchestrator.pipeline import from_yaml

    return from_yaml(config_path)


def find_configs() -> list[str]:
    cfg_dir = ROOT / "configs"
    if not cfg_dir.exists():
        return []
    return sorted(str(p) for p in cfg_dir.glob("*.yaml"))


def short_name(path: str) -> str:
    return pathlib.Path(path).stem


# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("🔍 RAG Debug")
st.sidebar.markdown("---")

configs = find_configs()
if not configs:
    st.sidebar.error("No YAML configs found in configs/")
    st.stop()

selected_config = st.sidebar.selectbox(
    "Pipeline config",
    configs,
    format_func=short_name,
)

try:
    pipeline = load_pipeline(selected_config)
    st.sidebar.success(f"✅ {short_name(selected_config)}")
except Exception as e:
    st.sidebar.error(f"Failed to load pipeline:\n{e}")
    st.stop()

top_k = st.sidebar.slider("top_k (candidates)", 5, 50, 20)
top_n = st.sidebar.slider("top_n (after rerank)", 1, 10, 5)
run_eval = st.sidebar.toggle("Run evaluator", value=False)
st.sidebar.markdown("---")
st.sidebar.caption(f"Python {sys.version.split()[0]}  |  ROOT: {ROOT.name}")

# ── Session state ─────────────────────────────────────────────────────────────
if "index_stats" not in st.session_state:
    st.session_state.index_stats = None
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "index_log" not in st.session_state:
    st.session_state.index_log = []

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_pipeline, tab_index, tab_query, tab_eval = st.tabs(
    ["⚙️ Pipeline", "📥 Index", "🔍 Query", "📊 Evaluate"]
)

# ─── Tab 1: Pipeline inspector ────────────────────────────────────────────────
with tab_pipeline:
    st.header("⚙️ Assembled Pipeline")
    st.caption(f"Config: `{selected_config}`")

    modules = {
        "Ingestor": pipeline.ingestor,
        "Chunker": pipeline.chunker,
        "Embedder": pipeline.embedder,
        "Document Store": pipeline.document_store,
        "Vector Store": pipeline.vector_store,
        "Graph Store": pipeline.graph_store,
        "Entity Extractor": pipeline.entity_extractor,
        "LLM": pipeline.llm,
        "Query Processor": pipeline.query_processor,
        "Retriever": pipeline.retriever,
        "Reranker": pipeline.reranker,
        "Generator": pipeline.generator,
        "Evaluator": pipeline.evaluator,
    }

    rows = []
    for role, obj in modules.items():
        if obj is None:
            rows.append({"Module": role, "Class": "—", "Status": "➖ not configured"})
        else:
            rows.append(
                {
                    "Module": role,
                    "Class": type(obj).__name__,
                    "Status": "✅ active",
                }
            )

    import pandas as pd

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("#### Module details")
    for role, obj in modules.items():
        if obj is None:
            continue
        with st.expander(f"{role} — {type(obj).__name__}"):
            attrs = {
                k: v for k, v in vars(obj).items() if not k.startswith("_") and not callable(v)
            }
            if attrs:
                st.json({k: str(v) for k, v in attrs.items()})
            else:
                st.caption("No public attributes.")

# ─── Tab 2: Index ─────────────────────────────────────────────────────────────
with tab_index:
    st.header("📥 Index Documents")

    col1, col2 = st.columns([2, 1])
    with col1:
        source_path = st.text_input(
            "Document folder or file path",
            placeholder="/path/to/my/docs  or  ./my_docs",
        )
    with col2:
        build_graph = st.toggle("Build knowledge graph", value=bool(pipeline.graph_store))
        incremental = st.toggle("Incremental (skip unchanged)", value=True)

    uploaded = st.file_uploader(
        "…or upload files directly",
        accept_multiple_files=True,
        type=["txt", "md", "csv", "json", "py", "yaml"],
    )

    if st.button("▶ Run indexing", type="primary"):
        from rag_workbench.orchestrator.runner import index_documents

        # Write uploaded files to a temp dir if provided
        if uploaded:
            tmp_dir = tempfile.mkdtemp()
            for uf in uploaded:
                (pathlib.Path(tmp_dir) / uf.name).write_bytes(uf.read())
            source = tmp_dir
        elif source_path.strip():
            source = source_path.strip()
        else:
            st.error("Provide a folder path or upload files.")
            st.stop()

        state_db = str(ROOT / ".rag" / "debug_state.db")
        with st.spinner("Indexing…"):
            t0 = time.time()
            try:
                stats = index_documents(
                    source,
                    pipeline,
                    incremental=incremental,
                    state_path=state_db,
                    build_graph=build_graph,
                )
                elapsed = time.time() - t0
                st.session_state.index_stats = stats
                st.session_state.index_log.append(
                    {
                        "config": short_name(selected_config),
                        "source": source,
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
        c1.metric("Docs found", s.get("total_docs", "—"))
        c2.metric("Indexed", s.get("indexed", "—"))
        c3.metric("Skipped", s.get("skipped", "—"))
        c4.metric("Chunks", s.get("total_chunks", "—"))
        c5.metric("Entities", s.get("total_entities", "—"))

        if s.get("total_relations"):
            st.info(f"🕸️ Graph: {s['total_entities']} entities, {s['total_relations']} relations")

    if st.session_state.index_log:
        st.markdown("#### Index history")
        st.dataframe(
            pd.DataFrame(st.session_state.index_log), use_container_width=True, hide_index=True
        )

# ─── Tab 3: Query ─────────────────────────────────────────────────────────────
with tab_query:
    st.header("🔍 Query")

    query_text = st.text_area(
        "Enter your question", height=80, placeholder="What is retrieval-augmented generation?"
    )

    if st.button("▶ Run query", type="primary"):
        if not query_text.strip():
            st.warning("Please enter a query.")
        else:
            from rag_workbench.orchestrator.runner import query_pipeline

            with st.spinner("Retrieving and generating…"):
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
        st.caption(f"Generated in {elapsed:.2f}s")

        st.markdown(f"#### Retrieved sources ({len(result.sources)})")
        for i, src in enumerate(result.sources):
            label = (
                f"[{i + 1}] score={src.score:.4f}  "
                f"method={src.retrieval_method or '—'}  "
                f"source={src.source or src.id}"
            )
            with st.expander(label):
                st.text(src.content)
                if src.metadata:
                    st.json({k: str(v) for k, v in src.metadata.items() if not k.startswith("_")})

# ─── Tab 4: Evaluate ──────────────────────────────────────────────────────────
with tab_eval:
    st.header("📊 Evaluate")

    if not run_eval:
        st.info("Enable **Run evaluator** in the sidebar, then run a query in the Query tab.")
    elif not st.session_state.last_result:
        st.info("Run a query first (Query tab).")
    else:
        result, _ = st.session_state.last_result
        metrics = result.metadata.get("evaluation") or result.metadata.get("eval") or {}

        if not metrics:
            st.warning(
                "No evaluation metrics returned. Check that the pipeline has an evaluator configured."
            )
        else:
            st.markdown("#### Metrics")
            cols = st.columns(len(metrics))
            for col, (k, v) in zip(cols, metrics.items()):
                if isinstance(v, float):
                    col.metric(k.replace("_", " ").title(), f"{v:.3f}")
                else:
                    col.metric(k.replace("_", " ").title(), str(v))

        st.markdown("#### Answer faithfulness check")
        st.caption("Does the answer stay within the retrieved context?")
        if result.sources:
            context = " ".join(s.content for s in result.sources)
            answer_words = set(result.answer.lower().split())
            context_words = set(context.lower().split())
            overlap = len(answer_words & context_words) / max(len(answer_words), 1)
            st.progress(min(overlap, 1.0), text=f"Word overlap with context: {overlap:.0%}")
        else:
            st.caption("No sources retrieved.")

        st.markdown("#### Full result metadata")
        st.json({k: str(v) for k, v in result.metadata.items()})
