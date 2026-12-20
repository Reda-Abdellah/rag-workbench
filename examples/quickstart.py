"""Search this repository's own documentation with BM25: no API key, no model download.

pip install -e .
python examples/quickstart.py "why is Qdrant the default production store?"
"""

import sys
import tempfile
from pathlib import Path

import yaml

from rag_workbench.orchestrator.pipeline import from_config
from rag_workbench.orchestrator.runner import index_documents, query_pipeline

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    question = " ".join(sys.argv[1:]) or "why is Qdrant the default production store?"
    config = yaml.safe_load((ROOT / "configs" / "phase1_keyword_search.yaml").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        # keep the demo stateless: index into a throwaway SQLite file
        config["modules"]["document_store"]["path"] = str(Path(tmp) / "keyword.db")
        # split Markdown at its headings so each hit is one coherent section
        config["modules"]["chunker"] = {
            "type": "heading_aware",
            "heading_regex": r"^(#{1,6})\s+(.+)$",
        }
        pipeline = from_config(config)
        stats = index_documents(
            str(ROOT / "docs"), pipeline, state_path=str(Path(tmp) / "state.db")
        )
        print(f"Indexed {stats['total_docs']} docs into {stats['total_chunks']} chunks.\n")
        result = query_pipeline(question, pipeline, top_k=5, top_n=3)
    print(f"Q: {question}\n")
    for i, src in enumerate(result.sources, 1):
        excerpt = " ".join(src.content.split())[:220]
        print(
            f"[{i}] {Path(src.source).relative_to(ROOT)}  (score {src.score:.2f})\n    {excerpt}…\n"
        )


if __name__ == "__main__":
    main()
