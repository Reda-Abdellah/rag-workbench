from __future__ import annotations

import hashlib
import pathlib

from rag_workbench.core.interfaces import Ingestor
from rag_workbench.core.registry import register
from rag_workbench.core.types import Document


@register("ingestor", "file")
class FileIngestor(Ingestor):
    SUPPORTED = {".txt", ".md", ".csv", ".json", ".py", ".rst", ".html", ".xml", ".yaml", ".yml"}

    def ingest(self, source: str) -> list:
        path = pathlib.Path(source)
        if path.is_dir():
            files = [
                f for f in path.rglob("*") if f.is_file() and f.suffix.lower() in self.SUPPORTED
            ]
        elif path.is_file():
            files = [path]
        else:
            return []

        docs = []
        for fp in sorted(files):
            try:
                content = self._read(fp)
                if not content.strip():
                    continue
                did = hashlib.md5(str(fp).encode()).hexdigest()
                docs.append(
                    Document(
                        id=did,
                        content=content,
                        source=str(fp),
                        metadata={
                            "mtime": fp.stat().st_mtime,
                            "size": fp.stat().st_size,
                            "suffix": fp.suffix,
                        },
                    )
                )
            except Exception:
                pass
        return docs

    def _read(self, fp: pathlib.Path) -> str:
        if fp.suffix == ".pdf":
            try:
                import pypdf

                reader = pypdf.PdfReader(str(fp))
                return "\n".join(p.extract_text() or "" for p in reader.pages)
            except ImportError:
                return ""
        if fp.suffix in (".docx",):
            try:
                import docx

                return "\n".join(p.text for p in docx.Document(str(fp)).paragraphs)
            except ImportError:
                return ""
        return fp.read_text(errors="ignore")
