from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any

from rag_workbench.core.interfaces import Ingestor
from rag_workbench.core.registry import register
from rag_workbench.core.types import Document

# pymupdf4llm.helpers.utils.md_path rewrites every save path with these
# substitutions before calling pix.save(), but only mkdir()s the *original*
# directory the caller passed in. If our dir name contains any of these chars,
# pix.save() targets a directory that doesn't exist. Pre-sanitising here keeps
# the two paths in sync.
_PATH_SANITIZE = {
    "(": "-",
    ")": "-",
    "[": "-",
    "]": "-",
    " ": "_",
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2015": "-",
    "\u2212": "-",
}


def sanitize_path_component(name: str) -> str:
    """Apply the same path sanitisation pymupdf4llm uses internally."""
    for src, dst in _PATH_SANITIZE.items():
        name = name.replace(src, dst)
    return name


@register("ingestor", "pymupdf4llm")
class PyMuPDF4LLMIngestor(Ingestor):
    """PDF ingestor that uses pymupdf4llm to emit GitHub-flavored markdown.

    For every PDF it produces a single `Document` whose `content` is the full
    page-joined markdown and whose `metadata` carries structural signals that
    downstream heading-aware chunkers can exploit:

      - page_count, page_offsets  (char offsets of each page in `content`)
      - toc_items                 (PDF outline as [level, title, page] triples)
      - pdf_metadata              (title, author, subject, creator, …)
      - parser: "pymupdf4llm"
      - images                    (list of {page, path} — populated when
                                   write_images=True)

    Image extraction
    ----------------
    When `write_images=True`, every raster figure (and, unless
    `ignore_graphics=True`, every vector diagram rasterised by pymupdf4llm)
    is saved under `<image_root>/<rel_parent>/<pdf_stem><image_dir_suffix>/`.
    `rel_parent` is derived from the path passed to `ingest()` so that a
    directory ingest mirrors the source tree.
    """

    # pymupdf4llm writes files as "<pdf_name>-<page4>-<idx2>.<ext>".
    _IMG_NAME_RE = re.compile(r".*-(\d{4})-(\d+)\.[^.]+$")

    def __init__(
        self,
        allowed_suffixes: list[str] | None = None,
        page_separator: str = "\n\n",
        write_images: bool = False,
        image_root: str | None = None,
        image_dir_suffix: str = "_images",
        image_format: str = "png",
        image_dpi: int = 150,
        image_size_limit: float = 0.05,
        ignore_graphics: bool = False,
    ) -> None:
        self.allowed = set(s.lower() for s in (allowed_suffixes or [".pdf"]))
        self.page_separator = page_separator
        self.write_images = write_images
        self.image_root = Path(image_root).expanduser() if image_root else None
        self.image_dir_suffix = image_dir_suffix
        self.image_format = image_format
        self.image_dpi = image_dpi
        self.image_size_limit = image_size_limit
        self.ignore_graphics = ignore_graphics

        if self.write_images and self.image_root is None:
            raise ValueError(
                "write_images=True requires image_root to be set "
                "(directory where '<stem>_images/' folders will be created)."
            )

    def ingest(self, source: str) -> list[Document]:
        try:
            import pymupdf4llm  # lazy import (optional dep)
        except ImportError as e:
            raise ImportError(
                "pymupdf4llm is required for the 'pymupdf4llm' ingestor. "
                "Install it via: pip install pymupdf4llm"
            ) from e

        root = Path(source)
        is_dir = root.is_dir()
        paths = sorted(root.rglob("*")) if is_dir else [root]
        docs: list[Document] = []
        for fp in paths:
            if not fp.is_file() or fp.suffix.lower() not in self.allowed:
                continue
            rel_parent = fp.parent.relative_to(root) if is_dir else Path("")
            doc = self._ingest_one(fp, rel_parent, pymupdf4llm)
            if doc is not None:
                docs.append(doc)
        return docs

    def _ingest_one(self, fp: Path, rel_parent: Path, pymupdf4llm: Any) -> Document | None:
        img_dir: Path | None = None
        kwargs: dict[str, Any] = dict(
            page_chunks=True,
            extract_words=False,
            show_progress=False,
        )
        if self.write_images:
            assert self.image_root is not None
            safe_stem = sanitize_path_component(fp.stem)
            safe_parent = Path(*[sanitize_path_component(p) for p in rel_parent.parts])
            img_dir = self.image_root / safe_parent / f"{safe_stem}{self.image_dir_suffix}"
            img_dir.mkdir(parents=True, exist_ok=True)
            kwargs.update(
                write_images=True,
                image_path=str(img_dir),
                image_format=self.image_format,
                dpi=self.image_dpi,
                image_size_limit=self.image_size_limit,
                ignore_graphics=self.ignore_graphics,
            )

        pages = pymupdf4llm.to_markdown(str(fp), **kwargs)
        if not pages:
            return None

        parts: list[str] = []
        page_offsets: list[int] = []
        toc_items: list[list[Any]] = []
        cursor = 0
        for p in pages:
            text = p.get("text") or ""
            page_offsets.append(cursor)
            parts.append(text)
            cursor += len(text) + len(self.page_separator)
            for item in p.get("toc_items") or []:
                toc_items.append(list(item))

        content = self.page_separator.join(parts).strip()
        if not content:
            return None

        first_meta = pages[0].get("metadata") or {}
        pdf_metadata = {
            k: first_meta.get(k)
            for k in ("title", "author", "subject", "keywords", "creator", "producer")
            if first_meta.get(k)
        }

        images = self._collect_images(img_dir) if img_dir is not None else []

        return Document(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, str(fp))),
            content=content,
            source=str(fp),
            metadata={
                "filename": fp.name,
                "suffix": fp.suffix.lower(),
                "parser": "pymupdf4llm",
                "page_count": len(pages),
                "page_offsets": page_offsets,
                "toc_items": toc_items,
                "pdf_metadata": pdf_metadata,
                "image_dir": str(img_dir) if img_dir else None,
                "images": images,
            },
        )

    def _collect_images(self, img_dir: Path) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for f in sorted(img_dir.iterdir()):
            if not f.is_file():
                continue
            m = self._IMG_NAME_RE.match(f.name)
            page = int(m.group(1)) if m else None
            index = int(m.group(2)) if m else None
            out.append({"page": page, "index": index, "path": str(f)})
        return out
