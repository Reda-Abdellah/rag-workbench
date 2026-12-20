"""Heading-aware chunker that splits documents at section boundaries.

Splits text at heading boundaries detected by a configurable regex,
preserving a ``section_path`` breadcrumb list in each chunk's metadata.
Falls back to recursive character-based splitting within sections that
exceed ``max_chunk_size``.

The expected input is a ``Document`` whose content contains section markers
of the form ``[SECTION: Heading A > Heading B > Heading C]`` on their own
line, as produced by section-annotating ingestors.  If no markers are found,
the entire document is chunked using recursive splitting (graceful fallback).
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from rag_workbench.core.interfaces import Chunker
from rag_workbench.core.registry import register
from rag_workbench.core.types import Chunk, Document

# Default marker pattern matching [SECTION: A > B > C]
_SECTION_MARKER_RE = re.compile(
    r"^\[SECTION:\s*(.+?)\]\s*$",
    re.MULTILINE,
)

# Default heading regex for direct heading detection in unmarked text
_DEFAULT_HEADING_RE = re.compile(
    r"^[ \t]*"
    r"(\d+(?:\.\d+)*|[IVXivx]+(?:\.\d+)*)"
    r"[\.\s]+"
    r"([A-ZÀ-ÖØ-Þ\u0100-\u024F].{2,120})"
    r"\s*$",
    re.MULTILINE,
)

# Separator hierarchy for recursive fallback (same as RecursiveChunker)
_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _recursive_split(text: str, max_size: int, overlap: int) -> list[str]:
    """Split text using recursive separator strategy (like RecursiveChunker).

    Separator selection rejects positions within the leading ``overlap`` region
    of the window — a separator landing there would emit a tiny chunk and then
    advance only ``max(split_pos - overlap, 1)`` chars, degenerating into a
    1-char-per-iteration loop that produces thousands of micro-chunks on long
    bodies with a single early separator (on long guideline PDFs this inflated
    heading-aware chunk counts 8×).
    """
    if not text.strip():
        return []
    if len(text) <= max_size:
        return [text]

    # Minimum advance per iteration. Guarantees progress and caps the output
    # at ~ceil(len(text) / min_advance) chunks in the worst case.
    min_advance = max(max_size - overlap, max_size // 2, 1)

    chunks: list[str] = []
    pending = text
    while len(pending) > max_size:
        split_pos = -1
        for sep in _SEPARATORS:
            if sep == "":
                split_pos = max_size
                break
            # Only accept separators that yield a chunk at least `min_advance`
            # chars long — otherwise the overlap rewind re-reads the same
            # region and we fragment. rfind's `start` arg is inclusive.
            pos = pending.rfind(sep, min_advance, max_size)
            if pos > 0:
                split_pos = pos + len(sep)
                break
        if split_pos <= 0 or split_pos >= len(pending):
            split_pos = max_size
        piece = pending[:split_pos]
        if piece.strip():
            chunks.append(piece)
        pending = pending[max(split_pos - overlap, min_advance) :]
    if pending.strip():
        chunks.append(pending)
    return chunks


def _parse_sections_from_markers(text: str) -> list[dict[str, Any]]:
    """Parse [SECTION: ...] markers into a list of section dicts.

    Returns list of {"breadcrumb": ["A", "B", "C"], "body": "..."}
    """
    markers = list(_SECTION_MARKER_RE.finditer(text))
    if not markers:
        return []

    sections: list[dict[str, Any]] = []

    # Preamble before first marker
    preamble = text[: markers[0].start()].strip()
    if preamble:
        sections.append({"breadcrumb": [], "body": preamble})

    for i, m in enumerate(markers):
        breadcrumb_str = m.group(1).strip()
        breadcrumb = [part.strip() for part in breadcrumb_str.split(">")]
        start = m.end()
        end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
        body = text[start:end].strip()
        sections.append({"breadcrumb": breadcrumb, "body": body})

    return sections


@register("chunker", "heading_aware")
class HeadingAwareChunker(Chunker):
    """Chunker that splits at section heading boundaries.

    Parameters
    ----------
    max_chunk_size:
        Maximum chunk size in characters.
    min_chunk_size:
        Sections smaller than this are merged with the next sibling
        under the same parent heading (if ``merge_small`` is True).
    overlap:
        Character overlap between sub-chunks within a section.
    heading_regex:
        Optional regex pattern for direct heading detection (used as
        fallback when no [SECTION:] markers are present).  Must have
        two capture groups: (number, title).
    merge_small:
        Whether to merge small adjacent sections under the same parent.
    """

    def __init__(
        self,
        max_chunk_size: int = 800,
        min_chunk_size: int = 150,
        overlap: int = 64,
        heading_regex: str | None = None,
        merge_small: bool = True,
    ) -> None:
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.overlap = overlap
        self.merge_small = merge_small
        self._heading_re = (
            re.compile(heading_regex, re.MULTILINE) if heading_regex else _DEFAULT_HEADING_RE
        )

    def chunk(self, doc: Document) -> list[Chunk]:
        sections = _parse_sections_from_markers(doc.content)

        if not sections:
            # Fallback: no section markers found, use recursive splitting
            return self._fallback_chunk(doc)

        if self.merge_small:
            sections = self._merge_small_sections(sections)

        chunks: list[Chunk] = []
        chunk_idx = 0

        for sec in sections:
            breadcrumb = sec["breadcrumb"]
            body = sec["body"]

            if len(body) <= self.max_chunk_size:
                # Single chunk for this section
                chunks.append(
                    self._make_chunk(
                        doc,
                        body,
                        chunk_idx,
                        breadcrumb,
                    )
                )
                chunk_idx += 1
            else:
                # Section too large: sub-split with recursive strategy
                sub_parts = _recursive_split(
                    body,
                    self.max_chunk_size,
                    self.overlap,
                )
                for part in sub_parts:
                    chunks.append(
                        self._make_chunk(
                            doc,
                            part,
                            chunk_idx,
                            breadcrumb,
                        )
                    )
                    chunk_idx += 1

        return chunks

    def _fallback_chunk(self, doc: Document) -> list[Chunk]:
        """Chunk without section markers using recursive splitting."""
        parts = _recursive_split(
            doc.content,
            self.max_chunk_size,
            self.overlap,
        )
        chunks: list[Chunk] = []
        for i, part in enumerate(parts):
            chunks.append(self._make_chunk(doc, part, i, []))
        return chunks

    def _merge_small_sections(
        self,
        sections: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Merge adjacent small sections that share the same parent breadcrumb."""
        if len(sections) <= 1:
            return sections

        merged: list[dict[str, Any]] = []
        accumulator: dict[str, Any] | None = None

        for sec in sections:
            if accumulator is None:
                accumulator = {
                    "breadcrumb": list(sec["breadcrumb"]),
                    "body": sec["body"],
                }
                continue

            acc_parent = (
                accumulator["breadcrumb"][:-1] if len(accumulator["breadcrumb"]) > 1 else None
            )
            sec_parent = sec["breadcrumb"][:-1] if len(sec["breadcrumb"]) > 1 else None
            same_parent = (
                acc_parent is not None and sec_parent is not None and acc_parent == sec_parent
            )
            combined_len = len(accumulator["body"]) + len(sec["body"]) + 2

            if (
                same_parent
                and len(accumulator["body"]) < self.min_chunk_size
                and combined_len <= self.max_chunk_size
            ):
                # Merge: use the parent breadcrumb
                accumulator["body"] = accumulator["body"] + "\n\n" + sec["body"]
                # Keep the broader (parent) breadcrumb
                if len(sec["breadcrumb"]) > len(accumulator["breadcrumb"]):
                    pass  # keep accumulator's breadcrumb (it's broader or same level)
                accumulator["breadcrumb"] = sec["breadcrumb"][:-1] or sec["breadcrumb"]
            else:
                merged.append(accumulator)
                accumulator = {
                    "breadcrumb": list(sec["breadcrumb"]),
                    "body": sec["body"],
                }

        if accumulator is not None:
            merged.append(accumulator)

        return merged

    def _make_chunk(
        self,
        doc: Document,
        content: str,
        idx: int,
        section_path: list[str],
    ) -> Chunk:
        chunk_id = hashlib.md5(
            f"{doc.id}:{idx}".encode(),
        ).hexdigest()
        meta = dict(doc.metadata)
        meta["section_path"] = section_path
        return Chunk(
            id=chunk_id,
            content=content,
            source=doc.source,
            parent_id=doc.id,
            chunk_index=idx,
            metadata=meta,
        )
