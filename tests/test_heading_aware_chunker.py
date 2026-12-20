"""Tests for the heading-aware chunker."""

from rag_workbench.core.types import Document
from rag_workbench.modules.chunking.heading_aware import (
    HeadingAwareChunker,
    _parse_sections_from_markers,
    _recursive_split,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _doc(content: str, doc_id: str = "doc-1", **meta) -> Document:
    return Document(id=doc_id, content=content, source="test.xml", metadata=meta)


SECTIONED_DOC = """\
Preamble text before any section.

[SECTION: 1 Introduction]
1 Introduction
This is the introduction.

[SECTION: 2 Methods > 2.1 Population]
2.1 Population
We recruited 100 patients with thyroid disorders from three hospitals.

[SECTION: 2 Methods > 2.2 Laboratory analysis]
2.2 Laboratory analysis
Blood samples were analyzed for TSH, T4L, and anti-TPO antibodies.

[SECTION: 2 Methods > 2.3 Statistical methods]
2.3 Statistical methods
We used logistic regression for the primary analysis.

[SECTION: 3 Results]
3 Results
TSH levels were elevated in 45% of patients. T4L was low in 30%.
"""


# ---------------------------------------------------------------------------
# _parse_sections_from_markers
# ---------------------------------------------------------------------------


class TestParseSections:
    def test_parses_markers(self):
        sections = _parse_sections_from_markers(SECTIONED_DOC)
        assert len(sections) == 6  # preamble + 5 sections
        assert sections[0]["breadcrumb"] == []  # preamble
        assert sections[1]["breadcrumb"] == ["1 Introduction"]
        assert sections[2]["breadcrumb"] == ["2 Methods", "2.1 Population"]

    def test_empty_text(self):
        assert _parse_sections_from_markers("") == []

    def test_no_markers(self):
        assert _parse_sections_from_markers("Just plain text without sections.") == []

    def test_single_section(self):
        text = "[SECTION: 1 Only section]\n1 Only section\nSome content here."
        sections = _parse_sections_from_markers(text)
        assert len(sections) == 1
        assert sections[0]["breadcrumb"] == ["1 Only section"]
        assert "Some content here." in sections[0]["body"]


# ---------------------------------------------------------------------------
# HeadingAwareChunker — basic behavior
# ---------------------------------------------------------------------------


class TestHeadingAwareChunkerBasic:
    def test_three_level_headings_correct_section_path(self):
        """Synthetic: document with 3 levels of headings, verify each chunk
        has correct section_path."""
        chunker = HeadingAwareChunker(max_chunk_size=800, min_chunk_size=50)
        doc = _doc(SECTIONED_DOC)
        chunks = chunker.chunk(doc)

        # Should have chunks for preamble + each section
        assert len(chunks) >= 5

        # Find section paths
        paths = [c.metadata["section_path"] for c in chunks]

        # Preamble has empty path
        assert paths[0] == []

        # Introduction
        assert paths[1] == ["1 Introduction"]

        # Nested sections under Methods
        assert paths[2] == ["2 Methods", "2.1 Population"]
        assert paths[3] == ["2 Methods", "2.2 Laboratory analysis"]

    def test_chunks_inherit_doc_metadata(self):
        chunker = HeadingAwareChunker(max_chunk_size=800)
        doc = _doc(SECTIONED_DOC, category="RecommandationsProfessionnelles")
        chunks = chunker.chunk(doc)

        for c in chunks:
            assert c.metadata["category"] == "RecommandationsProfessionnelles"
            assert "section_path" in c.metadata

    def test_parent_id_set(self):
        chunker = HeadingAwareChunker(max_chunk_size=800)
        doc = _doc(SECTIONED_DOC)
        chunks = chunker.chunk(doc)
        for c in chunks:
            assert c.parent_id == "doc-1"

    def test_chunk_indices_sequential(self):
        chunker = HeadingAwareChunker(max_chunk_size=800)
        doc = _doc(SECTIONED_DOC)
        chunks = chunker.chunk(doc)
        indices = [c.chunk_index for c in chunks]
        assert indices == list(range(len(chunks)))


# ---------------------------------------------------------------------------
# Edge case: section larger than max_chunk_size
# ---------------------------------------------------------------------------


class TestOversizedSection:
    def test_large_section_splits_preserves_breadcrumb(self):
        """Section larger than max_chunk_size splits correctly,
        breadcrumbs preserved on all sub-chunks."""
        large_body = "Word " * 200  # ~1000 chars
        text = f"[SECTION: 1 Big section]\n1 Big section\n{large_body}"
        chunker = HeadingAwareChunker(max_chunk_size=300, min_chunk_size=50)
        doc = _doc(text)
        chunks = chunker.chunk(doc)

        assert len(chunks) > 1
        for c in chunks:
            assert c.metadata["section_path"] == ["1 Big section"]
            assert len(c.content) <= 300 + 10  # small tolerance for boundary

    def test_mixed_sizes(self):
        """Mix of small and large sections."""
        small = "[SECTION: 1 Small]\n1 Small\nShort content."
        large_body = "Sentence here. " * 100
        large = f"[SECTION: 2 Large]\n2 Large\n{large_body}"
        text = f"{small}\n\n{large}"

        chunker = HeadingAwareChunker(max_chunk_size=400, min_chunk_size=50)
        doc = _doc(text)
        chunks = chunker.chunk(doc)

        # First chunk is the small section
        assert chunks[0].metadata["section_path"] == ["1 Small"]
        assert len(chunks[0].content) < 400

        # Remaining chunks are sub-splits of the large section
        for c in chunks[1:]:
            assert c.metadata["section_path"] == ["2 Large"]


# ---------------------------------------------------------------------------
# Edge case: no headings found — fallback to recursive
# ---------------------------------------------------------------------------


class TestFallback:
    def test_no_markers_falls_back_to_recursive(self):
        """No headings found — falls back to recursive chunker cleanly."""
        plain_text = "This is a plain document without any section markers. " * 30
        chunker = HeadingAwareChunker(max_chunk_size=200, min_chunk_size=50)
        doc = _doc(plain_text)
        chunks = chunker.chunk(doc)

        assert len(chunks) > 1
        for c in chunks:
            assert c.metadata["section_path"] == []
            assert c.parent_id == "doc-1"

    def test_empty_document(self):
        chunker = HeadingAwareChunker(max_chunk_size=800)
        doc = _doc("")
        chunks = chunker.chunk(doc)
        assert chunks == []


# ---------------------------------------------------------------------------
# Edge case: malformed numbering
# ---------------------------------------------------------------------------


class TestMalformedInput:
    def test_skipped_levels_doesnt_crash(self):
        """Heading levels skip from 1 to 1.1.1 — no crash."""
        text = """\
[SECTION: 1 Top]
1 Top
Top-level content.

[SECTION: 1 Top > 1.1.1 Deep]
1.1.1 Deep
Deeply nested content skipping level 2.

[SECTION: 2 Another top]
2 Another top
More content.
"""
        chunker = HeadingAwareChunker(max_chunk_size=800)
        doc = _doc(text)
        chunks = chunker.chunk(doc)
        assert len(chunks) == 3
        assert chunks[1].metadata["section_path"] == ["1 Top", "1.1.1 Deep"]

    def test_out_of_order_doesnt_crash(self):
        """Section numbers go backwards — still produces valid chunks."""
        text = """\
[SECTION: 3 Third]
3 Third
Content of the third section with enough text to stand alone.

[SECTION: 1 First]
1 First
Content of the first section appearing after the third.
"""
        chunker = HeadingAwareChunker(max_chunk_size=800, merge_small=False)
        doc = _doc(text)
        chunks = chunker.chunk(doc)
        assert len(chunks) == 2


# ---------------------------------------------------------------------------
# Merge small sections
# ---------------------------------------------------------------------------


class TestMergeSmall:
    def test_small_siblings_merged(self):
        text = """\
[SECTION: 1 Parent > 1.1 A]
1.1 A
Tiny.

[SECTION: 1 Parent > 1.2 B]
1.2 B
Also tiny.

[SECTION: 2 Other]
2 Other
Separate section with enough content to stand alone by itself.
"""
        chunker = HeadingAwareChunker(
            max_chunk_size=800,
            min_chunk_size=100,
            merge_small=True,
        )
        doc = _doc(text)
        chunks = chunker.chunk(doc)

        # 1.1 and 1.2 should be merged (both < min_chunk_size, same parent)
        # So we expect 2 chunks: merged 1.1+1.2 and section 2
        assert len(chunks) == 2

    def test_merge_disabled(self):
        text = """\
[SECTION: 1 Parent > 1.1 A]
1.1 A
Tiny.

[SECTION: 1 Parent > 1.2 B]
1.2 B
Also tiny.
"""
        chunker = HeadingAwareChunker(
            max_chunk_size=800,
            min_chunk_size=100,
            merge_small=False,
        )
        doc = _doc(text)
        chunks = chunker.chunk(doc)
        assert len(chunks) == 2  # Not merged


# ---------------------------------------------------------------------------
# _recursive_split
# ---------------------------------------------------------------------------


class TestRecursiveSplit:
    def test_short_text_single_chunk(self):
        assert _recursive_split("short text", 100, 10) == ["short text"]

    def test_empty_text(self):
        assert _recursive_split("", 100, 10) == []
        assert _recursive_split("   ", 100, 10) == []

    def test_splits_at_paragraph(self):
        text = "Paragraph one.\n\nParagraph two."
        parts = _recursive_split(text, 20, 0)
        assert len(parts) >= 2

    def test_early_separator_does_not_fragment(self):
        """Regression: a preferred separator (``\\n\\n``) landing within the
        ``overlap`` region at the start of the window used to trigger a
        1-char-per-iteration loop that emitted thousands of micro-chunks
        of size ``[64, 63, 62, 61, …]``. On long guideline PDFs this caused an
        8× over-split with ``heading_aware`` chunking.

        A 2000-char body with a single early ``\\n\\n`` and max_size=800,
        overlap=64 should produce ~3 chunks, not ~1000.
        """
        body = "abc\n\n" + ("x" * 2000)  # separator at pos 3, well below overlap=64
        parts = _recursive_split(body, 800, 64)
        assert len(parts) <= 5, (
            f"Expected ~3 chunks; got {len(parts)} (sizes={[len(p) for p in parts[:10]]})"
        )
        # No chunk should be degenerately tiny (< overlap). The old algorithm
        # emitted a descending ladder 64, 63, 62, … that we must not regress to.
        tiny = [len(p) for p in parts if len(p) < 64]
        assert len(tiny) <= 1, f"Unexpected tiny chunks: {tiny}"

    def test_no_separator_long_body(self):
        """A body with no separators and length ~3× max_size produces the
        expected 3 chunks bounded by max_size."""
        body = "x" * 2400
        parts = _recursive_split(body, 800, 64)
        assert len(parts) == 4  # 800, 800, 800, 192 (overlap-based)
        for p in parts[:-1]:
            assert len(p) <= 800

    def test_heading_aware_on_pathological_body_bounded(self):
        """End-to-end: a guideline-like body with an early ``\\n\\n`` at the top of
        a single oversized section must NOT explode into thousands of tiny
        sub-chunks. Bounded to ceil(len(body) / (max_size - overlap)) + a
        small slack."""
        body = "abc\n\n" + ("Prose sentence without paragraph breaks. " * 200)
        text = f"[SECTION: 1 Big]\n1 Big\n{body}"
        chunker = HeadingAwareChunker(max_chunk_size=800, min_chunk_size=150, overlap=64)
        doc = _doc(text)
        chunks = chunker.chunk(doc)
        # Without the fix: ~hundreds of chunks. With the fix: < 20.
        assert len(chunks) < 20, (
            f"Over-split regression: got {len(chunks)} chunks for a ~{len(body)}-char body"
        )
