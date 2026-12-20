from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from rag_workbench.core.registry import get
from rag_workbench.modules.ingestion.pymupdf4llm_ingestor import (
    PyMuPDF4LLMIngestor,
    sanitize_path_component,
)


def _install_fake_pymupdf4llm(
    monkeypatch,
    pages_by_path: dict[str, list[dict]],
    images_to_write: dict[str, list[str]] | None = None,
) -> None:
    """Replace `pymupdf4llm` in sys.modules with a stub that returns canned pages.

    pages_by_path maps an absolute path string to the list of page dicts the
    stub should return when `to_markdown(path, page_chunks=True, ...)` is called.

    images_to_write maps a path to a list of filenames the stub should drop
    inside the kwargs['image_path'] directory, simulating pymupdf4llm's
    side-effect of writing extracted images.
    """
    fake = types.ModuleType("pymupdf4llm")

    def to_markdown(path, **kwargs):
        assert kwargs.get("page_chunks") is True, "ingestor must request page_chunks"
        if kwargs.get("write_images") and images_to_write and str(path) in images_to_write:
            img_dir = Path(kwargs["image_path"])
            img_dir.mkdir(parents=True, exist_ok=True)
            for name in images_to_write[str(path)]:
                (img_dir / name).write_bytes(b"\x89PNG\r\n\x1a\n")  # minimal PNG header
        return pages_by_path[str(path)]

    fake.to_markdown = to_markdown
    monkeypatch.setitem(sys.modules, "pymupdf4llm", fake)


def test_is_registered():
    assert get("ingestor", "pymupdf4llm") is PyMuPDF4LLMIngestor


def test_ingest_single_pdf_builds_document_with_structure(tmp_path, monkeypatch):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-fake")  # content doesn't matter; stub bypasses parsing

    _install_fake_pymupdf4llm(
        monkeypatch,
        {
            str(pdf): [
                {
                    "text": "# Title\n\nIntro paragraph.",
                    "metadata": {"title": "T", "author": "A", "page_number": 1},
                    "toc_items": [[1, "Title", 1]],
                },
                {
                    "text": "## Section A\n\nBody A.",
                    "metadata": {"page_number": 2},
                    "toc_items": [[2, "Section A", 2]],
                },
            ]
        },
    )

    docs = PyMuPDF4LLMIngestor().ingest(str(pdf))
    assert len(docs) == 1
    doc = docs[0]

    # content joins pages using the configured separator
    assert "# Title" in doc.content
    assert "## Section A" in doc.content

    md = doc.metadata
    assert md["parser"] == "pymupdf4llm"
    assert md["filename"] == "sample.pdf"
    assert md["suffix"] == ".pdf"
    assert md["page_count"] == 2
    assert md["toc_items"] == [[1, "Title", 1], [2, "Section A", 2]]
    assert md["pdf_metadata"] == {"title": "T", "author": "A"}

    # page_offsets must point at the actual start of each page inside content
    offsets = md["page_offsets"]
    assert len(offsets) == 2
    assert doc.content[offsets[0] :].startswith("# Title")
    assert doc.content[offsets[1] :].startswith("## Section A")


def test_ingest_directory_only_picks_pdfs(tmp_path, monkeypatch):
    pdf_a = tmp_path / "a.pdf"
    pdf_b = tmp_path / "sub" / "b.pdf"
    pdf_b.parent.mkdir()
    (tmp_path / "notes.txt").write_text("skip me")
    for p in (pdf_a, pdf_b):
        p.write_bytes(b"%PDF-fake")

    _install_fake_pymupdf4llm(
        monkeypatch,
        {
            str(pdf_a): [{"text": "a", "metadata": {}, "toc_items": []}],
            str(pdf_b): [{"text": "b", "metadata": {}, "toc_items": []}],
        },
    )

    docs = PyMuPDF4LLMIngestor().ingest(str(tmp_path))
    sources = sorted(Path(d.source).name for d in docs)
    assert sources == ["a.pdf", "b.pdf"]


def test_empty_pdf_is_skipped(tmp_path, monkeypatch):
    pdf = tmp_path / "empty.pdf"
    pdf.write_bytes(b"%PDF-fake")
    _install_fake_pymupdf4llm(
        monkeypatch,
        {str(pdf): [{"text": "", "metadata": {}, "toc_items": []}]},
    )
    assert PyMuPDF4LLMIngestor().ingest(str(pdf)) == []


def test_write_images_requires_image_root():
    with pytest.raises(ValueError, match="image_root"):
        PyMuPDF4LLMIngestor(write_images=True)


def test_write_images_saves_to_stem_folder_and_records_metadata(tmp_path, monkeypatch):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-fake")
    image_root = tmp_path / "out"

    _install_fake_pymupdf4llm(
        monkeypatch,
        pages_by_path={
            str(pdf): [
                {"text": "# P1", "metadata": {"page_number": 1}, "toc_items": []},
                {"text": "# P2", "metadata": {"page_number": 2}, "toc_items": []},
            ]
        },
        images_to_write={
            str(pdf): ["paper.pdf-0001-00.png", "paper.pdf-0002-03.png"],
        },
    )

    ing = PyMuPDF4LLMIngestor(
        write_images=True,
        image_root=str(image_root),
        image_dir_suffix="_images",
    )
    docs = ing.ingest(str(pdf))
    assert len(docs) == 1
    md = docs[0].metadata

    expected_dir = image_root / "paper_images"
    assert expected_dir.is_dir()
    assert md["image_dir"] == str(expected_dir)

    images = md["images"]
    assert len(images) == 2
    assert {i["page"] for i in images} == {1, 2}
    assert all(Path(i["path"]).exists() for i in images)


def test_directory_ingest_mirrors_tree_under_image_root(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    (corpus / "guides").mkdir(parents=True)
    pdf = corpus / "guides" / "fiche.pdf"
    pdf.write_bytes(b"%PDF-fake")
    image_root = tmp_path / "images_out"

    _install_fake_pymupdf4llm(
        monkeypatch,
        pages_by_path={str(pdf): [{"text": "body", "metadata": {}, "toc_items": []}]},
        images_to_write={str(pdf): ["fiche.pdf-0001-00.png"]},
    )

    docs = PyMuPDF4LLMIngestor(write_images=True, image_root=str(image_root)).ingest(str(corpus))
    assert len(docs) == 1
    assert (image_root / "guides" / "fiche_images" / "fiche.pdf-0001-00.png").exists()


def test_sanitize_path_component_matches_pymupdf4llm_rules():
    assert sanitize_path_component("guide__mrc (1)") == "guide__mrc_-1-"
    assert sanitize_path_component("file with [brackets]") == "file_with_-brackets-"
    assert sanitize_path_component("Depliant MRC") == "Depliant_MRC"
    # already safe → unchanged
    assert sanitize_path_component("already_safe-name") == "already_safe-name"


def test_stem_with_parens_creates_sanitised_image_dir(tmp_path, monkeypatch):
    """pymupdf4llm would fail to save images into a directory whose name
    contains '(' or ')' — the ingestor must pre-sanitise."""
    pdf = tmp_path / "paper (v2).pdf"
    pdf.write_bytes(b"%PDF-fake")
    image_root = tmp_path / "out"

    _install_fake_pymupdf4llm(
        monkeypatch,
        pages_by_path={str(pdf): [{"text": "body", "metadata": {}, "toc_items": []}]},
        images_to_write={str(pdf): ["paper-v2-.pdf-0001-00.png"]},
    )

    docs = PyMuPDF4LLMIngestor(write_images=True, image_root=str(image_root)).ingest(str(pdf))
    md = docs[0].metadata
    # sanitised: "(", ")" → "-" and " " → "_"
    assert md["image_dir"].endswith("paper_-v2-_images")
    assert Path(md["image_dir"]).is_dir()


def test_missing_dependency_raises_clear_error(tmp_path, monkeypatch):
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF-fake")
    monkeypatch.setitem(sys.modules, "pymupdf4llm", None)  # force ImportError on `import`
    with pytest.raises(ImportError, match="pip install pymupdf4llm"):
        PyMuPDF4LLMIngestor().ingest(str(pdf))
