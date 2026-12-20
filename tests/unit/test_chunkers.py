from rag_workbench.core.types import Document
from rag_workbench.modules.chunking.fixed import FixedSizeChunker
from rag_workbench.modules.chunking.hierarchical import HierarchicalChunker
from rag_workbench.modules.chunking.recursive import RecursiveChunker

DOC = Document(id="d1", content="Alpha beta gamma delta epsilon. " * 20)
SHORT = Document(id="d2", content="Short.")


def test_fixed_produces_chunks():
    assert len(FixedSizeChunker(chunk_size=50, overlap=10).chunk(DOC)) > 1


def test_fixed_short_doc():
    assert len(FixedSizeChunker(chunk_size=200, overlap=20).chunk(SHORT)) >= 1


def test_recursive_produces_chunks():
    assert len(RecursiveChunker(chunk_size=80, overlap=10).chunk(DOC)) > 1


def test_hierarchical_parent_child_link():
    chunks = HierarchicalChunker(parent_size=100, child_size=40, overlap=10).chunk(DOC)
    parents = [c for c in chunks if c.metadata.get("level") == "parent"]
    children = [c for c in chunks if c.metadata.get("level") == "child"]
    assert len(parents) > 0 and len(children) > 0
    assert {c.parent_id for c in children}.issubset({p.id for p in parents})


def test_hierarchical_children_have_parent_id():
    chunks = HierarchicalChunker(parent_size=100, child_size=30, overlap=5).chunk(DOC)
    for c in chunks:
        if c.metadata.get("level") == "child":
            assert c.parent_id is not None
