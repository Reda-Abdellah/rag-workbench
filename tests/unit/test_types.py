from rag_workbench.core.types import Chunk, Document, GenerationResult, RetrievedChunk


def test_document_defaults():
    d = Document(id="1", content="hello")
    assert d.metadata == {}
    assert d.source is None


def test_chunk_parent_link():
    c = Chunk(id="c1", content="text", parent_id="p1", chunk_index=2)
    assert c.parent_id == "p1"
    assert c.chunk_index == 2
    assert c.embedding is None


def test_retrieved_chunk_defaults():
    r = RetrievedChunk(id="r1", content="ctx")
    assert r.score == 0.0
    assert r.retrieval_method == ""


def test_generation_result():
    r = RetrievedChunk(id="s1", content="src", score=0.9)
    g = GenerationResult(answer="answer", sources=[r])
    assert g.verified is False
    assert len(g.sources) == 1
