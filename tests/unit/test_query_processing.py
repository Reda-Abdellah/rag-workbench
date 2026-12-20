from rag_workbench.modules.llm.mock import MockLLMClient
from rag_workbench.modules.query_processing.hyde import HyDEProcessor
from rag_workbench.modules.query_processing.identity import IdentityProcessor
from rag_workbench.modules.query_processing.multi_query import MultiQueryProcessor


def test_identity():
    assert IdentityProcessor().process("q") == ["q"]


def test_multi_query():
    llm = MockLLMClient(response="paraphrase 1\nparaphrase 2\nparaphrase 3")
    res = MultiQueryProcessor(llm=llm, n=3).process("what is RAG?")
    assert res[0] == "what is RAG?"
    assert len(res) == 4


def test_hyde():
    llm = MockLLMClient(response="RAG retrieves documents then generates answers.")
    res = HyDEProcessor(llm=llm).process("what is RAG?")
    assert len(res) == 2 and res[0] == "what is RAG?"
