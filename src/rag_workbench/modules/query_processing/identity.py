from rag_workbench.core.interfaces import QueryProcessor
from rag_workbench.core.registry import register


@register("query_processor", "identity")
class IdentityProcessor(QueryProcessor):
    def process(self, query):
        return [query]
