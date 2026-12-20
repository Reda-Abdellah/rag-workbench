from rag_workbench.core.interfaces import Ingestor
from rag_workbench.core.registry import register
from rag_workbench.core.types import Document


@register("ingestor", "database")
class DatabaseIngestor(Ingestor):
    """Ingest rows from a SQL table. source = DSN string or sqlite path.
    Config: type: database / table: my_table / text_col: body / id_col: id
    """

    def __init__(
        self,
        table: str = "documents",
        text_col: str = "content",
        id_col: str = "id",
        where: str = "",
        limit: int = 10000,
    ):
        self.table = table
        self.text_col = text_col
        self.id_col = id_col
        self.where = where
        self.limit = limit

    def ingest(self, source: str) -> list[Document]:
        import sqlite3

        conn = sqlite3.connect(source)
        where = f"WHERE {self.where}" if self.where else ""
        rows = conn.execute(
            f"SELECT {self.id_col},{self.text_col} FROM {self.table} {where} LIMIT {self.limit}"
        ).fetchall()
        conn.close()
        return [
            Document(id=str(r[0]), content=str(r[1] or ""), source=f"{source}::{self.table}")
            for r in rows
        ]
