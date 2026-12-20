# Contributing — Adding New Modules

The system is designed so that adding a new implementation **never requires modifying existing code**. Follow these steps:

---

## Step 1: Pick your module type

Find the relevant ABC in `core/interfaces.py`. For example, to add a new retriever:

```python
class Retriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievedChunk]: ...
```

---

## Step 2: Create the implementation file

```python
# modules/retrieval/my_retriever.py

from rag_workbench.core.interfaces import Retriever
from rag_workbench.core.registry import register
from rag_workbench.core.types import RetrievedChunk

@register("retriever", "my_retriever")   # ← this is the YAML `type:` name
class MyRetriever(Retriever):
    def __init__(self, my_param: int = 42):
        self.my_param = my_param

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        # ... your implementation
        return []
```

The `@register` decorator is the only wiring needed. The orchestrator will find it.

---

## Step 3: Add to the auto-import list

In `orchestrator/pipeline.py`, add your module to the `_auto_import_all()` function:

```python
"modules.retrieval.my_retriever",
```

---

## Step 4: Write tests

```python
# tests/unit/test_my_retriever.py

import pytest
from rag_workbench.modules.retrieval.my_retriever import MyRetriever

def test_returns_list():
    r = MyRetriever(my_param=10)
    result = r.retrieve("test query", top_k=5)
    assert isinstance(result, list)

def test_retrieval_method():
    # ...
```

---

## Step 5: Add a YAML config

```yaml
# configs/my_config.yaml
pipeline: my_pipeline
modules:
  # ... standard modules ...
  retriever:
    type: my_retriever
    my_param: 42
```

---

## Adding a New Module Type

If you need a capability that doesn't exist (e.g. a `Summariser`):

1. Add the ABC to `core/interfaces.py`
2. Add the field (Optional) to `Pipeline` in `orchestrator/pipeline.py`
3. Add build logic in `from_config()` — follow the pattern for `graph_store`
4. Inject into dependents via `extra_kwargs` where needed

---

## Code Style

- Type hints on all public method signatures
- No imports from `modules/` inside `core/`
- No globals except the registry
- Every implementation must have at least 3 unit tests
- `MockLLMClient` / `InMemoryDocumentStore` for test isolation — never hit external APIs in tests
- Files should be self-contained: one class per file, all helpers private

---

## Dependency Policy

| Layer | Allowed deps |
|-------|-------------|
| `core/` | stdlib only |
| `modules/` | stdlib + optional extras (lazy import inside methods) |
| `orchestrator/` | stdlib + `core/` + `modules/` |
| `tests/` | `pytest` + any module |

Optional dependencies must be imported inside methods with a clear `ImportError` message directing the user to `pip install <package>`.
