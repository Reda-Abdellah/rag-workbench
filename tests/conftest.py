# Import every module once so all @register() decorators populate the registry
# before any test runs.
from rag_workbench.orchestrator.pipeline import _auto_import_all

_auto_import_all()
