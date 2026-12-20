import pytest

from rag_workbench.core.registry import all_of, get, register


def test_register_and_get():
    @register("test_module", "dummy")
    class DummyImpl:
        pass

    cls = get("test_module", "dummy")
    assert cls is DummyImpl


def test_get_unknown_raises():
    with pytest.raises(KeyError, match="Available"):
        get("test_module", "nonexistent")


def test_all_of():
    result = all_of("test_module")
    assert "dummy" in result
