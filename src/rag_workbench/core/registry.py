from __future__ import annotations

_REGISTRY: dict[str, dict[str, type]] = {}


def register(module_type: str, name: str):
    def decorator(cls):
        _REGISTRY.setdefault(module_type, {})[name] = cls
        return cls

    return decorator


def get(module_type: str, name: str) -> type:
    available = _REGISTRY.get(module_type, {})
    if name not in available:
        raise KeyError(f"[{module_type}] '{name}' not found. Available: {list(available)}")
    return available[name]


def all_of(module_type: str) -> dict[str, type]:
    return dict(_REGISTRY.get(module_type, {}))
