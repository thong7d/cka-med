"""Research-gap discovery package: 10 peer-reviewed 2024-2026 inference methods, RAG corpus, and combinations."""

from cka_med.research.registry import (
    METHOD_REGISTRY,
    get_method,
    list_methods,
    predict_with_method,
)

__all__ = [
    "METHOD_REGISTRY",
    "get_method",
    "list_methods",
    "predict_with_method",
]
