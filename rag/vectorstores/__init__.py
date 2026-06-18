"""Vector store factory. Switch backends via VECTOR_BACKEND in .env."""
from __future__ import annotations

from ..config import Settings
from .base import VectorStore, SearchHit


def get_vector_store(settings: Settings, dim: int) -> VectorStore:
    backend = settings.vector_backend
    if backend == "faiss":
        from .faiss_store import FaissStore
        return FaissStore(index_dir=settings.index_dir, dim=dim)
    if backend == "azure_search":
        from .azure_search import AzureSearchStore
        return AzureSearchStore(settings=settings, dim=dim)
    raise ValueError(f"unknown VECTOR_BACKEND: {backend!r}")


__all__ = ["get_vector_store", "VectorStore", "SearchHit"]
