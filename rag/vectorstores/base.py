"""Vector store interface shared by all backends."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class SearchHit:
    id: str
    score: float
    text: str
    metadata: dict[str, Any]


class VectorStore(ABC):
    """Minimal contract every backend (FAISS, Azure AI Search, ...) implements."""

    @abstractmethod
    def reset(self) -> None:
        """Drop any existing data so the index can be rebuilt from scratch."""

    @abstractmethod
    def add(self, ids: list[str], vectors: np.ndarray, payloads: list[dict[str, Any]]) -> None:
        """Add vectors. payloads[i] must contain at least 'text' and 'metadata'."""

    @abstractmethod
    def replace_app(
        self, app: str, ids: list[str], vectors: np.ndarray, payloads: list[dict[str, Any]]
    ) -> None:
        """Remove existing vectors tagged with `app`, then add the given ones.

        Used for incremental, per-app re-ingest so a single app's release does
        not force re-embedding every other app.
        """

    @abstractmethod
    def search(self, vector: np.ndarray, k: int, where: dict | None = None) -> list[SearchHit]:
        """Return the k nearest payloads to a query vector.

        `where` is an optional exact-match metadata filter, e.g. {"app": "orders"}.
        """

    @abstractmethod
    def save(self) -> None:
        """Persist the index (no-op for managed/remote backends)."""

    @abstractmethod
    def load(self) -> None:
        """Load a previously persisted index (no-op for managed backends)."""

    @abstractmethod
    def count(self) -> int:
        """Number of vectors currently stored."""
