"""Load a persisted index and answer semantic queries against it."""
from __future__ import annotations

from .config import Settings, get_settings
from .embeddings import Embedder, get_embedder
from .vectorstores import get_vector_store, SearchHit, VectorStore


class Retriever:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.embedder: Embedder = get_embedder(self.settings)
        self.store: VectorStore = get_vector_store(self.settings, dim=self.embedder.dim)
        self.store.load()

    def search(self, query: str, k: int | None = None, app: str | None = None) -> list[SearchHit]:
        k = k or self.settings.top_k
        vector = self.embedder.embed([query])[0]
        where = {"app": app} if app else None
        return self.store.search(vector, k, where=where)

    def list_apps(self) -> list[str]:
        """Distinct app tags present in the index (best-effort)."""
        payloads = getattr(self.store, "payloads", None)
        if not payloads:
            return []
        return sorted({
            p["metadata"].get("app")
            for p in payloads
            if p.get("metadata", {}).get("app")
        })
