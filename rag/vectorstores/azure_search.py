"""Azure AI Search (vector) backend.

Drop-in replacement for FAISS: set VECTOR_BACKEND=azure_search and the relevant
AZURE_SEARCH_* values in .env, then `pip install azure-search-documents azure-core`.

Index is created automatically on reset() if it does not exist.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..config import Settings
from .base import VectorStore, SearchHit

VECTOR_FIELD = "embedding"
PROFILE = "hnsw-profile"
ALGO = "hnsw-config"


class AzureSearchStore(VectorStore):
    def __init__(self, settings: Settings, dim: int):
        # lazy imports so FAISS users don't need azure libs installed
        from azure.core.credentials import AzureKeyCredential
        from azure.search.documents import SearchClient
        from azure.search.documents.indexes import SearchIndexClient

        if not settings.azure_search_endpoint or not settings.azure_search_api_key:
            raise ValueError(
                "AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_API_KEY must be set "
                "for VECTOR_BACKEND=azure_search"
            )

        self.dim = dim
        self.index_name = settings.azure_search_index
        cred = AzureKeyCredential(settings.azure_search_api_key)
        self._index_client = SearchIndexClient(settings.azure_search_endpoint, cred)
        self._client = SearchClient(settings.azure_search_endpoint, self.index_name, cred)

    def _ensure_index(self) -> None:
        from azure.search.documents.indexes.models import (
            SearchIndex, SimpleField, SearchField, SearchFieldDataType,
            VectorSearch, VectorSearchProfile, HnswAlgorithmConfiguration,
        )

        fields = [
            SimpleField(name="id", type=SearchFieldDataType.String, key=True),
            SimpleField(name="app", type=SearchFieldDataType.String, filterable=True),
            SearchField(name="text", type=SearchFieldDataType.String, searchable=True),
            SimpleField(name="metadata", type=SearchFieldDataType.String),
            SearchField(
                name=VECTOR_FIELD,
                type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                searchable=True,
                vector_search_dimensions=self.dim,
                vector_search_profile_name=PROFILE,
            ),
        ]
        vector_search = VectorSearch(
            profiles=[VectorSearchProfile(name=PROFILE, algorithm_configuration_name=ALGO)],
            algorithms=[HnswAlgorithmConfiguration(name=ALGO)],
        )
        self._index_client.create_or_update_index(
            SearchIndex(name=self.index_name, fields=fields, vector_search=vector_search)
        )

    def reset(self) -> None:
        try:
            self._index_client.delete_index(self.index_name)
        except Exception:
            pass
        self._ensure_index()

    def add(self, ids: list[str], vectors: np.ndarray, payloads: list[dict[str, Any]]) -> None:
        import json

        vectors = np.asarray(vectors, dtype="float32")
        docs = []
        for _id, vec, payload in zip(ids, vectors, payloads):
            docs.append({
                "id": _sanitize_key(_id),
                "app": payload["metadata"].get("app"),
                "text": payload["text"],
                "metadata": json.dumps(payload["metadata"]),
                VECTOR_FIELD: vec.tolist(),
            })
        # upload in batches of 1000 (service limit)
        for i in range(0, len(docs), 1000):
            self._client.upload_documents(documents=docs[i:i + 1000])

    def replace_app(self, app: str, ids: list[str], vectors: np.ndarray,
                    payloads: list[dict[str, Any]]) -> None:
        self._delete_app(app)
        self.add(ids, vectors, payloads)

    def _delete_app(self, app: str) -> None:
        """Delete every document tagged with `app` (paged by key)."""
        results = self._client.search(
            search_text="*", filter=f"app eq '{_odata_escape(app)}'",
            select=["id"], top=100000,
        )
        keys = [{"id": r["id"]} for r in results]
        for i in range(0, len(keys), 1000):
            self._client.delete_documents(documents=keys[i:i + 1000])

    def search(self, vector: np.ndarray, k: int, where: dict | None = None) -> list[SearchHit]:
        import json

        from azure.search.documents.models import VectorizedQuery

        vector = np.asarray(vector, dtype="float32").reshape(-1)
        vq = VectorizedQuery(vector=vector.tolist(), k_nearest_neighbors=k, fields=VECTOR_FIELD)
        # only the indexed 'app' field is server-side filterable
        flt = None
        if where and where.get("app"):
            flt = f"app eq '{_odata_escape(where['app'])}'"
        results = self._client.search(
            search_text=None, vector_queries=[vq], top=k, filter=flt
        )
        hits: list[SearchHit] = []
        for r in results:
            hits.append(SearchHit(
                id=r["id"],
                score=float(r.get("@search.score", 0.0)),
                text=r["text"],
                metadata=json.loads(r.get("metadata") or "{}"),
            ))
        return hits

    def save(self) -> None:
        # managed service: nothing to persist locally
        pass

    def load(self) -> None:
        # index lives in the service; ensure it exists
        self._ensure_index()

    def count(self) -> int:
        return self._client.get_document_count()


def _sanitize_key(key: str) -> str:
    """Azure Search keys allow only letters, digits, _, -, =."""
    import base64
    return base64.urlsafe_b64encode(key.encode("utf-8")).decode("ascii").rstrip("=")


def _odata_escape(value: str) -> str:
    """Escape a string literal for an OData filter (single quote -> doubled)."""
    return value.replace("'", "''")
