"""Pluggable embedding providers. Default: local sentence-transformers."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .config import Settings


class Embedder(ABC):
    dim: int

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 array of L2-normalised embeddings."""


def _normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class LocalEmbedder(Embedder):
    """sentence-transformers model running locally (no API key)."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # lazy import

        self.model = SentenceTransformer(model_name)
        # method was renamed across sentence-transformers versions
        if hasattr(self.model, "get_embedding_dimension"):
            self.dim = self.model.get_embedding_dimension()
        else:
            self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return _normalize(vecs)


class AzureOpenAIEmbedder(Embedder):
    """Azure OpenAI embeddings (e.g. text-embedding-3-small)."""

    def __init__(self, settings: Settings):
        from openai import AzureOpenAI  # lazy import

        if not settings.azure_openai_endpoint or not settings.azure_openai_api_key:
            raise ValueError(
                "AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY must be set "
                "for EMBEDDING_PROVIDER=azure_openai"
            )
        self.client = AzureOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
        )
        self.deployment = settings.azure_openai_embedding_deployment
        # discover dimensionality with a probe call
        probe = self.client.embeddings.create(model=self.deployment, input=["dim probe"])
        self.dim = len(probe.data[0].embedding)

    def embed(self, texts: list[str]) -> np.ndarray:
        resp = self.client.embeddings.create(model=self.deployment, input=texts)
        vecs = np.array([d.embedding for d in resp.data], dtype="float32")
        return _normalize(vecs)


def get_embedder(settings: Settings) -> Embedder:
    provider = settings.embedding_provider
    if provider == "local":
        return LocalEmbedder(settings.embedding_model)
    if provider == "azure_openai":
        return AzureOpenAIEmbedder(settings)
    raise ValueError(f"unknown EMBEDDING_PROVIDER: {provider!r}")
