"""Central configuration, loaded from environment / .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


def _get(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


@dataclass(frozen=True)
class Settings:
    # paths
    data_dir: str
    index_dir: str

    # backends
    vector_backend: str          # "faiss" | "azure_search"
    embedding_provider: str      # "local" | "azure_openai"

    # local embeddings
    embedding_model: str

    # azure openai embeddings
    azure_openai_endpoint: str
    azure_openai_api_key: str
    azure_openai_api_version: str
    azure_openai_embedding_deployment: str

    # azure ai search
    azure_search_endpoint: str
    azure_search_api_key: str
    azure_search_index: str

    # retrieval
    top_k: int

    # agent / llm
    llm_provider: str            # "anthropic" | "openai" | "ollama"
    agent_model: str
    agent_max_steps: int
    agent_max_tokens: int
    # anthropic
    anthropic_api_key: str
    # openai-compatible (OpenAI, Azure OpenAI, GitHub Models / Copilot, gateways)
    openai_api_key: str
    openai_base_url: str
    openai_model: str


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        data_dir=_get("DATA_DIR", "./data"),
        index_dir=_get("INDEX_DIR", "./index"),
        vector_backend=_get("VECTOR_BACKEND", "faiss").lower(),
        embedding_provider=_get("EMBEDDING_PROVIDER", "local").lower(),
        embedding_model=_get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        azure_openai_endpoint=_get("AZURE_OPENAI_ENDPOINT"),
        azure_openai_api_key=_get("AZURE_OPENAI_API_KEY"),
        azure_openai_api_version=_get("AZURE_OPENAI_API_VERSION", "2024-06-01"),
        azure_openai_embedding_deployment=_get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small"),
        azure_search_endpoint=_get("AZURE_SEARCH_ENDPOINT"),
        azure_search_api_key=_get("AZURE_SEARCH_API_KEY"),
        azure_search_index=_get("AZURE_SEARCH_INDEX", "config-rag"),
        top_k=int(_get("TOP_K", "5") or "5"),
        llm_provider=_get("LLM_PROVIDER", "anthropic").lower(),
        agent_model=_get("AGENT_MODEL", "claude-sonnet-4-6"),
        agent_max_steps=int(_get("AGENT_MAX_STEPS", "6") or "6"),
        agent_max_tokens=int(_get("AGENT_MAX_TOKENS", "1024") or "1024"),
        anthropic_api_key=_get("ANTHROPIC_API_KEY"),
        openai_api_key=_get("OPENAI_API_KEY"),
        openai_base_url=_get("OPENAI_BASE_URL"),
        openai_model=_get("OPENAI_MODEL"),
    )
