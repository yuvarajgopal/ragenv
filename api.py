"""FastAPI service for the config RAG — query it remotely over HTTP.

Run:
    uvicorn api:app --host 0.0.0.0 --port 8000
    # or: python api.py

Interactive docs at http://<host>:8000/docs

Endpoints:
    GET  /health           -> active config + index status
    POST /query            -> raw semantic retrieval (no LLM, no quota)
    POST /ask              -> agentic, grounded answer with sources (uses LLM)
    POST /ingest           -> (re)build the index from DATA_DIR
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag.config import get_settings
from rag.ingest import ingest

settings = get_settings()
app = FastAPI(
    title="Config RAG API",
    version="0.1.0",
    description="Retrieve and answer questions over .properties / .vmargs config files.",
)


# --------------------------------------------------------------------------- #
# Lazy singletons (loaded once, on first use)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _retriever():
    from rag.retriever import Retriever
    return Retriever(settings)


@lru_cache(maxsize=1)
def _agent():
    from rag.agent import RagAgent
    return RagAgent(settings)


def _index_ready() -> bool:
    if settings.vector_backend != "faiss":
        return True
    return os.path.exists(os.path.join(settings.index_dir, "faiss.index"))


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class QueryRequest(BaseModel):
    question: str = Field(..., examples=["what https port does REF-SERVER use?"])
    top_k: int | None = Field(None, ge=1, le=50)
    app: str | None = Field(None, examples=["orders-service"],
                            description="optional: restrict retrieval to one app")


class Source(BaseModel):
    app: str | None = None
    file: str | None = None
    key: str | None = None
    value: str | None = None
    text: str | None = None
    score: float | None = None


class QueryResponse(BaseModel):
    question: str
    results: list[Source]


class AskResponse(BaseModel):
    question: str
    answer: str
    steps: int
    sources: list[Source]


class IngestResponse(BaseModel):
    indexed: int


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "index_ready": _index_ready(),
        "vector_backend": settings.vector_backend,
        "embedding_provider": settings.embedding_provider,
        "llm_provider": settings.llm_provider,
        "model": settings.openai_model or settings.agent_model,
    }


@app.get("/apps")
def apps() -> dict[str, list[str]]:
    try:
        return {"apps": _retriever().list_apps()}
    except FileNotFoundError:
        raise HTTPException(status_code=409, detail="index not built; POST /ingest first")


@app.post("/ingest", response_model=IngestResponse)
def do_ingest() -> IngestResponse:
    try:
        n = ingest(settings, verbose=False)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    _retriever.cache_clear()
    _agent.cache_clear()
    return IngestResponse(indexed=n)


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    """Raw semantic retrieval — no LLM, no API quota required."""
    if not _index_ready():
        raise HTTPException(status_code=409, detail="index not built; POST /ingest first")
    try:
        hits = _retriever().search(req.question, k=req.top_k, app=req.app)
    except FileNotFoundError:
        raise HTTPException(status_code=409, detail="index not built; POST /ingest first")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    results = [
        Source(
            app=h.metadata.get("app"),
            file=h.metadata.get("file"),
            key=h.metadata.get("key") or h.metadata.get("arg"),
            value=h.metadata.get("value"),
            text=h.text,
            score=round(h.score, 4),
        )
        for h in hits
    ]
    return QueryResponse(question=req.question, results=results)


@app.post("/ask", response_model=AskResponse)
def ask(req: QueryRequest) -> AskResponse:
    """Agentic, grounded answer with citations — uses the configured LLM."""
    if not _index_ready():
        raise HTTPException(status_code=409, detail="index not built; POST /ingest first")
    try:
        result = _agent().ask(req.question)
    except FileNotFoundError:
        raise HTTPException(status_code=409, detail="index not built; POST /ingest first")
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        if "insufficient_quota" in msg or "429" in msg:
            raise HTTPException(
                status_code=402,
                detail="LLM quota exceeded; add billing or use POST /query (no LLM).",
            )
        raise HTTPException(status_code=500, detail=msg)

    sources: list[Source] = []
    for s in result.searches:
        for r in s["results"]:
            sources.append(Source(**r))
    return AskResponse(
        question=req.question,
        answer=result.answer,
        steps=result.steps,
        sources=sources,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
