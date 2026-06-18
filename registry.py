"""Central property registry API — API-key authenticated.

Stores every key=value entry from every .properties / .vmargs file.
TeamCity SCPs config files to the server, then calls this API.

Endpoints:
    POST /registry/props              upsert all properties for an app (MySQL)
    GET  /registry/props/{app}        all properties (optional ?category= filter)
    GET  /registry/hosts/{app}        all host entries for an app
    GET  /registry/hosts/{app}/{svc}  hosts for a specific service prefix
    GET  /registry/apps               list registered apps
    POST /ingest                      rebuild RAG embeddings → vector store
    GET  /health                      DB + vector store status

Run:
    uvicorn registry:app --host 0.0.0.0 --port 8001
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Generator

import pymysql
import pymysql.cursors
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, Security
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel, Field

load_dotenv()

# ---------------------------------------------------------------------------
# DB
# ---------------------------------------------------------------------------
_DB = dict(
    host=os.environ.get("REGISTRY_DB_HOST", "localhost"),
    port=int(os.environ.get("REGISTRY_DB_PORT", "3306")),
    user=os.environ.get("REGISTRY_DB_USER", ""),
    password=os.environ.get("REGISTRY_DB_PASS", ""),
    database=os.environ.get("REGISTRY_DB_NAME", "config_registry"),
    cursorclass=pymysql.cursors.DictCursor,
    autocommit=False,
)
_SSL_CA = os.environ.get("REGISTRY_DB_SSL_CA", "")


@contextmanager
def _db() -> Generator[pymysql.Connection, None, None]:
    conn = pymysql.connect(**_DB, ssl={"ca": _SSL_CA} if _SSL_CA else None)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Auth — one master key
# ---------------------------------------------------------------------------
_MASTER_KEY = os.environ.get("REGISTRY_API_KEY", "")
_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)


def require_api_key(key: str = Security(_key_header)) -> None:
    if not _MASTER_KEY:
        raise HTTPException(status_code=500, detail="REGISTRY_API_KEY not configured on server.")
    if key != _MASTER_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key.")


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class PropertyEntry(BaseModel):
    prop_key:    str = Field(..., examples=["trade-service.TRADE-SERVICE01"])
    value:       str = Field(..., examples=["trade01.com"])
    category:    str = Field("property", examples=["host", "port", "memory", "vmarg"])
    source_file: str = Field(..., examples=["host.properties"])


class RegisterRequest(BaseModel):
    app:     str = Field(..., examples=["TDVDS"])
    entries: list[PropertyEntry]


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Config Property Registry",
    version="1.0.0",
    description="Central registry for all service properties. API-key authenticated.",
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    try:
        with _db() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
    except Exception as exc:
        return {"status": "degraded", "db": str(exc)}

    from rag.config import get_settings
    s = get_settings()
    return {
        "status": "ok",
        "db": "connected",
        "vector_backend": s.vector_backend,
        "embedding_provider": s.embedding_provider,
        "llm_provider": s.llm_provider,
    }


@app.get("/registry/apps")
def list_apps(_: None = Depends(require_api_key)) -> dict:
    with _db() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT DISTINCT app FROM property_registry ORDER BY app")
            return {"apps": [r["app"] for r in cur.fetchall()]}


@app.get("/registry/props/{app_name}")
def get_props(
    app_name: str,
    category: str | None = Query(None, description="host | port | memory | vmarg | common"),
    _: None = Depends(require_api_key),
) -> dict:
    """All properties for an app, optionally filtered by category."""
    conditions, params = ["app=%s"], [app_name]
    if category:
        conditions.append("category=%s")
        params.append(category)

    with _db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT prop_key, value, category, source_file, updated_at "
                "FROM property_registry WHERE " + " AND ".join(conditions) + " ORDER BY prop_key",
                params,
            )
            rows = cur.fetchall()

    if not rows:
        detail = f"No properties found for app='{app_name}'"
        if category:
            detail += f", category='{category}'"
        raise HTTPException(status_code=404, detail=detail + ".")

    return {
        "app": app_name,
        "category": category,
        "count": len(rows),
        "properties": [
            {"prop_key": r["prop_key"], "value": r["value"],
             "category": r["category"], "source_file": r["source_file"],
             "updated_at": str(r["updated_at"])}
            for r in rows
        ],
    }


@app.get("/registry/hosts/{app_name}")
def get_all_hosts(app_name: str, _: None = Depends(require_api_key)) -> dict:
    """All host entries for an app."""
    with _db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT prop_key, value FROM property_registry "
                "WHERE app=%s AND category='host' ORDER BY prop_key",
                (app_name,),
            )
            rows = cur.fetchall()

    if not rows:
        raise HTTPException(status_code=404, detail=f"No hosts found for app '{app_name}'.")

    return {
        "app": app_name,
        "count": len(rows),
        "hosts": [{"service_key": r["prop_key"], "host": r["value"]} for r in rows],
    }


@app.get("/registry/hosts/{app_name}/{service_name}")
def get_service_hosts(app_name: str, service_name: str, _: None = Depends(require_api_key)) -> dict:
    """Hosts for a specific service prefix within an app (LIKE 'service.')."""
    with _db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT prop_key, value FROM property_registry "
                "WHERE app=%s AND category='host' AND prop_key LIKE %s ORDER BY prop_key",
                (app_name, f"{service_name}.%"),
            )
            rows = cur.fetchall()

    if not rows:
        raise HTTPException(
            status_code=404,
            detail=f"No hosts found for app='{app_name}', service='{service_name}'.",
        )

    return {
        "app": app_name,
        "service": service_name,
        "count": len(rows),
        "hosts": [{"service_key": r["prop_key"], "host": r["value"]} for r in rows],
    }


@app.post("/registry/props", status_code=200)
def register_props(req: RegisterRequest, _: None = Depends(require_api_key)) -> dict:
    """Upsert all properties for an app. Called by register.py on every release."""
    if not req.entries:
        raise HTTPException(status_code=400, detail="No entries provided.")
    with _db() as conn:
        with conn.cursor() as cur:
            for e in req.entries:
                cur.execute(
                    """
                    INSERT INTO property_registry (app, prop_key, value, category, source_file)
                    VALUES (%s, %s, %s, %s, %s)
                    ON DUPLICATE KEY UPDATE
                        value=VALUES(value), category=VALUES(category),
                        source_file=VALUES(source_file), updated_at=NOW()
                    """,
                    (req.app, e.prop_key, e.value, e.category, e.source_file),
                )
    return {"registered": len(req.entries), "app": req.app}


class IngestRequest(BaseModel):
    app: str | None = Field(
        None,
        description="Re-embed only this app (incremental). Omit to rebuild all apps.",
        examples=["TDVDS"],
    )


@app.post("/ingest", status_code=200)
def ingest(req: IngestRequest | None = None, _: None = Depends(require_api_key)) -> dict:
    """Rebuild RAG embeddings from DATA_DIR and push to the vector store.

    Pass {"app": "<name>"} to re-embed just one app instead of everything.
    """
    app_name = req.app if req else None
    try:
        from rag.ingest import ingest as rag_ingest
        count = rag_ingest(verbose=False, app=app_name)
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return {"indexed": count}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("registry:app", host="0.0.0.0", port=8001, reload=False)
