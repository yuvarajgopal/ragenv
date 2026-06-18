"""Central property registry API — Azure SQL backed, API-key authenticated.

Stores every entry from every .properties / .vmargs file, normalized by
app -> service -> category. TeamCity's register.py is the only writer; it sends
the nested payload below on every release. The RAG container indexes the same
files independently from Nexus — both stamped with the same release_version.

Payload (POST /registry/props):
    {
      "app": "TDVDS",
      "release_version": "<git-sha>",
      "services": {
        "trade-service":   {"host": {"TRADE-SERVER01": "trade01.com"}},
        "pricing-service": {"port": {"PRICE-SERVER.http": "9090"}}
      },
      "common": {"vmargs": ["-XX:+UseG1GC"]}
    }

Endpoints:
    POST /registry/props              upsert all properties for an app + drop stale
    GET  /registry/props/{app}        all properties (optional ?service= / ?category=)
    GET  /registry/hosts/{app}        all host entries for an app
    GET  /registry/hosts/{app}/{svc}  hosts for a specific service
    GET  /registry/apps               list registered apps + their release_version
    GET  /health                      DB status + per-app db vs index version drift

Run:
    uvicorn registry:app --host 0.0.0.0 --port 8001
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Generator

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, Security
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel, Field

from rag.logging_config import get_logger

if TYPE_CHECKING:
    import pyodbc

load_dotenv()
log = get_logger("registry")

# ---------------------------------------------------------------------------
# DB connection (Azure SQL / SQL Server via ODBC Driver 18)
# ---------------------------------------------------------------------------
def _conn_string() -> str:
    """Build the ODBC connection string from env.

    REGISTRY_DB_CONNECTION_STRING, if set, is used verbatim. Otherwise it is
    assembled from parts. Auth modes (REGISTRY_DB_AUTH):
      - "msi"   Managed Identity        (default; no secret in config)
      - "aad"   Entra default credential (az login / service principal env)
      - "sql"   SQL login               (needs REGISTRY_DB_USER / _PASS)
    """
    override = os.environ.get("REGISTRY_DB_CONNECTION_STRING", "").strip()
    if override:
        return override

    driver = os.environ.get("REGISTRY_DB_DRIVER", "ODBC Driver 18 for SQL Server")
    server = os.environ.get("REGISTRY_DB_HOST", "")
    database = os.environ.get("REGISTRY_DB_NAME", "config_registry")
    auth = os.environ.get("REGISTRY_DB_AUTH", "msi").lower()

    parts = [
        f"Driver={{{driver}}}",
        f"Server=tcp:{server},1433",
        f"Database={database}",
        "Encrypt=yes",
        "TrustServerCertificate=no",
        "Connection Timeout=30",
    ]
    if auth == "sql":
        parts.append(f"UID={os.environ.get('REGISTRY_DB_USER', '')}")
        parts.append(f"PWD={os.environ.get('REGISTRY_DB_PASS', '')}")
    elif auth == "aad":
        parts.append("Authentication=ActiveDirectoryDefault")
    else:  # msi
        parts.append("Authentication=ActiveDirectoryMsi")
    return ";".join(parts) + ";"


@contextmanager
def _db() -> "Generator[pyodbc.Connection, None, None]":
    import pyodbc
    # Driver-manager pooling: pyodbc reuses warm physical connections keyed by
    # the connection string, so connect-per-request is cheap.
    pyodbc.pooling = True
    conn = pyodbc.connect(_conn_string())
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
    import hmac
    if not _MASTER_KEY:
        raise HTTPException(status_code=500, detail="REGISTRY_API_KEY not configured on server.")
    # constant-time compare to avoid leaking the key via response timing
    if not hmac.compare_digest(key, _MASTER_KEY):
        raise HTTPException(status_code=403, detail="Invalid API key.")


# ---------------------------------------------------------------------------
# Schemas — the nested, "meaningful" payload
# ---------------------------------------------------------------------------
class CommonConfig(BaseModel):
    vmargs: list[str] = Field(default_factory=list)


class RegisterRequest(BaseModel):
    app: str = Field(..., examples=["TDVDS"])
    release_version: str = Field(..., examples=["a1b2c3d"])
    # services[service][category][prop_key] = value
    services: dict[str, dict[str, dict[str, str]]] = Field(default_factory=dict)
    common: CommonConfig = Field(default_factory=CommonConfig)


def _flatten(req: RegisterRequest) -> list[tuple[str, str, str, str]]:
    """Nested payload -> rows of (service, category, prop_key, value)."""
    rows: list[tuple[str, str, str, str]] = []
    for service, cats in req.services.items():
        for category, kv in cats.items():
            for prop_key, value in kv.items():
                rows.append((service, category, prop_key, value))
    for arg in req.common.vmargs:
        rows.append(("common", "vmarg", arg, arg))
    return rows


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Config Property Registry",
    version="2.0.0",
    description="Central registry for all service properties. API-key authenticated.",
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    db_versions: dict[str, str] = {}
    try:
        with _db() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT app, MAX(release_version) FROM property_registry GROUP BY app"
            )
            db_versions = {r[0]: r[1] for r in cur.fetchall()}
    except Exception as exc:
        log.error("health: DB check failed: %s", exc)
        # don't leak connection internals to the caller
        return {"status": "degraded", "db": "unreachable"}

    from rag.config import get_settings
    from rag.ingest import read_index_version
    s = get_settings()

    # API + RAG share this container, so we can compare the DB's release versions
    # against the version the local FAISS index was built with → detect drift.
    index_meta = read_index_version(s) or {}
    index_version = index_meta.get("release_version")
    distinct_db = set(db_versions.values())
    in_sync = bool(index_version) and distinct_db <= {index_version}

    return {
        "status": "ok",
        "db": "connected",
        "vector_backend": s.vector_backend,
        "embedding_provider": s.embedding_provider,
        "llm_provider": s.llm_provider,
        "index_version": index_version,
        "db_versions": db_versions,
        "in_sync": in_sync,
    }


@app.get("/registry/apps")
def list_apps(_: None = Depends(require_api_key)) -> dict:
    with _db() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT app, MAX(release_version) AS release_version, MAX(updated_at) AS updated_at "
            "FROM property_registry GROUP BY app ORDER BY app"
        )
        return {"apps": [
            {"app": r[0], "release_version": r[1], "updated_at": str(r[2])}
            for r in cur.fetchall()
        ]}


@app.get("/registry/props/{app_name}")
def get_props(
    app_name: str,
    service: str | None = Query(None, description="restrict to one service"),
    category: str | None = Query(None, description="host | port | memory | vmarg | common"),
    _: None = Depends(require_api_key),
) -> dict:
    """All properties for an app, optionally filtered by service and/or category."""
    conditions, params = ["app = ?"], [app_name]
    if service:
        conditions.append("service = ?")
        params.append(service)
    if category:
        conditions.append("category = ?")
        params.append(category)

    with _db() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT service, category, prop_key, value, release_version, updated_at "
            "FROM property_registry WHERE " + " AND ".join(conditions) +
            " ORDER BY service, category, prop_key",
            params,
        )
        rows = cur.fetchall()

    if not rows:
        detail = f"No properties found for app='{app_name}'"
        if service:
            detail += f", service='{service}'"
        if category:
            detail += f", category='{category}'"
        raise HTTPException(status_code=404, detail=detail + ".")

    return {
        "app": app_name,
        "service": service,
        "category": category,
        "count": len(rows),
        "properties": [
            {"service": r[0], "category": r[1], "prop_key": r[2], "value": r[3],
             "release_version": r[4], "updated_at": str(r[5])}
            for r in rows
        ],
    }


@app.get("/registry/hosts/{app_name}")
def get_all_hosts(app_name: str, _: None = Depends(require_api_key)) -> dict:
    """All host entries for an app."""
    with _db() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT service, prop_key, value FROM property_registry "
            "WHERE app = ? AND category = 'host' ORDER BY service, prop_key",
            [app_name],
        )
        rows = cur.fetchall()

    if not rows:
        raise HTTPException(status_code=404, detail=f"No hosts found for app '{app_name}'.")

    return {
        "app": app_name,
        "count": len(rows),
        "hosts": [{"service": r[0], "node": r[1], "host": r[2]} for r in rows],
    }


@app.get("/registry/hosts/{app_name}/{service_name}")
def get_service_hosts(app_name: str, service_name: str, _: None = Depends(require_api_key)) -> dict:
    """Hosts for a specific service within an app."""
    with _db() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT prop_key, value FROM property_registry "
            "WHERE app = ? AND service = ? AND category = 'host' ORDER BY prop_key",
            [app_name, service_name],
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
        "hosts": [{"node": r[0], "host": r[1]} for r in rows],
    }


@app.post("/registry/props", status_code=200)
def register_props(req: RegisterRequest, _: None = Depends(require_api_key)) -> dict:
    """Upsert all properties for an app, then delete any that are no longer present.

    Every current row is stamped with this release_version; stale rows keep an
    older version and are removed in the same transaction. Called by register.py
    on every release.
    """
    import pyodbc

    rows = _flatten(req)
    if not rows:
        raise HTTPException(status_code=400, detail="No entries provided.")

    merge = """
        MERGE dbo.property_registry AS tgt
        USING (SELECT ? AS app, ? AS service, ? AS category,
                      ? AS prop_key, ? AS value, ? AS release_version) AS src
          ON  tgt.app = src.app AND tgt.service = src.service
          AND tgt.category = src.category AND tgt.prop_key = src.prop_key
        WHEN MATCHED THEN
            UPDATE SET value = src.value, release_version = src.release_version,
                       updated_at = SYSUTCDATETIME()
        WHEN NOT MATCHED THEN
            INSERT (app, service, category, prop_key, value, release_version)
            VALUES (src.app, src.service, src.category, src.prop_key,
                    src.value, src.release_version);
    """
    try:
        with _db() as conn:
            cur = conn.cursor()
            cur.fast_executemany = True
            cur.executemany(
                merge,
                [(req.app, s, c, k, v, req.release_version) for (s, c, k, v) in rows],
            )
            # drop anything for this app not refreshed by the current release
            cur.execute(
                "DELETE FROM property_registry WHERE app = ? AND release_version <> ?",
                [req.app, req.release_version],
            )
            deleted = cur.rowcount
    except pyodbc.Error as exc:
        log.error("register_props failed for app=%s: %s", req.app, exc)
        raise HTTPException(status_code=500, detail="database error")

    log.info("registered app=%s rows=%d deleted=%d version=%s",
             req.app, len(rows), deleted, req.release_version)
    return {"registered": len(rows), "deleted": deleted,
            "app": req.app, "release_version": req.release_version}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("registry:app", host="0.0.0.0", port=8001, reload=False)
