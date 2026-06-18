# Config RAG — How It Works & What's Done

## Purpose
A system that makes ~20 applications' configuration (`.properties` / `.vmargs`) both
**exactly queryable** (structured registry in a database) and **semantically searchable**
(RAG + an LLM agent), from a single source of truth: the git repo.

## Architecture (2 runtime units + CI)
```
git repo (data/<app>/*.properties|*.vmargs)  ──  SOURCE OF TRUTH
        │
        ▼  TeamCity build (one commit SHA = release_version)
   ┌─────────────────────────────────────────────────────────────┐
   │ (a) register.py  → parse files → POST API → Azure SQL        │
   │ (b) bundle data/ → Nexus tgz                                 │
   └─────────────────────────────────────────────────────────────┘
        │ (b)
        ▼
   App container (API + RAG, one process)
     • FastAPI: property CRUD + lookups (Azure SQL via pyodbc)
     • RAG: pull tgz → parse files → embed → FAISS (on startup)
     • /health reports DB version vs index version (drift = visible)

   App servers ← properties tgz (for their own runtime; not read by RAG)
```

## How it works
- **Structured path (DB):** `register.py` parses each app's files with the shared parser
  (`rag/configio.py`) into a nested **app → service → category → key/value** payload and
  upserts it into Azure SQL. `service` = first dotted key segment; vmargs are app-wide
  (`common`). The API serves exact lookups (`/registry/props`, `/registry/hosts/...`).
- **Semantic path (RAG):** the container parses the same files into one *enriched sentence
  per line* (includes app + service + meaning), embeds them (local MiniLM by default,
  Azure OpenAI optional), and stores vectors in FAISS. `cli.py query` does raw retrieval;
  `cli.py ask`/`chat` runs an **LLM agent** that calls a `search_config` tool, filters by
  app, and answers with citations.
- **Pluggable backends:** embeddings, vector store, and LLM each swap via one `.env` value.

## How drift is avoided
The DB and the index are **two derivations of one git commit**. Both are stamped with the
same `release_version` (git SHA). The single guarantee that keeps them identical: **both
sides use the same parser** (`rag/configio.py`) — the API never gets its own copy. The DB
upsert deletes any keys not in the current release; the container re-indexes only when the
SHA changes (`ingest_if_changed`); `/health` flags `in_sync=false` if versions diverge.

## What was done (production hardening)
| Area | Done |
|---|---|
| Shared parser | One `configio.py`; removed 5 duplicated copies across ops scripts + RAG |
| DB | Ported MySQL → **Azure SQL (pyodbc)**; MERGE upsert; **stale-key delete**; pooling |
| Payload | Nested app→service→category; `service` a first-class field end-to-end |
| Drift | git-SHA version stamp on DB + index; version-aware startup ingest; `/health` check |
| Incremental | Per-app re-ingest (`replace_app`) without re-embedding other apps |
| Robustness | Embedding-dimension guard (fails loud on model change) |
| Ops | Structured logging; constant-time API-key compare; OData-injection escaping |
| Repro | `requirements.lock` (exact pins) |

## Evaluation (retrieval, local MiniLM)
| Query | Top hit | Score |
|---|---|---|
| "https port for pricing" | `pricing-service…https = 9443` ✓ | 0.56 |
| "trade service hostnames" | `trade-service.TRADE-SERVER02 = trade02.com` ✓ | 0.64 |
| "maximum jvm heap size" | `…PRICE-SERVER.max = -Xmx16g` ✓ | 0.62 |
| "garbage collector setting" | wrong (returned heap, not `-XX:+UseG1GC`) ✗ | 0.29 |

**Finding:** the small local embedding model handles natural-language keys well but is weak
on terse JVM flag tokens. This is acceptable by design — RAG is for fuzzy NL questions; the
**exact paths cover precise lookups**. The GC flag RAG missed resolves cleanly via both the
DB (`GET /registry/props/TDVDS?category=vmarg` → `-XX:+UseG1GC`) and the local file system
(`getprops.py TDVDS --category vmarg`), which share the same `configio` parser. To also
improve RAG itself: use the agentic `ask` path, or `EMBEDDING_PROVIDER=azure_openai`.

## Open items (deferred)
- **Automated tests + CI** (none yet).
- **FAISS concurrency / atomic writes** (no lock between simultaneous re-ingests).
- **Live DB verification** — the pyodbc/Azure SQL path is written but not yet run against a
  real Azure SQL instance.
